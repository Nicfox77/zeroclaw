//! Codex-style multi-file patch editing.

use async_trait::async_trait;
use serde_json::json;
use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};
use zeroclaw_api::tool::{Tool, ToolOutput, ToolResult, with_ephemeral_workspace_warning};
use zeroclaw_config::policy::SecurityPolicy;

const BEGIN_PATCH: &str = "*** Begin Patch";
const END_PATCH: &str = "*** End Patch";
const ADD_FILE_PREFIX: &str = "*** Add File: ";
const UPDATE_FILE_PREFIX: &str = "*** Update File: ";
const DELETE_FILE_PREFIX: &str = "*** Delete File: ";
const MOVE_TO_PREFIX: &str = "*** Move to: ";
const END_OF_FILE_MARKER: &str = "*** End of File";
const MAX_PATCH_CHANGES: usize = 128;

static QUARANTINE_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Apply one Codex-style patch containing add, update, and delete operations.
pub struct ApplyPatchTool {
    security: Arc<SecurityPolicy>,
    persistent_writes: bool,
}

impl ApplyPatchTool {
    pub fn new(security: Arc<SecurityPolicy>) -> Self {
        Self {
            security,
            persistent_writes: true,
        }
    }

    pub fn new_with_persistence(security: Arc<SecurityPolicy>, persistent_writes: bool) -> Self {
        Self {
            security,
            persistent_writes,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParsedChange {
    Add {
        path: String,
        lines: Vec<String>,
    },
    Delete {
        path: String,
    },
    Update {
        path: String,
        move_to: Option<String>,
        hunks: Vec<UpdateHunk>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct UpdateHunk {
    anchor: Option<String>,
    lines: Vec<HunkLine>,
    end_of_file: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HunkLine {
    kind: HunkLineKind,
    text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HunkLineKind {
    Context,
    Remove,
    Add,
}

#[derive(Debug)]
struct PreparedChange {
    display_path: String,
    path: PathBuf,
    parent: cap_std::fs::Dir,
    file_name: OsString,
    kind: PreparedKind,
}

#[derive(Debug)]
enum PreparedKind {
    Add {
        content: String,
    },
    Update {
        original: String,
        content: String,
    },
    Move {
        original: String,
        content: String,
        destination: ResolvedTarget,
        destination_display: String,
        permissions: std::fs::Permissions,
    },
    Delete {
        original: String,
        permissions: std::fs::Permissions,
    },
}

#[derive(Debug)]
enum AppliedChange {
    Add {
        parent: cap_std::fs::Dir,
        file_name: OsString,
        identity: same_file::Handle,
    },
    Update {
        parent: cap_std::fs::Dir,
        file_name: OsString,
        original: String,
        file: tokio::fs::File,
    },
    Move {
        source: PathBuf,
        destination: PathBuf,
        source_parent: cap_std::fs::Dir,
        source_name: OsString,
        destination_parent: cap_std::fs::Dir,
        destination_name: OsString,
        original: String,
        permissions: std::fs::Permissions,
        strategy: MoveStrategy,
        file: tokio::fs::File,
        destination_file: Option<tokio::fs::File>,
    },
    Delete {
        parent: cap_std::fs::Dir,
        file_name: OsString,
        original: String,
        permissions: std::fs::Permissions,
    },
}

#[derive(Debug, Clone, Copy)]
enum MoveStrategy {
    Renamed,
    Copied,
}

#[derive(Debug, Clone)]
struct FileLine {
    body: String,
    ending: String,
}

fn open_regular_file_no_follow(
    parent: &cap_std::fs::Dir,
    file_name: &OsStr,
    writable: bool,
) -> std::io::Result<std::fs::File> {
    use cap_fs_ext::{FollowSymlinks, OpenOptionsFollowExt};

    let mut options = cap_std::fs::OpenOptions::new();
    options
        .read(true)
        .write(writable)
        .follow(FollowSymlinks::No);
    #[cfg(unix)]
    {
        use cap_std::fs::OpenOptionsExt;
        options.custom_flags(rustix::fs::OFlags::NONBLOCK.bits() as i32);
    }
    let file = parent.open_with(file_name, &options)?.into_std();
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::other("path is not a regular file"));
    }
    Ok(file)
}

fn read_regular_file_no_follow(
    parent: &cap_std::fs::Dir,
    file_name: &OsStr,
) -> std::io::Result<(String, std::fs::Permissions)> {
    let mut file = open_regular_file_no_follow(parent, file_name, false)?;
    let permissions = file.metadata()?.permissions();
    let mut content = String::new();
    file.read_to_string(&mut content)?;
    Ok((content, permissions))
}

fn create_new_file_no_follow(
    parent: &cap_std::fs::Dir,
    file_name: &OsStr,
) -> std::io::Result<std::fs::File> {
    use cap_fs_ext::{FollowSymlinks, OpenOptionsFollowExt};

    let mut options = cap_std::fs::OpenOptions::new();
    options
        .write(true)
        .create_new(true)
        .follow(FollowSymlinks::No);
    Ok(parent.open_with(file_name, &options)?.into_std())
}

#[async_trait]
impl Tool for ApplyPatchTool {
    fn name(&self) -> &str {
        "apply_patch"
    }

    fn description(&self) -> &str {
        "Apply a multi-file patch using Codex patch syntax. Start with '*** Begin Patch' and end with '*** End Patch'. Use '*** Update File: path' with hunks of space-prefixed context, '-' removals, and '+' additions; add '*** Move to: new_path' to move the updated file, and '*** End of File' when a hunk must match at EOF. Use '*** Add File: path' with '+' lines, and '*** Delete File: path'. Paths and every hunk are validated before any file is written. Update hunks must match exactly once; add an '@@ exact unique context line' before a hunk when its context is otherwise ambiguous. A patch may contain at most 128 file changes."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": {
                "patch": {
                    "type": "string",
                    "description": "Patch text beginning with '*** Begin Patch' and ending with '*** End Patch'. Update lines must include their leading space, minus, or plus marker. Paths are workspace-relative unless an absolute path is permitted by policy."
                }
            },
            "required": ["patch"]
        })
    }

    async fn execute(&self, args: serde_json::Value) -> anyhow::Result<ToolResult> {
        let patch = args
            .get("patch")
            .and_then(|value| value.as_str())
            .ok_or_else(|| {
                ::zeroclaw_log::record!(
                    WARN,
                    ::zeroclaw_log::Event::new(module_path!(), ::zeroclaw_log::Action::Reject)
                        .with_outcome(::zeroclaw_log::EventOutcome::Failure)
                        .with_attrs(serde_json::json!({"param": "patch"})),
                    "apply_patch: missing patch parameter"
                );
                anyhow::Error::msg("Missing 'patch' parameter")
            })?;

        if !self.security.can_act() {
            return Ok(failure("Action blocked: autonomy is read-only"));
        }

        let parsed = match parse_patch(patch) {
            Ok(parsed) => parsed,
            Err(error) => return Ok(failure(error)),
        };

        let prepared = match self.prepare_changes(parsed).await {
            Ok(prepared) => prepared,
            Err(error) => return Ok(failure(error)),
        };

        let mut result = self.apply_prepared(prepared).await;
        if !self.persistent_writes && result.success {
            result.output.map_text(with_ephemeral_workspace_warning);
        }
        Ok(result)
    }
}

impl ApplyPatchTool {
    async fn prepare_changes(
        &self,
        changes: Vec<ParsedChange>,
    ) -> Result<Vec<PreparedChange>, String> {
        if changes.len() > MAX_PATCH_CHANGES {
            return Err(format!(
                "patch contains {} file changes; the maximum is {MAX_PATCH_CHANGES}",
                changes.len()
            ));
        }
        let mut prepared = Vec::with_capacity(changes.len());
        let mut seen_paths = HashSet::new();

        for change in changes {
            let prepared_change = match change {
                ParsedChange::Add { path, lines } => {
                    let target = self.resolve_target(&path, false, true).await?;
                    if !seen_paths.insert(target.path.clone()) {
                        return Err(format!("duplicate path in patch: {path}"));
                    }
                    let content = serialize_added_lines(&lines);
                    PreparedChange {
                        display_path: path,
                        path: target.path,
                        parent: target.parent,
                        file_name: target.file_name,
                        kind: PreparedKind::Add { content },
                    }
                }
                ParsedChange::Delete { path } => {
                    let target = self.resolve_target(&path, true, false).await?;
                    if !seen_paths.insert(target.path.clone()) {
                        return Err(format!("duplicate path in patch: {path}"));
                    }
                    let (original, permissions) =
                        read_regular_file_no_follow(&target.parent, &target.file_name).map_err(
                            |error| format!("failed to read {path} before deleting it: {error}"),
                        )?;
                    PreparedChange {
                        display_path: path,
                        path: target.path,
                        parent: target.parent,
                        file_name: target.file_name,
                        kind: PreparedKind::Delete {
                            original,
                            permissions,
                        },
                    }
                }
                ParsedChange::Update {
                    path,
                    move_to,
                    hunks,
                } => {
                    let target = self.resolve_target(&path, true, false).await?;
                    if !seen_paths.insert(target.path.clone()) {
                        return Err(format!("duplicate path in patch: {path}"));
                    }
                    let (original, permissions) =
                        read_regular_file_no_follow(&target.parent, &target.file_name).map_err(
                            |error| format!("failed to read {path} before updating it: {error}"),
                        )?;
                    let content = apply_hunks(&original, &hunks)
                        .map_err(|error| format!("{path}: {error}"))?;
                    if content == original && move_to.is_none() {
                        return Err(format!("{path}: patch did not change the file"));
                    }
                    if let Some(destination_display) = move_to {
                        let destination = self
                            .resolve_target(&destination_display, false, true)
                            .await?;
                        if destination.path == target.path {
                            return Err(format!(
                                "{path}: move destination is the same as the source"
                            ));
                        }
                        if !seen_paths.insert(destination.path.clone()) {
                            return Err(format!("duplicate path in patch: {destination_display}"));
                        }
                        PreparedChange {
                            display_path: path,
                            path: target.path,
                            parent: target.parent,
                            file_name: target.file_name,
                            kind: PreparedKind::Move {
                                original,
                                content,
                                destination,
                                destination_display,
                                permissions,
                            },
                        }
                    } else {
                        PreparedChange {
                            display_path: path,
                            path: target.path,
                            parent: target.parent,
                            file_name: target.file_name,
                            kind: PreparedKind::Update { original, content },
                        }
                    }
                }
            };
            prepared.push(prepared_change);
        }

        Ok(prepared)
    }

    async fn resolve_target(
        &self,
        path: &str,
        must_exist: bool,
        must_not_exist: bool,
    ) -> Result<ResolvedTarget, String> {
        if path.is_empty() {
            return Err("patch path must not be empty".into());
        }
        if path.contains('\0') {
            return Err(format!("path not allowed: contains null byte: {path}"));
        }
        if Path::new(path)
            .components()
            .any(|component| matches!(component, Component::ParentDir))
        {
            return Err(format!("path not allowed by security policy: {path}"));
        }
        if !self.security.is_path_allowed(path) {
            return Err(format!("path blocked by security policy: {path}"));
        }

        let full_path = self.security.resolve_tool_path(path);
        let Some(parent_path) = full_path.parent() else {
            return Err(format!("invalid path, missing parent directory: {path}"));
        };

        let mut existing_ancestor = parent_path;
        loop {
            match tokio::fs::symlink_metadata(existing_ancestor).await {
                Ok(_) => break,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    let Some(next) = existing_ancestor.parent() else {
                        return Err(format!("path has no existing parent directory: {path}"));
                    };
                    existing_ancestor = next;
                }
                Err(error) => {
                    return Err(format!("failed to inspect path {path}: {error}"));
                }
            }
        }

        let canonical_ancestor = tokio::fs::canonicalize(existing_ancestor)
            .await
            .map_err(|error| format!("failed to resolve path {path}: {error}"))?;
        let missing_suffix = parent_path
            .strip_prefix(existing_ancestor)
            .map_err(|_| format!("failed to bind path to its resolved parent: {path}"))?;
        if !missing_suffix.as_os_str().is_empty() {
            return Err(format!(
                "parent directory must already exist before applying a patch: {path}"
            ));
        }

        if !self.security.is_resolved_path_allowed(&canonical_ancestor) {
            return Err(self
                .security
                .resolved_path_violation_message(&canonical_ancestor));
        }

        let Some(file_name) = full_path.file_name() else {
            return Err(format!("invalid path, missing file name: {path}"));
        };
        let file_name = file_name.to_os_string();
        let target = canonical_ancestor.join(&file_name);
        if !self.security.is_resolved_path_allowed(&target) {
            return Err(self.security.resolved_path_violation_message(&target));
        }
        if self.security.is_runtime_config_path(&full_path)
            || self.security.is_runtime_config_path(&target)
        {
            return Err(self.security.runtime_config_violation_message(&target));
        }

        let parent =
            crate::helpers::filesystem_boundary::open_absolute_dir_nofollow(&canonical_ancestor)
                .map_err(|error| format!("failed to bind parent directory for {path}: {error}"))?;

        match parent.symlink_metadata(&file_name) {
            Ok(metadata) => {
                if metadata.is_symlink() {
                    return Err(format!(
                        "refusing to patch through symlink: {}",
                        target.display()
                    ));
                }
                if !metadata.is_file() {
                    return Err(format!("patch target is not a regular file: {path}"));
                }
                if must_not_exist {
                    return Err(format!("file already exists: {path}"));
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                if must_exist {
                    return Err(format!("file does not exist: {path}"));
                }
            }
            Err(error) => {
                return Err(format!("failed to inspect target file {path}: {error}"));
            }
        }

        Ok(ResolvedTarget {
            path: target,
            parent,
            file_name,
        })
    }

    async fn apply_prepared(&self, changes: Vec<PreparedChange>) -> ToolResult {
        let mut applied = Vec::with_capacity(changes.len());
        let mut output = Vec::with_capacity(changes.len());

        for change in changes {
            let PreparedChange {
                display_path,
                path,
                parent,
                file_name,
                kind,
            } = change;
            let apply_result = match kind {
                PreparedKind::Add { content } => {
                    match create_new_file_no_follow(&parent, &file_name) {
                        Ok(file) => {
                            let identity = file
                                .try_clone()
                                .map_err(|error| error.to_string())
                                .and_then(|clone| {
                                    same_file::Handle::from_file(clone)
                                        .map_err(|error| error.to_string())
                                });
                            match identity {
                                Ok(identity) => {
                                    let mut file = tokio::fs::File::from_std(file);
                                    applied.push(AppliedChange::Add {
                                        parent,
                                        file_name,
                                        identity,
                                    });
                                    if let Err(error) = file.write_all(content.as_bytes()).await {
                                        Err(format!(
                                            "failed to write added file {display_path}: {error}"
                                        ))
                                    } else if let Err(error) = file.flush().await {
                                        Err(format!(
                                            "failed to flush added file {display_path}: {error}"
                                        ))
                                    } else {
                                        output.push(format!("added {display_path}"));
                                        Ok(())
                                    }
                                }
                                Err(error) => {
                                    let file = tokio::fs::File::from_std(file);
                                    let cleanup =
                                        remove_owned_file(&file, &parent, &file_name).await.err();
                                    let cleanup = cleanup
                                        .map(|error| format!("; cleanup also failed: {error}"))
                                        .unwrap_or_default();
                                    Err(format!(
                                        "failed to bind added file {display_path}: {error}{cleanup}"
                                    ))
                                }
                            }
                        }
                        Err(error) => Err(format!("failed to add file {display_path}: {error}")),
                    }
                }
                PreparedKind::Update { original, content } => {
                    match self
                        .open_unchanged_regular_file(
                            &parent,
                            &file_name,
                            &original,
                            &display_path,
                            true,
                        )
                        .await
                    {
                        Ok(mut file) => {
                            let write_result = replace_open_file(&mut file, &content).await;
                            applied.push(AppliedChange::Update {
                                parent,
                                file_name,
                                original: original.clone(),
                                file,
                            });
                            match write_result {
                                Ok(()) => {
                                    output.push(format!("updated {display_path}"));
                                    Ok(())
                                }
                                Err(error) => {
                                    Err(format!("failed to update {display_path}: {error}"))
                                }
                            }
                        }
                        Err(error) => Err(error),
                    }
                }
                PreparedKind::Move {
                    original,
                    content,
                    destination:
                        ResolvedTarget {
                            path: destination_path,
                            parent: destination_parent,
                            file_name: destination_name,
                        },
                    destination_display,
                    permissions,
                } => {
                    match self
                        .open_unchanged_regular_file(
                            &parent,
                            &file_name,
                            &original,
                            &display_path,
                            true,
                        )
                        .await
                    {
                        Ok(mut file) => {
                            match rename_no_replace(
                                &parent,
                                &file_name,
                                &destination_parent,
                                &destination_name,
                            ) {
                                Ok(()) => {
                                    match ensure_open_file_matches_entry(
                                        &file,
                                        &destination_parent,
                                        &destination_name,
                                    )
                                    .await
                                    {
                                        Ok(()) => {
                                            let update_result = if content == original {
                                                Ok(())
                                            } else {
                                                replace_open_file(&mut file, &content).await
                                            };
                                            applied.push(AppliedChange::Move {
                                                source: path.clone(),
                                                destination: destination_path.clone(),
                                                source_parent: parent,
                                                source_name: file_name,
                                                destination_parent,
                                                destination_name,
                                                original: original.clone(),
                                                permissions: permissions.clone(),
                                                strategy: MoveStrategy::Renamed,
                                                file,
                                                destination_file: None,
                                            });
                                            match update_result {
                                                Ok(()) => {
                                                    output.push(format!(
                                                        "moved {display_path} to {destination_display}"
                                                    ));
                                                    Ok(())
                                                }
                                                Err(error) => Err(format!(
                                                    "failed to update renamed file {destination_display}: {error}"
                                                )),
                                            }
                                        }
                                        Err(error) => Err(format!(
                                            "refusing to use {destination_display}: {error}; the destination was left in place instead of moving an unverified entry back to {display_path}"
                                        )),
                                    }
                                }
                                Err(error) if error.kind() == std::io::ErrorKind::Unsupported => {
                                    match create_move_destination(
                                        &destination_parent,
                                        &destination_name,
                                        &destination_display,
                                        &content,
                                        &permissions,
                                    )
                                    .await
                                    {
                                        Ok(destination_file) => {
                                            let source_result = async {
                                                ensure_open_file_matches_entry(
                                                    &destination_file,
                                                    &destination_parent,
                                                    &destination_name,
                                                )
                                                .await
                                                .map_err(|error| {
                                                    format!(
                                                        "refusing to remove move source {display_path} because destination {destination_display} changed: {error}"
                                                    )
                                                })?;
                                                remove_owned_file(&file, &parent, &file_name)
                                                    .await
                                                    .map_err(|error| {
                                                        format!(
                                                            "failed to remove move source {display_path}: {error}"
                                                        )
                                                    })
                                            }
                                            .await;
                                            match source_result {
                                                Ok(()) => {
                                                    applied.push(AppliedChange::Move {
                                                        source: path.clone(),
                                                        destination: destination_path.clone(),
                                                        source_parent: parent,
                                                        source_name: file_name,
                                                        destination_parent,
                                                        destination_name,
                                                        original: original.clone(),
                                                        permissions: permissions.clone(),
                                                        strategy: MoveStrategy::Copied,
                                                        file,
                                                        destination_file: Some(destination_file),
                                                    });
                                                    output.push(format!(
                                                        "moved {display_path} to {destination_display}"
                                                    ));
                                                    Ok(())
                                                }
                                                Err(error) => {
                                                    let cleanup = remove_owned_file(
                                                        &destination_file,
                                                        &destination_parent,
                                                        &destination_name,
                                                    )
                                                    .await
                                                    .err();
                                                    let cleanup = cleanup
                                                        .map(|error| {
                                                            format!(
                                                                "; destination cleanup failed: {error}"
                                                            )
                                                        })
                                                        .unwrap_or_default();
                                                    Err(format!("{error}{cleanup}"))
                                                }
                                            }
                                        }
                                        Err(error) => Err(error),
                                    }
                                }
                                Err(error) => Err(format!(
                                    "failed to move {display_path} to {destination_display}: {error}"
                                )),
                            }
                        }
                        Err(error) => Err(error),
                    }
                }
                PreparedKind::Delete {
                    original,
                    permissions,
                } => match self
                    .open_unchanged_regular_file(
                        &parent,
                        &file_name,
                        &original,
                        &display_path,
                        false,
                    )
                    .await
                {
                    Ok(file) => match remove_owned_file(&file, &parent, &file_name).await {
                        Ok(()) => {
                            applied.push(AppliedChange::Delete {
                                parent,
                                file_name,
                                original: original.clone(),
                                permissions: permissions.clone(),
                            });
                            output.push(format!("deleted {display_path}"));
                            Ok(())
                        }
                        Err(error) => Err(format!("failed to delete {display_path}: {error}")),
                    },
                    Err(error) => Err(error),
                },
            };

            if let Err(error) = apply_result {
                let rollback_errors = rollback(applied).await;
                if rollback_errors.is_empty() {
                    return failure(format!("{error}; all earlier changes were rolled back"));
                }
                return failure(format!(
                    "{error}; rollback was incomplete: {}",
                    rollback_errors.join("; ")
                ));
            }
        }

        success(format!(
            "Applied patch ({} file change{}): {}",
            output.len(),
            if output.len() == 1 { "" } else { "s" },
            output.join(", ")
        ))
    }

    async fn open_unchanged_regular_file(
        &self,
        parent: &cap_std::fs::Dir,
        file_name: &OsStr,
        expected: &str,
        display_path: &str,
        writable: bool,
    ) -> Result<tokio::fs::File, String> {
        let file = open_regular_file_no_follow(parent, file_name, writable).map_err(|error| {
            format!(
                "failed to open {display_path} without following symlinks before writing: {error}"
            )
        })?;
        let mut file = tokio::fs::File::from_std(file);
        let metadata = file.metadata().await.map_err(|error| {
            format!("failed to inspect opened file {display_path} before writing: {error}")
        })?;
        if !metadata.is_file() {
            return Err(format!(
                "refusing to patch {display_path}: opened handle is not a regular file"
            ));
        }
        file.seek(std::io::SeekFrom::Start(0))
            .await
            .map_err(|error| format!("failed to seek {display_path} before reading: {error}"))?;
        let mut current = String::new();
        file.read_to_string(&mut current)
            .await
            .map_err(|error| format!("failed to re-read {display_path} before writing: {error}"))?;
        file.seek(std::io::SeekFrom::Start(0))
            .await
            .map_err(|error| format!("failed to seek {display_path} before writing: {error}"))?;
        if current != expected {
            return Err(format!(
                "refusing to patch {display_path}: file changed after validation"
            ));
        }
        Ok(file)
    }
}

#[derive(Debug)]
struct ResolvedTarget {
    path: PathBuf,
    parent: cap_std::fs::Dir,
    file_name: OsString,
}

async fn ensure_open_file_matches_entry(
    file: &tokio::fs::File,
    parent: &cap_std::fs::Dir,
    file_name: &OsStr,
) -> std::io::Result<()> {
    let file_metadata = file.metadata().await?;
    if !file_metadata.is_file() {
        return Err(std::io::Error::other(
            "the path no longer identifies the validated open file",
        ));
    }

    let cloned = file.try_clone().await?.into_std().await;
    let opened_handle = same_file::Handle::from_file(cloned)?;
    let entry_handle =
        same_file::Handle::from_file(open_regular_file_no_follow(parent, file_name, false)?)?;
    if opened_handle != entry_handle {
        return Err(std::io::Error::other(
            "the path no longer identifies the validated open file",
        ));
    }
    Ok(())
}

async fn replace_open_file(file: &mut tokio::fs::File, content: &str) -> std::io::Result<()> {
    file.set_len(0).await?;
    file.seek(std::io::SeekFrom::Start(0)).await?;
    file.write_all(content.as_bytes()).await?;
    file.flush().await
}

async fn create_move_destination(
    destination_parent: &cap_std::fs::Dir,
    destination_name: &OsStr,
    destination_display: &str,
    content: &str,
    permissions: &std::fs::Permissions,
) -> Result<tokio::fs::File, String> {
    let file =
        create_new_file_no_follow(destination_parent, destination_name).map_err(|error| {
            format!("failed to create move destination {destination_display}: {error}")
        })?;
    let mut file = tokio::fs::File::from_std(file);

    let write_result = async {
        file.write_all(content.as_bytes()).await?;
        file.flush().await?;
        file.set_permissions(permissions.clone()).await
    }
    .await;
    if let Err(error) = write_result {
        let cleanup = remove_owned_file(&file, destination_parent, destination_name)
            .await
            .err();
        let cleanup = cleanup
            .map(|error| format!("; destination cleanup failed: {error}"))
            .unwrap_or_default();
        return Err(format!(
            "failed to populate move destination {destination_display}: {error}{cleanup}"
        ));
    }

    ensure_open_file_matches_entry(&file, destination_parent, destination_name)
        .await
        .map_err(|error| {
            format!(
                "refusing to use move destination {destination_display}: {error}; the unexpected path entry was left in place"
            )
        })?;
    Ok(file)
}

async fn remove_owned_file(
    file: &tokio::fs::File,
    parent: &cap_std::fs::Dir,
    file_name: &OsStr,
) -> std::io::Result<()> {
    let quarantined = quarantine_entry(file, parent, file_name).await?;
    match parent.remove_file(&quarantined) {
        Ok(()) => Ok(()),
        Err(error) => {
            let restore = restore_quarantined_entry(parent, &quarantined, file_name);
            match restore {
                Ok(()) => Err(error),
                Err(restore_error) => Err(std::io::Error::other(format!(
                    "failed to remove validated entry: {error}; restoring its original name also failed: {restore_error}"
                ))),
            }
        }
    }
}

fn next_quarantine_name() -> OsString {
    let sequence = QUARANTINE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    OsString::from(format!(
        ".zeroclaw-patch-{}-{nanos}-{sequence}.tmp",
        std::process::id()
    ))
}

async fn quarantine_entry(
    file: &tokio::fs::File,
    parent: &cap_std::fs::Dir,
    file_name: &OsStr,
) -> std::io::Result<OsString> {
    for _ in 0..16 {
        let quarantined = next_quarantine_name();
        match rename_no_replace(parent, file_name, parent, &quarantined) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) if error.kind() == std::io::ErrorKind::Unsupported => {
                move_via_hard_link_no_replace(parent, file_name, &quarantined)?;
            }
            Err(error) => return Err(error),
        }

        match ensure_open_file_matches_entry(file, parent, &quarantined).await {
            Ok(()) => return Ok(quarantined),
            Err(error) => {
                let restore = restore_quarantined_entry(parent, &quarantined, file_name);
                return Err(match restore {
                    Ok(()) => error,
                    Err(restore_error) => std::io::Error::other(format!(
                        "validated entry changed before removal: {error}; restoring it also failed: {restore_error}"
                    )),
                });
            }
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "could not allocate a unique quarantine name",
    ))
}

async fn quarantine_for_rollback(
    file: &tokio::fs::File,
    destination_parent: &cap_std::fs::Dir,
    destination_name: &OsStr,
    source_parent: &cap_std::fs::Dir,
) -> std::io::Result<OsString> {
    for _ in 0..16 {
        let quarantined = next_quarantine_name();
        match rename_no_replace(
            destination_parent,
            destination_name,
            source_parent,
            &quarantined,
        ) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }

        match ensure_open_file_matches_entry(file, source_parent, &quarantined).await {
            Ok(()) => return Ok(quarantined),
            Err(error) => {
                let restore = rename_no_replace(
                    source_parent,
                    &quarantined,
                    destination_parent,
                    destination_name,
                );
                return Err(match restore {
                    Ok(()) => error,
                    Err(restore_error) => std::io::Error::other(format!(
                        "destination changed before rollback: {error}; restoring it also failed: {restore_error}"
                    )),
                });
            }
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "could not allocate a unique quarantine name",
    ))
}

fn restore_quarantined_entry(
    parent: &cap_std::fs::Dir,
    quarantined: &OsStr,
    file_name: &OsStr,
) -> std::io::Result<()> {
    match rename_no_replace(parent, quarantined, parent, file_name) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::Unsupported => {
            move_via_hard_link_no_replace(parent, quarantined, file_name)
        }
        Err(error) => Err(error),
    }
}

fn move_via_hard_link_no_replace(
    parent: &cap_std::fs::Dir,
    source: &OsStr,
    destination: &OsStr,
) -> std::io::Result<()> {
    parent.hard_link(source, parent, destination)?;
    match parent.remove_file(source) {
        Ok(()) => Ok(()),
        Err(error) => {
            let _ = parent.remove_file(destination);
            Err(error)
        }
    }
}

async fn write_new_regular_file_no_follow(
    parent: &cap_std::fs::Dir,
    file_name: &OsStr,
    content: &str,
    permissions: Option<std::fs::Permissions>,
) -> std::io::Result<()> {
    let file = create_new_file_no_follow(parent, file_name)?;
    let mut file = tokio::fs::File::from_std(file);
    let write_result = async {
        file.write_all(content.as_bytes()).await?;
        file.flush().await?;
        match permissions {
            Some(permissions) => file.set_permissions(permissions).await,
            None => Ok(()),
        }
    }
    .await;
    if let Err(error) = write_result {
        let _ = remove_owned_file(&file, parent, file_name).await;
        return Err(error);
    }
    Ok(())
}

fn failure(message: impl Into<String>) -> ToolResult {
    ToolResult {
        success: false,
        output: ToolOutput::default(),
        error: Some(message.into()),
    }
}

fn success(message: impl Into<String>) -> ToolResult {
    ToolResult {
        success: true,
        output: ToolOutput::text(message),
        error: None,
    }
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn rename_no_replace(
    source_parent: &cap_std::fs::Dir,
    source_name: &OsStr,
    destination_parent: &cap_std::fs::Dir,
    destination_name: &OsStr,
) -> std::io::Result<()> {
    use rustix::io::Errno;

    match rustix::fs::renameat_with(
        source_parent,
        source_name,
        destination_parent,
        destination_name,
        rustix::fs::RenameFlags::NOREPLACE,
    ) {
        Ok(()) => Ok(()),
        Err(error)
            if [
                Errno::XDEV,
                Errno::INVAL,
                Errno::NOSYS,
                Errno::NOTSUP,
                Errno::OPNOTSUPP,
            ]
            .contains(&error) =>
        {
            Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                format!("atomic no-replace rename unavailable: {error}"),
            ))
        }
        Err(error) => Err(std::io::Error::from(error)),
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
fn rename_no_replace(
    _source_parent: &cap_std::fs::Dir,
    _source_name: &OsStr,
    _destination_parent: &cap_std::fs::Dir,
    _destination_name: &OsStr,
) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "atomic no-replace rename is unavailable on this platform",
    ))
}

async fn rollback(applied: Vec<AppliedChange>) -> Vec<String> {
    let mut errors = Vec::new();
    for change in applied.into_iter().rev() {
        let result = match change {
            AppliedChange::Add {
                parent,
                file_name,
                identity,
            } => {
                async {
                    let current_file = open_regular_file_no_follow(&parent, &file_name, false)?;
                    let current = same_file::Handle::from_file(current_file.try_clone()?)?;
                    if current != identity {
                        Err(std::io::Error::other(
                            "refusing to remove an added path replaced after the patch",
                        ))
                    } else {
                        let current_file = tokio::fs::File::from_std(current_file);
                        remove_owned_file(&current_file, &parent, &file_name).await
                    }
                }
                .await
            }
            AppliedChange::Update {
                parent,
                file_name,
                original,
                mut file,
                ..
            } => {
                async {
                    ensure_open_file_matches_entry(&file, &parent, &file_name).await?;
                    replace_open_file(&mut file, &original).await
                }
                .await
            }
            AppliedChange::Move {
                source,
                destination,
                source_parent,
                source_name,
                destination_parent,
                destination_name,
                original,
                permissions,
                strategy,
                file,
                destination_file,
            } => match strategy {
                MoveStrategy::Renamed => {
                    rollback_renamed_move(
                        &source_parent,
                        &source_name,
                        &destination_parent,
                        &destination_name,
                        &original,
                        &permissions,
                        file,
                    )
                    .await
                }
                MoveStrategy::Copied => match destination_file {
                    Some(destination_file) => {
                        rollback_copied_move(
                            &source,
                            &source_parent,
                            &source_name,
                            &destination,
                            &destination_parent,
                            &destination_name,
                            &original,
                            permissions,
                            file,
                            destination_file,
                        )
                        .await
                    }
                    None => Err(std::io::Error::other(
                        "copied move is missing its destination file handle",
                    )),
                },
            },
            AppliedChange::Delete {
                parent,
                file_name,
                original,
                permissions,
                ..
            } => {
                write_new_regular_file_no_follow(&parent, &file_name, &original, Some(permissions))
                    .await
            }
        };
        if let Err(error) = result {
            errors.push(error.to_string());
        }
    }
    errors
}

async fn rollback_renamed_move(
    source_parent: &cap_std::fs::Dir,
    source_name: &OsStr,
    destination_parent: &cap_std::fs::Dir,
    destination_name: &OsStr,
    original: &str,
    permissions: &std::fs::Permissions,
    mut file: tokio::fs::File,
) -> std::io::Result<()> {
    ensure_open_file_matches_entry(&file, destination_parent, destination_name).await?;
    let quarantined =
        match quarantine_for_rollback(&file, destination_parent, destination_name, source_parent)
            .await
        {
            Ok(quarantined) => quarantined,
            Err(error) if error.kind() == std::io::ErrorKind::Unsupported => {
                write_new_regular_file_no_follow(
                    source_parent,
                    source_name,
                    original,
                    Some(permissions.clone()),
                )
                .await?;
                return remove_owned_file(&file, destination_parent, destination_name).await;
            }
            Err(error) => return Err(error),
        };

    if let Err(error) = rename_no_replace(source_parent, &quarantined, source_parent, source_name) {
        let restore = rename_no_replace(
            source_parent,
            &quarantined,
            destination_parent,
            destination_name,
        );
        return Err(match restore {
            Ok(()) => error,
            Err(restore_error) => std::io::Error::other(format!(
                "failed to restore the move source: {error}; restoring the destination also failed: {restore_error}"
            )),
        });
    }

    ensure_open_file_matches_entry(&file, source_parent, source_name).await?;
    replace_open_file(&mut file, original).await?;
    file.set_permissions(permissions.clone()).await
}

async fn rollback_copied_move(
    source: &Path,
    source_parent: &cap_std::fs::Dir,
    source_name: &OsStr,
    destination: &Path,
    destination_parent: &cap_std::fs::Dir,
    destination_name: &OsStr,
    original: &str,
    permissions: std::fs::Permissions,
    _source_file: tokio::fs::File,
    destination_file: tokio::fs::File,
) -> std::io::Result<()> {
    if let Err(error) =
        write_new_regular_file_no_follow(source_parent, source_name, original, Some(permissions))
            .await
    {
        return Err(std::io::Error::other(format!(
            "failed to restore move source {}: {error}; the moved destination was retained",
            source.display()
        )));
    }
    remove_owned_file(&destination_file, destination_parent, destination_name)
        .await
        .map_err(|error| {
            std::io::Error::other(format!(
                "restored move source but failed to remove moved destination {}: {error}",
                destination.display()
            ))
        })
}

fn parse_patch(patch: &str) -> Result<Vec<ParsedChange>, String> {
    let mut lines = patch.lines().enumerate().peekable();
    match lines.next() {
        Some((_, line)) if line.trim() == BEGIN_PATCH => {}
        Some((line_number, _)) => {
            return Err(format!(
                "invalid patch at line {}: expected '{BEGIN_PATCH}'",
                line_number + 1
            ));
        }
        None => return Err(format!("empty patch: expected '{BEGIN_PATCH}'")),
    }

    let mut changes = Vec::new();
    let mut saw_end = false;
    while let Some((line_number, line)) = lines.next() {
        let line_number = line_number + 1;
        if line.trim() == END_PATCH {
            saw_end = true;
            let remaining: Vec<_> = lines.collect();
            if let Some((line_number, _line)) = remaining
                .into_iter()
                .find(|(_, line)| !line.trim().is_empty())
            {
                return Err(format!(
                    "invalid patch at line {}: content after '{END_PATCH}'",
                    line_number + 1
                ));
            }
            break;
        }

        let header_kind = if let Some(path) = line.strip_prefix(ADD_FILE_PREFIX) {
            Some((PatchHeaderKind::Add, path))
        } else if let Some(path) = line.strip_prefix(UPDATE_FILE_PREFIX) {
            Some((PatchHeaderKind::Update, path))
        } else {
            line.strip_prefix(DELETE_FILE_PREFIX)
                .map(|path| (PatchHeaderKind::Delete, path))
        };
        let Some((kind, path)) = header_kind else {
            return Err(format!(
                "invalid patch at line {line_number}: expected a file header or '{END_PATCH}'"
            ));
        };
        if path.is_empty() {
            return Err(format!("invalid patch at line {line_number}: empty path"));
        }

        let mut body = Vec::new();
        while let Some((body_line_number, body_line)) = lines.peek().copied() {
            if is_patch_delimiter(body_line) {
                break;
            }
            lines.next();
            body.push((body_line_number + 1, body_line));
        }

        let change = match kind {
            PatchHeaderKind::Add => ParsedChange::Add {
                path: path.to_string(),
                lines: parse_add_lines(&body)?,
            },
            PatchHeaderKind::Delete => {
                if let Some((line_number, line)) = body.first() {
                    return Err(format!(
                        "invalid delete at line {line_number}: unexpected body line '{line}'"
                    ));
                }
                ParsedChange::Delete {
                    path: path.to_string(),
                }
            }
            PatchHeaderKind::Update => {
                let (move_to, hunks) = parse_update(&body)?;
                ParsedChange::Update {
                    path: path.to_string(),
                    move_to,
                    hunks,
                }
            }
        };
        changes.push(change);
    }

    if !saw_end {
        return Err(format!("invalid patch: missing '{END_PATCH}'"));
    }
    if changes.is_empty() {
        return Err("invalid patch: contains no file operations".into());
    }
    Ok(changes)
}

/// Summarize an `apply_patch` request without exposing patch contents.
///
/// Approval and progress surfaces use this to show the affected paths and
/// operation counts while keeping the full patch in the structured tool call.
pub fn summarize_patch(patch: &str) -> Result<String, String> {
    let changes = parse_patch(patch)?;
    let mut adds = 0usize;
    let mut updates = 0usize;
    let mut moves = 0usize;
    let mut deletes = 0usize;
    let mut paths = Vec::with_capacity(changes.len());

    for change in &changes {
        match change {
            ParsedChange::Add { path, .. } => {
                adds += 1;
                paths.push(format!("add {path}"));
            }
            ParsedChange::Update { path, move_to, .. } => {
                updates += 1;
                if let Some(destination) = move_to {
                    moves += 1;
                    paths.push(format!("move {path} -> {destination}"));
                } else {
                    paths.push(format!("update {path}"));
                }
            }
            ParsedChange::Delete { path } => {
                deletes += 1;
                paths.push(format!("delete {path}"));
            }
        }
    }

    let mut counts = Vec::new();
    for (label, count) in [
        ("add", adds),
        ("update", updates.saturating_sub(moves)),
        ("move", moves),
        ("delete", deletes),
    ] {
        if count > 0 {
            counts.push(format!("{count} {label}"));
        }
    }
    let first_paths = paths.iter().take(4).cloned().collect::<Vec<_>>().join(", ");
    let remaining = paths.len().saturating_sub(4);
    let suffix = if remaining > 0 {
        format!(", and {remaining} more")
    } else {
        String::new()
    };
    Ok(format!(
        "{} file change{} ({}){}{}",
        changes.len(),
        if changes.len() == 1 { "" } else { "s" },
        counts.join(", "),
        if first_paths.is_empty() { "" } else { ": " },
        first_paths,
    ) + &suffix)
}

#[derive(Debug, Clone, Copy)]
enum PatchHeaderKind {
    Add,
    Update,
    Delete,
}

fn is_patch_delimiter(line: &str) -> bool {
    line.trim() == END_PATCH
        || line.starts_with(ADD_FILE_PREFIX)
        || line.starts_with(UPDATE_FILE_PREFIX)
        || line.starts_with(DELETE_FILE_PREFIX)
}

fn parse_add_lines(body: &[(usize, &str)]) -> Result<Vec<String>, String> {
    body.iter()
        .map(|(line_number, line)| {
            if let Some(content) = line.strip_prefix('+') {
                Ok(content.to_string())
            } else {
                Err(format!(
                    "invalid add at line {line_number}: every content line must start with '+'"
                ))
            }
        })
        .collect()
}

fn parse_update(body: &[(usize, &str)]) -> Result<(Option<String>, Vec<UpdateHunk>), String> {
    let mut move_to = None;
    let mut hunk_lines = Vec::new();
    let mut saw_hunk_content = false;

    for (line_number, line) in body {
        if let Some(destination) = line.strip_prefix(MOVE_TO_PREFIX) {
            if move_to.is_some() {
                return Err(format!(
                    "invalid update at line {line_number}: duplicate '{MOVE_TO_PREFIX}' header"
                ));
            }
            if saw_hunk_content {
                return Err(format!(
                    "invalid update at line {line_number}: '{MOVE_TO_PREFIX}' must precede all hunks"
                ));
            }
            if destination.is_empty() {
                return Err(format!(
                    "invalid update at line {line_number}: move destination is empty"
                ));
            }
            move_to = Some(destination.to_string());
        } else {
            saw_hunk_content = true;
            hunk_lines.push((*line_number, *line));
        }
    }

    if hunk_lines.is_empty() && move_to.is_some() {
        return Ok((move_to, Vec::new()));
    }
    Ok((move_to, parse_update_hunks(&hunk_lines)?))
}

fn parse_update_hunks(body: &[(usize, &str)]) -> Result<Vec<UpdateHunk>, String> {
    let mut hunks = Vec::new();
    let mut current: Option<UpdateHunk> = None;
    let mut saw_end_of_file = false;

    for (line_number, line) in body {
        if line.trim() == END_OF_FILE_MARKER {
            if saw_end_of_file {
                return Err(format!(
                    "invalid update at line {line_number}: duplicate '{END_OF_FILE_MARKER}'"
                ));
            }
            let Some(hunk) = current.as_mut() else {
                return Err(format!(
                    "invalid update at line {line_number}: '{END_OF_FILE_MARKER}' has no hunk"
                ));
            };
            hunk.end_of_file = true;
            saw_end_of_file = true;
            continue;
        }
        if saw_end_of_file {
            if line.trim().is_empty() {
                continue;
            }
            return Err(format!(
                "invalid update at line {line_number}: content after '{END_OF_FILE_MARKER}'"
            ));
        }
        if let Some(anchor) = line.strip_prefix("@@") {
            if let Some(hunk) = current.take() {
                validate_hunk(&hunk)?;
                hunks.push(hunk);
            }
            let anchor = anchor.trim();
            current = Some(UpdateHunk {
                anchor: (!anchor.is_empty()).then(|| anchor.to_string()),
                lines: Vec::new(),
                end_of_file: false,
            });
            continue;
        }

        let hunk = current.get_or_insert_with(|| UpdateHunk {
            anchor: None,
            lines: Vec::new(),
            end_of_file: false,
        });
        let (kind, text) = if let Some(text) = line.strip_prefix(' ') {
            (HunkLineKind::Context, text)
        } else if let Some(text) = line.strip_prefix('-') {
            (HunkLineKind::Remove, text)
        } else if let Some(text) = line.strip_prefix('+') {
            (HunkLineKind::Add, text)
        } else if line.is_empty() {
            (HunkLineKind::Context, "")
        } else {
            return Err(format!(
                "invalid update at line {line_number}: expected ' ', '-', '+', or '@@'"
            ));
        };
        hunk.lines.push(HunkLine {
            kind,
            text: text.to_string(),
        });
    }

    if let Some(hunk) = current {
        validate_hunk(&hunk)?;
        hunks.push(hunk);
    }
    if hunks.is_empty() {
        return Err("update file operation contains no hunks".into());
    }
    Ok(hunks)
}

fn validate_hunk(hunk: &UpdateHunk) -> Result<(), String> {
    if !hunk
        .lines
        .iter()
        .any(|line| matches!(line.kind, HunkLineKind::Add | HunkLineKind::Remove))
    {
        return Err("update hunk contains no additions or removals".into());
    }
    Ok(())
}

fn serialize_added_lines(lines: &[String]) -> String {
    if lines.is_empty() {
        return String::new();
    }
    let mut content = String::new();
    for line in lines {
        content.push_str(line);
        content.push('\n');
    }
    content
}

fn apply_hunks(content: &str, hunks: &[UpdateHunk]) -> Result<String, String> {
    let mut lines = split_file_lines(content);
    let default_ending = preferred_line_ending(&lines);
    let mut cursor = 0usize;
    let pure_additions: Vec<_> = hunks
        .iter()
        .enumerate()
        .filter(|(_, hunk)| {
            !hunk
                .lines
                .iter()
                .any(|line| matches!(line.kind, HunkLineKind::Context | HunkLineKind::Remove))
        })
        .collect();

    // Codex appends a pure addition chunk at EOF. Validate its optional
    // context anchor against the original file before applying other hunks.
    for (hunk_index, hunk) in &pure_additions {
        if let Some(anchor) = hunk.anchor.as_deref() {
            unique_anchor_line(&lines, anchor, *hunk_index)?;
        }
    }

    for (hunk_index, hunk) in hunks.iter().enumerate() {
        let old_lines: Vec<&str> = hunk
            .lines
            .iter()
            .filter(|line| matches!(line.kind, HunkLineKind::Context | HunkLineKind::Remove))
            .map(|line| line.text.as_str())
            .collect();

        if old_lines.is_empty() {
            continue;
        }

        let anchor_floor = if let Some(anchor) = hunk.anchor.as_deref() {
            unique_anchor_line(&lines, anchor, hunk_index)?
        } else {
            0
        };
        let search_floor = cursor.max(anchor_floor);
        let mut matches = Vec::new();
        if old_lines.len() <= lines.len() {
            for start in search_floor..=lines.len() - old_lines.len() {
                if lines[start..start + old_lines.len()]
                    .iter()
                    .map(|line| line.body.as_str())
                    .eq(old_lines.iter().copied())
                {
                    matches.push(start);
                }
            }
        }
        if hunk.end_of_file {
            matches.retain(|start| start.saturating_add(old_lines.len()) == lines.len());
        }

        let start = match matches.as_slice() {
            [start] => *start,
            [] => {
                return Err(format!(
                    "hunk {} did not match the file at or after line {}",
                    hunk_index + 1,
                    search_floor + 1
                ));
            }
            _ => {
                return Err(format!(
                    "hunk {} matches {} places; add a unique '@@ exact line' anchor or more context{}",
                    hunk_index + 1,
                    matches.len(),
                    if hunk.end_of_file {
                        " at end of file"
                    } else {
                        ""
                    }
                ));
            }
        };

        let matched = &lines[start..start + old_lines.len()];
        let mut replacement = Vec::new();
        let mut matched_index = 0usize;
        for hunk_line in &hunk.lines {
            match hunk_line.kind {
                HunkLineKind::Context => {
                    replacement.push(matched[matched_index].clone());
                    matched_index += 1;
                }
                HunkLineKind::Remove => {
                    matched_index += 1;
                }
                HunkLineKind::Add => replacement.push(FileLine {
                    body: hunk_line.text.clone(),
                    ending: String::new(),
                }),
            }
        }

        let last_emitted_kind = hunk
            .lines
            .iter()
            .rev()
            .find(|line| line.kind != HunkLineKind::Remove)
            .map(|line| line.kind);
        let replacement_len = replacement.len();
        for (index, line) in replacement.iter_mut().enumerate() {
            let needs_separator_or_final_newline = line.ending.is_empty()
                && (index + 1 < replacement_len || last_emitted_kind == Some(HunkLineKind::Add));
            if needs_separator_or_final_newline {
                line.ending = default_ending.clone();
            }
        }

        lines.splice(start..start + old_lines.len(), replacement);
        cursor = start.saturating_add(replacement_len);
    }

    if !pure_additions.is_empty() {
        if lines.last().is_some_and(|line| line.ending.is_empty())
            && let Some(last) = lines.last_mut()
        {
            last.ending.clone_from(&default_ending);
        }
        for (_, hunk) in pure_additions {
            for hunk_line in &hunk.lines {
                if hunk_line.kind == HunkLineKind::Add {
                    lines.push(FileLine {
                        body: hunk_line.text.clone(),
                        ending: default_ending.clone(),
                    });
                }
            }
        }
    }

    Ok(join_file_lines(&lines))
}

fn unique_anchor_line(
    lines: &[FileLine],
    anchor: &str,
    hunk_index: usize,
) -> Result<usize, String> {
    let anchor_matches: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter_map(|(index, line)| (line.body == anchor).then_some(index))
        .collect();
    match anchor_matches.as_slice() {
        [index] => Ok(*index),
        [] => Err(format!(
            "hunk {} anchor '@@ {anchor}' did not match a complete line",
            hunk_index + 1
        )),
        _ => Err(format!(
            "hunk {} anchor '@@ {anchor}' matches {} complete lines; make it unique",
            hunk_index + 1,
            anchor_matches.len()
        )),
    }
}

fn split_file_lines(content: &str) -> Vec<FileLine> {
    if content.is_empty() {
        return Vec::new();
    }
    content
        .split_inclusive('\n')
        .map(|line| {
            if let Some(body) = line.strip_suffix("\r\n") {
                FileLine {
                    body: body.to_string(),
                    ending: "\r\n".into(),
                }
            } else if let Some(body) = line.strip_suffix('\n') {
                FileLine {
                    body: body.to_string(),
                    ending: "\n".into(),
                }
            } else {
                FileLine {
                    body: line.to_string(),
                    ending: String::new(),
                }
            }
        })
        .collect()
}

fn preferred_line_ending(lines: &[FileLine]) -> String {
    lines
        .iter()
        .find_map(|line| (!line.ending.is_empty()).then(|| line.ending.clone()))
        .unwrap_or_else(|| "\n".into())
}

fn join_file_lines(lines: &[FileLine]) -> String {
    let mut content = String::new();
    for line in lines {
        content.push_str(&line.body);
        content.push_str(&line.ending);
    }
    content
}

#[cfg(test)]
mod tests {
    use super::*;
    use zeroclaw_config::autonomy::AutonomyLevel;

    fn test_tool(workspace: &Path) -> ApplyPatchTool {
        ApplyPatchTool::new(Arc::new(SecurityPolicy {
            autonomy: AutonomyLevel::Supervised,
            workspace_dir: workspace.to_path_buf(),
            ..SecurityPolicy::default()
        }))
    }

    #[test]
    fn name_and_schema() {
        let directory = tempfile::tempdir().unwrap();
        let tool = test_tool(directory.path());
        assert_eq!(tool.name(), "apply_patch");
        let schema = tool.parameters_schema();
        assert!(schema["properties"]["patch"].is_object());
        assert!(
            schema["required"]
                .as_array()
                .unwrap()
                .contains(&json!("patch"))
        );
    }

    #[tokio::test]
    async fn updates_multiple_files() {
        let directory = tempfile::tempdir().unwrap();
        tokio::fs::write(directory.path().join("a.txt"), "alpha\n")
            .await
            .unwrap();
        tokio::fs::write(directory.path().join("b.txt"), "beta\n")
            .await
            .unwrap();
        let tool = test_tool(directory.path());

        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Update File: a.txt\n@@\n-alpha\n+ALPHA\n*** Update File: b.txt\n@@\n-beta\n+BETA\n*** End Patch\n"
            }))
            .await
            .unwrap();

        assert!(result.success, "error: {:?}", result.error);
        assert_eq!(
            tokio::fs::read_to_string(directory.path().join("a.txt"))
                .await
                .unwrap(),
            "ALPHA\n"
        );
        assert_eq!(
            tokio::fs::read_to_string(directory.path().join("b.txt"))
                .await
                .unwrap(),
            "BETA\n"
        );
        assert!(result.output.contains("updated a.txt"));
        assert!(result.output.contains("updated b.txt"));
    }

    #[tokio::test]
    async fn adds_and_deletes_files() {
        let directory = tempfile::tempdir().unwrap();
        tokio::fs::write(directory.path().join("remove.txt"), "old\n")
            .await
            .unwrap();
        let tool = test_tool(directory.path());

        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Add File: new.txt\n+hello\n+world\n*** Delete File: remove.txt\n*** End Patch\n"
            }))
            .await
            .unwrap();

        assert!(result.success, "error: {:?}", result.error);
        assert_eq!(
            tokio::fs::read_to_string(directory.path().join("new.txt"))
                .await
                .unwrap(),
            "hello\nworld\n"
        );
        assert!(
            !tokio::fs::try_exists(directory.path().join("remove.txt"))
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn rejects_unprefixed_blank_lines_in_added_files() {
        let directory = tempfile::tempdir().unwrap();
        let tool = test_tool(directory.path());

        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Add File: invalid.txt\n+one\n\n+three\n*** End Patch\n"
            }))
            .await
            .unwrap();

        assert!(!result.success);
        assert!(
            result
                .error
                .as_deref()
                .unwrap_or("")
                .contains("every content line must start with '+'")
        );
        assert!(
            !tokio::fs::try_exists(directory.path().join("invalid.txt"))
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn rejects_patches_above_the_file_descriptor_budget() {
        let directory = tempfile::tempdir().unwrap();
        let tool = test_tool(directory.path());
        let changes = (0..=MAX_PATCH_CHANGES)
            .map(|index| format!("*** Add File: file-{index}.txt\n+x\n"))
            .collect::<String>();
        let patch = format!("*** Begin Patch\n{changes}*** End Patch\n");

        let result = tool.execute(json!({ "patch": patch })).await.unwrap();

        assert!(!result.success);
        assert!(
            result
                .error
                .as_deref()
                .unwrap_or("")
                .contains("maximum is 128")
        );
        assert_eq!(
            std::fs::read_dir(directory.path()).unwrap().count(),
            0,
            "the patch must be rejected before any file is created"
        );
    }

    #[cfg(unix)]
    #[test]
    fn refusing_a_fifo_does_not_block() {
        let directory = tempfile::tempdir().unwrap();
        assert!(
            std::process::Command::new("mkfifo")
                .arg(directory.path().join("pipe"))
                .status()
                .unwrap()
                .success()
        );
        let parent =
            cap_std::fs::Dir::open_ambient_dir(directory.path(), cap_std::ambient_authority())
                .unwrap();
        let started = std::time::Instant::now();

        let error = open_regular_file_no_follow(&parent, OsStr::new("pipe"), false).unwrap_err();

        assert!(started.elapsed() < std::time::Duration::from_secs(1));
        assert!(error.to_string().contains("not a regular file"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn deletes_read_only_files() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("read-only.txt");
        tokio::fs::write(&path, "remove me\n").await.unwrap();
        tokio::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o444))
            .await
            .unwrap();
        let tool = test_tool(directory.path());

        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Delete File: read-only.txt\n*** End Patch\n"
            }))
            .await
            .unwrap();

        assert!(result.success, "error: {:?}", result.error);
        assert!(!tokio::fs::try_exists(path).await.unwrap());
    }

    #[tokio::test]
    async fn moves_a_file_and_applies_an_update() {
        let directory = tempfile::tempdir().unwrap();
        tokio::fs::write(directory.path().join("old.txt"), "before\n")
            .await
            .unwrap();
        let tool = test_tool(directory.path());

        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Update File: old.txt\n*** Move to: new.txt\n@@\n-before\n+after\n*** End Patch\n"
            }))
            .await
            .unwrap();

        assert!(result.success, "error: {:?}", result.error);
        assert!(
            !tokio::fs::try_exists(directory.path().join("old.txt"))
                .await
                .unwrap()
        );
        assert_eq!(
            tokio::fs::read_to_string(directory.path().join("new.txt"))
                .await
                .unwrap(),
            "after\n"
        );
        assert!(result.output.contains("moved old.txt to new.txt"));
    }

    #[tokio::test]
    async fn moves_a_file_without_changing_its_contents() {
        let directory = tempfile::tempdir().unwrap();
        tokio::fs::write(directory.path().join("old.txt"), "same\n")
            .await
            .unwrap();
        #[cfg(unix)]
        let original_inode = {
            use std::os::unix::fs::MetadataExt;
            tokio::fs::metadata(directory.path().join("old.txt"))
                .await
                .unwrap()
                .ino()
        };
        let tool = test_tool(directory.path());

        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Update File: old.txt\n*** Move to: new.txt\n*** End Patch\n"
            }))
            .await
            .unwrap();

        assert!(result.success, "error: {:?}", result.error);
        assert_eq!(
            tokio::fs::read_to_string(directory.path().join("new.txt"))
                .await
                .unwrap(),
            "same\n"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(
                tokio::fs::metadata(directory.path().join("new.txt"))
                    .await
                    .unwrap()
                    .ino(),
                original_inode,
                "same-filesystem moves must preserve inode identity"
            );
        }
    }

    #[tokio::test]
    async fn move_never_replaces_an_existing_destination() {
        let directory = tempfile::tempdir().unwrap();
        tokio::fs::write(directory.path().join("old.txt"), "source\n")
            .await
            .unwrap();
        tokio::fs::write(directory.path().join("new.txt"), "destination\n")
            .await
            .unwrap();
        let tool = test_tool(directory.path());

        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Update File: old.txt\n*** Move to: new.txt\n*** End Patch\n"
            }))
            .await
            .unwrap();

        assert!(!result.success);
        assert!(
            result
                .error
                .as_deref()
                .unwrap_or("")
                .contains("file already exists: new.txt")
        );
        assert_eq!(
            tokio::fs::read_to_string(directory.path().join("old.txt"))
                .await
                .unwrap(),
            "source\n"
        );
        assert_eq!(
            tokio::fs::read_to_string(directory.path().join("new.txt"))
                .await
                .unwrap(),
            "destination\n"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn moves_preserve_existing_hard_link_relationships() {
        use std::os::unix::fs::MetadataExt;

        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("old.txt");
        let linked = directory.path().join("linked.txt");
        tokio::fs::write(&source, "same inode\n").await.unwrap();
        tokio::fs::hard_link(&source, &linked).await.unwrap();
        let tool = test_tool(directory.path());

        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Update File: old.txt\n*** Move to: new.txt\n@@\n-same inode\n+updated inode\n*** End Patch\n"
            }))
            .await
            .unwrap();

        assert!(result.success, "error: {:?}", result.error);
        let destination = directory.path().join("new.txt");
        assert_eq!(
            tokio::fs::metadata(&destination).await.unwrap().ino(),
            tokio::fs::metadata(&linked).await.unwrap().ino(),
            "moving one hard link must not split the inode"
        );
        assert_eq!(
            tokio::fs::read_to_string(&linked).await.unwrap(),
            "updated inode\n"
        );
    }

    #[test]
    fn summary_reports_paths_and_operation_counts_without_content() {
        let patch = "*** Begin Patch\n*** Delete File: old.txt\n*** Add File: new.txt\n+replacement secret\n*** Update File: src/lib.rs\n@@\n-old secret\n+new secret\n*** End Patch\n";
        let summary = summarize_patch(patch).unwrap();
        assert!(summary.contains("3 file changes"));
        assert!(summary.contains("delete old.txt"));
        assert!(summary.contains("add new.txt"));
        assert!(summary.contains("update src/lib.rs"));
        assert!(!summary.contains("secret"));
    }

    #[tokio::test]
    async fn validates_every_change_before_writing_any_file() {
        let directory = tempfile::tempdir().unwrap();
        tokio::fs::write(directory.path().join("a.txt"), "alpha\n")
            .await
            .unwrap();
        let tool = test_tool(directory.path());

        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Update File: a.txt\n@@\n-alpha\n+ALPHA\n*** Update File: missing.txt\n@@\n-beta\n+BETA\n*** End Patch\n"
            }))
            .await
            .unwrap();

        assert!(!result.success);
        assert!(
            result
                .error
                .as_deref()
                .unwrap_or("")
                .contains("file does not exist: missing.txt")
        );
        assert_eq!(
            tokio::fs::read_to_string(directory.path().join("a.txt"))
                .await
                .unwrap(),
            "alpha\n"
        );
    }

    #[tokio::test]
    async fn rejects_ambiguous_update_context() {
        let directory = tempfile::tempdir().unwrap();
        tokio::fs::write(directory.path().join("a.txt"), "same\nsame\n")
            .await
            .unwrap();
        let tool = test_tool(directory.path());

        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Update File: a.txt\n@@\n-same\n+changed\n*** End Patch\n"
            }))
            .await
            .unwrap();

        assert!(!result.success);
        assert!(
            result
                .error
                .as_deref()
                .unwrap_or("")
                .contains("matches 2 places")
        );
        assert_eq!(
            tokio::fs::read_to_string(directory.path().join("a.txt"))
                .await
                .unwrap(),
            "same\nsame\n"
        );
    }

    #[tokio::test]
    async fn anchor_disambiguates_update_context() {
        let directory = tempfile::tempdir().unwrap();
        let original = "fn one() {\nsame\n}\nfn two() {\nsame\n}\n";
        tokio::fs::write(directory.path().join("a.txt"), original)
            .await
            .unwrap();
        let tool = test_tool(directory.path());

        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Update File: a.txt\n@@ fn two() {\n-same\n+changed\n*** End Patch\n"
            }))
            .await
            .unwrap();

        assert!(result.success, "error: {:?}", result.error);
        assert_eq!(
            tokio::fs::read_to_string(directory.path().join("a.txt"))
                .await
                .unwrap(),
            "fn one() {\nsame\n}\nfn two() {\nchanged\n}\n"
        );
    }

    #[tokio::test]
    async fn appends_a_pure_addition_chunk_at_end_of_file() {
        let directory = tempfile::tempdir().unwrap();
        tokio::fs::write(directory.path().join("a.txt"), "body\n")
            .await
            .unwrap();
        let tool = test_tool(directory.path());

        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Update File: a.txt\n@@\n+footer\n+last\n*** End Patch\n"
            }))
            .await
            .unwrap();

        assert!(result.success, "error: {:?}", result.error);
        assert_eq!(
            tokio::fs::read_to_string(directory.path().join("a.txt"))
                .await
                .unwrap(),
            "body\nfooter\nlast\n"
        );
    }

    #[tokio::test]
    async fn end_of_file_marker_anchors_the_final_hunk() {
        let directory = tempfile::tempdir().unwrap();
        tokio::fs::write(directory.path().join("a.txt"), "body\nnot last\n")
            .await
            .unwrap();
        let tool = test_tool(directory.path());

        let failed = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Update File: a.txt\n@@ body\n-body\n+changed\n*** End of File\n*** End Patch\n"
            }))
            .await
            .unwrap();
        assert!(!failed.success);
        assert_eq!(
            tokio::fs::read_to_string(directory.path().join("a.txt"))
                .await
                .unwrap(),
            "body\nnot last\n"
        );

        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Update File: a.txt\n@@ not last\n-not last\n+final\n*** End of File\n*** End Patch\n"
            }))
            .await
            .unwrap();

        assert!(result.success, "error: {:?}", result.error);
        assert_eq!(
            tokio::fs::read_to_string(directory.path().join("a.txt"))
                .await
                .unwrap(),
            "body\nfinal\n"
        );
    }

    #[tokio::test]
    async fn preserves_existing_crlf_line_endings() {
        let directory = tempfile::tempdir().unwrap();
        tokio::fs::write(directory.path().join("a.txt"), "one\r\ntwo\r\nthree\r\n")
            .await
            .unwrap();
        let tool = test_tool(directory.path());

        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Update File: a.txt\n@@\n two\n-three\n+THREE\n*** End Patch\n"
            }))
            .await
            .unwrap();

        assert!(result.success, "error: {:?}", result.error);
        assert_eq!(
            tokio::fs::read_to_string(directory.path().join("a.txt"))
                .await
                .unwrap(),
            "one\r\ntwo\r\nTHREE\r\n"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn rollback_restores_deleted_file_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("deleted.txt");
        tokio::fs::write(&path, "restore me\n").await.unwrap();
        tokio::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640))
            .await
            .unwrap();
        let permissions = tokio::fs::metadata(&path).await.unwrap().permissions();
        tokio::fs::remove_file(&path).await.unwrap();
        let parent =
            cap_std::fs::Dir::open_ambient_dir(directory.path(), cap_std::ambient_authority())
                .unwrap();

        let errors = rollback(vec![AppliedChange::Delete {
            parent,
            file_name: OsString::from("deleted.txt"),
            original: "restore me\n".into(),
            permissions,
        }])
        .await;

        assert!(errors.is_empty(), "rollback errors: {errors:?}");
        assert_eq!(
            tokio::fs::read_to_string(&path).await.unwrap(),
            "restore me\n"
        );
        assert_eq!(
            tokio::fs::metadata(path)
                .await
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o640
        );
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[tokio::test]
    async fn rollback_restores_renamed_move_in_place() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source.txt");
        let destination = directory.path().join("destination.txt");
        tokio::fs::write(&source, "original\n").await.unwrap();
        tokio::fs::set_permissions(&source, std::fs::Permissions::from_mode(0o750))
            .await
            .unwrap();
        let original_inode = tokio::fs::metadata(&source).await.unwrap().ino();
        let permissions = tokio::fs::metadata(&source).await.unwrap().permissions();
        let parent =
            cap_std::fs::Dir::open_ambient_dir(directory.path(), cap_std::ambient_authority())
                .unwrap();
        let source_name = OsString::from("source.txt");
        let destination_name = OsString::from("destination.txt");
        let file = tokio::fs::File::from_std(
            open_regular_file_no_follow(&parent, &source_name, true).unwrap(),
        );

        rename_no_replace(&parent, &source_name, &parent, &destination_name).unwrap();
        tokio::fs::write(&destination, "changed\n").await.unwrap();
        let destination_parent = parent.try_clone().unwrap();
        let errors = rollback(vec![AppliedChange::Move {
            source: source.clone(),
            destination: destination.clone(),
            source_parent: parent,
            source_name,
            destination_parent,
            destination_name,
            original: "original\n".into(),
            permissions,
            strategy: MoveStrategy::Renamed,
            file,
            destination_file: None,
        }])
        .await;

        assert!(errors.is_empty(), "rollback errors: {errors:?}");
        assert!(!tokio::fs::try_exists(&destination).await.unwrap());
        assert_eq!(
            tokio::fs::read_to_string(&source).await.unwrap(),
            "original\n"
        );
        let metadata = tokio::fs::metadata(&source).await.unwrap();
        assert_eq!(metadata.ino(), original_inode);
        assert_eq!(metadata.permissions().mode() & 0o777, 0o750);
    }

    #[tokio::test]
    async fn renamed_move_rollback_refuses_a_replaced_destination() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source.txt");
        let destination = directory.path().join("destination.txt");
        let saved_original = directory.path().join("saved-original.txt");
        tokio::fs::write(&source, "original\n").await.unwrap();
        let parent =
            cap_std::fs::Dir::open_ambient_dir(directory.path(), cap_std::ambient_authority())
                .unwrap();
        let source_name = OsString::from("source.txt");
        let destination_name = OsString::from("destination.txt");
        let file = tokio::fs::File::from_std(
            open_regular_file_no_follow(&parent, &source_name, true).unwrap(),
        );
        rename_no_replace(&parent, &source_name, &parent, &destination_name).unwrap();
        tokio::fs::rename(&destination, &saved_original)
            .await
            .unwrap();
        tokio::fs::write(&destination, "replacement\n")
            .await
            .unwrap();
        let destination_parent = parent.try_clone().unwrap();

        let errors = rollback(vec![AppliedChange::Move {
            source: source.clone(),
            destination: destination.clone(),
            source_parent: parent,
            source_name,
            destination_parent,
            destination_name,
            original: "original\n".into(),
            permissions: tokio::fs::metadata(&saved_original)
                .await
                .unwrap()
                .permissions(),
            strategy: MoveStrategy::Renamed,
            file,
            destination_file: None,
        }])
        .await;

        assert!(!errors.is_empty());
        assert!(!tokio::fs::try_exists(&source).await.unwrap());
        assert_eq!(
            tokio::fs::read_to_string(&destination).await.unwrap(),
            "replacement\n"
        );
        assert_eq!(
            tokio::fs::read_to_string(&saved_original).await.unwrap(),
            "original\n"
        );
    }

    #[tokio::test]
    async fn copied_move_rollback_retains_destination_when_source_cannot_be_recreated() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source.txt");
        let destination = directory.path().join("destination.txt");
        tokio::fs::write(&source, "occupied\n").await.unwrap();
        tokio::fs::write(&destination, "only-copy\n").await.unwrap();
        let parent =
            cap_std::fs::Dir::open_ambient_dir(directory.path(), cap_std::ambient_authority())
                .unwrap();
        let source_name = OsString::from("source.txt");
        let destination_name = OsString::from("destination.txt");
        let source_file = tokio::fs::File::from_std(
            open_regular_file_no_follow(&parent, &source_name, true).unwrap(),
        );
        let destination_file = tokio::fs::File::from_std(
            open_regular_file_no_follow(&parent, &destination_name, true).unwrap(),
        );
        let destination_parent = parent.try_clone().unwrap();

        let errors = rollback(vec![AppliedChange::Move {
            source: source.clone(),
            destination: destination.clone(),
            source_parent: parent,
            source_name,
            destination_parent,
            destination_name,
            original: "original\n".into(),
            permissions: tokio::fs::metadata(&destination)
                .await
                .unwrap()
                .permissions(),
            strategy: MoveStrategy::Copied,
            file: source_file,
            destination_file: Some(destination_file),
        }])
        .await;

        assert!(!errors.is_empty());
        assert_eq!(
            tokio::fs::read_to_string(&destination).await.unwrap(),
            "only-copy\n"
        );
        assert_eq!(
            tokio::fs::read_to_string(&source).await.unwrap(),
            "occupied\n"
        );
    }

    #[tokio::test]
    async fn rejects_traversal() {
        let directory = tempfile::tempdir().unwrap();
        let tool = test_tool(directory.path());
        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Add File: ../escape.txt\n+no\n*** End Patch\n"
            }))
            .await
            .unwrap();
        assert!(!result.success);
        assert!(
            result
                .error
                .as_deref()
                .unwrap_or("")
                .contains("not allowed")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn rejects_symlink_target() {
        let directory = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let outside_file = outside.path().join("outside.txt");
        tokio::fs::write(&outside_file, "outside\n").await.unwrap();
        std::os::unix::fs::symlink(&outside_file, directory.path().join("link.txt")).unwrap();
        let tool = test_tool(directory.path());

        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Update File: link.txt\n@@\n-outside\n+changed\n*** End Patch\n"
            }))
            .await
            .unwrap();

        assert!(!result.success);
        let error = result.error.as_deref().unwrap_or("");
        assert!(
            error.contains("symlink")
                || error.contains("blocked")
                || error.contains("escapes workspace"),
            "unexpected error: {error}"
        );
        assert_eq!(
            tokio::fs::read_to_string(outside_file).await.unwrap(),
            "outside\n"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn keeps_the_validated_parent_capability_if_its_path_is_replaced() {
        let directory = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::create_dir(directory.path().join("parent")).unwrap();
        tokio::fs::write(directory.path().join("parent/file.txt"), "inside\n")
            .await
            .unwrap();
        tokio::fs::write(outside.path().join("file.txt"), "outside\n")
            .await
            .unwrap();
        let tool = test_tool(directory.path());

        let prepared = tool
            .prepare_changes(
                parse_patch(
                    "*** Begin Patch\n*** Update File: parent/file.txt\n@@\n-inside\n+changed\n*** End Patch\n",
                )
                .unwrap(),
            )
            .await
            .unwrap();
        std::fs::rename(
            directory.path().join("parent"),
            directory.path().join("moved-parent"),
        )
        .unwrap();
        std::os::unix::fs::symlink(outside.path(), directory.path().join("parent")).unwrap();

        let result = tool.apply_prepared(prepared).await;

        assert!(result.success, "error: {:?}", result.error);
        assert_eq!(
            tokio::fs::read_to_string(directory.path().join("moved-parent/file.txt"))
                .await
                .unwrap(),
            "changed\n"
        );
        assert_eq!(
            tokio::fs::read_to_string(outside.path().join("file.txt"))
                .await
                .unwrap(),
            "outside\n"
        );
    }

    #[tokio::test]
    async fn read_only_mode_blocks_patch() {
        let directory = tempfile::tempdir().unwrap();
        tokio::fs::write(directory.path().join("a.txt"), "alpha\n")
            .await
            .unwrap();
        let tool = ApplyPatchTool::new(Arc::new(SecurityPolicy {
            autonomy: AutonomyLevel::ReadOnly,
            workspace_dir: directory.path().to_path_buf(),
            ..SecurityPolicy::default()
        }));
        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Update File: a.txt\n@@\n-alpha\n+ALPHA\n*** End Patch\n"
            }))
            .await
            .unwrap();
        assert!(!result.success);
        assert!(result.error.as_deref().unwrap_or("").contains("read-only"));
    }

    #[tokio::test]
    async fn warns_when_workspace_is_ephemeral() {
        let directory = tempfile::tempdir().unwrap();
        tokio::fs::write(directory.path().join("a.txt"), "alpha\n")
            .await
            .unwrap();
        let security = Arc::new(SecurityPolicy {
            autonomy: AutonomyLevel::Supervised,
            workspace_dir: directory.path().to_path_buf(),
            ..SecurityPolicy::default()
        });
        let tool = ApplyPatchTool::new_with_persistence(security, false);
        let result = tool
            .execute(json!({
                "patch": "*** Begin Patch\n*** Update File: a.txt\n@@\n-alpha\n+ALPHA\n*** End Patch\n"
            }))
            .await
            .unwrap();
        assert!(result.success, "error: {:?}", result.error);
        assert!(result.output.contains("EPHEMERAL WORKSPACE"));
        assert!(result.output.contains("updated a.txt"));
    }
}
