//! Codex-style multi-file patch editing.

use async_trait::async_trait;
use serde_json::json;
use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use tokio::io::AsyncWriteExt;
use zeroclaw_api::tool::{Tool, ToolOutput, ToolResult, with_ephemeral_workspace_warning};
use zeroclaw_config::policy::SecurityPolicy;

const BEGIN_PATCH: &str = "*** Begin Patch";
const END_PATCH: &str = "*** End Patch";
const ADD_FILE_PREFIX: &str = "*** Add File: ";
const UPDATE_FILE_PREFIX: &str = "*** Update File: ";
const DELETE_FILE_PREFIX: &str = "*** Delete File: ";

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
        hunks: Vec<UpdateHunk>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct UpdateHunk {
    anchor: Option<String>,
    lines: Vec<HunkLine>,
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
    kind: PreparedKind,
}

#[derive(Debug)]
enum PreparedKind {
    Add { content: String },
    Update { original: String, content: String },
    Delete { original: String },
}

#[derive(Debug)]
enum AppliedChange {
    Add { path: PathBuf },
    Update { path: PathBuf, original: String },
    Delete { path: PathBuf, original: String },
}

#[derive(Debug, Clone)]
struct FileLine {
    body: String,
    ending: String,
}

#[async_trait]
impl Tool for ApplyPatchTool {
    fn name(&self) -> &str {
        "apply_patch"
    }

    fn description(&self) -> &str {
        "Apply a multi-file patch using Codex patch syntax. Start with '*** Begin Patch' and end with '*** End Patch'. Use '*** Update File: path' with hunks of space-prefixed context, '-' removals, and '+' additions; use '*** Add File: path' with '+' lines; use '*** Delete File: path'. Paths and every hunk are validated before any file is written. Update hunks must match exactly once; add an '@@ exact unique context line' before a hunk when its context is otherwise ambiguous."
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
                        kind: PreparedKind::Add { content },
                    }
                }
                ParsedChange::Delete { path } => {
                    let target = self.resolve_target(&path, true, false).await?;
                    if !seen_paths.insert(target.path.clone()) {
                        return Err(format!("duplicate path in patch: {path}"));
                    }
                    let original =
                        tokio::fs::read_to_string(&target.path)
                            .await
                            .map_err(|error| {
                                format!("failed to read {path} before deleting it: {error}")
                            })?;
                    PreparedChange {
                        display_path: path,
                        path: target.path,
                        kind: PreparedKind::Delete { original },
                    }
                }
                ParsedChange::Update { path, hunks } => {
                    let target = self.resolve_target(&path, true, false).await?;
                    if !seen_paths.insert(target.path.clone()) {
                        return Err(format!("duplicate path in patch: {path}"));
                    }
                    let original =
                        tokio::fs::read_to_string(&target.path)
                            .await
                            .map_err(|error| {
                                format!("failed to read {path} before updating it: {error}")
                            })?;
                    let content = apply_hunks(&original, &hunks)
                        .map_err(|error| format!("{path}: {error}"))?;
                    if content == original {
                        return Err(format!("{path}: patch did not change the file"));
                    }
                    PreparedChange {
                        display_path: path,
                        path: target.path,
                        kind: PreparedKind::Update { original, content },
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
        let Some(parent) = full_path.parent() else {
            return Err(format!("invalid path, missing parent directory: {path}"));
        };

        let mut existing_ancestor = parent;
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
        let missing_suffix = parent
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
        let target = canonical_ancestor.join(file_name);
        if !self.security.is_resolved_path_allowed(&target) {
            return Err(self.security.resolved_path_violation_message(&target));
        }
        if self.security.is_runtime_config_path(&full_path)
            || self.security.is_runtime_config_path(&target)
        {
            return Err(self.security.runtime_config_violation_message(&target));
        }

        match tokio::fs::symlink_metadata(&target).await {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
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

        Ok(ResolvedTarget { path: target })
    }

    async fn apply_prepared(&self, changes: Vec<PreparedChange>) -> ToolResult {
        let mut applied = Vec::with_capacity(changes.len());
        let mut output = Vec::with_capacity(changes.len());

        for change in changes {
            let apply_result = match &change.kind {
                PreparedKind::Add { content } => {
                    let mut options = tokio::fs::OpenOptions::new();
                    options.write(true).create_new(true);
                    match options.open(&change.path).await {
                        Ok(mut file) => {
                            if let Err(error) = file.write_all(content.as_bytes()).await {
                                drop(file);
                                let _ = tokio::fs::remove_file(&change.path).await;
                                Err(format!(
                                    "failed to write added file {}: {error}",
                                    change.display_path
                                ))
                            } else if let Err(error) = file.flush().await {
                                drop(file);
                                let _ = tokio::fs::remove_file(&change.path).await;
                                Err(format!(
                                    "failed to flush added file {}: {error}",
                                    change.display_path
                                ))
                            } else {
                                applied.push(AppliedChange::Add {
                                    path: change.path.clone(),
                                });
                                output.push(format!("added {}", change.display_path));
                                Ok(())
                            }
                        }
                        Err(error) => Err(format!(
                            "failed to add file {}: {error}",
                            change.display_path
                        )),
                    }
                }
                PreparedKind::Update { original, content } => {
                    match self
                        .verify_unchanged_regular_file(&change.path, original, &change.display_path)
                        .await
                    {
                        Ok(()) => match tokio::fs::write(&change.path, content).await {
                            Ok(()) => {
                                applied.push(AppliedChange::Update {
                                    path: change.path.clone(),
                                    original: original.clone(),
                                });
                                output.push(format!("updated {}", change.display_path));
                                Ok(())
                            }
                            Err(error) => {
                                Err(format!("failed to update {}: {error}", change.display_path))
                            }
                        },
                        Err(error) => Err(error),
                    }
                }
                PreparedKind::Delete { original } => {
                    match self
                        .verify_unchanged_regular_file(&change.path, original, &change.display_path)
                        .await
                    {
                        Ok(()) => match tokio::fs::remove_file(&change.path).await {
                            Ok(()) => {
                                applied.push(AppliedChange::Delete {
                                    path: change.path.clone(),
                                    original: original.clone(),
                                });
                                output.push(format!("deleted {}", change.display_path));
                                Ok(())
                            }
                            Err(error) => {
                                Err(format!("failed to delete {}: {error}", change.display_path))
                            }
                        },
                        Err(error) => Err(error),
                    }
                }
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

    async fn verify_unchanged_regular_file(
        &self,
        path: &Path,
        expected: &str,
        display_path: &str,
    ) -> Result<(), String> {
        let metadata = tokio::fs::symlink_metadata(path)
            .await
            .map_err(|error| format!("failed to inspect {display_path} before writing: {error}"))?;
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            return Err(format!(
                "refusing to patch a file that changed type or became a symlink: {display_path}"
            ));
        }
        let current = tokio::fs::read_to_string(path)
            .await
            .map_err(|error| format!("failed to re-read {display_path} before writing: {error}"))?;
        if current != expected {
            return Err(format!(
                "refusing to patch {display_path}: file changed after validation"
            ));
        }
        Ok(())
    }
}

struct ResolvedTarget {
    path: PathBuf,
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

async fn rollback(applied: Vec<AppliedChange>) -> Vec<String> {
    let mut errors = Vec::new();
    for change in applied.into_iter().rev() {
        let result = match change {
            AppliedChange::Add { path } => tokio::fs::remove_file(path).await,
            AppliedChange::Update { path, original } => {
                tokio::fs::write(path, original.as_bytes()).await
            }
            AppliedChange::Delete { path, original } => {
                tokio::fs::write(path, original.as_bytes()).await
            }
        };
        if let Err(error) = result {
            errors.push(error.to_string());
        }
    }
    errors
}

fn parse_patch(patch: &str) -> Result<Vec<ParsedChange>, String> {
    let mut lines = patch.lines().enumerate().peekable();
    match lines.next() {
        Some((_, line)) if line.trim_end() == BEGIN_PATCH => {}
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
        if line.trim_end() == END_PATCH {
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
            PatchHeaderKind::Update => ParsedChange::Update {
                path: path.to_string(),
                hunks: parse_update_hunks(&body)?,
            },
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

#[derive(Debug, Clone, Copy)]
enum PatchHeaderKind {
    Add,
    Update,
    Delete,
}

fn is_patch_delimiter(line: &str) -> bool {
    line.trim_end() == END_PATCH
        || line.starts_with(ADD_FILE_PREFIX)
        || line.starts_with(UPDATE_FILE_PREFIX)
        || line.starts_with(DELETE_FILE_PREFIX)
}

fn parse_add_lines(body: &[(usize, &str)]) -> Result<Vec<String>, String> {
    body.iter()
        .map(|(line_number, line)| {
            if let Some(content) = line.strip_prefix('+') {
                Ok(content.to_string())
            } else if line.is_empty() {
                Ok(String::new())
            } else {
                Err(format!(
                    "invalid add at line {line_number}: every content line must start with '+'"
                ))
            }
        })
        .collect()
}

fn parse_update_hunks(body: &[(usize, &str)]) -> Result<Vec<UpdateHunk>, String> {
    let mut hunks = Vec::new();
    let mut current: Option<UpdateHunk> = None;

    for (line_number, line) in body {
        if let Some(anchor) = line.strip_prefix("@@") {
            if let Some(hunk) = current.take() {
                validate_hunk(&hunk)?;
                hunks.push(hunk);
            }
            let anchor = anchor.trim();
            current = Some(UpdateHunk {
                anchor: (!anchor.is_empty()).then(|| anchor.to_string()),
                lines: Vec::new(),
            });
            continue;
        }

        let hunk = current.get_or_insert_with(|| UpdateHunk {
            anchor: None,
            lines: Vec::new(),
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
        .any(|line| matches!(line.kind, HunkLineKind::Context | HunkLineKind::Remove))
    {
        return Err(
            "update hunk needs at least one space-prefixed context line or '-' removal line".into(),
        );
    }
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

    for (hunk_index, hunk) in hunks.iter().enumerate() {
        let old_lines: Vec<&str> = hunk
            .lines
            .iter()
            .filter(|line| matches!(line.kind, HunkLineKind::Context | HunkLineKind::Remove))
            .map(|line| line.text.as_str())
            .collect();

        let anchor_floor = if let Some(anchor) = hunk.anchor.as_deref() {
            let anchor_matches: Vec<usize> = lines
                .iter()
                .enumerate()
                .filter_map(|(index, line)| (line.body == anchor).then_some(index))
                .collect();
            match anchor_matches.as_slice() {
                [index] => *index,
                [] => {
                    return Err(format!(
                        "hunk {} anchor '@@ {anchor}' did not match a complete line",
                        hunk_index + 1
                    ));
                }
                _ => {
                    return Err(format!(
                        "hunk {} anchor '@@ {anchor}' matches {} complete lines; make it unique",
                        hunk_index + 1,
                        anchor_matches.len()
                    ));
                }
            }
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
                    "hunk {} matches {} places; add a unique '@@ exact line' anchor or more context",
                    hunk_index + 1,
                    matches.len()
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

    Ok(join_file_lines(&lines))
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
