//! Delivery identities and state only. No memory text, vectors, or transcript copies.
use rusqlite::{Connection, OptionalExtension, params};
use sha2::{Digest, Sha256};
use std::{path::Path, sync::Mutex};
use zeroclaw_api::memory_traits::PrincipalScope;

#[derive(Clone, Debug)]
pub struct Stream {
    pub id: String,
    pub agent: String,
    pub principal: String,
    pub session: String,
    pub branch: String,
    pub cursor: u64,
}
#[derive(Clone, Debug)]
pub struct Delivery {
    pub id: String,
    pub stream: String,
    pub terminal: String,
    pub operation: Option<String>,
    pub status: String,
}

#[derive(Clone, Debug)]
pub struct Backfill {
    pub id: String,
    pub stream: String,
    pub cursor: u64,
    pub through: u64,
    pub since: Option<i64>,
    pub until: Option<i64>,
}

/// A durable document rebuild intent. Generation is the canonical identity of
/// this rewrite, so replay never reuses an append operation from the deleted body.
#[derive(Clone, Debug)]
pub struct Rebuild {
    pub stream: String,
    pub bank: String,
    pub document: String,
    pub generation: String,
    pub phase: String,
}

pub struct Note {
    pub operation: String,
    pub agent: String,
    pub scope: PrincipalScope,
    pub items: Vec<super::client::Item>,
}

// Each indexed frontier contributes at most 64 rows. Ordinary ticks do not
// scan completed delivery history to discover that the frontier is unchanged.
const SOURCE_RECHECK_SQL: &str = "
SELECT * FROM (SELECT identity,stream,terminal,operation,status FROM deliveries WHERE stream=?1 AND operation IS NOT NULL AND status!='erased' AND checked_revision IS NULL LIMIT 64)
UNION SELECT * FROM (SELECT identity,stream,terminal,operation,status FROM deliveries WHERE stream=?1 AND operation IS NOT NULL AND status!='erased' AND checked_revision<?2 LIMIT 64)
UNION SELECT * FROM (SELECT identity,stream,terminal,operation,status FROM deliveries WHERE stream=?1 AND operation IS NOT NULL AND status!='erased' AND checked_revision>?2 LIMIT 64)
UNION SELECT * FROM (SELECT identity,stream,terminal,operation,status FROM deliveries WHERE stream=?1 AND status='erasing' LIMIT 64)
LIMIT 64";

pub struct Ledger {
    connection: Mutex<Connection>,
}
impl Ledger {
    pub fn open(data: &Path) -> anyhow::Result<Self> {
        let directory = data.join("hindsight");
        std::fs::create_dir_all(&directory)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o700))?;
        }
        let mut connection = Connection::open(directory.join("delivery.db"))?;
        connection.busy_timeout(std::time::Duration::from_secs(5))?;
        connection.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS source_audits(bank_id TEXT PRIMARY KEY,revision TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS activity(operation TEXT PRIMARY KEY,last_success TEXT,last_error TEXT,last_error_at TEXT,duration_ms INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS agents(alias TEXT PRIMARY KEY,identity TEXT NOT NULL UNIQUE);
            CREATE TABLE IF NOT EXISTS banks(scope_key TEXT PRIMARY KEY,agent_identity TEXT NOT NULL,bank_id TEXT NOT NULL UNIQUE);
            CREATE TABLE IF NOT EXISTS streams(identity TEXT PRIMARY KEY,agent TEXT NOT NULL,principal TEXT NOT NULL,session TEXT NOT NULL,branch TEXT NOT NULL,cursor INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS backfills(identity TEXT PRIMARY KEY,stream TEXT NOT NULL,cursor INTEGER NOT NULL DEFAULT 0,through INTEGER NOT NULL,since_millis INTEGER,until_millis INTEGER,status TEXT NOT NULL DEFAULT 'pending');
            CREATE TABLE IF NOT EXISTS deliveries(identity TEXT PRIMARY KEY,stream TEXT NOT NULL,terminal TEXT NOT NULL,sequence INTEGER NOT NULL,operation TEXT,status TEXT NOT NULL DEFAULT 'pending',attempts INTEGER NOT NULL DEFAULT 0,next_attempt INTEGER NOT NULL DEFAULT 0,error_key TEXT,UNIQUE(stream,terminal));
            CREATE TABLE IF NOT EXISTS notes(operation TEXT PRIMARY KEY,agent TEXT NOT NULL,scope TEXT NOT NULL,items TEXT NOT NULL,next_attempt INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS operations(identity TEXT PRIMARY KEY,bank_id TEXT NOT NULL,document_id TEXT NOT NULL,operation_id TEXT NOT NULL UNIQUE,status TEXT NOT NULL,updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);")?;
        let schema =
            connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let has_revision = {
            let mut q = schema.prepare("PRAGMA table_info(deliveries)")?;
            q.query_map([], |r| r.get::<_, String>(1))?
                .collect::<Result<Vec<_>, _>>()?
                .iter()
                .any(|name| name == "checked_revision")
        };
        if !has_revision {
            schema.execute(
                "ALTER TABLE deliveries ADD COLUMN checked_revision TEXT",
                [],
            )?;
        }
        schema.execute_batch("CREATE TABLE IF NOT EXISTS pending_consolidation(
                bank_id TEXT PRIMARY KEY, receipt TEXT NOT NULL, changed INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS retention_control(id INTEGER PRIMARY KEY CHECK(id=1),intent TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS retention_inflight(id INTEGER PRIMARY KEY CHECK(id=1),operation TEXT NOT NULL);")?;
        schema.execute_batch("CREATE INDEX IF NOT EXISTS delivery_active ON deliveries(status,next_attempt,sequence);
            CREATE TABLE IF NOT EXISTS conversation_rebuilds(stream TEXT PRIMARY KEY,bank TEXT NOT NULL,document TEXT NOT NULL,generation TEXT NOT NULL,phase TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS rebuild_bank ON conversation_rebuilds(bank,phase);
            CREATE INDEX IF NOT EXISTS delivery_order ON deliveries(stream,sequence,status);
            CREATE TABLE IF NOT EXISTS erasure_refreshes(delivery TEXT NOT NULL,model TEXT NOT NULL,operation TEXT NOT NULL,PRIMARY KEY(delivery,model));
            CREATE INDEX IF NOT EXISTS delivery_stream ON deliveries(stream,sequence);
            CREATE INDEX IF NOT EXISTS delivery_operation ON deliveries(operation,checked_revision,status);
            CREATE INDEX IF NOT EXISTS operation_bank ON operations(bank_id,operation_id);
            CREATE INDEX IF NOT EXISTS operation_document ON operations(bank_id,document_id);
            CREATE INDEX IF NOT EXISTS delivery_source_revision ON deliveries(stream,checked_revision) WHERE operation IS NOT NULL AND status!='erased';
            CREATE INDEX IF NOT EXISTS delivery_erasing ON deliveries(stream) WHERE status='erasing';
            CREATE INDEX IF NOT EXISTS operation_completed ON operations(status,updated_at);")?;
        schema.commit()?;
        Ok(Self {
            connection: Mutex::new(connection),
        })
    }
    pub fn retention_control(&self) -> anyhow::Result<super::retention::Control> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let value: Option<String> = c
            .query_row("SELECT intent FROM retention_control WHERE id=1", [], |r| {
                r.get(0)
            })
            .optional()?;
        value
            .map(|v| serde_json::from_str(&v).map_err(anyhow::Error::from))
            .transpose()
            .map(|v| v.unwrap_or_default())
    }
    pub fn set_retention_control(&self, control: &super::retention::Control) -> anyhow::Result<()> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        c.execute("INSERT INTO retention_control(id,intent) VALUES(1,?1) ON CONFLICT(id) DO UPDATE SET intent=excluded.intent", [serde_json::to_string(control)?])?;
        Ok(())
    }
    pub fn retention_in_flight(&self) -> anyhow::Result<Option<String>> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        Ok(c.query_row(
            "SELECT operation FROM retention_inflight WHERE id=1",
            [],
            |r| r.get(0),
        )
        .optional()?)
    }
    /// Admission is its own durable fact: operation status alone cannot distinguish
    /// a queued note from an attempted submission whose acknowledgement was lost.
    pub fn claim_retention(&self, operation: &str) -> anyhow::Result<bool> {
        let mut c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let tx = c.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let exists: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM operations WHERE operation_id=?1)",
            [operation],
            |r| r.get(0),
        )?;
        anyhow::ensure!(exists, "hindsight_unknown_delivery_operation");
        tx.execute(
            "INSERT OR IGNORE INTO retention_inflight(id,operation) VALUES(1,?1)",
            [operation],
        )?;
        let claimed: String = tx.query_row(
            "SELECT operation FROM retention_inflight WHERE id=1",
            [],
            |r| r.get(0),
        )?;
        tx.commit()?;
        Ok(claimed == operation)
    }
    /// Created receipts for upstream full-refresh operations during erasure;
    /// definitions and memory content remain solely in Hindsight.
    pub fn erasure_refresh(&self, delivery: &str, model: &str) -> anyhow::Result<Option<String>> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        Ok(c.query_row(
            "SELECT operation FROM erasure_refreshes WHERE delivery=?1 AND model=?2",
            params![delivery, model],
            |r| r.get(0),
        )
        .optional()?)
    }
    pub fn record_erasure_refresh(
        &self,
        delivery: &str,
        model: &str,
        operation: &str,
    ) -> anyhow::Result<()> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        c.execute("INSERT INTO erasure_refreshes(delivery,model,operation) VALUES(?1,?2,?3) ON CONFLICT(delivery,model) DO UPDATE SET operation=excluded.operation", params![delivery,model,operation])?;
        Ok(())
    }
    /// Observed delivery/transport facts only; no prompt, result, or credential text.
    pub fn observe(
        &self,
        operation: &str,
        error: Option<&str>,
        duration_ms: u64,
    ) -> anyhow::Result<()> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        c.execute("INSERT INTO activity(operation,last_success,last_error,last_error_at,duration_ms) VALUES(?1,CASE WHEN ?2 IS NULL THEN CURRENT_TIMESTAMP ELSE NULL END,?2,CASE WHEN ?2 IS NOT NULL THEN CURRENT_TIMESTAMP ELSE NULL END,?3) ON CONFLICT(operation) DO UPDATE SET last_success=CASE WHEN ?2 IS NULL THEN CURRENT_TIMESTAMP ELSE last_success END,last_error=?2,last_error_at=CASE WHEN ?2 IS NOT NULL THEN CURRENT_TIMESTAMP ELSE last_error_at END,duration_ms=?3",params![operation,error,duration_ms])?;
        Ok(())
    }
    pub fn diagnostics(&self) -> anyhow::Result<serde_json::Value> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let mut q=c.prepare("SELECT operation,last_success,last_error,last_error_at,duration_ms FROM activity ORDER BY operation")?;
        let activity=q.query_map([],|r|Ok(serde_json::json!({"operation":r.get::<_,String>(0)?,"last_success":r.get::<_,Option<String>>(1)?,"last_error":r.get::<_,Option<String>>(2)?,"last_error_at":r.get::<_,Option<String>>(3)?,"duration_ms":r.get::<_,u64>(4)?})))?.collect::<Result<Vec<_>,_>>()?;
        let last_retain: Option<String> = c.query_row(
            "SELECT max(updated_at) FROM operations WHERE status='completed'",
            [],
            |r| r.get(0),
        )?;
        let backfills: usize = c.query_row(
            "SELECT count(*) FROM backfills WHERE status='pending'",
            [],
            |r| r.get(0),
        )?;
        let mut q=c.prepare("SELECT DISTINCT error_key FROM deliveries WHERE error_key IS NOT NULL ORDER BY error_key LIMIT 32")?;
        let errors = q
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        let mut q = c.prepare("SELECT bank_id FROM banks ORDER BY bank_id LIMIT 100")?;
        let rebuilds: usize = c.query_row(
            "SELECT count(*) FROM conversation_rebuilds WHERE phase!='completed'",
            [],
            |r| r.get(0),
        )?;
        let banks = q
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        let pending_consolidations: usize =
            c.query_row("SELECT count(*) FROM pending_consolidation", [], |r| {
                r.get(0)
            })?;
        let pending_notes: usize = c.query_row("SELECT count(*) FROM notes", [], |r| r.get(0))?;
        Ok(
            serde_json::json!({"pending_consolidations":pending_consolidations,"pending_notes":pending_notes,"operations":activity,"last_successful_retain":last_retain,"pending_backfills":backfills,"pending_conversation_rebuilds":rebuilds,"delivery_errors":errors,"banks":banks}),
        )
    }
    pub fn register_stream(
        &self,
        agent: &str,
        principal: &str,
        session: &str,
        branch: &str,
        cursor: u64,
    ) -> anyhow::Result<()> {
        let id = hash(&serde_json::to_vec(&(agent, principal, session, branch))?);
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        c.execute("INSERT OR IGNORE INTO streams(identity,agent,principal,session,branch,cursor) VALUES(?1,?2,?3,?4,?5,?6)",params![id,agent,principal,session,branch,cursor])?;
        Ok(())
    }
    pub fn streams(&self) -> anyhow::Result<Vec<Stream>> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let mut q = c.prepare(
            "SELECT identity,agent,principal,session,branch,cursor FROM streams ORDER BY identity",
        )?;
        Ok(q.query_map([], |r| {
            Ok(Stream {
                id: r.get(0)?,
                agent: r.get(1)?,
                principal: r.get(2)?,
                session: r.get(3)?,
                branch: r.get(4)?,
                cursor: r.get(5)?,
            })
        })?
        .collect::<Result<_, _>>()?)
    }
    /// The cursor advances atomically with materialized references. At capacity it
    /// stays behind the canonical stream; one cursor represents any size backlog.
    pub fn advance(
        &self,
        stream: &Stream,
        through: u64,
        terminal: Option<&str>,
        capacity: usize,
    ) -> anyhow::Result<bool> {
        let mut c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let tx = c.transaction()?;
        if let Some(terminal) = terminal {
            let id = hash(&serde_json::to_vec(&(&stream.id, terminal))?);
            let exists: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM deliveries WHERE identity=?1)",
                [&id],
                |r| r.get(0),
            )?;
            if !exists {
                let count: usize = tx.query_row(
                    "SELECT (SELECT count(*) FROM deliveries WHERE status IN ('pending','processing','failed','erasing','retry_requested'))+(SELECT count(*) FROM notes)",
                    [],
                    |r| r.get(0),
                )?;
                if count >= capacity {
                    return Ok(false);
                }
                tx.execute(
                    "INSERT INTO deliveries(identity,stream,terminal,sequence) VALUES(?1,?2,?3,?4)",
                    params![id, stream.id, terminal, through],
                )?;
            }
        }
        tx.execute(
            "UPDATE streams SET cursor=max(cursor,?1) WHERE identity=?2",
            params![through, stream.id],
        )?;
        tx.commit()?;
        Ok(true)
    }
    pub fn pending(&self, limit: usize, retry_failed: bool) -> anyhow::Result<Vec<Delivery>> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        // One outstanding append per stream, even while its predecessor is in
        // backoff or requires manual retry. Later appends must not overtake it.
        let mut q = c.prepare("SELECT d.identity,d.stream,d.terminal,d.operation,d.status FROM deliveries d WHERE (d.status IN ('pending','processing','retry_requested') OR (d.status='failed' AND ?1)) AND d.next_attempt<=unixepoch() AND NOT EXISTS(SELECT 1 FROM deliveries previous WHERE previous.stream=d.stream AND previous.sequence<d.sequence AND previous.status NOT IN ('completed','erased')) AND NOT EXISTS(SELECT 1 FROM conversation_rebuilds r WHERE r.stream=d.stream AND r.phase IN ('draining','refreshing')) ORDER BY d.sequence,d.rowid LIMIT ?2")?;
        Ok(q.query_map(params![retry_failed, limit], |r| {
            Ok(Delivery {
                id: r.get(0)?,
                stream: r.get(1)?,
                terminal: r.get(2)?,
                operation: r.get(3)?,
                status: r.get(4)?,
            })
        })?
        .collect::<Result<_, _>>()?)
    }
    /// Existing operation membership is the durable batch definition. New
    /// batches select only a contiguous, ready prefix of one stream's queue.
    pub fn batch_candidates(
        &self,
        first: &Delivery,
        limit: usize,
    ) -> anyhow::Result<Vec<Delivery>> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let sql = if first.operation.is_some() {
            "SELECT identity,stream,terminal,operation,status,next_attempt<=unixepoch() FROM deliveries WHERE operation=?1 ORDER BY sequence,rowid LIMIT ?2"
        } else {
            "SELECT identity,stream,terminal,operation,status,next_attempt<=unixepoch() FROM deliveries WHERE stream=(SELECT stream FROM deliveries WHERE identity=?1) AND sequence>=(SELECT sequence FROM deliveries WHERE identity=?1) AND status NOT IN ('completed','erased') ORDER BY sequence,rowid LIMIT ?2"
        };
        let key = first.operation.as_deref().unwrap_or(&first.id);
        let mut q = c.prepare(sql)?;
        let rows = q.query_map(params![key, limit + 1], |r| {
            Ok((
                Delivery {
                    id: r.get(0)?,
                    stream: r.get(1)?,
                    terminal: r.get(2)?,
                    operation: r.get(3)?,
                    status: r.get(4)?,
                },
                r.get::<_, bool>(5)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (delivery, ready) = row?;
            if first.operation.is_none()
                && (out.len() == limit
                    || (!out.is_empty()
                        && (delivery.operation.is_some()
                            || delivery.status != "pending"
                            || !ready)))
            {
                break;
            }
            anyhow::ensure!(
                delivery.stream == first.stream,
                "hindsight_batch_stream_mismatch"
            );
            out.push(delivery);
        }
        anyhow::ensure!(
            !out.is_empty() && out[0].id == first.id && out.len() <= limit,
            "hindsight_invalid_delivery_batch"
        );
        Ok(out)
    }
    /// Source adapters may release transient payloads after durable acknowledgement.
    pub fn source_delivery_complete(&self, stream: &str, terminal: &str) -> anyhow::Result<bool> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        Ok(c.query_row("SELECT EXISTS(SELECT 1 FROM deliveries WHERE stream=?1 AND terminal=?2 AND status IN ('completed','erased'))", params![stream,terminal], |r|r.get(0))?)
    }
    pub fn complete_operation_deliveries(&self, operation: &str) -> anyhow::Result<()> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        c.execute("UPDATE deliveries SET status='completed',error_key=NULL,next_attempt=0 WHERE operation=?1 AND status NOT IN ('erasing','erased')",[operation])?;
        Ok(())
    }
    pub fn stream_backfilling(&self, stream: &str) -> anyhow::Result<bool> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        Ok(c.query_row(
            "SELECT EXISTS(SELECT 1 FROM backfills WHERE stream=?1 AND status='pending')",
            [stream],
            |r| r.get(0),
        )?)
    }
    pub fn generation(&self, stream: &str) -> anyhow::Result<String> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        Ok(c.query_row(
            "SELECT generation FROM conversation_rebuilds WHERE stream=?1",
            [stream],
            |r| r.get(0),
        )
        .optional()?
        .unwrap_or_default())
    }
    pub fn has_legacy_sources(&self, stream: &str) -> anyhow::Result<bool> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        Ok(c.query_row("SELECT EXISTS(SELECT 1 FROM deliveries d JOIN operations o ON d.operation=o.operation_id WHERE d.stream=?1 AND d.status!='erased' AND o.document_id NOT LIKE 'zeroclaw:conversation:%')", [stream], |r|r.get(0))?)
    }
    pub fn begin_rebuild(&self, stream: &str, bank: &str, document: &str) -> anyhow::Result<()> {
        let mut c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let tx = c.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        tx.execute("INSERT INTO conversation_rebuilds(stream,bank,document,generation,phase) VALUES(?1,?2,?3,?4,'draining') ON CONFLICT(stream) DO UPDATE SET generation=excluded.generation,phase='draining' WHERE conversation_rebuilds.phase!='draining'",params![stream,bank,document,uuid::Uuid::new_v4().to_string()])?;
        tx.execute("DELETE FROM source_audits WHERE bank_id=?1", [bank])?;
        tx.commit()?;
        Ok(())
    }
    pub fn rebuilds(&self) -> anyhow::Result<Vec<Rebuild>> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let mut q=c.prepare("SELECT stream,bank,document,generation,phase FROM conversation_rebuilds WHERE phase!='completed' LIMIT 32")?;
        Ok(q.query_map([], |r| {
            Ok(Rebuild {
                stream: r.get(0)?,
                bank: r.get(1)?,
                document: r.get(2)?,
                generation: r.get(3)?,
                phase: r.get(4)?,
            })
        })?
        .collect::<Result<_, _>>()?)
    }
    pub fn rebuild_pending(&self, bank: &str) -> anyhow::Result<bool> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        Ok(c.query_row("SELECT EXISTS(SELECT 1 FROM conversation_rebuilds WHERE bank=?1 AND phase!='completed')",[bank],|r|r.get(0))?)
    }
    pub fn draining_operations(&self, stream: &str) -> anyhow::Result<Vec<String>> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let mut q=c.prepare("SELECT DISTINCT o.operation_id FROM operations o JOIN deliveries d ON d.operation=o.operation_id WHERE d.stream=?1 AND o.status NOT IN ('completed','failed','cancelled') LIMIT 16")?;
        Ok(q.query_map([stream], |r| r.get(0))?
            .collect::<Result<_, _>>()?)
    }
    /// Called only after the upstream document has been deleted. Atomic reset
    /// leaves source references intact and allocates fresh append UUIDs on replay.
    pub fn replay_rebuild(&self, rebuild: &Rebuild) -> anyhow::Result<()> {
        let mut c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let tx = c.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        tx.execute("UPDATE deliveries SET status='erased',checked_revision=NULL WHERE stream=?1 AND status='erasing'",[&rebuild.stream])?;
        tx.execute("UPDATE deliveries SET status='pending',operation=NULL,checked_revision=NULL,next_attempt=0,attempts=0,error_key=NULL WHERE stream=?1 AND status!='erased'",[&rebuild.stream])?;
        tx.execute(
            "UPDATE conversation_rebuilds SET phase='replaying' WHERE stream=?1 AND generation=?2",
            params![rebuild.stream, rebuild.generation],
        )?;
        tx.commit()?;
        Ok(())
    }
    pub fn replay_complete(&self, stream: &str) -> anyhow::Result<bool> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        Ok(c.query_row("SELECT NOT EXISTS(SELECT 1 FROM deliveries WHERE stream=?1 AND status NOT IN ('completed','erased'))",[stream],|r|r.get(0))?)
    }
    pub fn rebuild_phase(&self, rebuild: &Rebuild, phase: &str) -> anyhow::Result<()> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        c.execute(
            "UPDATE conversation_rebuilds SET phase=?1 WHERE stream=?2 AND generation=?3",
            params![phase, rebuild.stream, rebuild.generation],
        )?;
        Ok(())
    }
    pub fn delivery_state(
        &self,
        id: &str,
        status: &str,
        operation: Option<&str>,
        error_key: Option<&str>,
    ) -> anyhow::Result<()> {
        let mut c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let tx = c.transaction()?;
        tx.execute("DELETE FROM source_audits WHERE bank_id IN (SELECT o.bank_id FROM operations o JOIN deliveries d ON o.operation_id=coalesce(?1,d.operation) WHERE d.identity=?2 AND (?3='erasing' OR d.operation IS NULL OR d.operation!=?1))",params![operation,id,status])?;
        tx.execute("UPDATE deliveries SET status=?1,operation=coalesce(?2,operation),error_key=?3,attempts=attempts+CASE WHEN ?3 IS NULL THEN 0 ELSE 1 END,next_attempt=unixepoch()+CASE WHEN ?3 IS NULL THEN 1 ELSE min(300,5*(1 << min(attempts,6))) END WHERE identity=?4",params![status,operation,error_key,id])?;
        tx.commit()?;
        Ok(())
    }
    pub fn backfill(
        &self,
        stream: &str,
        through: u64,
        since: Option<i64>,
        until: Option<i64>,
    ) -> anyhow::Result<String> {
        let id = hash(&serde_json::to_vec(&(stream, through, since, until))?);
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        c.execute("INSERT OR IGNORE INTO backfills(identity,stream,through,since_millis,until_millis) VALUES(?1,?2,?3,?4,?5)",params![id,stream,through,since,until])?;
        Ok(id)
    }
    pub fn backfills(&self) -> anyhow::Result<Vec<Backfill>> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let mut q=c.prepare("SELECT identity,stream,cursor,through,since_millis,until_millis FROM backfills WHERE status='pending' ORDER BY identity LIMIT 32")?;
        Ok(q.query_map([], |r| {
            Ok(Backfill {
                id: r.get(0)?,
                stream: r.get(1)?,
                cursor: r.get(2)?,
                through: r.get(3)?,
                since: r.get(4)?,
                until: r.get(5)?,
            })
        })?
        .collect::<Result<_, _>>()?)
    }
    pub fn advance_backfill(
        &self,
        job: &Backfill,
        stream: &Stream,
        through: u64,
        terminal: Option<&str>,
        capacity: usize,
    ) -> anyhow::Result<bool> {
        let mut c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let tx = c.transaction()?;
        if let Some(terminal) = terminal {
            let id = hash(&serde_json::to_vec(&(&stream.id, terminal))?);
            let exists: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM deliveries WHERE identity=?1)",
                [&id],
                |r| r.get(0),
            )?;
            if !exists {
                let count: usize = tx.query_row(
                    "SELECT (SELECT count(*) FROM deliveries WHERE status IN ('pending','processing','failed','erasing','retry_requested'))+(SELECT count(*) FROM notes)",
                    [],
                    |r| r.get(0),
                )?;
                if count >= capacity {
                    return Ok(false);
                }
                tx.execute(
                    "INSERT INTO deliveries(identity,stream,terminal,sequence) VALUES(?1,?2,?3,?4)",
                    params![id, stream.id, terminal, through],
                )?;
            }
        }
        tx.execute("UPDATE backfills SET cursor=max(cursor,?1),status=CASE WHEN ?1>=through THEN 'completed' ELSE 'pending' END WHERE identity=?2",params![through,job.id])?;
        tx.commit()?;
        Ok(true)
    }
    pub fn revision_candidates(
        &self,
        stream: &str,
        revision: &str,
    ) -> anyhow::Result<Vec<Delivery>> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let mut q = c.prepare(SOURCE_RECHECK_SQL)?;
        Ok(q.query_map(params![stream, revision], |r| {
            Ok(Delivery {
                id: r.get(0)?,
                stream: r.get(1)?,
                terminal: r.get(2)?,
                operation: r.get(3)?,
                status: r.get(4)?,
            })
        })?
        .collect::<Result<_, _>>()?)
    }
    /// Extends a same-frontier validation receipt with this newly checked
    /// source. The reference and proof are committed before HTTP submission.
    pub fn attach_validated_source(
        &self,
        id: &str,
        operation: &str,
        revision: &str,
    ) -> anyhow::Result<()> {
        self.attach_validated_sources(&[id], operation, revision)
    }
    /// Atomically bind all sources before a batch can be submitted. No transcript
    /// copies or extra membership store: delivery.operation owns that fact.
    pub fn attach_validated_sources(
        &self,
        ids: &[&str],
        operation: &str,
        revision: &str,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(!ids.is_empty(), "hindsight_empty_delivery_batch");
        let mut c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let tx = c.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let bank: String = tx.query_row(
            "SELECT bank_id FROM operations WHERE operation_id=?1",
            [operation],
            |r| r.get(0),
        )?;
        for id in ids {
            let changed=tx.execute("UPDATE deliveries SET status='processing',operation=?1,checked_revision=?2,error_key=NULL,next_attempt=unixepoch()+1 WHERE identity=?3 AND status NOT IN ('erasing','erased') AND (operation IS NULL OR operation=?1)",params![operation,revision,id])?;
            anyhow::ensure!(changed == 1, "hindsight_delivery_source_changed");
        }
        tx.execute(
            "DELETE FROM source_audits WHERE bank_id=?1 AND revision!=?2",
            params![bank, revision],
        )?;
        tx.commit()?;
        Ok(())
    }
    pub fn checked_revision(&self, id: &str, revision: &str) -> anyhow::Result<()> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        c.execute(
            "UPDATE deliveries SET checked_revision=?1 WHERE identity=?2",
            params![revision, id],
        )?;
        Ok(())
    }
    pub fn operation_source(&self, id: &str) -> anyhow::Result<(String, String)> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        Ok(c.query_row(
            "SELECT bank_id,document_id FROM operations WHERE operation_id=?1",
            [id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?)
    }
    /// A source-audit receipt records a completed validation decision for a
    /// native erasure frontier. It contains no cached permissions: callers
    /// still resolve live policy and the canonical native frontier every time.
    pub fn source_audited(&self, bank: &str, revision: &str) -> anyhow::Result<bool> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        Ok(c.query_row(
            "SELECT EXISTS(SELECT 1 FROM source_audits WHERE bank_id=?1 AND revision=?2)",
            params![bank, revision],
            |r| r.get(0),
        )?)
    }
    pub fn record_source_audit(&self, bank: &str, revision: &str) -> anyhow::Result<()> {
        let mut c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        // The proof and receipt are one transaction: a concurrently attached
        // source must not invalidate the proof before a stale receipt is saved.
        let tx = c.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let rebuilding: bool=tx.query_row("SELECT EXISTS(SELECT 1 FROM conversation_rebuilds WHERE bank=?1 AND phase!='completed')",[bank],|r|r.get(0))?;
        anyhow::ensure!(
            !rebuilding,
            "hindsight_conversation_erasure_rebuild_pending"
        );
        let blocked: bool = tx.query_row("SELECT EXISTS(SELECT 1 FROM deliveries d JOIN operations o ON d.operation=o.operation_id WHERE o.bank_id=?1 AND d.status!='erased' AND (d.status='erasing' OR d.checked_revision IS NULL OR d.checked_revision!=?2))",params![bank,revision],|r|r.get(0))?;
        anyhow::ensure!(!blocked, "hindsight_source_erasure_reconciliation_pending");
        tx.execute("INSERT INTO source_audits(bank_id,revision) VALUES(?1,?2) ON CONFLICT(bank_id) DO UPDATE SET revision=excluded.revision",params![bank,revision])?;
        tx.commit()?;
        Ok(())
    }
    pub fn has_transcript_sources(&self, bank: &str) -> anyhow::Result<bool> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        Ok(c.query_row("SELECT EXISTS(SELECT 1 FROM deliveries d JOIN operations o ON d.operation=o.operation_id WHERE o.bank_id=?1 AND d.status!='erased')",[bank],|r|r.get(0))?)
    }
    /// Standalone explicit notes have no canonical chat record to reference.
    /// Their screened delivery body is spooled only until upstream completion;
    /// it is never searched or used as a substitute memory backend.
    pub fn queue_note(
        &self,
        bank: &str,
        agent: &str,
        scope: &PrincipalScope,
        items: &[super::client::Item],
        capacity: usize,
    ) -> anyhow::Result<String> {
        anyhow::ensure!(items.len() == 1, "hindsight_note_requires_one_document");
        let document = &items[0].document_id;
        let fingerprint = hash(&serde_json::to_vec(&(
            &items[0].content,
            &items[0].context,
            &items[0].metadata,
        ))?);
        let prefix = format!("note:{fingerprint}:");
        let mut c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let tx = c.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        // Operation rows create the canonical ordering of accepted note intents.
        // Fingerprints are delivery metadata, never a second memory authority.
        let previous: Option<(String,String,String)> = tx.query_row(
            "SELECT identity,operation_id,status FROM operations WHERE bank_id=?1 AND document_id=?2 ORDER BY rowid DESC LIMIT 1",params![bank,document],|r|Ok((r.get(0)?,r.get(1)?,r.get(2)?))
        ).optional()?;
        let operation = match previous {
            Some((identity, operation, status))
                if identity.starts_with(&prefix) && status != "completed" =>
            {
                operation
            }
            _ => {
                let operation = uuid::Uuid::new_v4().to_string();
                tx.execute("INSERT INTO operations(identity,bank_id,document_id,operation_id,status) VALUES(?1,?2,?3,?4,'pending')",params![format!("{prefix}{operation}"),bank,document,operation])?;
                operation
            }
        };
        let exists: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM notes WHERE operation=?1)",
            [&operation],
            |r| r.get(0),
        )?;
        if !exists {
            let count:usize=tx.query_row("SELECT (SELECT count(*) FROM notes)+(SELECT count(*) FROM deliveries WHERE status IN ('pending','processing','failed','erasing','retry_requested'))",[],|r|r.get(0))?;
            anyhow::ensure!(count < capacity, "hindsight_delivery_queue_full");
            tx.execute(
                "INSERT INTO notes(operation,agent,scope,items) VALUES(?1,?2,?3,?4)",
                params![
                    operation,
                    agent,
                    serde_json::to_string(scope)?,
                    serde_json::to_string(items)?
                ],
            )?;
        }
        tx.commit()?;
        Ok(operation)
    }
    pub fn note_is_next(&self, operation: &str) -> anyhow::Result<bool> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        Ok(c.query_row("SELECT NOT EXISTS(SELECT 1 FROM notes n JOIN operations older ON n.operation=older.operation_id JOIN operations current ON current.operation_id=?1 WHERE older.bank_id=current.bank_id AND older.document_id=current.document_id AND older.rowid<current.rowid)",[operation],|r|r.get(0))?)
    }
    pub fn note(&self, operation: &str) -> anyhow::Result<Option<Note>> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let row = c
            .query_row(
                "SELECT agent,scope,items FROM notes WHERE operation=?1",
                [operation],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                    ))
                },
            )
            .optional()?;
        row.map(|(agent, scope, items)| {
            Ok(Note {
                operation: operation.into(),
                agent,
                scope: serde_json::from_str(&scope)?,
                items: serde_json::from_str(&items)?,
            })
        })
        .transpose()
    }
    pub fn pending_notes(&self, retry_failed: bool) -> anyhow::Result<Vec<Note>> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let mut q=c.prepare("SELECT n.operation,n.agent,n.scope,n.items FROM notes n JOIN operations o ON n.operation=o.operation_id WHERE n.next_attempt<=unixepoch() AND (o.status!='failed' OR ?1) AND NOT EXISTS(SELECT 1 FROM notes p JOIN operations older ON p.operation=older.operation_id WHERE older.bank_id=o.bank_id AND older.document_id=o.document_id AND older.rowid<o.rowid) ORDER BY o.rowid LIMIT 16")?;
        let rows = q
            .query_map([retry_failed], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        rows.into_iter()
            .map(|(operation, agent, scope, items)| {
                Ok(Note {
                    operation,
                    agent,
                    scope: serde_json::from_str(&scope)?,
                    items: serde_json::from_str(&items)?,
                })
            })
            .collect()
    }
    pub(super) fn note_pending(&self, bank: &str, document: &str) -> anyhow::Result<bool> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        Ok(c.query_row("SELECT EXISTS(SELECT 1 FROM notes n JOIN operations o ON o.operation_id=n.operation WHERE o.bank_id=?1 AND o.document_id=?2)",params![bank,document], |r|r.get(0))?)
    }
    pub fn complete_note(&self, operation: &str) -> anyhow::Result<()> {
        let mut c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let tx = c.transaction()?;
        tx.execute("UPDATE operations SET status='completed',updated_at=CURRENT_TIMESTAMP WHERE operation_id=?1",[operation])?;
        tx.execute("DELETE FROM notes WHERE operation=?1", [operation])?;
        tx.execute(
            "DELETE FROM retention_inflight WHERE operation=?1",
            [operation],
        )?;
        tx.commit()?;
        Ok(())
    }
    pub fn defer_note(&self, operation: &str, failed: bool) -> anyhow::Result<()> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        c.execute(
            "UPDATE notes SET next_attempt=unixepoch()+30 WHERE operation=?1",
            [operation],
        )?;
        if failed {
            c.execute("UPDATE operations SET status='failed',updated_at=CURRENT_TIMESTAMP WHERE operation_id=?1",[operation])?;
        }
        Ok(())
    }
    pub fn retry_pending(&self) -> anyhow::Result<usize> {
        let mut c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let tx = c.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let notes = tx.execute("UPDATE notes SET next_attempt=0", [])?;
        // This creates an explicit operator retry intent, distinct from the
        // live policy governing automatic retries of failed operations.
        tx.execute("UPDATE operations SET status='retry_requested' WHERE operation_id IN (SELECT operation FROM notes)",[])?;
        let deliveries=tx.execute("UPDATE deliveries SET status='retry_requested',next_attempt=0,error_key=NULL WHERE status IN ('pending','processing','failed','retry_requested')",[])?;
        tx.commit()?;
        Ok(notes + deliveries)
    }
    pub fn delivery_counts(&self) -> anyhow::Result<std::collections::BTreeMap<String, usize>> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let mut q = c.prepare("SELECT CASE WHEN status='retry_requested' THEN 'pending' ELSE status END,count(*) FROM (SELECT status FROM deliveries UNION ALL SELECT o.status FROM notes n JOIN operations o ON n.operation=o.operation_id) GROUP BY CASE WHEN status='retry_requested' THEN 'pending' ELSE status END")?;
        Ok(q.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<Result<_, _>>()?)
    }
    pub fn agent(&self, alias: &str) -> anyhow::Result<String> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        c.execute(
            "INSERT OR IGNORE INTO agents(alias,identity) VALUES(?1,?2)",
            params![alias, uuid::Uuid::new_v4().to_string()],
        )?;
        Ok(
            c.query_row("SELECT identity FROM agents WHERE alias=?1", [alias], |r| {
                r.get(0)
            })?,
        )
    }
    pub fn bank(
        &self,
        agent_identity: &str,
        alias: &str,
        scope: &PrincipalScope,
        template: &str,
    ) -> anyhow::Result<String> {
        anyhow::ensure!(
            !scope.principal_id.trim().is_empty(),
            "hindsight_principal_required"
        );
        anyhow::ensure!(
            scope
                .namespace
                .as_deref()
                .is_none_or(|n| !n.trim().is_empty())
                && scope
                    .tenant_id
                    .as_deref()
                    .is_none_or(|n| !n.trim().is_empty()),
            "hindsight_invalid_scope_dimension"
        );
        let scope_key = hash(&serde_json::to_vec(&(
            agent_identity,
            &scope.principal_id,
            scope.namespace.as_deref().unwrap_or("default"),
            &scope.tenant_id,
        ))?);
        let slug: String = alias
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .take(24)
            .collect();
        let bank = format!("{}-{}", template.replace("{agent}", &slug), scope_key);
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        c.execute(
            "INSERT OR IGNORE INTO banks(scope_key,agent_identity,bank_id) VALUES(?1,?2,?3)",
            params![scope_key, agent_identity, bank],
        )?;
        Ok(c.query_row(
            "SELECT bank_id FROM banks WHERE scope_key=?1",
            [scope_key],
            |r| r.get(0),
        )?)
    }
    /// UUID is durably allocated before network submission. Repeated source identity reuses it.
    pub fn operation(&self, bank: &str, document: &str, digest: &str) -> anyhow::Result<String> {
        let key = hash(&serde_json::to_vec(&(bank, document, digest))?);
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        c.execute("INSERT OR IGNORE INTO operations(identity,bank_id,document_id,operation_id,status) VALUES(?1,?2,?3,?4,'pending')",params![key,bank,document,uuid::Uuid::new_v4().to_string()])?;
        Ok(c.query_row(
            "SELECT operation_id FROM operations WHERE identity=?1",
            [key],
            |r| r.get(0),
        )?)
    }
    /// Coalesce completed retains by bank. A receipt guards against a newer
    // completion arriving while the previous batch is being submitted.
    pub(super) fn pending_consolidations(&self) -> anyhow::Result<Vec<(String, String, String)>> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let mut q = c.prepare(
            "SELECT a.alias,p.bank_id,p.receipt FROM pending_consolidation p
            JOIN banks b ON b.bank_id=p.bank_id JOIN agents a ON a.identity=b.agent_identity
            WHERE p.changed <= unixepoch()-30 ORDER BY p.changed LIMIT 16",
        )?;
        Ok(
            q.query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
                .collect::<rusqlite::Result<Vec<_>>>()?,
        )
    }
    pub(super) fn consolidation_submitted(&self, bank: &str, receipt: &str) -> anyhow::Result<()> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        c.execute(
            "DELETE FROM pending_consolidation WHERE bank_id=?1 AND receipt=?2",
            params![bank, receipt],
        )?;
        Ok(())
    }
    pub fn update(&self, operation: &str, status: &str) -> anyhow::Result<()> {
        self.record_status(operation, status, false)
    }

    pub(super) fn record_status(
        &self,
        operation: &str,
        status: &str,
        deferred: bool,
    ) -> anyhow::Result<()> {
        let mut c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        let tx = c.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let changed = tx.execute(
            "UPDATE operations SET status=?1,updated_at=CURRENT_TIMESTAMP WHERE operation_id=?2",
            params![status, operation],
        )?;
        anyhow::ensure!(changed == 1, "hindsight_unknown_delivery_operation");
        if deferred && status == "completed" {
            tx.execute("INSERT INTO pending_consolidation(bank_id,receipt,changed)
                SELECT bank_id,operation_id,unixepoch() FROM operations WHERE operation_id=?1
                ON CONFLICT(bank_id) DO UPDATE SET receipt=excluded.receipt,changed=excluded.changed", [operation])?;
        }
        if matches!(status, "completed" | "failed" | "cancelled") {
            tx.execute(
                "DELETE FROM retention_inflight WHERE operation=?1",
                [operation],
            )?;
        }
        tx.commit()?;
        Ok(())
    }
    pub fn status(&self, operation: &str) -> anyhow::Result<Option<String>> {
        let c = self
            .connection
            .lock()
            .map_err(|_| anyhow::Error::msg("hindsight_delivery_lock_poisoned"))?;
        Ok(c.query_row(
            "SELECT status FROM operations WHERE operation_id=?1",
            [operation],
            |r| r.get(0),
        )
        .optional()?)
    }
}
pub fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn batch_attachment_is_atomic_when_a_member_is_erased() {
        let dir = tempfile::tempdir().unwrap();
        let ledger = Ledger::open(dir.path()).unwrap();
        ledger
            .register_stream("fixture", "owner", "session", "branch", 0)
            .unwrap();
        let stream = ledger.streams().unwrap().remove(0);
        ledger.advance(&stream, 1, Some("first"), 16).unwrap();
        ledger.advance(&stream, 2, Some("second"), 16).unwrap();
        let first = ledger.pending(1, true).unwrap().remove(0);
        let batch = ledger.batch_candidates(&first, 32).unwrap();
        assert_eq!(batch.len(), 2);
        ledger
            .delivery_state(&batch[1].id, "erased", None, None)
            .unwrap();
        let operation = ledger
            .operation("bank", "zeroclaw:conversation:fixture", "batch")
            .unwrap();
        assert!(
            ledger
                .attach_validated_sources(&[&batch[0].id, &batch[1].id], &operation, "revision")
                .is_err()
        );
        let unchanged = ledger.pending(1, true).unwrap().remove(0);
        assert_eq!(unchanged.id, batch[0].id);
        assert!(unchanged.operation.is_none());
        assert_eq!(unchanged.status, "pending");
    }
    #[test]
    fn ordered_appends_block_overtaking_even_during_backoff_and_manual_retry() {
        let dir = tempfile::tempdir().unwrap();
        let ledger = Ledger::open(dir.path()).unwrap();
        ledger
            .register_stream("a", "owner", "session", "branch", 0)
            .unwrap();
        let stream = ledger.streams().unwrap().remove(0);
        ledger.advance(&stream, 1, Some("first"), 16).unwrap();
        ledger.advance(&stream, 2, Some("second"), 16).unwrap();
        let jobs = ledger.pending(16, true).unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].terminal, "first");
        ledger
            .delivery_state(&jobs[0].id, "failed", None, Some("outage"))
            .unwrap();
        assert!(ledger.pending(16, false).unwrap().is_empty());
        assert!(ledger.pending(16, true).unwrap().is_empty());
        ledger
            .delivery_state(&jobs[0].id, "completed", None, None)
            .unwrap();
        assert_eq!(ledger.pending(16, true).unwrap()[0].terminal, "second");
    }
    #[test]
    fn conversation_rebuild_survives_restart_fences_bank_and_reuses_new_generation() {
        let dir = tempfile::tempdir().unwrap();
        let ledger = Ledger::open(dir.path()).unwrap();
        ledger
            .register_stream("a", "owner", "session", "branch", 0)
            .unwrap();
        let stream = ledger.streams().unwrap().remove(0);
        ledger.advance(&stream, 1, Some("first"), 16).unwrap();
        ledger.advance(&stream, 2, Some("second"), 16).unwrap();
        let first = ledger.pending(16, true).unwrap().remove(0);
        let original = ledger.operation("bank", "document", &first.id).unwrap();
        ledger
            .attach_validated_source(&first.id, &original, "revision")
            .unwrap();
        ledger
            .delivery_state(&first.id, "completed", None, None)
            .unwrap();
        let second = ledger.pending(16, true).unwrap().remove(0);
        ledger
            .delivery_state(&second.id, "erasing", None, None)
            .unwrap();
        ledger
            .begin_rebuild(&stream.id, "bank", "document")
            .unwrap();
        assert!(ledger.pending(16, true).unwrap().is_empty());
        assert!(ledger.rebuild_pending("bank").unwrap());
        assert!(ledger.record_source_audit("bank", "revision").is_err());
        let generation = ledger.generation(&stream.id).unwrap();
        assert!(!generation.is_empty());
        drop(ledger);
        let ledger = Ledger::open(dir.path()).unwrap();
        let rebuild = ledger.rebuilds().unwrap().remove(0);
        assert_eq!(rebuild.generation, generation);
        ledger.replay_rebuild(&rebuild).unwrap();
        let replay = ledger.pending(16, true).unwrap().remove(0);
        assert_eq!(replay.terminal, "first");
        let new = ledger
            .operation("bank", "document", &format!("{}:{generation}", replay.id))
            .unwrap();
        assert_ne!(new, original);
        assert_eq!(
            ledger
                .operation("bank", "document", &format!("{}:{generation}", replay.id))
                .unwrap(),
            new
        );
        ledger
            .delivery_state(&replay.id, "completed", None, None)
            .unwrap();
        assert!(ledger.replay_complete(&stream.id).unwrap());
        ledger.rebuild_phase(&rebuild, "completed").unwrap();
        assert!(!ledger.rebuild_pending("bank").unwrap());
        assert_eq!(ledger.generation(&stream.id).unwrap(), generation);
    }

    #[test]
    fn scope_binding_and_idempotency_survive_reopen_without_storing_content() {
        let d = tempfile::tempdir().unwrap();
        let l = Ledger::open(d.path()).unwrap();
        let agent = l.agent("fixture").unwrap();
        let a = l
            .bank(
                &agent,
                "fixture",
                &PrincipalScope::new("owner-a"),
                "test-{agent}",
            )
            .unwrap();
        let b = l
            .bank(
                &agent,
                "fixture",
                &PrincipalScope::new("owner-b"),
                "test-{agent}",
            )
            .unwrap();
        assert_ne!(a, b);
        let op = l.operation(&a, "source-turn", "hash-only").unwrap();
        drop(l);
        let l = Ledger::open(d.path()).unwrap();
        assert_eq!(agent, l.agent("fixture").unwrap());
        assert_eq!(op, l.operation(&a, "source-turn", "hash-only").unwrap());
        l.update(&op, "processing").unwrap();
        assert_eq!(l.status(&op).unwrap().as_deref(), Some("processing"));
    }
}

#[cfg(test)]
mod delivery_tests {
    use super::*;
    #[test]
    fn bounded_queue_preserves_unmaterialized_tail_and_replays_idempotently() {
        let d = tempfile::tempdir().unwrap();
        let l = Ledger::open(d.path()).unwrap();
        l.register_stream("agent", "owner", "conversation", "branch", 100)
            .unwrap();
        let s = l.streams().unwrap().remove(0);
        assert!(l.advance(&s, 101, Some("turn-one"), 1).unwrap());
        assert!(!l.advance(&s, 102, Some("turn-two"), 1).unwrap());
        assert_eq!(l.streams().unwrap()[0].cursor, 101);
        let pending = l.pending(10, true).unwrap();
        assert_eq!(pending.len(), 1);
        drop(l);
        let l = Ledger::open(d.path()).unwrap();
        assert!(l.advance(&s, 101, Some("turn-one"), 1).unwrap());
        assert_eq!(l.pending(10, true).unwrap().len(), 1);
        l.delivery_state(&pending[0].id, "completed", None, None)
            .unwrap();
        assert!(l.advance(&s, 102, Some("turn-two"), 1).unwrap());
        assert_eq!(l.streams().unwrap()[0].cursor, 102);
        assert_eq!(l.pending(10, true).unwrap().len(), 1);
    }
    #[test]
    fn explicit_backfill_resumes_without_rewinding_live_capture_or_duplicating_turns() {
        let d = tempfile::tempdir().unwrap();
        let l = Ledger::open(d.path()).unwrap();
        l.register_stream("agent", "owner", "conversation", "branch", 100)
            .unwrap();
        let s = l.streams().unwrap().remove(0);
        l.backfill(&s.id, 99, None, None).unwrap();
        let job = l.backfills().unwrap().remove(0);
        assert!(
            l.advance_backfill(&job, &s, 50, Some("old-turn"), 10)
                .unwrap()
        );
        assert_eq!(l.streams().unwrap()[0].cursor, 100);
        drop(l);
        let l = Ledger::open(d.path()).unwrap();
        let job = l.backfills().unwrap().remove(0);
        assert_eq!(job.cursor, 50);
        l.advance_backfill(&job, &s, 50, Some("old-turn"), 10)
            .unwrap();
        l.advance_backfill(&job, &s, 99, None, 10).unwrap();
        assert!(l.backfills().unwrap().is_empty());
        assert_eq!(l.pending(10, true).unwrap().len(), 1);
        l.register_stream("agent", "owner", "conversation", "branch", 0)
            .unwrap();
        assert_eq!(l.streams().unwrap()[0].cursor, 100);
    }
    #[test]
    fn implicit_and_explicit_default_namespace_share_one_bank() {
        let d = tempfile::tempdir().unwrap();
        let l = Ledger::open(d.path()).unwrap();
        let id = l.agent("a").unwrap();
        let scope = PrincipalScope::new("owner");
        assert_eq!(
            l.bank(&id, "a", &scope, "z-{agent}").unwrap(),
            l.bank(
                &id,
                "a",
                &scope.with_namespace(Some("default".into())),
                "z-{agent}"
            )
            .unwrap()
        );
    }
}

#[cfg(test)]
mod recovery_tests {
    use super::*;
    #[test]
    fn standalone_note_body_survives_uncertain_delivery_and_is_removed_on_completion() {
        let d = tempfile::tempdir().unwrap();
        let ledger = Ledger::open(d.path()).unwrap();
        let scope = PrincipalScope::new("owner").with_agent(Some("fixture".into()));
        let item = super::super::client::Item {
            update_mode: None,
            content: "screened explicit note".into(),
            document_id: "document".into(),
            timestamp: "2026-01-01T00:00:00Z".into(),
            context: "explicit note".into(),
            metadata: Default::default(),
        };
        let operation = ledger
            .queue_note("bank", "fixture", &scope, &[item], 1)
            .unwrap();
        drop(ledger);
        let ledger = Ledger::open(d.path()).unwrap();
        let note = ledger.note(&operation).unwrap().unwrap();
        assert_eq!(note.operation, operation);
        assert_eq!(note.items[0].content, "screened explicit note");
        assert_eq!(ledger.delivery_counts().unwrap()["pending"], 1);
        ledger.complete_note(&operation).unwrap();
        assert!(ledger.note(&operation).unwrap().is_none());
        assert_eq!(
            ledger.status(&operation).unwrap().as_deref(),
            Some("completed")
        );
    }
    #[test]
    fn keyed_note_versions_are_ordered_and_reverting_content_creates_a_new_intent() {
        let directory = tempfile::tempdir().unwrap();
        let ledger = Ledger::open(directory.path()).unwrap();
        let scope = PrincipalScope::new("owner").with_agent(Some("fixture".into()));
        let mut item = super::super::client::Item {
            update_mode: None,
            content: "first value".into(),
            document_id: "note-document".into(),
            timestamp: "2026-01-01T00:00:00Z".into(),
            context: "explicit note".into(),
            metadata: Default::default(),
        };
        let first = ledger
            .queue_note("bank", "fixture", &scope, &[item.clone()], 8)
            .unwrap();
        assert_eq!(
            first,
            ledger
                .queue_note("bank", "fixture", &scope, &[item.clone()], 8)
                .unwrap()
        );
        item.content = "second value".into();
        let second = ledger
            .queue_note("bank", "fixture", &scope, &[item.clone()], 8)
            .unwrap();
        assert_ne!(first, second);
        assert!(!ledger.note_is_next(&second).unwrap());
        assert_eq!(ledger.pending_notes(true).unwrap().len(), 1);
        ledger.complete_note(&first).unwrap();
        assert!(ledger.note_is_next(&second).unwrap());
        ledger.complete_note(&second).unwrap();
        item.content = "first value".into();
        let restored = ledger
            .queue_note("bank", "fixture", &scope, &[item], 8)
            .unwrap();
        assert_ne!(restored, first);
        assert_ne!(restored, second);
        assert_eq!(ledger.pending_notes(true).unwrap()[0].operation, restored);
        ledger.complete_note(&restored).unwrap();
        // A completed receipt proves an old write, not current remote content:
        // the Control Plane may since have removed or corrected that document.
        let item = super::super::client::Item {
            update_mode: None,
            content: "first value".into(),
            document_id: "note-document".into(),
            timestamp: "2026-01-01T00:00:00Z".into(),
            context: "explicit note".into(),
            metadata: Default::default(),
        };
        assert_ne!(
            restored,
            ledger
                .queue_note("bank", "fixture", &scope, &[item], 8)
                .unwrap()
        );
    }
    #[test]
    fn explicit_retry_is_deliverable_when_automatic_failed_retries_are_disabled() {
        let directory = tempfile::tempdir().unwrap();
        let ledger = Ledger::open(directory.path()).unwrap();
        ledger
            .register_stream("fixture", "owner", "session", "branch", 0)
            .unwrap();
        let stream = ledger.streams().unwrap().remove(0);
        ledger.advance(&stream, 1, Some("turn"), 2).unwrap();
        let delivery = ledger.pending(1, true).unwrap().remove(0);
        ledger
            .delivery_state(&delivery.id, "failed", None, Some("fixture_failure"))
            .unwrap();
        let scope = PrincipalScope::new("owner").with_agent(Some("fixture".into()));
        let item = super::super::client::Item {
            update_mode: None,
            content: "fixture note".into(),
            document_id: "note".into(),
            timestamp: "2026-01-01T00:00:00Z".into(),
            context: "explicit note".into(),
            metadata: Default::default(),
        };
        let operation = ledger
            .queue_note("bank", "fixture", &scope, &[item], 2)
            .unwrap();
        ledger.update(&operation, "failed").unwrap();
        assert!(ledger.pending(8, false).unwrap().is_empty());
        assert!(ledger.pending_notes(false).unwrap().is_empty());
        assert_eq!(ledger.retry_pending().unwrap(), 2);
        assert_eq!(
            ledger.pending(8, false).unwrap()[0].status,
            "retry_requested"
        );
        assert_eq!(ledger.pending_notes(false).unwrap().len(), 1);
        assert_eq!(ledger.delivery_counts().unwrap()["pending"], 2);
        assert!(!ledger.advance(&stream, 2, Some("another-turn"), 2).unwrap());
    }
    #[test]
    fn validated_append_extends_the_receipt_and_unchanged_frontier_uses_indexes() {
        let directory = tempfile::tempdir().unwrap();
        let ledger = Ledger::open(directory.path()).unwrap();
        ledger
            .register_stream("fixture", "owner", "session", "branch", 0)
            .unwrap();
        let stream = ledger.streams().unwrap().remove(0);
        ledger.advance(&stream, 1, Some("turn"), 2).unwrap();
        let delivery = ledger.pending(1, true).unwrap().remove(0);
        let operation = ledger.operation("bank", "document", "turn").unwrap();
        ledger.record_source_audit("bank", "frontier").unwrap();
        ledger
            .attach_validated_source(&delivery.id, &operation, "frontier")
            .unwrap();
        assert!(ledger.source_audited("bank", "frontier").unwrap());
        assert!(
            ledger
                .revision_candidates(&stream.id, "frontier")
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            ledger
                .revision_candidates(&stream.id, "another-frontier")
                .unwrap()
                .len(),
            1
        );
        {
            let c = ledger.connection.lock().unwrap();
            let mut query = c
                .prepare(&format!("EXPLAIN QUERY PLAN {SOURCE_RECHECK_SQL}"))
                .unwrap();
            let plan = query
                .query_map(params![stream.id, "frontier"], |row| {
                    row.get::<_, String>(3)
                })
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            assert!(
                plan.iter()
                    .any(|step| step.contains("delivery_source_revision")),
                "{plan:?}"
            );
            assert!(
                !plan.iter().any(|step| step == "SCAN deliveries"),
                "{plan:?}"
            );
        }
        ledger
            .delivery_state(&delivery.id, "erasing", None, None)
            .unwrap();
        assert!(
            ledger
                .attach_validated_source(&delivery.id, &operation, "frontier")
                .is_err()
        );
        assert_eq!(
            ledger.revision_candidates(&stream.id, "frontier").unwrap()[0].status,
            "erasing"
        );
    }
    #[test]
    fn new_source_attachment_and_erasure_invalidate_audit_receipts() {
        let d = tempfile::tempdir().unwrap();
        let ledger = Ledger::open(d.path()).unwrap();
        ledger
            .register_stream("agent", "owner", "session", "branch", 0)
            .unwrap();
        let stream = ledger.streams().unwrap().remove(0);
        ledger.advance(&stream, 1, Some("turn"), 10).unwrap();
        let delivery = ledger.pending(10, true).unwrap().remove(0);
        let operation = ledger.operation("bank", "document", "source").unwrap();
        ledger.record_source_audit("bank", "frontier").unwrap();
        ledger
            .delivery_state(&delivery.id, "processing", Some(&operation), None)
            .unwrap();
        assert!(!ledger.source_audited("bank", "frontier").unwrap());
        ledger.checked_revision(&delivery.id, "frontier").unwrap();
        assert!(ledger.record_source_audit("bank", "frontier").is_ok());
        ledger.record_source_audit("bank", "frontier").unwrap();
        ledger
            .delivery_state(&delivery.id, "processing", Some(&operation), None)
            .unwrap();
        assert!(ledger.source_audited("bank", "frontier").unwrap());
        ledger
            .delivery_state(&delivery.id, "erasing", None, None)
            .unwrap();
        assert!(!ledger.source_audited("bank", "frontier").unwrap());
        assert!(ledger.record_source_audit("bank", "frontier").is_err());
    }
}
