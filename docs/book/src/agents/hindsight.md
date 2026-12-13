# Hindsight memory

Hindsight extracts and consolidates long-term memories. Agents can use automatic recall, the standard memory tools and optional `hindsight_reflect` for deeper synthesis. Sessions retain ownership of conversation history.

## Configuration

Start with a provisioned Hindsight service and an existing agent. This example
selects Hindsight as the installation's shared backend. Each agent must use
`hindsight` or `none`. Remove cross-agent memory grants before enabling it.
Each agent and authenticated principal gets a separate bank.

Set `auto_retain = false` for explicit notes only. In that mode a fresh
installation can omit the `[channels]` section below. Automatic turn capture
requires SQLite session persistence. Both modes use a local SQLite delivery
ledger. Neither requires continuous conversation mode.

```toml
[memory]
backend = "hindsight"
consolidation_extract_facts = false
rerank_enabled = false

[memory.types]
enabled = false

[knowledge]
enabled = false

[memory.hindsight]
mode = "external"
api_url = "http://127.0.0.1:9077"
auto_retain = true
auto_recall = true

[channels]
session_persistence = true
session_backend = "sqlite"

[agents.assistant.memory]
backend = "hindsight"
```

Use the normal secret configuration mechanism for service credentials. Never commit credentials or a managed runtime profile. Managed mode additionally requires provisioning the pinned runtime/models and running `zeroclaw memory setup`; setup writes a protected profile, not a runtime installation. Start the daemon to run the background delivery worker. `zeroclaw memory status` reports service and delivery diagnostics; `zeroclaw memory retry-pending` schedules unfinished operations for reconciliation.

Hindsight reflection is an optional built-in: full tool selection includes it; minimal selection can add `hindsight_reflect` to `[tools].optional`. Permission policy still controls its availability. Turning off automatic recall leaves the standard memory tools available.

## Overnight processing

By default the daemon continuously drains the SQLite outbox. For a local model
that shares compute with chat, add this section to admit new retention and
consolidation jobs overnight.

```toml
[memory.hindsight.retention]
deferred = true
window = "23:00-06:00"
timezone = "America/Los_Angeles"
```

Use an IANA timezone. The start is inclusive and the end exclusive, including
on daylight saving transitions. Deferred mode without a window holds work
until a manual drain. Set `deferred = false` to return to continuous delivery.
The daemon must be running to process the queue.

- `zeroclaw memory status` shows scheduling and delivery state.
- `zeroclaw memory pause` suspends new submissions across restarts.
- `zeroclaw memory drain --minutes 60` temporarily overrides the schedule.
  After expiry, the configured schedule applies again.
- `zeroclaw memory resume` restores the configured schedule immediately.
- `zeroclaw memory retry-pending` retries unfinished deliveries subject to the schedule.

Deferred writes acknowledge a local durable receipt. They become searchable
after remote processing. The worker batches compatible turns and admits one
retain operation at a time. It reconciles unknown acknowledgements by operation
ID. Completed retains mark their bank for consolidation in the same SQLite
transaction. After 30 seconds without another completion for that bank, the
worker can submit one consolidation request during an allowed window. Later
completions schedule another pass. If the window closes first, the pending
request survives until the next window.

Managed mode disables automatic service consolidation when deferred. Reapply
the managed profile and restart after changing this setting. For external mode,
disable automatic consolidation on the service or bank yourself
(`HINDSIGHT_API_ENABLE_AUTO_CONSOLIDATION=false`). ZeroClaw never changes
an external service's scheduling policy. The window controls submission.
Already running jobs may finish after closing time. Remote consolidation
completion and retries belong to Hindsight. Recall, explicit reflection,
deletion and delivery status checks are independent of the schedule.

## Verify an external service

Run the backend suite from the repository root with
`cargo test --locked -p zeroclaw-memory --lib hindsight`. It covers completed-turn
capture, durable delivery, principal isolation, and deletion with temporary
storage and HTTP fixtures.

To check a provisioned service, set `ZEROCLAW_TEST_HINDSIGHT_URL` to a test
service origin and run:

```sh
cargo test --locked -p zeroclaw-memory --lib real_external_service_accepts_and_tracks_a_retain -- --ignored
```

This creates a disposable bank, submits a synthetic document, looks up the
operation by its client-generated ID, and deletes the bank. It verifies the
HTTP handoff without waiting for extraction. For end-to-end extraction, recall,
and reflection, use the separate `real_local_retain_recall_reflect_and_principal_isolation`
test with the same environment variable and an active model-backed worker.

## Conversation perspective

Transcript context identifies the assistant as the memory owner: "This is your
conversation history. You are [assistant]; [user] is the user." Extraction is
asked to use "I" and "my" for the assistant's actions and experiences, while
keeping the user's actions and preferences attributed to the user. Speaker names
come from the existing speaker resolver. This changes extraction guidance for
new delivery; it does not rewrite stored memories or source conversations.

## Recall dates

Automatic recall date stamps use the host system timezone, matching live message
timestamps. The backend converts the event timestamp (`occurred_start`), or the
mention timestamp (`mentioned_at`) when no event timestamp is supplied, before
rendering its calendar date. Timezone rules apply at the event's date, including
daylight saving time. Hindsight's stored timestamps and original transcripts are
unchanged; existing memories are localized when read. Missing timestamps remain
unstamped, and non-RFC3339 values retain their existing rendering behavior.

## Which turns enter the queue

ZeroClaw captures successful authenticated RPC Chat turns and sender-scoped
channel turns. It checks the admitted principal against session ownership and
live channel access. Shared rooms, unowned sessions, ACP/Code, cron and nested
work are excluded.

The source includes the original request, same-owner corrections that reached
the model, and its final answer. Corrections remain separate messages in order.
The worker excludes injected memories, tool output, intermediate messages,
reasoning and runtime notices. Capture times can differ from speech timestamps.
A separate follow-up enters the queue with its own completed turn.

## Durability and deletion

The final reply and the queued extraction payload commit together in
`sessions/sessions.db`. Earlier input can already be present. A stable turn ID
prevents duplicate capture on retry. The queue survives restarts and context
trimming. After acknowledgement ZeroClaw releases the pending text and keeps
a receipt for deletion checks.

A full queue or failed write rolls back the final session change. An answer
may have streamed to the client before persistence fails. Check RPC logs for
`hindsight_turn_commit_failed` and channel logs for session persistence errors.
ZeroClaw does not backfill historical transcripts automatically.

Deleting the source session schedules remote document deletion. Recall waits
for source checks and fails closed on ownership changes or unreadable sources.
Trimming context preserves extracted memories. The adapter cannot replay
individual turns once delivery text has been released.

When upgrading the standalone prototype, stop the old process first. The
adapter moves pending payloads and receipts from `hindsight/transcript-outbox.db`
into the session database before removing old rows. Repeating an interrupted
migration preserves released receipts.

## Memory tools and rollback

Use `zeroclaw memory list --agent assistant` for the selected operator bank.
Individual extracted facts use `hindsight:fact:<uuid>` references. This prefix
is reserved. Other keys, including plain UUIDs, refer to explicit notes.
Wait for queued note delivery before forgetting a note. Forgetting a note deletes its document. Forgetting a fact invalidates it.
Session-scoped recall excludes notes from other sessions. Derived knowledge
without a session tag is shared within the authorized bank.

Switching backends does not import or erase historical data. Preserve the
session database and the protected Hindsight directory together while pending
work exists. Pause delivery before changing services. A backend switch does
not erase previously submitted data from the old service.
