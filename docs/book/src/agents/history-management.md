# History management

The runtime keeps conversation history for each agent session and sends a
provider-facing working history to the model. Two complementary limits operate
on different representations:

1. **Token-budget trimming** acts on the provider-facing `ChatMessage` working
   history and drops oldest whole turns until the estimated context fits the
   token budget.
2. **Whole-turn retention** applies the runtime profile's configured history
   limit to structured `Agent::history` (`ConversationMessage`) and the
   provider-facing `ChatMessage` history used by the legacy agent loop.

Both limits retain turns atomically. A turn starts at a real user message and
includes the assistant response and any tool calls and tool results before the
next user message. Trimming therefore does not split a tool call from its
result. A user message whose text happens to begin with `[Tool results]` is
treated as part of the turn before it, not as a new turn.

## Whole-turn retention

`history_trim::trim_to_recent_turns` enforces the token budget.
`history_trim::trim_to_recent_turn_count` and
`history_trim::trim_conversation_to_recent_turns` enforce the configured turn
limit for the two history representations. Each keeps the newest complete turn
even when the configured value is `0`. This is intentional: preserving a
complete current turn is safer than dropping its newest messages or breaking a
tool exchange.

Leading system messages are retained. When no trim is needed, message order and
shape are left unchanged.

## Token budget

The token budget comes from `ResolvedRuntime::effective_context_budget()`:

- Existing profiles retain the historical 32,000-token budget when neither
  `max_context_tokens` nor `context_compact_ratio` is set, capped by the
  selected model's configured capacity when that capacity is smaller.
- `max_context_tokens` remains an absolute budget. An explicit value of `0`
  disables proactive token-budget trimming.
- Setting `context_compact_ratio` opts into a model-relative budget: the
  selected provider alias/model's `context_window` (or a 32,000 fallback when
  its capacity is unknown) multiplied by the ratio. Values outside `(0.0, 1.0]`
  are treated as unset. When both settings are present, `max_context_tokens`
  is a downward cap on the ratio-derived budget.
- When `history_pruning.enabled` is set with a positive
  `history_pruning.max_tokens`, that value pulls the budget down (never up),
  letting operators trim earlier.
- Every positive effective budget is capped by the selected model's
  *configured* capacity. The 32,000 fallback is a compatibility stub, not
  model truth: when the provider profile declares no `context_window` and the
  runtime profile sets a positive `max_context_tokens`, that budget is honored
  and also becomes the window operand (so a ratio applies to it) instead of
  being clamped down to 32,000. The explicit zero sentinel remains zero and
  continues to disable proactive trimming.

The effective budget is a proactive trimming target, not a hard request limit.
After dropping all eligible older turns, the runtime retains the newest complete
turn even if it remains above that target. It sends the request when the prepared
messages, images, hooks, and tool schemas fit the resolved model context window.
A request that still exceeds that capacity fails before provider dispatch; raising
the proactive target alone cannot make it fit. This capacity check also applies
when proactive trimming is disabled (`max_context_tokens = 0`) and to the final
summary request after the tool iteration limit is reached.

Capacity and budget are resolved together for the active provider/model route.
Classifier hints and explicit session switches use the same route selection as
provider dispatch, so the next model call, proactive trim, overflow diagnostic,
cost attribution, and client context meter use the selected provider/model and
its resolved pair. If the selected model does not match the model configured on
that provider profile, capacity is treated as unknown instead of borrowing the
profile's metadata for a different model. The internal 32,000 compatibility
fallback remains available for safety calculations, but wire clients receive no
`model_context_window` value for an unknown capacity.

Token counts are estimated by `history::estimate_history_tokens`: roughly four
characters per token plus four framing tokens per message. This is a heuristic,
not a provider tokenizer. Loadable `[IMAGE:...]` markers are charged a fixed
per-image cost only in messages whose images are dispatched: user turns and the
tool results of the current user turn. A tool result's images are the
attachments the tool declared, not marker text in its output. Older tool
results are priced as their message bytes, and system and
assistant text is priced as text.

Proactive token-budget trimming runs before the first provider call of a turn
when history already exceeds the effective budget and at provider-call
boundaries between tool-loop iterations. If a provider reports a context-window
overflow, the existing reactive recovery path retries after trimming to two
thirds of the current estimated history size. It does not derive a new recovery
target from model capacity. Both paths retain whole turns, so neither splits a
tool exchange.

## Whole-turn limit

`max_history_messages` is the legacy name of the history setting in an agent's
runtime profile. In structured agents and the legacy agent loop, its unit is a
complete user turn rather than an individual message row. Tool calls and tool
results remain part of their surrounding turn and do not consume independent
slots.

The default is `50` turns. An explicitly configured value is authoritative,
including `0`; the newest complete turn is still retained. The field name is
kept for schema compatibility and can be renamed in a future schema version.

Channel sender caches remain a separate exception: they count individual
message rows and preserve their existing `0`-means-default behavior.

## Visible trimming

Whenever token-budget trimming or the whole-turn limit drops older turns, the
runtime:

1. Inserts a breadcrumb before the first retained turn so the model knows that
   earlier context was omitted.
2. Emits `HistoryTrimmed` with the number of dropped messages, retained turns,
   and a reason identifying the token budget or turn limit.

The event is surfaced through the active client transport and through the
observer path used by dashboards and event subscribers. Trimming is therefore
not log-only and is not silent to either the model or connected clients.

The legacy `agent::run` path in `loop_.rs` reports count-based trimming through
logs only, without the breadcrumb or `HistoryTrimmed` event. This path serves
interactive use as well as one-shot and non-interactive daemon, cron, subagent,
and SOP callers.

## Tool context retention

`keep_tool_context_turns` (runtime profile, default `2`) is the number of
completed turns before the running one whose tool-call and tool-result rows are
still sent to the model. Every older turn is sent as its user prompt and its
closing assistant reply, so the model still sees what was asked and what was
answered without the raw tool output, and user and assistant rows keep
alternating on every provider. A turn that no reply closed (it ended on a call
or a result) is sent as its prompt and one
`[Tool exchange: N tool call(s) — results collapsed]` summary row, so the model
sees that calls were made rather than a prompt answered by nothing. The running
turn is always sent whole because the model needs its own results, so `0` keeps
tool context for the running turn only; the local-model preset's `1` keeps it
for one prior turn as well, and the `unbounded` preset uses `8`.

This is a request-time bound, not a transcript edit. The tool loop builds each
provider request from a collapsed copy; the working history and every store an
owner persists from it (channel sender cache, ACP transcript, CLI session file)
keep all their rows, so raising the value later shows older tool rows again. The
summary row is the pruning marker the providers already recognise, and it only
ever follows a user prompt, so no route sees two assistant rows in a row.

A turn collapses as a unit, in both native (`role=tool`) and prompt-mode
(`[Tool results]` carrier) shapes, so no orphan call or result is created. A
turn that ended on a call or a result keeps only its prompt and the summary. An
assistant row counts as a tool-call carrier when it names a tool the loop can
execute, the same test the loop applies before it runs a call, so an interrupted
exchange (a call whose results never arrived) is still summarised; a reply whose
JSON merely contains a `tool_calls` array naming no such tool, such as a quoted
API trace, executed nothing and is kept whole as the turn's reply.
Leading system messages and the trim breadcrumb are copied through. Rows the
loop itself appends inside a turn belong to the turn they interrupt and do not
open a new one for retention: its mid-turn feedback row (`[Tool call parse
error]`, user-role because no tool call id exists to attach it to) and the
prompt of each live SOP step (`[SOP: …]`), so a caller that resumes after its
steps still sends the tool round that opened its turn. Two loops that run on the
caller's own history as part of the caller's turn never collapse: live SOP steps
and the skill-review fork, since each step or review prompt is a user row and
the caller's turn would otherwise look older from inside them. The first request of a turn that collapses anything logs a `Tool
context collapsed` record with the row and turn counts; no `HistoryTrimmed`
event is emitted because no turn is lost.

On channels the same key also decides whether the current turn's tool rows are
persisted into the sender cache at all (`0` skips them).

## Pairing safety

Whole-turn retention is the primary tool-pairing guarantee: a tool call and its
result belong to the same turn and are retained or dropped together. The orphan
sweep remains a final safety net for histories that were already inconsistent,
such as restored or externally modified sessions.

Tool-result length limits are separate. `max_tool_result_chars` bounds an
individual result when it is recorded; it does not trim conversation history.
Provider-side context enforcement is also separate, though a provider overflow
can trigger the runtime's reactive token-budget trim.

## Continuous personal conversation

An agent can use one ongoing conversation across selected private channels
and the terminal. A question asked on one linked device can refer to the
answer you just received on another. Each device keeps its own reply routing,
authentication, local transcript and tool permissions.

This feature is off by default. Use it only for identities belonging to the
same person. Every linked identity can learn information from the entire
shared conversation, including earlier turns from before that identity was
linked. A display name or a channel allowlist by itself never joins histories.

### Link the owner

Add the following settings to an existing agent. Replace the example names
and IDs with the verified identities for that installation. Omit bindings
you do not need. Channel routing and access checks still apply.

```toml
[agents.assistant.continuous]
enabled = true
terminal = true
principal = "user:example"
history_tokens = 16000
summary_share = 0.15
trigger_ratio = 0.8
emergency_ratio = 0.95
nightly_full_compaction = false
nightly_at = "03:00"
warm_cache = false
max_card_tokens = 1000
timeout_secs = 60

[agents.assistant.continuous.channels]
"telegram.personal" = "123456789"
```

- `terminal` includes interactive CLI prompts, one-shot operator prompts and
  the local daemon operator verified by peer credentials.
- `principal` matches the authenticated owner of an RPC Chat session or a
  signed-in dashboard chat. Leave it empty to exclude those identities.
- The channels table maps a configured channel instance to the exact private
  reply destination. Telegram requires the numeric user ID to match the chat.
  Adapters without a platform sender ID must independently confirm that the
  destination is a direct message. Unverified destinations stay isolated.
- Voice notes and live call utterances can join through the same contact
  binding when the adapter supplies that identity. The adapter keeps its own
  call interruption and delivery identifiers. Passive events, group messages,
  ordinary threads, cron, delegated work and Code sessions stay separate.

The CLI and daemon must use the same data directory and agent alias.
Two simultaneous linked turns wait for each other, including across processes.
A new local session still draws on the continuous history. Disabling the
feature restores separate context on the next configuration load.

### How the rolling deck works

ZeroClaw keeps completed user questions and final replies in SQLite under
`continuous/<conversation key>/conversation.db` in the data directory. The archive
starts with the first linked exchange. It does not import earlier sessions.
Media markers become placeholders. System prompts, tool traces and injected
long-term memories are excluded. The configured backend retrieves facts
independently of the deck.

Linked turns use one memory owner and one stable session key for automatic
saves, recall and native memory tools. The owner is the configured principal
or the local operator when omitted. Transport IDs still route replies.
Changing the owner starts a separate archive and memory scope. Restart the
daemon after editing these settings. Existing channel memories stay in place
and are never imported automatically.

SQLite uses private rows. Lucid keeps owner data on its local SQLite mirror
because the remote daemon cannot isolate owners. Markdown stores private
files under `continuous-memory/<conversation key>` in the data directory.
PostgreSQL and Qdrant use an isolated agent partition without sibling grants.
Disabling memory leaves history and compaction available. Backend retention
settings still apply. Linked turns skip the channel's shared consolidation
worker to keep private messages out of the workspace.

The history allowance is capped at half of the selected route's context
budget, leaving room for the current question, system text, tools and output.
With the example settings and enough capacity, the deck gets 2,400 estimated
tokens and recent exchanges get 13,600. The example has two thresholds.

- **Routine compaction** starts after the answer. At 10,880 estimated recent
  tokens (80% of 13,600), the worker summarizes an older range of exchanges.
  If a tool loop reaches 80% of the active request budget, it also flags the
  conversation for work after the turn, even if usage later falls. The loop
  keeps running. There must be an older exchange to summarize.
- **Emergency compaction** pauses the loop before its next model request
  at 95% of the active budget. The estimate includes tool schemas and uses
  provider usage calibration when available. The agent summarizes completed
  tool rounds, then resumes with the same turn and iteration limits. The
  temporary summary is only for that turn. It never becomes a deck card.
  A failed summary falls back to a bounded excerpt. System instructions,
  live user input and incomplete tool calls are ineligible. If a hook has
  changed the request structure or there is no safe range to compact,
  ordinary context safeguards still apply.

Set `emergency_ratio` above `trigger_ratio` and at most 1.0. These
thresholds apply only to linked conversations.

After saving the exchange, the worker holds the conversation lock until
the card is ready or the summary request times out. You can read the reply
and compose another message while it works. A linked follow-up that arrives
early waits for the remaining work. The one-shot terminal command prints
its answer before waiting for the worker at shutdown. If the process exits
during summarization, the source exchanges remain available on disk.

Each card covers a separate range of turn IDs. Earlier summaries are never
fed into the next summary request.

The newest cards and most recent complete exchanges fit within their separate
allowances. When a card rotates out, its original messages remain on disk.
An exchange larger than the entire recent allowance can be summarized from
a labeled excerpt. On timeout, failure or oversized output, the cursor stays
put for retry and the newest fitting exchanges remain available. Normal model
capacity safeguards still apply to each request.

### Optional local prompt prefill

Set `warm_cache = true` for a local llama.cpp chat-completions server on
`127.0.0.1` or `[::1]`. After a completed turn the background worker reads
the new bounded projection, releases the history lock and requests a cached
prefix with the original system messages and tool definitions. The server
may sample one token. ZeroClaw discards the response and executes no tools.

This is best effort. Changes to the system prompt, available tools or model
can reduce reuse. Other providers, multiple fallback destinations and
requests requiring media expansion are skipped. The extra inference can
compete with the next message on a busy server. Leave it off to avoid this
work. Measure cache hits on the server when tuning a local installation.

### Manual and nightly compaction

Send `/compact` from a linked direct chat to summarize all remaining complete
exchanges, including the most recent one. Each card covers original turns.
The rolling deck keeps its configured limit and the source transcript stays
in SQLite. Compaction never sends a synthetic user message.

To run the same operation overnight, enable `nightly_full_compaction` and set
`nightly_at` in the daemon's local time using a 24-hour clock. The daemon
checks every 30 seconds for the hour after that time, until local midnight
at the latest. A busy conversation or failed model call can retry in that
window. SQLite records each completed day so restarting the daemon does not
repeat the job. No daemon means no scheduled job.

Both operations use the agent's configured model provider and model. They
can make several model calls and hold the conversation lock while they run.
Choose a quiet time. If interrupted, the last committed card remains valid.

### Verify and manage the archive

1. Ask `zeroclaw agent -a assistant -m "Remember the example project name Juniper"`.
2. Ask the linked direct chat for the example project name, then restart the
   daemon and follow up from the terminal.
3. Verify that an unrelated sender receives no shared context. Use temporary
   test identities and synthetic data for this check.

Treat the archive and backups as sensitive. It stores plaintext and grows
with usage. Clearing a channel or deleting an RPC session leaves this
separate archive intact. To start over, stop all writers, move the agent's
archive directory including SQLite sidecar files to protected storage and
restart. The directory name uses `continuous_` and the SHA-256 digest of the
agent alias, a zero byte and the owner ID. Changing long-term memory backends leaves the archive in place.
