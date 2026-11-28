# khonliang-reviewer

Bus-native reviewer agent for the khonliang ecosystem.

The reviewer role is broader than code review: it evaluates PR diffs today and
extends to specs, FRs, docs, and other content via the library's kind-
extensible contract. Concrete review providers (Ollama, Claude-via-CLI,
Codex-via-CLI, GitHub-Copilot-via-CLI, TabbyAPI, future GPT/Gemini direct)
live in this repo; shared primitives live in `khonliang-reviewer-lib`.

## Current Role

Reviewer is the evaluation layer:

- accept a `ReviewRequest` from any caller (developer, bus, direct CLI)
- select a provider + model from the rule table, or honor the caller's choice
- run the review, parse structured findings, emit usage telemetry
- (for PR reviews) post results via the GitHub API
- track token usage and cost-estimates so subscription value is measurable

Reviewer does not own FR lifecycle, milestones, specs, git/GitHub workflow,
or repo hygiene. Those live in `khonliang-developer`.

## Runtime Shape

The active path is:

1. `khonliang-bus` runs the shared bus and MCP adapter.
2. Reviewer starts as an agent and registers skills with the bus.
3. Developer (or any caller) invokes `reviewer.review_pr` / `review_diff` /
   `usage_summary` through the bus.
4. Reviewer returns compact responses by default; large outputs are stored as
   bus artifacts and returned as refs.

## Setup

```sh
python -m venv .venv
.venv/bin/python -m pip install -e .
```

During local development of both repos in lockstep, install
`khonliang-reviewer-lib` as editable from the sibling checkout rather than
pulling from GitHub:

```sh
.venv/bin/python -m pip install -e ../khonliang-reviewer-lib
```

Copy and edit the config:

```sh
cp config.example.yaml config.yaml
```

`config.yaml` is local-only.

### Claude backend provisioning (optional)

The Claude-via-CLI provider needs a subscription OAuth token. This is not an
API key — it draws from your Claude Pro/Max quota. Generate once per
machine:

```sh
claude setup-token
# copy the printed token and add it to the agent's environment:
export CLAUDE_CODE_OAUTH_TOKEN=...
```

Never commit the token. Treat it like `GITHUB_WEBHOOK_SECRET`.

### Codex backend provisioning (optional)

The Codex-via-CLI provider drives the OpenAI ChatGPT subscription quota
through the `codex` binary's stored OAuth token (`~/.codex/auth.json`).
Provision once per machine:

```sh
codex login        # interactive ChatGPT sign-in
codex login status # confirm "Logged in using ChatGPT"
```

For the API-key fallback (pay-per-token, not subscription), set
`OPENAI_API_KEY` instead — `codex` reads it automatically when
`auth.json` is absent.

The `codex exec review` subcommand is *not* used by this provider: it is
repo-bound (sources the diff from `--uncommitted` / `--base` / `--commit`,
no stdin path) and lacks `--output-schema`, so it cannot honor the
`ReviewFinding` contract. The provider uses parent `codex exec` with
`--output-schema` and a stdin-piped prompt, which works on arbitrary diff
bytes and produces schema-validated JSON.

### GitHub Copilot backend provisioning (optional)

The GitHub-Copilot-via-CLI provider rides the operator's GitHub Copilot
Pro/Pro+/Business subscription via the `copilot` CLI binary (separate
from `gh`). Provision once per machine:

```sh
copilot login          # OAuth device flow; stores credentials
                       # in ~/.copilot/ or the OS keyring
```

For headless / CI use, set one of `COPILOT_GITHUB_TOKEN`, `GH_TOKEN`,
or `GITHUB_TOKEN` to a fine-grained PAT with the "Copilot Requests"
permission, an OAuth token from the GitHub Copilot CLI app, or an
OAuth token from the GitHub CLI (`gh`). Classic `ghp_` PATs are NOT
supported by Copilot.

Unlike claude_cli (`--json-schema`) and codex_cli (`--output-schema`),
the GitHub Copilot CLI has no schema-enforcement flag. The provider
embeds the response schema in the prompt body (same approach as the
Ollama path) and parses the JSONL event stream — taking the
`assistant.message` event with `phase: "final_answer"` and decoding
its `content` field as JSON. Tool surface is locked down via
`--available-tools=` (empty list) so the model can reason but not
edit files or invoke shell commands.

`copilot exec` and other interactive subcommands are NOT used. The
provider only uses `copilot -p <prompt> --output-format json
--allow-all-tools --available-tools= --no-color` — the headless gate
plus an empty tool surface gives review-only behavior with no risk of
the model attempting an action.

> **Privacy / argv exposure.** The GitHub Copilot CLI has no stdin or
> `--prompt-file` variant for non-interactive mode; the entire prompt
> (including the diff body) is passed as a single argv element to
> `copilot -p`. While the subprocess is running, that argument is
> visible to other local users via `ps`, `/proc/<pid>/cmdline`, or
> equivalent process-listing surfaces. **Don't route sensitive diff
> content through gh_copilot on a multi-user host.** The stdin-piping
> backends (claude_cli, codex_cli) keep the diff out of argv and do
> not have this exposure; route confidential reviews there. Argv
> overflow on very large diffs is also a real failure mode (hits OS
> `ARG_MAX`, ~128KB on Linux); the provider catches the resulting
> `OSError` and returns a structured errored result with a hint, but
> the reviewer should fall back to a stdin-capable backend for those
> cases anyway.

## Running

Start the reviewer agent against the bus:

```sh
.venv/bin/python -m reviewer.agent --id reviewer-primary --bus http://localhost:8787 --config /absolute/path/to/config.yaml
```

The agent registers `review_text` and `review_diff` bus skills. Provider
selection resolves in this order:

1. Caller-supplied `backend` + `model` (on either skill) — always win.
2. Rule table (`reviewer.rules.decide`) when the caller supplies neither
   — picks `(backend, model)` from `(kind, diff_size)` + cached
   `profile` (when available). Falls back to config defaults if no
   rule matches.
3. Config-level `default_provider` / `default_model` — the ultimate
   fallback.

The `model` argument is honored on all five backends:

- **Ollama** and **TabbyAPI** (fr_reviewer_50a5b842, landed) no longer
  talk directly to their engines — both are `DispatcherProvider`
  instances (`reviewer/providers/dispatcher_provider.py`) gatewayed
  through `khonliang-dispatcher` via `khonliang-dispatcher-lib`'s
  `DispatcherClient`, so the dispatcher's VRAM lease ledger / admission
  gate see reviewer's traffic instead of it competing for the shared
  local GPU outside the gateway's view. `model` still works exactly as
  before when the caller supplies one (an explicit
  `request.metadata["model"]` — an A/B-comparison pin, or the rule
  table's `kimi-k2.5:cloud` long-context escalation — is sent to the
  dispatcher as `model=`). Absent that, the provider falls back to
  its OWN per-backend `providers.<ollama|tabbyapi>.default_model`
  pin (same as the old `_resolve_model` convention) so an explicit
  backend choice — the rule table's default, or the tabby-unavailable
  degrade-to-ollama reroute — stays pinned to that specific engine
  rather than being handed to the dispatcher's skill resolver to
  redecide across both internal engines. Only when even that
  per-backend default is unset does the provider send `skill=<kind>`
  and let the dispatcher's own `skill_policy.yaml` resolve the model
  server-side. Configure the dispatcher's base
  URL via `providers.dispatcher.base_url` (default
  `http://localhost:8790`) and the per-call budget via
  `providers.dispatcher.deadline_s` (default `240`, generous vs. the
  old direct-HTTP timeouts since a dispatcher call may queue behind
  other tenants or swap a model in first). `claude_cli`/`codex_cli`/
  `gh_copilot` are external APIs with no local GPU footprint and are
  untouched by this — see `dispatcher-will-own-tabbyapi` project
  memory for the (not-yet-scoped) external-LLM follow-on.

  Backend-specific generation options are still forwarded through the
  gateway (`ChatTask.options`): Ollama's `num_ctx` (config-pinned via
  `providers.ollama.num_ctx`, or the same auto-bump-from-prompt-length
  heuristic as before), and TabbyAPI's `max_tokens` /
  `chat_template_kwargs: {"enable_thinking": false}`. One known,
  accepted gap: Ollama's `format: "json"` grammar-constraint has no
  equivalent in the dispatcher's wire contract today (it's a
  top-level sibling of `options` in Ollama's own native API, not a
  nested key) — filed as a dispatcher-side follow-on,
  `fr_dispatcher_ba059d43`.
- **Claude-via-CLI** threads `model` through as `claude -p --model
  <spec>` (accepts aliases like `opus`/`sonnet` or full ids like
  `claude-opus-4-7`).
- **Codex-via-CLI** threads `model` through as `codex exec -m <spec>`.
  On the bus-skill path the selector usually supplies a model — either
  the caller's `model` argument or, when the caller picks `codex_cli`
  without a `model`, the provider's own
  `CodexCliProviderConfig.default_model` (configurable in
  `config.yaml` under `providers.codex_cli.default_model`). Only when
  both are empty does the provider omit `-m`, and in that case codex
  falls back to its **built-in default model** — not the user's
  `~/.codex/config.toml`, because the subprocess argv also passes
  `--ignore-user-config` for deterministic behavior across operators.
  If you want a deterministic per-provider default, set
  `providers.codex_cli.default_model` explicitly. Note also that the
  selector deliberately does **not** apply `config.default_model` to a
  non-default backend, because the global default is paired with the
  default backend (e.g. `qwen2.5-coder:14b` is an Ollama model, not a
  Codex one).
- **GitHub-Copilot-via-CLI** threads `model` through as `copilot -p
  -m <spec>` (`gpt-5.4`, `claude-sonnet-4.5`, etc.; see the GitHub
  Copilot model catalog). Same precedence as Codex: caller's `model`
  arg → `providers.gh_copilot.default_model` → omit `-m` and let
  `copilot -p` pick its own ambient default. Optional
  `providers.gh_copilot.reasoning_effort` (`low`/`medium`/`high`/
  `xhigh`) maps to `--effort` on the CLI for callers that want
  depth control without per-request plumbing.

`review_pr` (GitHub fetch + post) and `usage_summary` (SQLite-backed
aggregation) are also registered alongside `review_text` / `review_diff`
as part of the current bus-skill surface.

`review_pr` reviews the captured base/head comparison and fetches full specs
at that head. It rechecks both commits immediately before posting at the
captured head. `artifact_reviews` lists per-spec outcomes and backend/model
when known. A failed spec makes the overall review errored and prevents posting;
any completed findings remain available in the result.

### Review artifact storage

`artifacts.backend: bus` (default) preserves the existing artifact routing.
With `artifacts.backend: store`, Reviewer uses the typed skills on
`store-primary` for source artifacts, review history, and verdict-disagreement
records. Enable this only after deploying the Store authority, importing
the existing artifact IDs, and installing the StoreClient with atomic
create-and-hold support ([khonliang-bus-lib#26](https://github.com/tolldog/khonliang-bus-lib/pull/26)).
Store mode never falls back to the legacy route.

Before enabling Store mode or Store sweeps, backfill holds using the complete
migration manifest of existing review and verdict-disagreement artifact IDs,
one ID per line. Use the same `--id` as the Reviewer service:

```sh
.venv/bin/python -m reviewer.agent backfill-review-holds --id reviewer-primary \
  --bus http://localhost:8787 --artifact-ids-file reviewer-artifact-ids.txt
```

The command is idempotent. It reports successes and per-ID errors as JSON
and exits nonzero if any hold could not be registered. Resolve any failures
before proceeding. New records are created with their retention hold in
the same write; a hold failure never publishes a new `review_artifact_id`.

Reviewer verifies every page against the stored artifact's UTF-8 size and
digest. Incomplete source reads return `coverage: incomplete` without
running a review. Store errors retain their type under `error_category`
(for example, `store_unavailable` or `store_capacity`). History or verdict
probe write errors leave the review usable but appear under
`persistence_error` or `verdict_probe_error`, respectively.

### Independent PR review receipts

Configure `github_app.app_id`, `github_app.installation_id`, and
`github_app.private_key_path` to enable receipt issuance. Install a dedicated
GitHub App with **Pull requests: read/write**, **Contents: read** and
**Metadata: read** on the repositories Reviewer serves. Keep its PEM outside
all checkouts, readable only by Reviewer. The PEM is loaded at startup;
restart to rotate it. Developer should trust the App's **bot account ID**,
not the App or installation ID. Reviewer never uses the user token to post
a receipt.

Set `review_integrity.policy_path` in both services to the same operator-owned
YAML file (see `independence-policy.example.yaml`). Relative paths are resolved
from each service's configuration file. `different_vendor` compares upstream
model vendors, not the transport; unknown models, missing/malformed author
trailers, and unattested human trailers cannot establish independence. With
the App enabled, automatic selection considers independent local candidates,
without escalating to cloud. A caller pin may still run an advisory review if
it fails independence.

Reviewer binds a receipt to every commit in the paginated, pinned base/head
comparison, its merge base, the numeric repository ID, and the completed diff
and spec passes. Receipt-capable Ollama paths use engine-reported identity and
completion metadata (also when routed through Dispatcher); results without
equivalent evidence from other providers are advisory. Truncated or incomplete
coverage, custom instructions, and dry runs do not issue receipts. Blocking
`concern` findings are evaluated before display filtering.

Successful issuance returns `receipt.review_id`, `receipt.disposition`, and
`receipt.policy_id`. The block is attached to a submitted `COMMENTED` review
at the pinned head; it is not a GitHub approval. If the App is absent, ordinary
review posting continues with `reason_codes: ["no_receipt_issuer"]` (plus any
other diagnostics). A changed head or base returns `stale` without posting.

`review_artifact` refuses to review a truncated store artifact and returns
`coverage: "incomplete"` and `error_category: "artifact_truncated"` without
running or persisting a review.

`list_models` returns the catalog of registered backends and their
declared models, including a cheap availability hint per backend
(binary on PATH, auth file present, env var set — no network probe,
no model invocation):

```python
result = await bus.call("reviewer-primary.list_models", {})
# {"providers": [
#   {"backend": "claude_cli", "default_model": "",
#    "models": ["claude-opus-4-7", "claude-sonnet-4-6", "claude-haiku-4-5"],
#    "available": true, "reason": ""},
#   {"backend": "codex_cli", "default_model": "",
#    "models": ["gpt-5"], "available": true, "reason": ""},
#   {"backend": "ollama", "default_model": "qwen2.5-coder:14b",
#    "models": ["qwen2.5-coder:14b", "glm-4.7-flash", ...],
#    "available": true, "reason": ""}
# ]}
```

Pass `{"backend": "<name>"}` to filter to a single backend (or get
an empty list when unknown). The declared-models list is sourced
from `default_pricing.yaml` rows for that backend, with the
provider's own default model surfaced first when set. For real
liveness checks, call the provider's `healthcheck()` method directly
— the `available` flag from `list_models` is intentionally cheap
and may report true for backends that are configured but currently
down (e.g. an Ollama server that has stopped).

## Repository Boundaries

- `khonliang-reviewer`: this repo — provider implementations, bus skills,
  GitHub posting, SQLite usage storage, rule-table policy.
- `khonliang-reviewer-lib`: shared review contracts and helpers (provider
  interface, review / usage / pricing dataclasses, cost math).
- `khonliang-developer`: FR lifecycle, specs, milestones, git/GitHub
  workflow. Developer consumes reviewer output; it does not own review.
- `khonliang-bus` / `khonliang-bus-lib`: service registry, skill contracts,
  transport, agent communication.

When logic is useful outside this application, put it in
`khonliang-reviewer-lib`. When logic manages implementation work (FRs,
specs, milestones, PRs), put it in `khonliang-developer`.

## Validation

```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m compileall reviewer
```
