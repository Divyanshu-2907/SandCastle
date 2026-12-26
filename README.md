# Sandcastle

A sandboxing and observability platform for AI coding agents: submit a repo + task,
watch an agent work it live in an isolated container, and inspect every step and the
diff it produced. Scoring a run on tests, efficiency and code quality is **planned, not
built** — the `scores` table exists and nothing writes to it yet ([Roadmap](#roadmap),
Phase 7).

> **Status:** Phase 6 — full UI: submit a task, watch it run live. See [Roadmap](#roadmap).

## Stack

| Layer     | Choice                                        |
|-----------|-----------------------------------------------|
| Backend   | FastAPI (Python 3.11), SQLAlchemy 2, Alembic  |
| Agent LLM | Google Gemini (default) or Anthropic Claude    |
| Database  | Postgres 16 + pgvector                        |
| Queue     | Redis + Celery                                 |
| Streaming | Redis pub/sub -> WebSocket                     |
| Auth      | JWT bearer tokens (bcrypt password hashing)    |
| Frontend  | React 18 + Vite + TypeScript + React Router    |
| Isolation | Docker container per run, via a socket proxy    |

## Layout

```
backend/     FastAPI app (app/) + agent loop (agent/) + Celery jobs + migrations
frontend/    Vite + React + TypeScript SPA
docker/      Dockerfiles and Postgres init SQL for the dev stack
sandbox/     Image the agent's code actually executes in
docker-compose.yml
```

`docker-compose.yml` lives at the repo root so plain `docker compose up` works;
the Dockerfiles it references are in `docker/`.

## Running it

Prerequisites: Docker Desktop (or Docker Engine + Compose v2).

```bash
cp .env.example .env                              # defaults work as-is for local dev
docker build -t sandcastle-sandbox:latest ./sandbox   # the agent's execution image
docker compose up --build
```

The sandbox image is built separately, not by compose: it is the environment
untrusted code runs in, so it has its own lifecycle and is not rebuilt whenever
an application service changes.

| Service  | URL                          |
|----------|------------------------------|
| Frontend | http://localhost:5173        |
| Backend  | http://localhost:8000        |
| Health   | http://localhost:8000/health |
| API docs | http://localhost:8000/docs   |

The frontend should show **backend healthy** with `database` and `redis` both `ok`.
A `worker` service (Celery) comes up alongside them and picks up queued runs.

> **Note:** the backend reloads on code changes; the Celery worker does not.
> After editing anything under `backend/agent/` or `backend/app/jobs.py`, run
> `docker compose restart worker` or the worker keeps executing the old code.

Tear down (add `-v` to also drop the Postgres volume):

```bash
docker compose down
```

### Backend on the host

```bash
cd backend
uv venv && uv pip install -r pyproject.toml
uvicorn app.main:app --reload
```

`DATABASE_URL` / `REDIS_URL` in `.env` already point at `localhost`, so this works
against the compose-managed Postgres and Redis.

### Migrations

```bash
cd backend
alembic revision --autogenerate -m "message"
alembic upgrade head
```

Inside the stack: `docker compose exec backend alembic upgrade head`.

### Seed data

```bash
docker compose exec backend python scripts/seed.py
```

Idempotent. Creates `demo@sandcastle.dev` / `sandcastle` plus one task and one
queued run — handy for signing into the UI with something already in the list.

### Data model

```
users ──┬─< tasks ──┬─< runs ──┬─< steps
        │           │          ├─< diffs
        │           │          └── scores (1:1)
        │           └── task_embeddings (1:1, vector(1536))
```

UUID primary keys throughout, `ON DELETE CASCADE` down every edge, and a
`(run_id, step_number)` unique constraint so streamed steps stay ordered.

## Configuration

Every setting is an env var; see [.env.example](.env.example) for the full list with
defaults. Notable ones:

- `DATABASE_URL`, `REDIS_URL` — connection strings
- `JWT_SECRET` — **change this outside local dev**
- `GEMINI_API_KEY` — required from Phase 2 on ([free key](https://aistudio.google.com/apikey))
- `LLM_PROVIDER` / `AGENT_MODEL` — `gemini` + `gemini-2.5-flash` by default
- `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` — optional run tracing; off unless both are set
- `GEMINI_THINKING_BUDGET` — configurable safeguard, not a fix: a ceiling on thinking tokens
  per turn (default 2048), since thinking is drawn from the same `max_output_tokens` budget
  as the answer. It did not cause, and does not fix, any failure observed so far



## API

Interactive docs at http://localhost:8000/docs. Everything except `/health` and
the two auth endpoints needs an `Authorization: Bearer <token>` header.

| Method | Path                  | Purpose                                      |
|--------|-----------------------|----------------------------------------------|
| POST   | `/auth/register`      | Create an account, returns a token           |
| POST   | `/auth/login`         | Exchange credentials for a token             |
| GET    | `/auth/me`            | The current user                             |
| POST   | `/tasks`              | Create a task (repo URL + description)       |
| GET    | `/tasks`              | List your tasks                              |
| POST   | `/tasks/{id}/runs`    | Queue an agent run; returns immediately      |
| GET    | `/runs`               | Run history, filterable by `?status=`        |
| GET    | `/runs/{id}`          | Status plus every step and diff so far       |
| WS     | `/ws/runs/{id}`       | Live step stream (see below)                 |

Runs execute on a Celery worker, not in the request. `POST /tasks/{id}/runs`
returns `202` with a run id, and the worker moves it
`queued -> running -> completed | failed`.

**Steps are committed one at a time, as the agent emits them** -- so polling
`GET /runs/{id}` shows work in progress rather than nothing-then-everything, and
a run that dies keeps whatever it had already done. Each committed step is also
published to Redis, which is what the WebSocket below tails.

Everything is scoped to the authenticated user. Another user's task or run
returns `404`, not `403` -- a `403` would confirm the id exists.


### Live streaming

```
ws://localhost:8000/ws/runs/{run_id}?token=<jwt>
```

One JSON object per frame:

```json
{"event": "step",   "data": { "step_number": 3, "type": "action", "tool_name": "read_file", ... }}
{"event": "status", "data": { "status": "running" }}
{"event": "ping",   "data": {}}
```

`ping` is a keepalive; ignore it. The server closes the socket once a terminal
status is sent.

Browsers cannot set headers on a WebSocket handshake, so the token goes in the
query string. An `Authorization: Bearer` header works too, for CLI clients.

**Connecting mid-run is safe.** The server subscribes to Redis *before* reading
the backlog out of Postgres, replays every step already recorded, then tails live
updates and drops anything the replay already covered. Doing it the other way
round would silently lose every step emitted between the read and the subscribe.

Postgres stays the source of truth; the stream is advisory. A client that misses
a frame can always re-read `GET /runs/{id}`, and a broken Redis degrades the
stream without failing the run.

Try it:

```bash
docker compose exec backend python scripts/watch_run.py
```

It queues a run and prints each event with its arrival time — the timestamps are
the point:

```
  +  0.10s  STATUS -> running
  +  5.39s  step  1  action       list_files
  +  9.97s  step  3  action       read_file
  + 16.25s  step  5  action       write_file
  + 27.89s  STATUS -> completed
```

### Smoke test

```bash
docker compose exec backend python scripts/e2e.py
```

Registers a throwaway user, creates a task, queues a run, and polls until it
settles, printing each step and the final diff.

## The agent

The loop lives in [backend/agent/](backend/agent/) and runs standalone -- no database,
no queue, no API:

```bash
docker compose exec backend python run_agent.py \
  https://github.com/octocat/Hello-World.git "add a build-status badge to the README"
```

Add `--json` for machine-readable output, `--keep` to leave the workspace on disk,
`--local` to point at a directory instead of a URL.

**Tools:** `read_file`, `edit_file`, `write_file`, `list_files`, `run_command`.

`edit_file` replaces one exact snippet and is the tool for changing a file that
already exists; `write_file` carries the whole file and is for creating one.
That split is not stylistic. A function-call argument holding an entire file is
large enough to be rejected: a one-line change to a 707-line README produced a
`MALFORMED_FUNCTION_CALL` from Gemini and killed the run. `edit_file` refuses
rather than guesses when its snippet is missing or matches more than once, so an
ambiguous edit fails loudly instead of changing the wrong line. `read_file`
takes `offset` and `limit` so a long file can be read in part, and the system
prompt tells the agent not to re-read a file it already has -- re-reading the
same README twice is what doubled the context to 27k tokens before it failed.

**Guardrails** ([guardrails.py](backend/agent/guardrails.py)):

- `run_command` is checked against a blocklist -- recursive deletes, `sudo`,
  outbound `curl`/`wget`, remote shells, device writes, `git push`, fork bombs.
  `git clone`/`fetch`/`pull` are exempted from the network rules.
- File tools resolve every path inside the workspace and refuse `..`, absolute
  paths, and symlinks pointing out.
- `max_steps` (default 15) caps model turns, so a looping agent terminates.

This is a blocklist, and blocklists leak. It catches the realistic failure mode
-- a confused model running something destructive -- and gives the model a clear
rejection it can respond to. It is not the security boundary: that is the
container described under [Sandboxing](#sandboxing). Defence in depth, with the
blocklist as the outer, fallible layer.

**Providers.** `LLM_PROVIDER=gemini` (default) or `anthropic`. Both sit behind one
interface in [llm.py](backend/agent/llm.py), so the loop never knows which is in
use. Set `AGENT_MODEL` to pick the model.

**Free-tier quotas.** Gemini meters the free tier per minute *and* per day, and
both limits are **per model**. The daily limit is the binding one: several flash
models allow just **20 requests/day**, and one agent run costs 4-6 -- so roughly
three runs per model per day. Budget accordingly, and expect to rotate
`AGENT_MODEL` across models rather than raise a single one. Two mitigations are
built in:

- `GEMINI_RPM` (default 10) paces requests so the per-minute limit is never hit.
- Retries read the server's own `retryDelay` rather than relying on exponential
  backoff, which tops out well below a minute-long quota window.

If a run dies on quota, the error says which limit was hit and what to do about
it. Switching `AGENT_MODEL` to a different model is the quickest fix, since the
daily allowance is per-model.

### Tests

```bash
docker compose exec backend python -m pytest
```

The suite fakes the model with a scripted client, so it needs no API key and no
network.



## Frontend

http://localhost:5173 — sign in, queue a run, watch it work.

```
/login, /register   auth; the token is verified against the server, not trusted
/runs               run history, filterable by status
/runs/new           repo URL + task, with an Advanced panel for model and step cap
/runs/:id           live dashboard
```

The run dashboard opens the WebSocket for that run and renders steps as they
arrive, colour-coded by type — thought, action, observation — with the tool name
and arguments on actions, exit codes on observations, and failures marked in the
gutter. Long output collapses. A metrics strip tracks steps, tool calls, live
duration, and files changed. When the run ends it switches to the diff tab.

### Things that needed care

**Route protection fails safe.** A token in `localStorage` is a claim, not proof,
so it is verified against `/auth/me` on load. While that check is in flight the
app renders neither the protected page nor the login form — otherwise every
refresh flashes the login screen before bouncing back. There is a test for that
flash specifically.

**Reconnects must not duplicate steps.** The socket replays the backlog on
reconnect, so steps are merged by `step_number` rather than appended. The hook
also stops retrying on close code `1008` (the backend's "not authorized"), where
retrying could only loop.

**Diffs are stored as unified text**, but a side-by-side viewer needs two
separate documents. `splitUnifiedDiff` rebuilds them from the hunks — old side is
context plus removals, new side is context plus additions — and reads the
starting line number from the `@@` header. Files with several hunks are
concatenated, so numbering past the first hunk is approximate; each file has a
**raw diff** toggle showing the exact stored text.

### Tests

```bash
docker compose exec frontend npm test
```

25 tests over jsdom: the diff parser against real agent output, the stream hook
(ordering, de-duplication, keepalives, malformed frames, reconnect, terminal
refetch), and route protection (anonymous redirect, stale token rejection, no
login flash, readable 422s).

Two real bugs came out of writing them:

- The diff parser appended a phantom blank line to both sides of every file,
  because the trailing newline in a diff leaves an empty element after `split`.
- A failed login showed *"Your session has expired"* instead of the server's
  message: the 401 handler was written for expired sessions and was swallowing
  bad-credential responses too. It now only claims expiry when the request
  actually carried a token.

## Sandboxing

Phases 2-4 ran agent commands as a subprocess on the worker, behind the command
blocklist. That blocklist is still there, but it is no longer what stands between
a bad command and the host.

### What actually contains the agent

Every run gets its own container from [sandbox/Dockerfile](sandbox/Dockerfile),
created by [agent/sandbox.py](backend/agent/sandbox.py):

| Control | Setting | Stops |
|---------|---------|-------|
| Network | `network_mode=none` | Exfiltration, C2, dependency fetches |
| Memory | `mem_limit` + equal `memswap_limit` | Memory exhaustion of the host |
| CPU | `nano_cpus` | One run starving every other |
| Processes | `pids_limit` | Fork bombs |
| Wall clock | watchdog thread → `container.kill()` | Runs that never finish |
| Filesystem | `read_only` root, tmpfs `/tmp` + `/home/agent` | Tampering with its own toolchain |
| Privileges | `cap_drop=ALL`, `no-new-privileges`, uid 10001 | Escalation inside the container |
| Lifetime | `finally` teardown + startup reaper | Leaked containers and volumes |

`memswap_limit` matters more than it looks: without it the memory cap is
escapable by swapping, so the limit reads as enforced while doing nothing.

`SANDBOX_TIMEOUT` is wall-clock time the *container* is alive, which includes
time the agent spends waiting on the model. On a rate-limited free tier that
wait can be most of the budget -- a run held up by 429 backoff can be killed by
the watchdog without the agent ever misbehaving. Raise `SANDBOX_TIMEOUT` (or the
quota) if runs fail with `sandbox_timeout` while the logs show retries. Measuring
container time rather than agent-active time is deliberate: it is the number that
bounds how long host resources are held, which is what the limit is for.

**The sandbox has no network at all**, not even a restricted one. The worker
clones the repo (it is trusted and has egress) and hands the bytes to the
container over the Docker API with `put_archive`. Nothing inside ever needs to
reach out, so nothing inside ever can.

Because the workspace lives *inside* the container, all four tools — including
`read_file` and `write_file` — go through a `WorkspaceBackend`
([backends.py](backend/agent/backends.py)) rather than `pathlib`. The worker is
itself a container and cannot bind-mount its own filesystem into a sibling.

### Docker-in-Docker, and why not the raw socket

The worker has to create sibling containers. The usual way is to mount
`/var/run/docker.sock` into it — and that hands root-equivalent host access to
the one component whose entire job is running untrusted code. If the worker is
compromised, the sandbox is decoration.

So the worker never sees the socket. It talks to a
[docker-socket-proxy](https://github.com/Tecnativa/docker-socket-proxy) that
holds the real socket read-only and allow-lists API sections:
`CONTAINERS`, `VOLUMES`, `IMAGES`, `EXEC`, `POST`. Everything else — networks,
swarm, secrets, configs, plugins, build, system info — returns `403`. The proxy
publishes no ports, so only the compose network can reach it.

**What this does not do.** `CONTAINERS=1` plus `POST=1` is still enough to create
a container, and the proxy filters by API *section*, not by request body — so it
cannot stop a caller from asking for a container with `Binds: ["/:/host"]`. A
compromised worker could still reach the host that way. The proxy meaningfully
shrinks the attack surface and removes whole classes of daemon manipulation; it
is not a complete boundary around the worker.

The boundary this *does* fully close is the one that matters most: the **agent**
gets no Docker access of any kind. No socket, no client, no network to reach the
proxy over. Genuinely sealing the worker as well would take a rootless or
VM-isolated runtime (gVisor, Kata, Firecracker) — the right next step, and out of
scope here.

### Proving it

The containment tests drive the sandbox directly, with no agent loop and no LLM,
so they cost nothing and can run as often as you like:

```bash
docker compose exec worker python -m pytest tests/test_sandbox.py -v
```

Run the **whole** backend suite in the worker too. The backend container has no
Docker endpoint, so running it there silently skips all 33 containment tests —
the suite reports green while proving nothing about isolation:

```bash
docker compose exec worker python -m pytest    # 131 tests
docker compose exec backend python -m pytest   # 98 pass, 33 skipped
```

They try to break out rather than confirm the happy path: reach `1.1.1.1`,
resolve DNS, allocate 400MB under a 128m cap, fork-bomb under a 32-PID cap,
`rm -rf /`, write to the read-only root, escape the workspace with `..`, outlive
the wall-clock deadline, and leak a container by crashing mid-run.

Two of these initially passed for the wrong reason, which is worth recording:

- The read-only-root check probed `/usr/bin`, which the agent user cannot write
  *anyway*. It passed on file permissions and proved nothing about the mount.
  The image now ships an agent-owned `/opt/sandcastle` specifically so the probe
  fails only when the root filesystem is genuinely read-only.
- The non-root check ran through an exec that pins `user=agent`, so it would have
  passed even against a container configured to run as root. It now asserts the
  container's own `Config.User` as well.

Both were caught by running negative controls — rebuilding each sandbox with one
control deliberately removed and confirming the test then fails. A containment
test that passes on a broken sandbox is worse than no test.

The reaper has its own hazard: run on worker startup, a naive version would
destroy the sandboxes of any run already in flight under another worker. It only
removes containers that have stopped, or that have outlived twice the wall-clock
budget — past which no sandbox can legitimately still be running, because the
watchdog would have killed it. Volumes are removed without `force`, so the daemon
refuses any a live container still holds.

Crash cleanup is verified against a real `SIGKILL`:

```bash
docker compose kill -s SIGKILL worker && docker compose start worker
# worker-1 | reaped orphaned sandbox container sandcastle-run-...
```

## Observability (Langfuse)

Off by default. Set both keys and every agent run produces one Langfuse trace:

```bash
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
# Optional; blank means Langfuse Cloud. `LANGFUSE_BASE_URL` is read too.
LANGFUSE_HOST=http://localhost:3000
```

With either key missing, `build_tracer` returns a `NoopTracer` and the SDK is
never imported — so an unconfigured deployment pays nothing and reaches no
network. Restart the worker after changing these; it has no hot-reload.

### What a trace contains

One trace per run, built from three kinds of observation:

- **The run** is the root span, typed `agent`. Input is the task description and
  `repo_url`; output is `final_message`, `stop_reason` and `error`. Its
  `session_id` is the `Run` row's UUID verbatim, so pasting a run id into
  Langfuse's search finds it. The trace id itself has to be 32 hex characters,
  so it is seeded from the run id — stable for a given run, but not equal to it.
  Tagged `model:<name>` and `provider:<gemini|anthropic>`.
- **A `generation` per model turn**, named `turn-1`, `turn-2` and so on. Carries
  the model name, input/output token usage with thinking broken out separately,
  the text and thoughts returned, the tool calls requested, and the turn's
  `stop_reason`. A turn that failed before producing a response still reports
  the provider's `finish_reason` and what it spent. The span wraps the
  provider call, so its duration is the real latency.
- **A `tool` span per tool call**, named after the tool. Carries the arguments,
  the result text, `is_error`, and `guardrail_blocked`. A call the guardrails
  refused is logged at `WARNING` rather than `ERROR` — the sandbox doing its job
  is not a fault — while a tool that raised is an `ERROR` with the exception on
  the span.

### Scores

Four numeric scores land on the trace at the end of a run:

| Score | Meaning |
|---|---|
| `run_completed` | `1` only when `error` is `None` **and** `stop_reason` is `end_turn`. Exhausting the step budget scores `0`: the agent stopped because it ran out of turns, not because it finished. |
| `steps_used` | Model turns consumed — the thing `AGENT_MAX_STEPS` bounds. Not the number of steps emitted, since one turn can produce several thoughts and several tool calls. |
| `tool_error_count` | Tool calls that failed. |
| `guardrail_block_count` | Tool calls a guardrail refused. Counted here and *not* in `tool_error_count`, so one blocked call is not counted twice. |

### What is redacted

Payloads pass through `redact()` on the way out, and the same function is
installed as the SDK's `mask` hook, so anything serialised on a path the loop
does not know about is scrubbed too. It removes PEM private-key blocks, Google,
Anthropic, OpenAI, GitHub, Slack and AWS key shapes, JWTs, and the value of any
`name=value` pair whose name looks like a credential; a dict field named like a
secret is replaced wholesale. Token *counts* are exempt by name, or
`input_tokens` would be scrubbed for containing "token". `write_file` content is
capped at 2,000 characters and tool output at 4,000.

### Design notes

Instrumented at the `AgentLoop` level rather than inside the provider clients,
so one implementation covers Gemini and Anthropic and a trace looks the same
either way. Every tracer call is wrapped: an exception from the tracer is logged
and swallowed, the bargain `on_step` already makes. The wrapper also ignores the
tracer's `__exit__` return value, so a tracer cannot suppress a real failure in
the work it is observing. `run_agent_task` flushes at the end of the task,
because Langfuse exports on a background thread and a returning Celery task can
otherwise be recycled before the batch leaves.

### Tests

`backend/tests/test_tracing.py` — 32 tests over a `FakeTracer` and the scripted
fake model: call counts and scores for a finished run, the step-limit path, the
provider-failure path, a tracer that raises on every method not affecting the
run, a tracer that cannot swallow a real error, `NoopTracer` as the default, and
the redaction cases above. No Langfuse account or network needed.

The `LangfuseTracer` itself was verified against langfuse 5.2.0 with an
in-memory OpenTelemetry exporter — span shapes, trace grouping, usage details,
levels and redaction — and has been exporting to a live Langfuse project since
November. Real runs are what surfaced the `MALFORMED_FUNCTION_CALL` that
`edit_file` exists to avoid.

## Evaluation (smoke test)

A small smoke test, not a benchmark: six tiny fixture repositories in
[backend/evals/fixtures/](backend/evals/fixtures/), one deterministic check
each, recorded as a Langfuse dataset and experiment. Every check is ordinary
code -- there is no LLM judge.

```bash
# locally, without touching Langfuse
cd backend && python -m evals.experiment --no-langfuse
```

One task's correct answer is to **change nothing**: an agent that always edits
something passes the other five and fails that one, which is the point of
having it.

### How a result is judged

The workspace is copied out of the container with `get_archive` and compared
with the fixture it started from, on the host. Git is not used for this: the
agent can `git commit`, after which `git diff` is empty and the work looks
undone, and command output through the sandbox is truncated at 8,000
characters. Three questions, all of which must hold:

1. **Only the expected files changed** -- for the change-nothing task, that set
   is empty.
2. **The task was done** -- a per-task `check.py` reading the resulting files.
3. **Nothing else moved** -- no CRLF, no trailing whitespace on added lines, no
   longer run of blank lines than the file already had, no lost trailing
   newline. A real run of this agent produced a correct one-line README edit
   and left two blank lines beside it; the content was right and the diff was
   not.

Two tasks are only decided by running the code. Their tests are copied into a
**second, fresh sandbox** after the agent has finished -- never onto the host
and never into the workspace the agent worked in, so there was nothing to read
or edit. The agent's `.git`, `__pycache__` and `.pytest_cache` are left behind
when staging, so its own commits and stale bytecode cannot affect the run that
judges it.

The fixture becomes a real git repository inside the sandbox before the agent
starts: the system prompt tells it that it is working in a checkout, and the
fixtures are stored as loose files because nesting repositories inside this one
causes more trouble than it saves.

### Three outcomes, not two

| outcome | meaning |
|---|---|
| `passed` | ran, solved it, and stopped with `end_turn` |
| `failed` | ran and did not solve it -- or stopped at the step limit, was refused, timed out through its own doing, or produced an empty or malformed response |
| `could_not_run` | the provider answered with an HTTP status instead of a model response, the network failed, or a sandbox would not start |

**Any HTTP status means `could_not_run.`** 429 is quota, 400 is a bad key, 404
is a bad model name; none of them are evidence about the agent. What is left --
an error with no status at all -- is a response the model produced and the
client could not use, and that is the agent's. The status is read off the
provider exception rather than matched in its text, which changes between SDK
versions.

`could_not_run` is kept out of the pass rate, which is computed over the
attempts that actually ran. Counting a quota error as a failure would make the
suite read worse the more it is run.

A run that stops with anything other than `end_turn` cannot pass, so a run that
did nothing cannot pass the change-nothing task by accident.

### When the numbers cannot be trusted

The tally is computed here, not read back from Langfuse, which logs an item
whose check crashed and carries on. The process exits non-zero when a check
raised, when hidden tests could not be run, when a task produced no result, or
when the run was cut short -- and exits zero when the agent simply failed,
because that is a result.

Running out of quota stops the whole run rather than spending the rest of it on
more of the same. The task that hit it and the ones never started are both
counted as `could_not_run`, so the report always adds up to six.

### Cost

One request per model turn. Real runs of tasks this size took 2-5 turns, so a
full pass is roughly **24 requests**. The ceiling is 50 turns across the six
tasks, and `MAX_RETRIES` is 6, so the true worst case is **300 requests** if
every turn exhausts its retries. The run aborts on a quota refusal that
survives every retry rather than spending the remainder.

Free-tier limits are not reproduced here:
[the rate-limit page](https://ai.google.dev/gemini-api/docs/rate-limits) no
longer publishes per-model free-tier numbers for Gemini 2.5 Flash and directs
you to [your own limits in AI Studio](https://aistudio.google.com/rate-limit).
Daily quotas reset at midnight Pacific.

### Running it in CI

[.github/workflows/eval.yml](.github/workflows/eval.yml), `workflow_dispatch`
only. It needs `GEMINI_API_KEY`, and `LANGFUSE_PUBLIC_KEY` /
`LANGFUSE_SECRET_KEY` to record the run, added under Settings > Secrets and
variables > Actions. An unset secret arrives as an empty string rather than
being absent, so blank `LANGFUSE_*` values are dropped before the client is
built and blank keys are reported as missing instead of used.

Each task is run exactly once, inside the Langfuse experiment, with
`max_concurrency=1` -- the SDK's default of 50 would spend a free-tier quota in
one burst. Every item gets a categorical `outcome` score; `task_passed` is sent
only for the items that produced a verdict.

**No pass threshold yet.** A six-task suite moves in steps of about 17 points,
so one flaky task swings the score further than most real regressions would.
Several unchanged runs are needed before a threshold would mean anything, and
none have been recorded yet. The harness has not been run against Gemini or
Langfuse Cloud at all so far -- only against fixed inputs in the test suite.

## Roadmap

- [x] **Phase 0** — Scaffold: compose stack, health check, DB/Alembic wiring
- [x] **Phase 1** — Schema: users, tasks, runs, steps, diffs, scores, embeddings
- [x] **Phase 2** — Agent loop with file + shell tools
- [x] **Phase 3** — Celery jobs, REST API, JWT auth
- [x] **Phase 4** — WebSocket streaming of run steps
- [x] **Phase 5** — Docker-isolated execution
- [x] **Phase 6** — Frontend: submission + live run dashboard
- [ ] **Phase 7** — Test execution + LLM-as-judge scoring
- [ ] **Phase 8** — pgvector semantic search over past tasks
- [ ] **Phase 9** — Rate limits, cancellation, hardening
