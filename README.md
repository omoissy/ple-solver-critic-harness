# PLE solver-critic harness

[![ci](https://github.com/omoissy/ple-solver-critic-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/omoissy/ple-solver-critic-harness/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

An agent harness for an engineering benchmark that checks every answer with a deterministic units-and-physics critic before it is delivered.

**Headline result:** on four self-authored illustrative tasks, the critic catches every planted error (wrong unit scale, a broken flow balance, an efficiency above 1). Mean score is 1.0 with the critic, after one revision per task, and 0.0 with it off (see [Results](#results)).

> **Limits:** these scores come from a scripted backend that replays fixed answers. It is not a model, and the numbers are not a PLE leaderboard score. A live-model run is planned.

![make demo: the critic rejects a moment in N*m, the solver revises to kN*m, and the critic passes](docs/make-demo.gif)

**Quickstart** (Python 3.11+, Make):

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt && make demo
```

A WebSocket agent harness for [Physical-Engineering's Last Exam](https://github.com/google-research/ple) (PLE), the engineering-deliverable benchmark behind the [Kaggle competition](https://www.kaggle.com/competitions/physical-engineerings-last-exam). The paper is [arXiv:2610.30537](https://arxiv.org/abs/2610.30537).

This repository targets the PLE benchmark protocol (protocol version 1 in the kit's `docs/protocol.md`). It is a portfolio project. It does not submit to Kaggle, and the numbers below are not a leaderboard score.

The loop follows the kit's `sample_submissions/plan-verify` shape: read the task, do the work, check it, revise while time remains, then send `done`. The checker here is deterministic. It replaces that sample's model verifier.

## Problem

Each PLE task runs in an isolated container and asks for a project deliverable: a calculation, a review, a drawing, or a memo. The official dev set is 29 public tasks; 56 more stay hidden. Graders score deliverables from 0 to 1. The harness itself runs in a second container with 2 CPUs, 4 GB of RAM, no general internet, and a WebSocket to the evaluator. The only outbound path is the declared model.

`submission.yaml` names the model with `model_api`. At runtime the kit injects `MODEL_NAME`, `MODEL_BASE_URL`, `MODEL_API_KEY`, and the matching `OPENAI_*` variables. `serve.py` must listen on `0.0.0.0:$PORT`.

## Architecture

The serve process is a plain state machine. That keeps the dependency set small enough for the 4 GB serve limit: pydantic, httpx, websockets, sympy, numpy, and pint.

```mermaid
flowchart TD
  evaluator[Evaluator] -->|task frame| server[WebSocket server]
  server --> router[Router and parser]
  router --> solver[Solver]
  solver --> calc[sympy, numpy, pint]
  solver --> files[exec, read_file, write_file]
  solver --> critic[Deterministic critic]
  critic -->|issues and time left| solver
  critic -->|pass or budget spent| formatter[Deliverable formatter]
  formatter -->|files and done| evaluator
```

Phases, in `ple_harness/loop.py`: `route`, `solve`, `criticize`, `revise`, `format`. A revision starts only when retries remain and `time_left` is above `wrap_up_sec` (default 60 seconds, at most 2 revisions). Messages, solutions, and critic verdicts are pydantic models. Checkers are a list, so a caller can replace or drop one.

The model backend is separate from the loop:

| Backend | When |
|---|---|
| `official` | Kit or any OpenAI-compatible endpoint. Uses `MODEL_BASE_URL` or `OPENAI_BASE_URL`, `MODEL_API_KEY` or `OPENAI_API_KEY`, and `MODEL_NAME`. This is what `submission.yaml` selects. |
| `ollama` | Local development. `OLLAMA_HOST` (default `http://127.0.0.1:11434`) and `OLLAMA_MODEL`. |
| `scripted` | Offline stand-in used by `make demo` and `make eval`. It emits a fixed solution for the illustrative tasks. It is not a model and not a PLE score. |

`official` omits `temperature` (Claude-family models in the kit reject it) and, when the model name contains `claude`, marks the system prompt and the newest text message with `cache_control`. Set `REASONING_EFFORT` only if you want to send that field. Retries cover timeouts, dropped connections, HTTP 429, and 5xx. HTTP 400 is not retried.

## Quickstart

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
make test
make demo
make eval
make ablate
```

`make test` runs pytest. `make demo` serves one illustrative task over a WebSocket and answers the protocol locally.

`LocalSession`, used by `make demo`, `make eval`, and the tests, runs the solver's `exec` commands on the host. It is not a sandbox. It splits the command with `shlex` and starts it without a shell (no pipes, redirection, globbing, or variable expansion), in the task directory, with a timeout and a minimal environment (`PATH`, `HOME` set to the task directory, `LANG`), so model API keys are not passed to the child. In the kit, `exec` goes to the evaluator's task container over the protocol instead. `make eval` runs all four illustrative tasks with the critic on and off, probes the official dataset, and writes `runs/eval/` (gitignored).

Ollama, for a real local model:

```bash
MODEL_BACKEND=ollama OLLAMA_MODEL=your-model python3 -m ple_harness.eval_runner --critic on --backend ollama
```

The kit container:

```bash
PORT=8765 MODEL_BACKEND=official MODEL_NAME="$MODEL_NAME" \
  MODEL_BASE_URL="$MODEL_BASE_URL" MODEL_API_KEY="$MODEL_API_KEY" \
  python3 serve.py
```

`submission.yaml` declares `google-cloud/gemini-3.8-flash`. That model was not called in the runs below.

## How the critic works

The solver must return one JSON solution: the deliverable body, quantities, derivations (`expression`, `inputs`, `result`), optional balances and bounds, and a format spec. The critic never calls a model.

1. **Dimensions** (`pint`). Each expression is evaluated with the declared input units. The result unit must have the same dimensionality. A kilo prefix still matches, because `N*m` and `kN*m` are both force times length.
2. **Bounds.** Length, area, and volume must be positive. Absolute temperature must be at least 0 K. Names that are an efficiency or a probability must lie in `[0, 1]`. A factor of safety must be positive. Declared minimum and maximum limits are checked in the stated unit.
3. **Conservation.** Inflows, outflows, and accumulation must share the balance kind's dimensionality, and `in - out - accumulation` must sit inside the relative tolerance.
4. **Re-derivation.** The same expression is computed again and compared with the stated magnitude, so a dropped factor of 1000 fails even when the dimensionality matches. Numbers in the deliverable must match the derivation result.
5. **Format.** The body must parse, contain the required keys or columns, and use a unit of the required scale (`kN*m`, not merely any moment unit).

Expressions are parsed by a small recursive-descent parser in `ple_harness/expr.py`, not by sympy's `parse_expr`, which calls `eval`. Only digits, letters, underscores, spaces, `.`, `+`, `-`, `*`, `/`, `**`, and parentheses are accepted. Every name becomes a plain symbol (so `E` and `I` are inputs, not Euler's number or the imaginary unit), `pi` is the constant, and `sqrt` is the only function. Attribute access, calls to anything else, dunder names, lambdas, and exponents above 100 are rejected. The same parser backs the `sympy_eval` tool. The critic then walks the result as numbers, symbols, `+`, `*`, powers, and `sqrt`.

### Critic memory across revisions

A revision prompt that shows only the latest verdict lets a solver fix one issue and bring back one it fixed before. Following Reflexion (Shinn et al., 2023), `ple_harness/reflection.py` keeps every failed verdict for the task. From the second revision on, the prompt adds the attempt history, the issues still open after a revision ("change the approach"), and the issues fixed earlier ("keep these fixed"). Issues are grouped by checker and quantity, such as `rederive: moment`.

If a revision returns the same solution as the attempt before it, the loop stops revising and formats what it has, since the critic would return the same verdict. `tests/test_reflection.py` drives both paths with a replay backend: a second revision that sees `Keep these fixed: format: moment` and `Change the approach for: rederive: moment`, and an unchanged revision that ends the loop after one retry instead of two. The memory has not been measured with a live model.

### Checker ablation

`make ablate` runs the illustrative set with all five checkers, with each one left out, and with each one alone (critic on, scripted backend, `runs/ablation/ablation.json`):

| checkers | planted errors caught | mean score | caught |
|---|---|---|---|
| all five | 4/4 | 1.00 | beam-moment, column-stress, pipe-continuity, pump-efficiency |
| without any one checker (5 runs) | 4/4 each | 1.00 each | all four |
| only dimensions | 1/4 | 0.25 | column-stress |
| only bounds | 1/4 | 0.25 | pump-efficiency |
| only conservation | 1/4 | 0.25 | pipe-continuity |
| only rederive | 4/4 | 1.00 | all four |
| only format | 2/4 | 0.50 | beam-moment, column-stress |

Every planted error is caught by at least two checkers, so dropping any one of them loses nothing on this set. Re-derivation alone catches all four, because each planted error also breaks the stated number. The other checkers each catch the error they were built for. Four self-authored tasks are too few to rank the checkers in general. The table shows coverage on this set, not on PLE.

On the illustrative set the scripted backend's first answer is wrong on purpose. The critic rejects it, and the one revision is the corrected answer. With `--critic off` the first answer is delivered as-is.

## Layout

```
submission.yaml          kit install, serve command, and model_api
serve.py                 process entry point
ple_harness/server.py    WebSocket server on 0.0.0.0:$PORT
ple_harness/session.py   protocol client and local workspace
ple_harness/loop.py      state machine
ple_harness/critic/      the five checkers
ple_harness/backend.py   scripted, Ollama, and official adapters
ple_harness/eval_runner.py
samples/                 illustrative tasks, not official PLE items
tests/
```

## Results

Recorded on Python 3.12.3 from this repository with the pinned requirements installed. `HF_TOKEN` was unset. The backend was `scripted`. Each command exited 0.

`make test`:

```
python -m pytest -q
........................................................................ [ 65%]
......................................                                   [100%]
118 passed in 1.93s
```

The `make test` block above was re-recorded on Python 3.12.16 after the critic memory and checker ablation were added; `make eval` on that run still gave mean 1.0 with the critic and 0.0 without. Before that, it was re-recorded on Python 3.12.3 after the expression parser and `LocalSession.exec` changes. The demo and eval blocks below are from the earlier run. After the change, `make demo` printed the same verdicts and deliverable, and `make eval` gave the same scores (mean 1.0 with the critic, 0.0 without); the dataset probe could not reach Hugging Face from that machine.

`make demo` (WebSocket, illustrative beam task):

```
demo task beam-moment via websocket, backend=scripted
log: phase route
log: phase solve
log: phase criticize
log: critic fail: rederive: moment: expression evaluates to 96.0 kilonewton * meter, result says 96.0 N*m | format: moment: unit 'N*m' does not match required 'kN*m'
log: phase revise
log: phase criticize
log: critic pass
log: phase format
--- final_message ---
Midspan moment is 96 kN*m from M = w*L**2/8.
Deliverable: moment.json
Critic: PASS after 1 revision(s)
- dimensions: pass: moment: [mass] * [length] ** 2 / [time] ** 2 matches kN*m
- bounds: pass: L: within universal bounds
- bounds: pass: w: within universal bounds
- bounds: pass: moment: within universal bounds
- bounds: pass: L: inside declared limits
- conservation: pass: no balances to check
- rederive: pass: moment: recomputed 96.0 kilonewton * meter agrees with 96.0 kN*m
- rederive: pass: deliverable numbers match the derivation results
- format: pass: JSON deliverable matches the format spec
Sample: illustrative, not an official PLE task.
--- deliverable ---
{"moment": 96, "unit": "kN*m"}
illustrative score 1.0 notes=[]
```

`make eval`:

```
dataset=illustrative backend=scripted
official dev set reachable=False metadata_status=200 file_status=401 gated=auto token_present=False
official detail: Access to dataset google/physical-engineerings-last-exam is restricted. You must have access to it and be authenticated to access it. Please log in.
critic on
  beam-moment  score=1.0  retries=1  critic=PASS  elapsed_sec=0.004597  tokens=0/0  cost_usd=0.0
    verdict 1: FAIL
      rederive: moment: expression evaluates to 96.0 kilonewton * meter, result says 96.0 N*m
      format: moment: unit 'N*m' does not match required 'kN*m'
    verdict 2: PASS
  column-stress  score=1.0  retries=1  critic=PASS  elapsed_sec=0.003204  tokens=0/0  cost_usd=0.0
    verdict 1: FAIL
      dimensions: stress: expression has dimensionality [mass] / [length] / [time] ** 2, result unit 'm' is [length]
      rederive: stress: expression evaluates to 25000.0 kilonewton / meter ** 2, result says 25.0 m
      format: stress: unit 'm' does not match required 'MPa'
    verdict 2: PASS
  pipe-continuity  score=1.0  retries=1  critic=PASS  elapsed_sec=0.017774  tokens=0/0  cost_usd=0.0
    verdict 1: FAIL
      conservation: volumetric_flow: inflow 9.0 liter / second minus outflow 10.0 liter / second leaves residual -1.0 liter / second (relative 0.1)
      rederive: Q3: expression evaluates to 9.0 liter / second, result says 10.0 L/s
    verdict 2: PASS
  pump-efficiency  score=1.0  retries=1  critic=PASS  elapsed_sec=0.002474  tokens=0/0  cost_usd=0.0
    verdict 1: FAIL
      bounds: efficiency: efficiency 1.35 is outside [0, 1]
      rederive: efficiency: expression evaluates to 0.75 dimensionless, result says 1.35 dimensionless
    verdict 2: PASS
  mean_score=1.0
critic off
  beam-moment  score=0.0  retries=0  critic=no-verdict  elapsed_sec=0.000254  tokens=0/0  cost_usd=0.0
  column-stress  score=0.0  retries=0  critic=no-verdict  elapsed_sec=0.000245  tokens=0/0  cost_usd=0.0
  pipe-continuity  score=0.0  retries=0  critic=no-verdict  elapsed_sec=0.000341  tokens=0/0  cost_usd=0.0
  pump-efficiency  score=0.0  retries=0  critic=no-verdict  elapsed_sec=0.000229  tokens=0/0  cost_usd=0.0
  mean_score=0.0
wrote runs/eval/summary.json
```

Read those scores as a check of this loop on four self-authored tasks. With the critic, mean score 1.0 after one retry each. With the critic off, mean score 0.0 and zero retries. Token counts are 0 and `cost_usd` is 0.0 because the scripted backend does not call a model. Cost stays null when a live backend reports tokens but `PRICE_INPUT_PER_MILLION` and `PRICE_OUTPUT_PER_MILLION` are unset.

The official dev set was not reachable. Dataset metadata returned HTTP 200 and `gated: auto`. Downloading `tasks/data-hall-mep-routing/instruction.md` returned HTTP 401: access is restricted and requires an authenticated account that has been granted the dataset. No token was present, so no official task was graded.

Per-task artifacts under `runs/eval/tasks/<id>/critic-on|critic-off/` contain `result.json`, `verdicts.json`, `final_message.md`, `deliverable.txt`, and `trace.json`. `runs/eval/summary.json` and `hf_access.json` are the rollup.

## Limits

- The illustrative mean is not a PLE score. The official grader, Harbor, and the hidden test set were not run. `kit check` was not run.
- The critic checks consistency of the solution the solver declares. A wrong formula that is internally consistent can pass. The reference score above is a separate check against the authored answer, and only for these four tasks.
- There is no MCP client. The session can send protocol `http` requests, and the local demo answers them with an error. Task apps (documents, mail, CAD) are not driven.
- Model calls are not streamed. Raise `MODEL_TIMEOUT_SEC` for long reasoning. The kit's egress proxy closes a connection that is idle for 30 minutes.
- The scripted revision is stored next to the bug. A live model has to produce the corrected JSON itself. That path is implemented and unmeasured here.
- `samples/` is labeled illustrative in the instruction, in `task.json`, and in `samples/README.md`.

## License

MIT. Copyright (c) 2026 omoissy.
