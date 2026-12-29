# TokenHawk

**Which prompts are worth a model call?** TokenHawk routes a batch through local Python solvers, optional CPU inference and a shared Fireworks request. A solver can abstain. The output still has to contain one answer per input, in order, before the deadline.

[Try it offline](#try-it-offline) · [Architecture](docs/ARCHITECTURE.md) · [Experiments](docs/RESEARCH.md) · [LoRA pilot](finetune/README.md) · [Testing](docs/TESTING.md)

Built for **AMD Developer Hackathon ACT II, Track 1**. The challenge covered eight task categories with **2 vCPUs, 4 GB RAM and 10 minutes** per batch. Teams had to clear an accuracy gate before competing on remote token usage.

## Try it offline

From the repository root with Python 3.11+. No install, model download, Docker daemon or API key required.

```bash
python3 -m scripts.demo
```

![Five example tasks split into three local answers and two deferred prompts. The deferred prompts form one unsent batch and get placeholders in the ordered output.](docs/routing.svg)

The [five prompts](examples/tasks.json) exercise the real batch runner. The stock solver computes **665 units**, the constraint solver identifies **Mira**, and the debugger repairs `largest(values)`. The review and physics question reach the cloud boundary. The [demo](scripts/demo.py) builds the request in memory, sends nothing and exposes the fallback text in JSON.

```bash
python3 -m scripts.demo --json
python3 -m scripts.demo --tasks examples/tasks.json
python3 -m scripts.compare_runs
```

Try changing the starting stock from 800 to 400. The result drops to 365, and the same two prompts are deferred.

## What happened under evaluation?

| Historical organizer run | Accuracy | Fireworks tokens |
| --- | ---: | ---: |
| Hybrid · deterministic solvers, MiniMax M3, Qwen summary repair | **89.5% (17/19)** | **2,651** |
| Local only · deterministic solvers and Gemma 4 E2B | 73.7% (14/19) | 0 |

The local-only image passed all ten retired examples in manual review, then missed the leaderboard accuracy gate. The model and routing policy both changed. These observations cannot tell us how many errors a fallback would have fixed. The later Qwen sentiment adapter was evaluated separately. Neither score represents a refreshed final test or a benchmark of this checkout.

**A narrower experiment:** on one matched 12-prompt batch, keeping IDs locally and asking for an ordered array reduced Fireworks usage from 1,005 to 831 tokens (**17.3%**). The more elaborate category-specific protocol cost 1,931 tokens across four calls. [Inspect the raw counts](docs/data/paired-runs.json) or [read the analysis and limitations](docs/RESEARCH.md).

## How the hybrid route works

1. **Check the input.** Reject duplicate IDs and malformed records before doing any model work.
2. **Solve recognized cases.** Apply bounded arithmetic, search for a unique constraint solution or repair a recognized Python syntax tree. Abstain when a rule cannot establish its conditions.
3. **Route the rest.** Optionally try a trusted local category through llama.cpp. Batch unresolved prompts and validate the response. Indexed mode keeps the task IDs in process.
4. **Write once.** Restore order, fill missing entries, validate the result set, then atomically replace `results.json`. A complete file can still contain unanswered tasks.

The eight categories are factual knowledge, math, sentiment, summarization, named entities, debugging, logic and code generation. Only a subset has deterministic rules.

## Explore the repository

| Question | Start here |
| --- | --- |
| How does the backend recover from failures? | [Runtime](app/runtime.py) · [Routing policy](app/strategy.py) · [File contract](app/io.py) |
| What exactly is verified? | [Solvers](app/deterministic.py) · [Validators](app/validators.py) · [Tests](tests/) |
| How were experiments controlled? | [Evaluation manifest](eval/manifests/v1.json) · [Graders](eval/grading.py) · [Token ledger](experiments/budget.py) |
| What was trained and rejected? | [Fine-tuning record](finetune/README.md) · [Model inventory](models/README.md) |
| How do I run the container? | [Offline Docker check](docs/TESTING.md#container-smoke-test) · [Historical recipes](docker/) |

## Run the checks

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest
```

The [CI workflow](.github/workflows/ci.yml) covers Python 3.11 and 3.14 and a model-free Docker smoke test. The test suite includes failure handling, ID alignment, model allowlisting, solver regressions and dataset reconstruction. [Testing notes](docs/TESTING.md) explain what these checks can and cannot establish.

> **Runtime boundary:** `python3 -m app.main` reads its environment and can make paid calls. The demo and saved-run comparison never construct a Fireworks client. Model weights, adapters, credentials and private logs are excluded from this source tree.
