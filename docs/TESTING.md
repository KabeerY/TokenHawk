# Testing and troubleshooting

[Overview](../README.md) · [Architecture](ARCHITECTURE.md) · [Research notes](RESEARCH.md)

Run commands from the repository root on Linux or macOS with Python 3.11+. The demo, dataset generators and comparison tool run with the standard library. Install [pytest](../requirements-dev.txt) for the suite. No credentials or model weights are needed.

## Reproduce the checks

```bash
python3 -m scripts.demo --json
python3 -m scripts.compare_runs
python3 -m pytest
```

| Scope | What to inspect |
| --- | --- |
| Routing preview | [Demo tests](../tests/test_demo.py) block socket construction, exercise new quantities, preserve input order and reject duplicate IDs. |
| Batch reliability | [Runtime tests](../tests/test_io_runtime.py) exercise partial providers, deadlines and fallback. [Contract tests](../tests/test_io_contract.py) cover file integrity. |
| Remote boundary | [Transport](../tests/test_fireworks.py) and [protocol](../tests/test_protocols.py) tests cover allowlisting, usage parsing, invalid responses and alignment. |
| Model policy | [Strategy tests](../tests/test_strategy.py) and [local client tests](../tests/test_local_llama.py) use controlled inputs in place of paid inference. |
| Reproducibility | [Research tests](../tests/test_research.py) regenerate both datasets, check hashes, rerun deterministic development cases and audit saved token counts. |

The suite counts software checks. It does not measure model accuracy. The [grader](../eval/grading.py) can execute code tests in a timed subprocess. Use trusted fixtures in an isolated environment. The grader is not a security sandbox.

## Rebuild the evaluation suite

```bash
python3 -m scripts.seal_eval artifacts/eval/review-v1
python3 -m finetune.generate_dataset --output-dir artifacts/pilot
```

The first command refuses to overwrite a sealed directory. Choose a new destination on repeat runs. [Evaluation v1](../eval/manifests/v1.json) has 160 generated tasks each for training, development and calibration, plus a 384-task held-out bank. Twenty disjoint 19-task batches use 380 of those 384 tasks. Ten retired prompts are separate. The seal records SHA-256 digests and family membership. Tests ignore only the seal timestamp in that comparison.

These counts describe fixtures. They do not imply that every model ran on every task. A family that informed tuning no longer gives a clean estimate of generalization. The [768-record training pilot](../finetune/README.md) is a separate dataset.

## Container smoke test

The [root Dockerfile](../Dockerfile) copies only the Python application. The build may need network access to pull the base image. The run can be disconnected.

```bash
mkdir -p output
docker build -t tokenhawk:offline .
docker run --rm --network none --cpus=2 --memory=4g \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/examples:/input:ro" -v "$PWD/output:/output" tokenhawk:offline
python3 -m json.tool output/results.json
```

Expect five ordered rows, with fallback text for `review` and `explain`. The [workflow](../.github/workflows/ci.yml) compares the entire file with the demo. This checks packaging and I/O. It does not exercise llama.cpp or Fireworks.

## Diagnose a run

| Symptom | First check |
| --- | --- |
| Exit 2 | Check the input schema, mount paths, write permissions and required provider configuration. The last `run_failed` event identifies the exception type. |
| Exit 1 | Unexpected runtime error. Reproduce with the sample batch and inspect stderr before reusing an old results file. |
| Exit 0 with placeholders | Inspect `run_finished.fallback_answers` and `deadline_fallbacks`. A missing candidate, rejected batch or exhausted deadline can preserve the schema while losing answers. |
| No cloud usage | Check `TOKENHAWK_MODE` before changing credentials. Local mode intentionally disables escalation. Auto mode also needs all three provider variables to enable Fireworks. |
| Remote batch failed | Check endpoint configuration, exact allowed model IDs, timeout and protocol shape. Never include keys, headers or private prompts in an issue. |

The [telemetry sink](../app/telemetry.py) writes JSON lines to stderr. Runtime call sites log error types and bounded fields. Saved experiment reports can contain additional data and should stay private.
