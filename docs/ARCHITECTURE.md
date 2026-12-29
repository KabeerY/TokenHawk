# Anatomy of a batch

[Overview](../README.md) · [Research record](RESEARCH.md) · [Operations and tests](TESTING.md)

TokenHawk runs once per batch. The container has one job: turn an ordered list of tasks into a complete results file under a shared time budget.

## File boundary

```json
[{"task_id":"a","prompt":"What is the difference between RAM and ROM?"}]
```

The [reader](../app/io.py) requires exactly two nonempty string fields per task, with unique IDs and no whitespace around IDs. It rejects duplicate JSON keys. Here is the valid output when no provider supplies an answer:

```json
[{"task_id":"a","answer":"Unable to determine the answer."}]
```

The [runtime](../app/runtime.py) drops unexpected IDs, invalidates duplicate answers and fills missing rows in original input order. Before replacing the destination, it checks IDs and nonempty answers, flushes and syncs a temporary file in the destination directory, then calls `os.replace`. Invalid input leaves the old file alone. Check the process exit code before consuming a previously used path.

## Routing policy

[app.main](../app/main.py) loads [configuration](../app/config.py) and asks [build_provider](../app/strategy.py) for the selected policy. `TOKENHAWK_MODE` controls this decision.

| Mode | Behavior |
| --- | --- |
| `auto` (default) | With complete Fireworks settings the normal entry point selects hybrid. Otherwise it uses a configured local runtime or just the deterministic solvers. |
| `hybrid` | Check deterministic rules, then enabled local categories, then send unresolved tasks to Fireworks if time allows. Requires Fireworks settings. |
| `local` | Requires a local runtime. No remote fallback, even if credentials exist. |
| `remote` | Send the batch directly to the selected Fireworks provider. |
| `fallback` | Emit a placeholder per task. Useful for testing the file boundary. |

**Offline demo.** [scripts/demo.py](../scripts/demo.py) constructs a hybrid provider directly. It omits llama.cpp and injects a request preview as the remote provider. It ignores runtime environment selection and uses a temporary output path. The root Docker image instead uses `auto` with no bundled model. With no credentials or local service it produces the same results on the sample.

### What earns a local answer?

- [Deterministic rules](../app/deterministic.py) recognize a bounded grammar. Inventory arithmetic applies operations in order. Assignment puzzles require an exhaustive, unique solution. Debugging matches a Python AST pattern and checks a proposed repair against rule-specific cases. A rule can still misinterpret natural language.
- [llama.cpp](../app/local_llama.py) is optional. In hybrid mode `TOKENHAWK_LOCAL_TRUST` enables specific categories for a first pass. [Contracts](../app/contracts.py) and [validators](../app/validators.py) check properties such as item counts or signatures. A fluent incorrect answer can satisfy a surface check. A local candidate that failed the trust check can still serve as a backup after remote failure.
- [Repair paths](../app/strategy.py) handle narrow issues such as summary length or missing entity labels. The historical baseline used Qwen for summary repair. The v3 recipe additionally trusted a sentiment adapter.

### Indexed transport

`TOKENHAWK_REMOTE_PROTOCOL=indexed` asks the provider for an ordered array. For the two deferred [demo tasks](../examples/tasks.json), the process retains `["review", "explain"]` and sends only the two prompts plus shared instructions. The [parser](../app/protocols.py) rejects missing or extra array items and empty strings. An equal-length but reordered answer array can still misalign tasks. A malformed batch can affect multiple answers.

The default protocol is `natural`. The historical hybrid recipes explicitly select `indexed`. The `kernel` protocol was an [experiment](RESEARCH.md#response-format). The experimental [probability optimizer](../app/optimizer.py) does not choose production routes.

## Operating limits

The default work window is 555 seconds: `TOKENHAWK_RUNTIME_SECONDS=600` less `TOKENHAWK_DEADLINE_RESERVE_SECONDS=45`. The deadline is cooperative. A blocking operation can overrun it. The hybrid path normally stops starting local attempts with 25 seconds remaining to leave time for remote work.

The [client](../app/fireworks.py) reads `FIREWORKS_API_KEY`, `FIREWORKS_BASE_URL` and comma-separated `ALLOWED_MODELS` at runtime. It appends `/chat/completions` to the base URL. A model preference matches a suffix but preserves the exact allowed ID. An explicit `TOKENHAWK_REMOTE_MODEL` must be on the list. Use a trusted endpoint and prompts you can share with it. The separate [experiment ledger](../experiments/budget.py) is not a billing limit on `app.main`.
