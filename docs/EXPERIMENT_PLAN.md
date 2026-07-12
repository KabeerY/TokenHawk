# TokenHawk experiment plan

Status: execution plan, version 1  
Date: 2026-07-12  
Objective: clear the Track 1 accuracy gate reliably, then minimize recorded Fireworks tokens.

This plan turns the hypotheses in `CONTEXT.md` into eight gated experiment families. The gates are sequential: a later family may use only variants that survived the earlier gate. We will stop variants early, preserve every run artifact, and avoid using organizer submissions as a substitute for our own evaluation.

## 1. What counts as winning

The optimization is lexicographic:

1. Produce a valid result for every task, exit successfully, and stay within the runtime/resource contract.
2. Clear the hidden accuracy gate with a safety margin across complete batches.
3. Among candidates meeting 1 and 2, minimize actual Fireworks `total_tokens` including failed calls and recovery calls.

Current leaderboard evidence suggests `16/19` is the present gate, but final judging will use a refreshed hidden set and may change the task count. Every local evaluation therefore uses:

```text
K(n) = ceil(0.80 * n)
```

unless an official rule explicitly changes the rate. `n` always comes from the input.

The leaderboard is non-authoritative for development decisions. It may lag, infrastructure errors may be misreported, and final prompts will differ. A leaderboard score can confirm that an image was pulled and executed; it cannot validate generalization or choose our architecture.

### Final internal qualification bar

A candidate is eligible for the final image only when it meets all of these on the locked blind evaluation:

- 100% task-ID coverage and valid output schema.
- Zero crashes, unbounded retries, or blank answers.
- Mean task accuracy at least 90%.
- 95% Wilson lower confidence bound on task accuracy at least 84%.
- At least 19 of 20 complete blind batches clear `K(n)`.
- No category below 85% accuracy.
- False-certification rate at most 1%: answers marked objectively verified but actually wrong.
- Batch runtime p95 at most 540 seconds and every run below 580 seconds.
- Peak resident memory at most 3.5 GiB under a 4 GiB cgroup.

Token efficiency is then used to choose among qualified candidates. The winning target is a median of at most 1,500 Fireworks tokens and p90 of at most 1,750 tokens per representative 19-task batch. Because hidden prompt lengths differ, also report relative reduction from the safest compact all-remote baseline. Missing the aspirational token target does not justify submitting an unsafe system.

## 2. Hard development budget

Development Fireworks use has a user-authorized hard global ceiling of **48 API calls and 100,000 provider-reported total tokens**. This is a maximum, not a target. Stop early when a result is decisive.

| Family | Calls | Total tokens | Purpose |
|---|---:|---:|---|
| E1 | 0 | 0 | Measurement contract and evaluation bank |
| E2 | 0 | 0 | Deterministic solving, verification, and rendering |
| E3 | 0 | 0 | Local model/runtime frontier |
| E4 | 8 | 18,000 | Remote model and batching baselines |
| E5 | 10 | 18,000 | Compact protocols, grammar, and HawkIR |
| E6 | 8 | 16,000 | Verified local-first hybrid policies |
| E7 | 4 | 5,000 | Robustness confirmation and RC1 |
| E8 | 2 | 3,000 | Exact-image remote smoke tests |
| **Total** | **48** | **100,000** | **Hard global cap** |

Budget accounting rules:

- Count a call when it reaches the endpoint, even if it times out, returns malformed output, or is retried.
- Count `usage.total_tokens`; separately retain prompt, completion, reasoning, cached, and recovery quantities when returned.
- A parser/recovery call is charged to the variant that caused it.
- Stop a family as soon as either its call cap or token cap is reached.
- Unused budget is not automatically transferred between families.
- Raising or reallocating a cap requires an explicit user decision recorded before the call.
- Dry runs, mocks, captured-response replays, local inference, and deterministic solvers consume no Fireworks budget.
- Official organizer evaluations consume submission slots and are tracked separately; they are never repeated merely to obtain a leaderboard score.

## 3. Evaluation and blind-batch protocol

### Data partitions

Use four visibly separate partitions:

1. `public-regression-v1`: the retired organizer examples. These are mandatory regressions but never count toward a performance claim.
2. `dev-v1`: at least 160 tasks, 20 per category, used freely for implementation and prompt iteration.
3. `cal-v1`: at least 160 tasks, 20 per category, used for thresholds, routing features, and candidate pruning.
4. `blind-v1`: exactly 20 batches of 19 tasks, held out until E8 candidate selection.

Splits must differ by generator/template family, source concepts, code problem family, and logic structure—not merely by random paraphrase. Generated math, logic, and code examples retain executable ground truth. Factual, sentiment, summarization, and NER examples retain explicit rubric atoms and allowed semantic variants.

For each 19-task blind batch, five categories receive two tasks and three categories receive three tasks. Rotate the three extra slots across batches so category totals remain nearly equal. Include straightforward, medium, strict-format, and adversarial variants. Do not tune the distribution to mimic the retired prompts too closely.

### Blindness rules

- Freeze the blind manifest, generator versions, seeds, gold data, and SHA-256 hashes before E4 begins.
- The implementation side may see only manifest hashes and aggregate counts.
- Choose at most two final candidates from `cal-v1`; freeze code, prompts, model files, thresholds, and container configuration before either sees `blind-v1`.
- Run both frozen candidates without changing anything between them.
- First disclosure is aggregate metrics only. Opening task-level prompts, answers, or failures retires `blind-v1` permanently.
- If a candidate is modified after blind disclosure, it must be evaluated on a newly generated, family-separated `blind-v2`; it cannot claim the `blind-v1` result.
- Do not use Fireworks as the evaluation judge. Objective graders and prewritten rubrics avoid spending budget and avoid circular model preferences.
- Ambiguous rubric cases are adjudicated independently and recorded. If an item remains genuinely ambiguous, remove it before unblinding or score all defensible answers as correct.

### Metrics recorded on every run

Quality:

- Task accuracy, category accuracy, and worst-category accuracy.
- Whole-batch pass rate at `K(n)`.
- Wilson confidence intervals.
- Contract compliance, missing/duplicate IDs, blank answers, truncation, and parser failures.
- Verified coverage, selective accuracy, false certification, and silent-error rate.
- For verification calls: false acceptance of wrong candidates and destructive edits to correct candidates.

Efficiency:

- Fireworks prompt, completion, reasoning, cached, and total tokens.
- Effective total tokens including failed and recovery calls.
- Calls per batch, remote task coverage, tokens per remotely handled task, and savings from the E4 remote baseline.
- Local prompt/generation time, end-to-end runtime, cold-start time, and peak RSS.

Reliability:

- Exit code, output atomicity, retry count, timeout count, deterministic-repeat agreement, image size, and architecture manifest.

No result is reported using character count, whitespace-token count, dollar cost, completion tokens alone, or an unrelated tokenizer.

## 4. The eight gated experiment families

## E1 — Measurement contract and evaluation bank

**Question:** Can we trust our own measurements before comparing architectures?

**Work:**

- Lock the exact input/output schema, atomic-write checks, and complete task-ID accounting.
- Encode the retired organizer cases as regressions.
- Create `dev-v1`, `cal-v1`, and the sealed `blind-v1` using family-separated generation.
- Build objective graders for math, logic, code, schema, counts, and format constraints.
- Write semantic rubrics for factual, sentiment, summarization, and NER.
- Define the run manifest, budget ledger, and metric calculations once.

**Budget:** 0 Fireworks calls, 0 tokens.

**Advance when:**

- Every organizer regression is represented and its expected acceptance conditions are testable.
- All eight categories have adequate dev/cal coverage.
- Re-running the same captured answers produces identical scores.
- The blind manifest is sealed and hash-recorded.
- The grader itself passes adversarial tests for partial answers, format tricks, and duplicate IDs.

**Kill/repair rule:** Retire any data item or grader whose gold answer is ambiguous or whose score changes across runs. Do not begin model comparisons with an unstable evaluator.

**User input needed:** None normally. The user should supply any newer organizer rule update if one appears; it becomes a versioned contract amendment rather than an informal change.

## E2 — Deterministic solving, verification, and rendering

**Question:** Which work can be made correct locally without trusting model confidence?

**Work:**

- Parse answer contracts such as sentence counts, bullet counts, word limits, labels, required evidence, entity types, and code signatures.
- Add deterministic arithmetic, finite-domain logic, schema, code-compile/test, and surface-format paths.
- Test typed payload renderers for sentiment, NER, numeric answers, logic assignments, and safe code patches.
- Attack every verifier with subtly wrong answers, not just malformed ones.

**Budget:** 0 Fireworks calls, 0 tokens.

**Advance when:**

- Objective contract checks detect all known retired-case violations.
- Verification precision is at least 99% on `dev-v1` and adversarial verifier tests.
- No verifier family has a repeated false-certification pattern.
- Renderers preserve all rubric atoms and produce valid final text deterministically.

**Kill/repair rule:** Disable a verifier or renderer immediately if false certification exceeds 1% or if it loses semantic content. Low coverage is acceptable; false certainty is not. A disabled path falls back to model handling.

**User input needed:** None.

## E3 — Local model and runtime frontier

**Question:** Which local model/quant gives the most reliable zero-token coverage under 2 vCPU, 4 GiB, and ten minutes?

**Work:**

- Compare Qwen3.5-2B, a fitting Qwen3.5-4B three-bit candidate, and at most one credible roughly 3B challenger.
- Use a persistent pinned local runtime, identical contracts, bounded outputs, and the E2 validators.
- Measure direct answers, formalization-plus-solver paths, and one adaptive second sample only on unresolved tasks.
- Test inside the real cgroup limits, including cold start.

**Budget:** 0 Fireworks calls, 0 tokens.

**Advance when:**

- Retain no more than two Pareto candidates.
- Each retained candidate stays below 3.5 GiB and p95 480 seconds on representative 19-task batches.
- A retained local path either reaches at least 80% task accuracy on `cal-v1`, or provides at least 30% verified coverage at 95%+ selective accuracy and therefore can materially reduce remote work.
- Thinking-mode behavior, stopping, and raw outputs are reproducible.

**Kill/repair rule:** Kill a model/quant after a reproducible OOM, any batch over 540 seconds, uncontrolled reasoning output, or strict domination in accuracy, verified coverage, runtime, and memory. Do not fine-tune in this family.

**User input needed:** Start Docker Desktop when cgroup testing begins and approve the exact model-weight downloads/storage footprint. Optional cloud/GPU details are not needed yet.

## E4 — Remote capability and batching baseline

**Question:** What accuracy/token frontier is available before adding a clever router or codec?

**Work:**

- Probe only model IDs actually present in `ALLOWED_MODELS`.
- Compare MiniMax and Kimi, if available, on paired `cal-v1` samples.
- Establish compact all-task batching, same-category batching, and a code/general split.
- Include a very small individual-call sample only to measure batching effects and parameter compatibility.
- Preserve unique prompts exactly; use concise natural-language outputs and safe caps.

**Pre-registered maximum:** 8 calls, 18,000 total tokens. Suggested allocation: two heterogeneous batches per available model, one category-split pair per model, and at most two compatibility/individual probes. Stop once one model/mode clearly dominates.

**Advance when:**

- At least one remote mode reaches 90%+ paired task accuracy with no missing task and no unrecovered parser failure.
- We have a measured safe baseline for total tokens, not a completion-only estimate.
- Unsupported parameters and model-specific output behavior are recorded.

**Kill/repair rule:** Remove a model from a category after two reproducible instruction/format failures or clear domination. If neither model reaches 90%, retain the safer per-category mapping and treat remote quality—not routing—as the E6 risk.

**User input needed:** Securely provide `FIREWORKS_API_KEY`, `FIREWORKS_BASE_URL`, and the live `ALLOWED_MODELS` through environment variables, never chat or Git. The current user-authorized development ceiling is 48 calls and 100,000 provider-reported tokens.

## E5 — Compact protocols, structured output, and HawkIR

**Question:** Can we reduce remote tokens without losing end-to-end answer correctness?

**Work:**

- Compare terse natural output, server-side grammar/schema, direct typed HawkIR payloads, full-candidate verification, and compact-candidate verification.
- Use same-category batches of three or four before any heterogeneous mega-batch.
- Measure Chat Completions versus raw Completions only if both are safely supported.
- Render compact payloads locally and grade the rendered answer, not the payload alone.
- Include subtly incorrect verifier candidates and charge every retry to the originating protocol.

**Pre-registered maximum:** 10 calls, 18,000 total tokens. Every variant uses paired tasks; no broad prompt search is allowed after six calls unless the remaining comparison is predeclared in the run log.

**Advance when:**

- A direct HawkIR/category protocol saves at least 15% effective total tokens versus matched terse natural output with no observed correctness, coverage, or parser loss.
- Grammar/schema mode advances only if its request accounting is understood and it preserves accuracy.
- Verify-and-patch advances only if it beats direct HawkIR on total tokens and correctness, false acceptance is at most 1%, and no correct candidate is destructively changed.

**Kill/repair rule:** Kill a protocol after any repeated semantic omission, more than 2% parser/recovery rate, or savings below 10% after overhead. Do not invent more symbols to rescue a losing codec.

**User input needed:** None after E4 authorization. Any request to exceed this family’s cap requires explicit approval and a new decision record.

## E6 — Verified local-first hybrid policy

**Question:** What is the cheapest policy that remains safely above the gate?

**Work:**

- Compare local-only, verified-local plus direct remote residue, a simple category/risk rule, and one selected compact rescue batch.
- Compare a calibrated gate-aware optimizer only if empirical `p_local`, remote uplift, and token costs are credible.
- Do not send local candidates remotely unless E5 proved verification cheaper than direct compact solving.
- Evaluate complete `cal-v1` batches and stress correlated failures by category.

**Pre-registered maximum:** 8 calls, 16,000 total tokens.

**Advance when:**

- At least one policy passes at least 19 of 20 calibration batches, reaches 90% mean task accuracy, and maintains at most 1% false certification.
- Its runtime remains below the E3 limits and all remote failures degrade to complete valid output.
- A complex optimizer is retained only if it saves at least 10% p90 tokens versus the best simple conservative policy with no loss in batch pass rate.

**Kill/repair rule:** Kill a policy that gains tokens mainly by hovering at exactly 80%, has category-correlated collapses, or depends on guessed probabilities. Prefer the simplest qualifying policy on a statistical tie.

**User input needed:** None. If no policy qualifies within the remaining budget, report the measured gap before requesting any expansion.

## E7 — Robustness, targeted remediation, and RC1 canary

**Question:** Does the selected architecture survive distribution shift and packaging before we expose the final blind set?

**Work:**

- Run stress families with longer passages, adversarial formatting, mixed sentiment, nested NER, edge-case code, and correlated category difficulty.
- Perform only failure-triggered remediation: retrieval if factual recall dominates failures; failure-driven LoRA only if a repeated learnable pattern and training hardware exist; otherwise prefer prompt/validator fixes.
- Freeze a release-candidate configuration and build `linux/amd64` RC1.
- Pull RC1 cleanly and exercise missing env, failed remote, malformed response, timeout reserve, and output atomicity.
- Make planned organizer submission 1 only after all local RC1 checks pass. Treat it as an infrastructure canary, not an accuracy experiment.

**Pre-registered maximum:** 4 development calls, 5,000 total tokens. The organizer canary is separately logged as one submission slot.

**Advance when:**

- RC1 passes three cold local container runs under 2 vCPU/4 GiB with complete valid output.
- No stress family falls below the inferred 80% gate, and the aggregate remains at or above the E6 qualification margin.
- The public image is pullable, has a `linux/amd64` manifest, and the organizer reports no `PULL_ERROR`, schema, model, or runtime violation.

**Kill/repair rule:** Do not react to canary leaderboard rank, token number, or accuracy unless an infrastructure defect is independently reproduced. A clear infrastructure failure is fixed locally before any retry; ambiguous queue lag is observed, not resubmitted.

**User input needed:** Registry owner/login, public repository target, the authenticated submission deadline, and explicit approval to publish RC1 and consume planned submission 1. Optional LoRA requires separate confirmation of AMD/cloud GPU availability.

## E8 — Locked blind evaluation, final image, and submission

**Question:** Which frozen candidate has earned the final submission?

**Work:**

- Freeze at most two candidates from E7 before opening `blind-v1`.
- Run the blind protocol once, select lexicographically by reliability, accuracy margin, tokens, then runtime.
- Build an immutable final tag from the selected commit and model digest.
- Pull the exact public tag into a clean environment and repeat schema, resource, cold-start, failure-fallback, and digest checks.
- Use at most two real remote smoke calls from the exact pulled image; all other final tests use local or captured responses.
- Make planned organizer submission 2 with the exact immutable tag. This is the final lock.

**Pre-registered maximum:** 2 development calls, 3,000 total tokens. Planned submission 2 consumes one organizer slot.

**Advance/finish when:**

- The chosen candidate meets every final internal qualification bar.
- The exact public digest passes clean-pull tests and contains no secrets, development datasets, caches, or unapproved model IDs.
- Results remain complete when the remote endpoint fails or returns malformed output.
- The final tag, digest, commit, configuration, blind aggregate, and submission timestamp are recorded.

**Kill/repair rule:** If neither frozen candidate qualifies, do not pretend the leaderboard can answer the question. Retire `blind-v1` if task-level data is opened, diagnose on dev/cal/stress data, and request a documented plan amendment before creating `blind-v2`. Do not submit a candidate known locally to be below the gate.

**User input needed:** Explicit approval for the final public push and planned submission 2, plus confirmation that the authenticated platform shows the intended image tag as final.

## 5. Submission policy: two planned attempts plus one emergency retry

Only these organizer submissions are planned:

1. **RC1 infrastructure canary:** after E7 local qualification. Its purpose is to confirm public pull, `linux/amd64`, environment wiring, allowed-model compliance, runtime, and output schema.
2. **Final lock:** after E8 blind qualification and exact-image validation. Use an immutable `final-<git8>` tag and record its digest.

One additional **emergency infrastructure retry** is permitted only when there is concrete evidence of `PULL_ERROR`, wrong architecture, registry visibility, corrupted image/tag, output path/schema, or another reproducible packaging defect. Requirements:

- Diagnose and reproduce the defect locally.
- Record the exact fix and new digest.
- Repeat the clean-pull checklist.
- Retry once; do not use it to chase rank, tokens, or a refreshed question set.

Queue lag, an unexpected accuracy score, or a leaderboard position is not an emergency. The organizer’s warning against repeated submissions applies.

## 6. Artifact and run naming

Every run receives an immutable UTC run ID:

```text
YYYYMMDDTHHMMSSZ__E<family>-R<sequence>__<dataset>__<strategy>__<model>__s<seed>__<git8>
```

Example:

```text
20260712T101530Z__E05-R003__cal-v1__hawkir-ner__minimax-m3__s0042__a1b2c3d4
```

Planned artifact layout:

```text
artifacts/experiments/<run-id>/
  manifest.json          # code/config/model/dataset hashes; never secrets
  tasks.sha256
  raw_responses.jsonl
  rendered_results.json
  usage.jsonl
  metrics.json
  resource.json
  budget.json
  notes.md
```

Dataset manifests use `public-regression-v1`, `dev-v1`, `cal-v1`, `stress-v1`, and `blind-v1`. Model artifacts record source, quant, file SHA-256, runtime commit, and chat template. Container tags use:

```text
ghcr.io/<owner>/tokenhawk:rc1-<git8>
ghcr.io/<owner>/tokenhawk:final-<git8>
```

Never overwrite either tag. Record the registry digest returned after push.

## 7. Decision log

End every family with one append-only decision record named:

```text
DR-E<family>-<sequence>
```

Each record contains:

```text
decision_id
timestamp_utc
family
question
candidate_run_ids
metrics_and_confidence_intervals
fireworks_calls_and_tokens_spent
budget_remaining
advance
kill
defer
rationale
known_risks
blind_status
user_input_or_approval
next_gate
```

A decision must cite run IDs, not recollection or leaderboard anecdotes. Rejected variants remain recorded so later turns do not repeat them. Any change to a gate, budget, dataset after freezing, or submission policy gets its own amendment record before action.

## 8. Stop rules

- Stop a comparison when a candidate is strictly dominated on accuracy, effective tokens, runtime, and reliability.
- Stop remote prompt searching when the remaining budget cannot produce a paired confirmation run.
- Stop codec work if safe natural batching already meets the token target or compact formats show semantic loss.
- Stop adding local complexity when it reduces fewer remote tokens than it costs in runtime/reliability margin.
- Stop fine-tuning unless failure clusters are repeated, verifiable, and absent from blind data.
- Stop leaderboard iteration after the two planned submissions unless the single emergency infrastructure condition is met.
- Ship the simplest candidate that clears the locked internal bar with the lowest measured Fireworks token distribution.
