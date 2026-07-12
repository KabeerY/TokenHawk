# TokenHawk durable project context

Last updated: 2026-07-13 (IST; user location: Bangalore, Karnataka)

This file is the continuity source for future Codex turns after conversation compaction. Read it before planning or implementing. The original user-supplied context dump remains at:

`/Users/kabeer/.codex/attachments/0b6a8bf5-104b-4cf0-914a-c12df06c5727/pasted-text.txt`

The dump is valuable reconnaissance, but its proposed architecture and model choices are hypotheses rather than binding decisions. The participant guide supplied directly by the user is the hard contract.

## 0. Current frozen-candidate snapshot

As of 2026-07-13, experiments are stopped and submission hardening is active:

- Production route: certified deterministic math/logic/debug families, one indexed MiniMax M3 residue call including ordinary code generation, then Qwen3.5-2B Q5 plus deterministic zero-scored format repair.
- Kimi K2.7 is excluded from normal production: it matched MiniMax on the paired code set while using more tokens, lost the logic comparison, and failed the summary batch protocol.
- All 295 local tests pass.
- Exact `linux/amd64` candidate size is 1,730,412,979 uncompressed bytes, far below the 10 GB compressed limit, and it runs inside 2 CPU / 4 GiB.
- Organizer retired 10-task audit: manual 10/10, 1,205 provider tokens, 3.6 seconds.
- Representative 19-task audit with remote code: manual 19/19, 1,173 provider tokens, 2.8 seconds.
- Independent 24-task, eight-category stress audit with remote code: manual 22/24, 2,101 provider tokens, 5.2 seconds, or about 1,663 tokens normalized to 19 tasks. This bank was opened for failure analysis and is now development/stress data, not blind evidence.
- The development ledger records 44 known calls and 35,486 provider-reported tokens. Some malformed-response calls did not expose usage to the client, so the Fireworks dashboard remains authoritative for billing totals.
- Remaining work is packaging only: freeze source, rebuild once, push a public immutable `linux/amd64` tag, pull it cleanly, rerun the mounted I/O contract, then submit that exact reference.

## 1. User intent and collaboration boundary

- The user is based in Bangalore, Karnataka. `Asia/Kolkata` is merely the standard IANA timezone identifier for Indian Standard Time, not the user's city.
- Primary objective: win AMD Developer Hackathon ACT II, Track 1, not merely submit.
- Work problem-first: understand scoring and failure mechanisms, research broadly, then lock architecture from measurements.
- Be candid and research-driven. Pressure-test assumptions, competitor claims, model choices, token accounting, runtime, and Docker reliability.
- Do not let Track 2 distract Track 1. Track 2/Gemma is a separate later lane only if time remains.
- The user prefers that the primary Codex agent personally understands foundational context. Use sub-agents later only for bounded implementation, testing, or independent experiments where parallelism is useful.
- Do not hardcode or memorize hidden/current evaluation answers. Generalize to refreshed variants.
- The workspace began as an empty Git repository on unborn `main` when inspected on 2026-07-11; the implementation described in section 21 now exists.

## 2. Track 1 hard contract

Build a general-purpose agent covering all eight categories:

1. Factual knowledge
2. Mathematical reasoning
3. Sentiment classification with justification
4. Text summarization with format/length constraints
5. Named entity recognition
6. Code debugging
7. Logical/deductive reasoning
8. Code generation

Container contract:

- Read `/input/tasks.json` on startup.
- Input is a JSON array of objects containing `task_id` and `prompt`.
- Write `/output/results.json` before exit.
- Output is a JSON array with exactly one object per input task, each containing `task_id` and `answer`.
- Exit 0 on success and non-zero on unrecoverable failure.
- Always prefer producing a schema-valid result for every task over crashing the whole run.

Injected environment variables:

```python
api_key = os.environ["FIREWORKS_API_KEY"]
base_url = os.environ["FIREWORKS_BASE_URL"]
models = os.environ["ALLOWED_MODELS"].split(",")
```

Rules:

- Do not bundle a final `.env` or secrets.
- All Fireworks calls must use `FIREWORKS_BASE_URL`.
- Only call model IDs present in runtime `ALLOWED_MODELS`.
- Do not hardcode allowed IDs as final truth; capability matching may inspect the runtime list.
- Local inference and local tokens count as zero toward the leaderboard token score.
- `ZERO_API_CALLS` is valid if accuracy passes.
- Maximum runtime: 10 minutes.
- Grading machine: 4 GB RAM, 2 vCPU.
- Compressed image size: at most 10 GB.
- Image must include a `linux/amd64` manifest.
- Submission rate limit: 10 per hour per team.
- Evaluation uses unseen prompt variants and may refresh questions.

Failure statuses to defend against:

- `PULL_ERROR`
- `RUNTIME_ERROR`
- `TIMEOUT`
- `OUTPUT_MISSING`
- `INVALID_RESULTS_SCHEMA`
- `MODEL_VIOLATION`
- `IMAGE_TOO_LARGE`
- `ACCURACY_GATE_FAILED`

## 3. Verified scoring state

The live leaderboard on 2026-07-11 showed:

1. Pathfinder0: 1,763 tokens, 84.2%
2. Kestrel v0.74: 2,520 tokens, 100.0%
3. NidraRoute: 2,578 tokens, 84.2%
4. Bastion Accuracy-First V18: 2,846 tokens, 84.2%
5. YOLOAI_v7r: 3,197 tokens, 84.2%

Source: <https://lablab.ai/ai-hackathons/amd-developer-hackathon-act-ii/live>

Accuracy moves in increments of about 5.3%, proving there are 19 judged tasks:

- 15/19 = 78.9%, and observed submissions at 78.9% failed.
- 16/19 = 84.2%, and observed submissions at 84.2% qualified.
- 17/19 = 89.5%.
- 18/19 = 94.7%.
- 19/19 = 100%.

Therefore the current leaderboard evidence implies a gate of 16 correct out of 19. Ranking is ascending total recorded Fireworks tokens after passing the gate.

This is an inference about the current scoring set, not a final-set constant. The organizers now explicitly say final judging will use a separate hidden set with the same format, difficulty, and scoring principles. Task count may change. Keep `n = len(tasks)` dynamic and model the gate as an accuracy rate unless the runtime configuration explicitly overrides it:

```python
n_tasks = len(tasks)
pass_k = int(os.environ["PASS_K"]) if os.getenv("PASS_K") else math.ceil(
    float(os.getenv("PASS_RATE", "0.80")) * n_tasks
)
```

At `n=19`, an 80% gate gives `ceil(15.2) = 16`, matching the observed boundary. `N_TASKS` should never be a trusted environment setting; derive it from the actual input.

The practical objective is not maximum average accuracy. It is:

> Minimize recorded Fireworks tokens while keeping the probability of clearing the current/final gate safely high.

Aim above the knife edge because task refreshes and LLM-judge variation may change individual outcomes. A sensible internal target is 17-18 expected correct with a high probability of clearing 16.

The distinction between expected accuracy and batch pass reliability is large. Under a simplified independent, equal-accuracy model for 19 tasks:

- Per-task accuracy `84.2%` gives only about `64.7%` probability of reaching at least 16.
- Per-task accuracy `90%` gives about `88.5%` pass probability.
- Per-task accuracy `92%` gives about `94.0%` pass probability.

Real category-correlated errors can make these estimates optimistic. Therefore “average score equals the gate” is not a safe local-only strategy; a zero-token system needs a substantial measured margin across whole blind batches.

## 4. Important correction to the inherited strategy

The supplied dump correctly recognized that local-heavy inference is promising, but it prematurely finalized:

- Qwen3.5-2B as the local model
- a generic local confidence/`UNSURE` gate
- 1,500-3,000 generic synthetic SFT examples
- independent per-task fallback thresholds
- unconditional `reasoning_effort="none"`

None of those should be locked without experiments.

The current leading architecture hypothesis is a **verification-first selective cascade**. Batch-level optimization is a possible later decision layer, not the foundation:

1. Compile every prompt into an internal answer contract: requested content, permitted labels, required evidence, exact length/format constraints, and output type.
2. Route to deterministic/symbolic paths when correctness is objectively checkable.
3. Produce local candidates for the remaining tasks.
4. Attach internal evidence: solver proof, recomputation, exhaustive constraint result, compilation/tests, retrieval support, or contract-coverage checks.
5. Distinguish hard verification from soft signals; partial tests or model agreement are not proofs.
6. Allocate additional free local compute adaptively to unresolved tasks.
7. Escalate only the uncertified/high-risk residue, preferably in one compact remote batch if tests show it is reliable.
8. Add calibrated batch optimization only after representative data makes `p_i`, `q_i`, and token-cost estimates credible.
9. Clean and validate all final outputs, then atomically write results.

Why this correction matters: a mathematically exact optimizer fed guessed probabilities is false precision. Verification can remove uncertainty directly; calibration and optimization can only rank the uncertainty that remains.

## 5. Gate-aware mathematical router

This section describes a later hybrid-routing layer. Do not implement it before the evaluation harness, local/remote baselines, and empirical risk estimates exist.

For task `i`, estimate:

- `p_i`: probability the chosen local answer is correct
- `q_i`: probability the remote answer is correct
- `c_i`: marginal recorded Fireworks tokens for escalating the task
- `t_i`: local/remote time cost where needed

Choose actions to solve, with `K` derived dynamically as described above:

```text
minimize    sum(remote token costs)
subject to  P(number correct >= K) >= PASS_PROB_TARGET
            total runtime <= internal deadline
```

For small batches, the probability of at least `K` correct can be computed exactly with a Poisson-binomial dynamic program:

```text
dp[0] = 1
for each correctness probability p:
    next[j] = dp[j] * (1-p) + dp[j-1] * p
P(pass) = sum(dp[K:n+1])
```

If escalating task `i` changes its correctness probability from `p_i` to `q_i`, the exact marginal pass-probability gain under independence is:

```text
(q_i - p_i) * P(S_without_i = K - 1)
```

Its basic value-per-token score is that gain divided by `c_i`.

Consequences:

- Route by expected gate-probability gain per token, not generic difficulty.
- A long summarization/code prompt may be expensive to send remotely and should remain local even when moderately uncertain.
- A short factual or logic prompt may be a cheap remote accuracy win.
- Batching adds a fixed overhead once plus marginal prompt/output costs per selected task.
- Correlated errors violate independence. Validate the policy on whole 19-task batches and use conservative/category-aware calibration or bootstrap estimates.

For the currently observed `n=19`, full subset enumeration is only `2^19 = 524,288` action sets and is a valid exact baseline if probability calculations are implemented efficiently. Do not generalize the rule to “brute force whenever `n <= 25`”: `2^25 = 33,554,432` subsets before scoring work. For larger batches, use branch-and-bound, a Pareto-frontier/meet-in-the-middle method, or a conservative greedy fallback. The optimizer must have a runtime cap and always return a safe policy.

Relevant research:

- Calibrated success forecasting for cost-optimal cascades: <https://openreview.net/pdf/de35c98a38e93a5cdbc30b46853bd0292e064675.pdf>
- FrugalGPT: <https://arxiv.org/abs/2305.05176>
- RouteLLM: <https://arxiv.org/abs/2406.18665>

## 6. Remote baselines and token-saving experiments

The original dump missed the most important remote baseline:

### One-call batch baseline

Send all 19 tasks to one serverless model in one compact request and request a compact ID-to-answer protocol. The 1,763-token leader may be using aggressive batching rather than a large bundled local model; this is unverified, so the baseline must be measured.

Benchmark at least:

1. One remote call for all 19 tasks.
2. One remote call containing only globally selected high-risk tasks.
3. Direct compact answers versus output-constrained typed payloads plus deterministic local rendering.
4. One `verify-and-repair` call containing selected tasks plus local candidate answers, returning only corrections.
5. Separate code batch to Kimi plus general batch to MiniMax, compared with one-model batching.

For audit mode:

```text
solve cost ~= prompt + full answer
audit cost ~= prompt + local candidate + corrections only
```

Audit saves tokens only when omitted full-answer output is larger than the added candidate plus correction output. It also risks anchoring the remote model to a wrong local answer, so accuracy must be measured.

### HawkIR / semantic-wire protocol audit (2026-07-12)

The user's semantic-codec idea is valuable, but the defensible version is narrower than a universal new language:

> Preserve unique task content; compress repeated instructions and remote output structure; use deterministic local rendering only where it is information-preserving.

The strongest initial form is an **output-side typed wire protocol**, not general semantic input compression. If a local compiler can safely reduce an unseen factual or summarization prompt to every required semantic atom, it has already solved much of the difficult understanding problem. If it cannot, the remote model cannot recover omitted information.

Use familiar ASCII fields and model-specific measured abbreviations. Do not assume exotic mathematical symbols are token-efficient or reliably understood.

Safe/unsafe starting policy:

- Strong candidates for typed payloads: sentiment label plus positive/negative evidence; NER typed spans; logic assignments; numeric result/calculation; deterministic code replacements.
- Conditional: factual propositions when local rendering adds only fixed glue; code function bodies when the signature/wrapper is unambiguous.
- Default to direct final text: semantic summarization and open-ended code generation, because local expansion can omit, distort, or invent rubric-relevant content.
- Preserve passages, code, numbers, names, and exact constraints verbatim on the input side unless a deterministic transformation is provably lossless.

#### Verify-and-patch break-even

Let:

- `P`: original task prompt tokens
- `A`: local candidate tokens added to the verifier request
- `Y`: compact direct remote answer tokens
- `K`: `OK` response tokens
- `R`: corrected payload tokens
- `r`: probability the selected local candidate is correct
- `H_d`, `H_v`: amortized direct/verifier protocol overhead

Then:

```text
C_direct = P + H_d + Y
C_verify = P + A + H_v + r*K + (1-r)*R

verify is cheaper only if:
A + r*K + (1-r)*R + (H_v-H_d) < Y
```

If `A` contains essentially the same semantic payload as `Y`, verification cannot win even at `r=1` before overhead. Therefore the fair baseline is **direct remote HawkIR plus local rendering**, not verbose remote regeneration. Verify-and-patch is allowed only when measured total-token economics are favorable, usually for long corrections or unusually short candidates.

#### Fireworks structured-output opportunity

Fireworks supports server-side GBNF grammar and JSON-schema constrained decoding through `response_format`. This may enforce exact line counts, task order, labels, and compact payload syntax without placing the full grammar in the message. However:

- Fireworks explicitly says the model does not automatically see the schema and still recommends a short semantic instruction.
- It is unverified whether grammar/schema request bytes are excluded from the hackathon proxy's recorded prompt-token accounting.
- Structured output can disable visible reasoning for some modes/models, which may save tokens or hurt accuracy.

Probe the exact proxy/model. Dynamically generated grammar could force one heterogeneous payload line per selected task in fixed order, eliminating repeated IDs and preventing omissions, but only enable it after end-to-end accuracy testing.

#### Decisive codec experiment

Start with 32 gold tasks, four per category. For each actual allowed remote model, use same-category batches of three or four before attempting one heterogeneous mega-batch. Compare:

1. Compact natural-language batch.
2. Compact natural-language batch plus server-side grammar/output caps.
3. Output-only typed HawkIR plus deterministic renderer.
4. Full-candidate verify-and-patch.
5. Compact-candidate HawkIR verify-and-patch.
6. Chat Completions versus raw Completions if both are safely forwarded, to measure chat-template overhead.

Record actual Fireworks `prompt_tokens`, `completion_tokens`, `total_tokens`, raw token IDs if available, end-to-end rendered-answer correctness, contract compliance, parser/retry rate, and whole-batch pass rate. Never use character count, whitespace-token count, OpenAI tokenizers, dollar cost, or completion tokens alone as the selection metric.

For verifier tests, include correct candidates and subtly wrong candidates: one missing NER entity, one-sided sentiment evidence, arithmetic operation error, missing summary coverage, plausible wrong logic assignment, code that fails an edge case, and factual text missing a critical relationship. Measure false accepts and destructive edits to correct candidates.

Charge parser/recovery failures to the protocol:

```text
effective cost = initial total tokens + P(failure) * recovery-call tokens
```

Enable direct HawkIR only per category when it saves roughly 15% or more versus terse natural output with no observed accuracy/parser loss. Keep verify-and-patch only if it beats **direct HawkIR**, not verbose regeneration, on both total tokens and correctness. Kill any codec variant if it causes repeatable accuracy/pass-rate loss or if savings disappear after protocol overhead and retries. HawkIR optimizes only the remote residue; it must not delay the higher-value work of increasing verified local coverage.

Research audit notes:

- Batch prompting is directly relevant, but published `5x`/`18.6-30.8%` results largely amortize few-shot/input overhead on homogeneous tasks and do not include our heterogeneous completion cost.
- Telegraph English is a 2026 arXiv preprint on long-context QA with OpenAI models; its mean observed reduction was about 41.5%, and `99.1%` was absolute multiple-choice QA accuracy, not proof that 99.1% of all facts survived.
- MetaGlyph used whitespace-based counts rather than each API tokenizer and showed highly model/operator-specific fidelity; it is evidence for abbreviation mining, not a universal symbolic language.
- JSON Whisperer is a real EMNLP 2025 editing paper, but its patch prompts increased total input+output tokens in the reported Claude and GPT-4o-mini comparisons even while reducing completion tokens.
- Learned gist/Z-token methods require training/modifying the consuming model and therefore cannot be decoded by fixed MiniMax/Kimi endpoints.
- LLMLingua/Selective Context target long contexts; reserve them for an empirically established long-prompt threshold.
- Chain of Draft's `7.6%` is a best case and showed meaningful losses on other settings, especially smaller models; do not make it a default.

Primary sources:

- Fireworks grammar mode: <https://docs.fireworks.ai/structured-responses/structured-output-grammar-based>
- Fireworks structured outputs: <https://docs.fireworks.ai/structured-responses/structured-response-formatting>
- Fireworks token usage: <https://docs.fireworks.ai/guides/querying-text-models>
- Batch Prompting: <https://aclanthology.org/2023.emnlp-industry.74/>
- Telegraph English: <https://arxiv.org/abs/2605.04426>
- MetaGlyph: <https://arxiv.org/abs/2601.07354>
- JSON Whisperer: <https://aclanthology.org/2025.emnlp-industry.88/>
- Chain of Draft: <https://arxiv.org/abs/2502.18600>
- LLMLingua: <https://arxiv.org/abs/2310.05736>
- Gisting: <https://arxiv.org/abs/2304.08467>

Compact remote protocol ideas:

- Define category codes once, not a repeated system prompt per task.
- Strip only deterministic boilerplate; preserve task payloads and constraints exactly.
- Use line-oriented `id<TAB>answer` or another compact robust delimiter if it beats JSON in tests.
- For code, use explicit sentinel blocks and a parser.
- Set tight but safe category/batch output caps and stop sequences.
- Measure both visible answers and `usage.prompt_tokens`, `usage.completion_tokens`, and `usage.total_tokens`.

Prompt caching improves latency/dollar price but must not be assumed to improve leaderboard token count. Probe the judging proxy because Fireworks still reports prompt and cached-prompt token quantities.

Prompt-compression models such as LLMLingua are research-backed, but hidden prompts are likely short enough that an extra compressor/model and lossy failure risk may not pay off. Prefer deterministic category-specific prompt compilation first.

Fireworks docs:

- Token usage and logprobs: <https://docs.fireworks.ai/guides/querying-text-models>
- Prompt caching: <https://docs.fireworks.ai/guides/prompt-caching>
- Chat API: <https://docs.fireworks.ai/api-reference/post-chatcompletions>

## 7. Remote model status

Known runtime allowed names from the supplied guide/context:

```text
minimax-m3
kimi-k2p7-code
gemma-4-31b-it
gemma-4-26b-a4b-it
gemma-4-31b-it-nvfp4
```

Always read `ALLOWED_MODELS` at runtime.

Verified Fireworks state on 2026-07-11:

- MiniMax M3 is serverless and ready.
- Kimi K2.7 Code is serverless and ready.
- The three listed Gemma 4 variants show serverless as unsupported and on-demand deployment only.

Sources:

- <https://fireworks.ai/models/fireworks/minimax-m3>
- <https://fireworks.ai/models/fireworks/kimi-k2p7-code>
- <https://fireworks.ai/models/fireworks/gemma-4-31b-it>
- <https://fireworks.ai/models/fireworks/gemma-4-26b-a4b-it>
- <https://fireworks.ai/models/fireworks/gemma-4-31b-it-nvfp4>

Track 1 judges may have special Gemma deployment access, but the participant container cannot assume an on-demand deployment exists. Keep Gemma capability support cleanly pluggable, but do not place unverified Gemma endpoints in the normal fallback path.

Do not send `reasoning_effort="none"` blindly. Fireworks documents model-specific behavior and some models reject `none`. Build a capability/probe table and retry safely without unsupported parameters. MiniMax M3 behavior must be measured through the exact development/proxy endpoint.

Source: <https://docs.fireworks.ai/api-reference/post-chatcompletions>

## 8. Local model candidates

No final model has been selected.

### Qwen3.5-2B

- Official language-model size: 2B parameters.
- Apache 2.0.
- Non-thinking is the documented default for the 2B variant.
- Unsloth GGUF approximate sizes:
  - Q4_K_M: 1.29 GB
  - UD-Q4_K_XL: 1.34 GB
  - Q5_K_M: 1.44 GB
  - Q6_K: 1.57 GB
- Safest memory/runtime candidate, but its general reasoning may be insufficient.

Sources:

- <https://huggingface.co/Qwen/Qwen3.5-2B>
- <https://huggingface.co/unsloth/Qwen3.5-2B-GGUF>

### Qwen3.5-4B

- Official language-model size: 4B parameters.
- Stronger official reasoning/instruction benchmarks than the 2B model, although benchmark modes must be compared carefully.
- Unsloth GGUF approximate sizes:
  - UD-IQ3_XXS: 1.95 GB
  - Q3_K_S: 2.11 GB
  - Q3_K_M: 2.29 GB
  - UD-Q3_K_XL: 2.44 GB
  - IQ4_XS: 2.48 GB
  - Q4_K_M: 2.78 GB
- A 3-bit 4B model may fit 4 GB and outperform a higher-precision 2B model. Memory, resident set, prompt-eval speed, generation speed, and accuracy must be tested under `--memory=4g --cpus=2`.

Sources:

- <https://huggingface.co/Qwen/Qwen3.5-4B>
- <https://huggingface.co/unsloth/Qwen3.5-4B-GGUF>

### Challenger

Benchmark one credible roughly 3B challenger rather than assuming Qwen wins. Ministral 3 3B is a reasonable candidate; Phi-4-mini is 3.8B and may be too tight but is reasoning-oriented. Do not bundle several large local models simultaneously without evidence.

## 9. Local inference runtime findings

Preferred backend remains `llama.cpp`/GGUF, but use a persistent `llama-server` process rather than launching the CLI once per task.

Important upstream findings:

- Qwen3.5 thinking-disable flags have behaved inconsistently in some `llama-cli` builds.
- Reports indicate `llama-server` applies the template setting more reliably after fixes.
- Pin and record a tested llama.cpp commit; inspect raw output to prove thinking is disabled when intended.
- Built-in Qwen3.5 MTP/speculative decoding support has been incomplete/changing. Do not make the submission depend on it.
- Grammar/JSON enforcement can interact badly with thinking mode. Test the exact pinned build.
- llama-server supports loading LoRA adapters and controlling adapter scales, which makes category adapters technically possible later.

Sources:

- <https://github.com/ggml-org/llama.cpp/issues/20409>
- <https://github.com/ggml-org/llama.cpp/issues/20039>
- <https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md>
- <https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md>

Initial runtime policy:

- One persistent local worker/server.
- Two CPU threads, benchmark batch/thread settings rather than assuming.
- Small context, likely 2K-8K based on observed prompts, to constrain KV memory.
- Strict category-specific output caps.
- Internal deadline around 480-540 seconds with a final-output reserve.
- Atomic output writing and per-task exception shielding.

## 10. Solver-augmented local paths

Do not force a small model to perform arithmetic or exhaustive deduction entirely in free-form text.

### Math

Preferred path:

```text
prompt -> local formalization into variables/equations -> safe symbolic solver -> concise natural-language answer
```

Use direct deterministic parsers for known safe patterns. For broader word problems, make the model emit a constrained declarative representation, not arbitrary executable Python. Validate the representation and units.

Research: <https://arxiv.org/abs/2304.09102>

### Logic

Preferred path:

```text
prompt -> entities/domains/constraints/query -> finite-domain enumeration or Z3 -> answer
```

Feed syntax/solver errors back for at most one bounded local repair pass. Logic-LM reported substantial gains by combining formalization, symbolic inference, and solver-error refinement.

Research: <https://arxiv.org/abs/2305.12295>

### Code

- Strip fences and normalize output.
- Compile Python safely.
- Extract explicit examples/tests from the prompt where possible.
- Run generated code in a resource-limited subprocess with a strict timeout and restricted imports/environment.
- Use compiler/test failure as objective evidence and permit one bounded repair pass.
- Do not execute arbitrary generated code directly in the main process.

### Structured categories

- Sentiment: validate label vocabulary and ensure a short justification when requested.
- NER: validate entity/type structure and coverage; classical regex/gazetteer paths may solve obvious dates, emails, URLs, and common suffix patterns.
- Summarization: objectively check sentence/word/bullet constraints, but semantic coverage still needs model judgment.

## 11. Correctness estimation and calibration

Do not trust a generated `CONFIDENCE: high` field by itself.

Candidate risk features:

- Task category and prompt length
- Strict formatting/constraint count
- Local average, minimum, and answer-token log probability
- Entropy/margin for constrained labels
- Agreement between normalized local samples
- Compiler, solver, schema, sentence-count, and unit checks
- Retrieval hit strength
- Refusal/hedging/truncation/repetition markers
- Answer length and stop reason
- Empirical category/model/quant error prior

Train a tiny post-hoc correctness forecaster on `(prompt features, local answer features, validator outcomes) -> correct/incorrect`, then calibrate using held-out data. Prefer simple logistic regression or gradient boosting plus isotonic/Platt calibration before adding a transformer router.

Use category-wise/Mondrian conformal thresholds only if the calibration set is sufficiently representative. Evaluate selective accuracy, coverage, AUROC/AUPRC, expected calibration error, and whole-batch pass probability.

Semantic entropy research finds multiple-sample semantic disagreement useful, but 5-10 full samples per task may exceed the CPU deadline. Use adaptive sampling:

1. One answer for clearly safe tasks.
2. A second answer for uncertain tasks.
3. Stop when normalized final answers agree.
4. Generate a third only on disagreement and only when time remains.

Normalize numbers, labels, entity sets, and code ASTs rather than comparing raw wording where possible.

Research:

- Semantic uncertainty: <https://arxiv.org/abs/2302.09664>
- Conformal abstention: <https://arxiv.org/abs/2502.06884>

## 12. Fine-tuning strategy

Fine-tuning is optional and comes after strong base-model measurements.

Avoid a generic 1,500-3,000 example SFT dump as the first move. Prefer **counterexample-guided, verifier-backed distillation**:

1. Build a broad train/dev/stress distribution across all eight categories.
2. Run the exact base model/quant/prompt stack.
3. Mine actual failures and low-confidence disagreements.
4. Ask a strong teacher for correct final answers and useful rationales/formalizations on those failures.
5. Mechanically verify math, logic, and code examples wherever possible.
6. Filter ambiguous or unverifiable teacher samples.
7. Mix hard counterexamples with a replay sample of easy/core tasks to avoid catastrophic forgetting.
8. Keep a blind calibration/test set never used for SFT, prompt tuning, or threshold selection.

Useful multi-task prefixes:

```text
FINAL      -> concise final answer only
FORMALIZE  -> equations/constraints/testable intermediate representation
RATIONALE  -> teacher rationale used as auxiliary training signal
ESCALATE   -> abstain when empirical evidence says this model family is unreliable
```

At inference, request `FINAL` or `FORMALIZE`; do not pay local runtime for verbose rationales unless they demonstrably help.

Research-backed directions:

- Distilling Step-by-Step uses rationale generation as an auxiliary training task to improve small-model data efficiency: <https://research.google/blog/distilling-step-by-step-outperforming-larger-language-models-with-less-training-data-and-smaller-model-sizes/>
- R-Tuning trains refusal awareness from the model's known/unknown boundary: <https://arxiv.org/abs/2311.09677>

For TokenHawk, `ESCALATE` labels must be based on empirical model failures, not subjective easy/hard labels. A separate calibrated correctness forecaster may still outperform generative abstention.

Potential later experiment: one multi-task LoRA versus two small category adapters (reasoning/code and language/extraction). llama-server can switch adapter scales, but adapter complexity is justified only by held-out gains.

## 13. Offline factual retrieval option

Local RAG is explicitly within the problem's enterprise/local-model framing and local tokens are free.

Current Kiwix options fit comfortably inside the 10 GB image:

- English Wikipedia `top` mini, June 2026: about 316 MB.
- Simple English Wikipedia all-mini, June 2026: about 450 MB.
- Mini archives contain article introductions and infoboxes.

Sources:

- <https://lb.download.kiwix.org/zim/wikipedia/>
- <https://get.kiwix.org/en/faq-items/what-do-mini-nopic-and-maxi-mean-in-the-wikipedia-zim-files/>

Possible path:

```text
factual prompt -> title/full-text retrieval -> top intros/infobox -> local grounded answer
```

This could reduce small-model factual hallucination at zero Fireworks tokens. It is lower priority until evaluation shows factual failures justify the extra 300-450 MB, libzim/Xapian dependencies, and retrieval complexity.

## 14. Evaluation program

Do not build against only the eight public practice prompts.

Create reproducible train/dev/stress batches with whole-batch size 19 and balanced/randomized category mixes. Include:

- Straightforward, medium, hard, ambiguous, adversarial, and strict-format variants
- Multiple phrasings of the same capability without copying public practice prompts verbatim
- Long inputs where remote prompt cost matters
- Code with executable hidden-style tests
- Math/logic with mechanically generated truth
- Summaries with objective length/format checks plus semantic rubrics

Record per task:

```text
task_id
category
prompt length / estimated remote tokens
deterministic path and result
local model / quant / prompt / sampling mode
local answer(s), logprobs, runtime, peak RSS
validator evidence
predicted correctness probability
selected action and reason
remote model / parameters / usage / latency
final answer
objective or judged correctness
```

Primary metrics:

- Accuracy and pass rate over complete 19-task batches
- Probability of at least 16 correct
- Fireworks prompt, completion, reasoning, and total tokens
- Selective local accuracy versus local coverage
- Silent local error rate
- Category-level accuracy
- Calibration error
- Runtime and peak memory under 2 vCPU/4 GB
- Docker cold-start and model warm-up time

The benchmark matrix must include:

1. `batch_remote`: one remote call for all tasks
2. `remote_safe`: reliable remote baseline
3. Qwen3.5-2B candidate quants
4. Qwen3.5-4B 3-bit/4-bit candidates that fit
5. One roughly 3B challenger
6. Direct local versus solver-augmented local
7. Local-only
8. Fixed-threshold hybrid versus calibrated gate-aware hybrid
9. Remote solve-from-scratch versus verify-and-repair

## 15. Build modes and likely repository shape

Likely runtime modes, names still provisional:

```text
TOKENHAWK_MODE=batch_remote
TOKENHAWK_MODE=remote_safe
TOKENHAWK_MODE=local_only
TOKENHAWK_MODE=local_first
TOKENHAWK_MODE=gate_aware
```

Planned tuning variables:

```text
PASS_RATE=0.80                  # default inferred rate; evaluate final assumptions
PASS_K=                        # optional explicit override; empty means derive from rate
PASS_PROB_TARGET=0.90          # calibrate; raise when estimates are noisy
MAX_REMOTE_TOKENS=             # optional hard budget
REMOTE_BATCH_MODE=selected     # none | selected | verify_repair | all
TOKENHAWK_MODE=gate_aware
```

`len(tasks)` is authoritative. Do not introduce an `N_TASKS` configuration that can disagree with input.

Do not create architectural sprawl before the measurement harness. A lean likely shape:

```text
app/
  main.py
  config.py
  io.py
  classify.py
  deterministic.py
  formalize.py
  validators.py
  local_client.py
  remote_client.py
  calibrate.py
  optimizer.py
  router.py
  telemetry.py
tests/
eval/
scripts/
models/
Dockerfile
requirements.txt
.dockerignore
README.md
```

The local model file may be excluded from Git but must be baked into the final image at build time. Never download weights during judged runtime.

## 16. Immediate sequence when work resumes

The next move is not broad production scaffolding or fine-tuning. It is a thin measurement spine:

1. Implement the exact `/input` -> `/output` contract and atomic output writer.
2. Encode the retired organizer cases as regression fixtures and build mechanically generated math/logic/code/format families with train/dev/blind family separation.
3. Implement the answer-contract compiler, schema/format validators, telemetry, and variable-size whole-batch scorer.
4. Benchmark a compact `batch_remote` accuracy/token upper-bound baseline using injected configuration.
5. Benchmark zero-call Qwen3.5-2B versus Qwen3.5-4B Q3 under enforced 2 vCPU/4 GB, measuring whole-batch pass rate rather than only average task accuracy.
6. Add deterministic, solver-augmented, and verifier-backed paths; rerun blind whole-batch evaluation.
7. Choose the simplest strategy supported by evidence: zero-call if it clears with a strong margin, otherwise local plus one selected rescue batch, otherwise compact remote batching.
8. Only for a genuinely hybrid winner, calibrate residual risks and compare a simple conservative policy with the gate-aware optimizer.
9. Fine-tune only if held-out failure analysis shows a clear, fixable gap after prompting, verification, and model/quant selection.
10. Build and smoke-test `linux/amd64` Docker, publish a public immutable image, submit, and iterate sparingly from leaderboard evidence.

Execution update on 2026-07-12:

- The authoritative gated protocol is `docs/EXPERIMENT_PLAN.md`.
- Exactly eight experiment families are planned.
- Development Fireworks usage is capped at 48 calls and 100,000 provider-reported total tokens; unused budget is not a target.
- Two organizer submissions are planned: an internally qualified RC1 infrastructure canary and the locked final image. One additional retry is permitted only for a locally reproduced infrastructure/packaging defect.
- The organizer leaderboard is not used as an architecture oracle; final hidden tasks refresh and current infrastructure/queue behavior are unreliable.
- The strict runtime I/O spine, batch-provider interface, atomic writer, deadline reserve, privacy-safe telemetry, and development budget ledger are implemented and tested.
- The retired regression/evaluation foundation is implemented. E1 remains open until family-separated generation covers all eight categories and a separate calibration split.
- Live Fireworks development experiments are active; every measured call is recorded in the ignored append-only ledger. No organizer submission has been spent yet.

Operational inputs that may be needed from the user later:

- Exact current submission deadline from the authenticated Event Schedule
- Development Fireworks key/base URL and actual allowed-model list, supplied securely via environment rather than chat/repo
- Docker/registry choice and authentication state
- GitHub repository/owner target
- Whether AMD cloud/GPU access is available for optional LoRA training

## 17. Organizer FAQ update and retired validation set

The organizers published a judging FAQ/self-check update on 2026-07-11. Treat it as an evaluation specification update:

- The live leaderboard may lag, and some failures can be infrastructure-related.
- Repeated resubmission does not move an entry up the queue and only adds load.
- Exact judge prompts and hidden cases remain private.
- Stable criteria are correctness, required format, reliability, runtime, and track-specific quality.
- The public examples below are retired scoring cases, not final questions.
- Final judging uses a separate hidden set with the same format, difficulty, and scoring principles.
- Passing the retired examples is necessary regression coverage, not evidence that the final set is solved.

Retired Track 1 cases and their judge-visible requirements:

1. `T01 factual_knowledge`: RGB primaries are red, green, blue; displays emit light and use additive mixing, unlike pigment-oriented subtractive RYB.
2. `T01b factual_knowledge`: deep learning is a subset of machine learning; traditional ML often relies on engineered features, while multilayer neural networks can learn representations from raw data.
3. `T01c factual_knowledge`: RAM is fast, volatile working memory for active data/programs; ROM is non-volatile storage for firmware/BIOS.
4. `T02 mathematical_reasoning`: `2400 - 37% + 800 - 640 = 1672`, with the operations applied in sequence.
5. `T02b mathematical_reasoning`: 30 cookies require `0.75 * 30/12 = 1.875` cups; at `$2.40/cup`, cost is `$4.50`.
6. `T03 sentiment_classification`: for late/damaged delivery followed by a working item and fast resolution, `Mixed`, `Neutral`, or `Positive` may pass only if the one-sentence reason acknowledges both negative and positive evidence. `Negative` fails. Because the prompt's stated label set omits `Mixed`, `Neutral` is the safest compliant label.
7. `T03b sentiment_classification`: same balanced-justification rule for damaged/missing packaging materials but a flawless, fast-to-set-up device; `Neutral` is again safest under the prompt's three-label contract.
8. `T04 text_summarization`: exactly two sentences covering both healthcare-ML opportunities and interpretability/privacy/liability/bias/regulatory challenges.
9. `T04b text_summarization`: exactly three bullet points, each no longer than 15 words, respectively covering benefits, challenges, and organizational response.
10. `T05 named_entity_recognition`: extract all five entities with correct types: Sundar Pichai/PERSON, March 15 2023/DATE, Google/ORGANIZATION, Zurich/LOCATION, ETH Zurich/ORGANIZATION.

What these cases change strategically:

- Factual knowledge appears to emphasize concise conceptual explanations rather than obscure recall; offline RAG is lower priority than model quality and answer coverage.
- Math is currently friendly to deterministic arithmetic/formalization and mechanical verification.
- Sentiment grading rewards evidence coverage and instruction compliance more than a brittle single-label ontology.
- Summarization has hard, mechanically checkable surface constraints. Generate, validate, and repair sentence/bullet/word counts locally.
- NER requires recall of every entity and must preserve nested/overlapping surface forms such as `Zurich` and `ETH Zurich`.
- The published excerpt does not expose retired cases for debugging, logic, or code generation; do not narrow the system to these five visible categories.
- Judge answers can accept semantic alternatives. Validators should enforce objective constraints without overconstraining wording.

Add these exact retired cases to the evaluation bank as regression tests, but never add prompt fingerprints or answer lookups to runtime routing.

Organizer self-check before saving a submission:

- Pull the exact image tag from a clean environment.
- Run without local files or manual setup.
- Confirm every input task ID has an answer.
- Validate output JSON and schema.
- Confirm exit code 0 and runtime below 10 minutes.
- Ensure the repository and image tag are public and accessible.

## 18. Docker image and submission runbook

There are two related deliverables:

1. **Evaluator image:** a public, immutable, `linux/amd64` Docker image reference for the Track 1 harness.
2. **Lablab project entry:** project metadata plus a public GitHub repository/README and any required presentation/demo fields shown in the authenticated submission flow.

Local machine check on 2026-07-11:

- Docker client `29.4.0` is installed on `darwin/arm64`.
- Docker Buildx `v0.33.0-desktop.1` is installed.
- The selected context is `desktop-linux`, but the Docker daemon was not running during the check. Start Docker Desktop before building/testing; no installation is currently needed.

Use an immutable tag such as `ghcr.io/<owner>/tokenhawk:final-<git-sha>` rather than relying only on `latest`. Do not overwrite the tag after validation. Record its digest.

On Apple Silicon, build and push the required architecture with Buildx:

```bash
docker buildx build \
  --platform linux/amd64 \
  -t ghcr.io/<owner>/tokenhawk:final-<git-sha> \
  --push .
```

Make the GHCR package public, then verify the remote manifest and pull the exact tag:

```bash
docker buildx imagetools inspect ghcr.io/<owner>/tokenhawk:final-<git-sha>
docker pull --platform linux/amd64 ghcr.io/<owner>/tokenhawk:final-<git-sha>
```

Run the pulled image under the judging limits, mounting only the official directories and injecting environment variables:

```bash
docker run --rm \
  --platform linux/amd64 \
  --cpus=2 \
  --memory=4g \
  -v "$PWD/input:/input:ro" \
  -v "$PWD/output:/output" \
  -e FIREWORKS_API_KEY \
  -e FIREWORKS_BASE_URL \
  -e ALLOWED_MODELS \
  ghcr.io/<owner>/tokenhawk:final-<git-sha>
```

Validate results locally:

```bash
jq -e 'type == "array" and all(.[]; has("task_id") and has("answer"))' output/results.json
jq -e --slurpfile tasks input/tasks.json 'length == ($tasks[0] | length)' output/results.json
```

Also compare the exact input/output task-ID sets, check for duplicate IDs and blank answers, time the full cold run, and test with a missing/failed remote call. The runtime should keep enough reserve below 10 minutes for registry/cold-start variance.

Submit the registry reference in image form only, for example:

```text
ghcr.io/<owner>/tokenhawk:final-<git-sha>
```

Do not prefix it with `https://`; include the explicit tag. A missing public permission or `linux/amd64` manifest can produce `PULL_ERROR`/runtime failures.

The official event page currently also asks for a public GitHub repository with setup/usage documentation and standard project submission fields. The authenticated Event Schedule/submission form is the source of truth for the exact deadline and which saved image is considered final. Before the deadline, save the already-validated immutable tag once and avoid queue-chasing resubmissions.

Official pages:

- Event/submission requirements: <https://lablab.ai/ai-hackathons/amd-developer-hackathon-act-ii?enroll=true>
- Track 1 submission/leaderboard surface: <https://lablab.ai/ai-hackathons/amd-developer-hackathon-act-ii/live>

## 19. Track 2 boundary

Track 2 video captioning is explicitly separate and deferred until Track 1 has a credible submission.

If time remains, the user's preference is to use Gemma meaningfully in Track 2. Re-open Track 2 rules and current Gemma availability at that time; do not reuse Track 1 assumptions. Do not add Track 2 dependencies, media tooling, or presentation work to the Track 1 runtime image.

## 20. Current decision ledger

Decided:

- Track 1 is primary.
- Foundational context is understood by the primary agent.
- No architecture/model is final without evaluation.
- Current leaderboard evidence implies 16/19; runtime task count and final-hidden gate must remain configurable/dynamic.
- Verification-first routing is the foundation; global gate-aware optimization is deferred until residual risks are empirically calibrated.
- One-call batching is a mandatory baseline.
- HawkIR is a per-category, output-side typed-wire experiment; direct compact remote solving plus deterministic rendering is its fair baseline.
- Verify-and-patch is not assumed token-efficient because candidate answers add scored prompt tokens.
- MiniMax M3 and Kimi K2.7 are the robust serverless remote candidates.
- Gemma support is later/pluggable, not a normal Track 1 dependency.
- Solver-backed verification is preferred where correctness can be made objective.
- Fine-tuning, if used, will be failure-driven and evaluated on blind held-out data.
- Track 2 remains isolated.
- Qwen3.5-4B UD-Q3_K_XL is rejected for this container: it reached 99.75% of the 4 GiB limit after one 2K-context request and also failed the factual probe.
- Qwen3.5-2B Q5_K_M is retained only for locally generated code. NER, sentiment HawkIR, factual, and summarization were rejected after held-out or transfer failures.
- The production local-code prompt must request a minimal implementation and forbid invented checks/exceptions; on the exact amd64 image this changed the four-family executable stress result from 3/4 in 99.3 seconds to 4/4 in 37.0 seconds.
- The current hybrid sends no task IDs to the remote model in indexed mode and never compresses unique task content lossily. Typed HawkIR remains category-gated and is not the production default until Fireworks measurements support it.
- The live protocol comparison is now decisive: one indexed MiniMax M3 batch used 831 tokens and reached 9/12 on the deliberately literal semantic proxy, versus 1,005 tokens and 3/12 for the natural object protocol. Typed HawkIR used 1,931 tokens, made four calls, and suffered two parser/render failures, so it is rejected for production.
- MiniMax M3 answer-only mode is selected by the final model-name suffix while preserving the exact injected allowlist value. The explicit `reasoning_effort="none"` request was accepted live; the omitted-control probe exhausted its short output cap in reasoning.
- Kimi K2.7 Code is not the routine code route: on the same four executable code tasks, both models scored 4/4, while Kimi used 622 tokens and MiniMax used 492. Kimi remains only a possible emergency option.
- The final candidate's `linux/amd64` 19-task rehearsal under 2 CPU / 4 GiB completed in 2.8 seconds, returned every task with no fallback, and used one 1,173-token remote call including three code tasks. Manual rubric audit judged 19/19 correct; all executable code rubrics passed.
- The NER rule was tested on all 20 calibration cases at 20/20 strict accuracy. Retired sentiment cases passed 2/2 strictly, and the difficult retired three-bullet summary passed every content and format check in two consecutive calls.
- Failure-driven stress remediation added certified tail-chunk/nearest-zero/interleave debug solvers, three finite logic families, conservative named Forum/Conference/Summit completion, certified inclusive-adjacency interval repair, strict summary prompt compilation, and zero-scored local/deterministic summary surface repair.
- A measured second MiniMax summary-repair call is rejected: it cost 1,114 additional tokens and fixed only one of three strict outputs. Fireworks remains a one-call residue solver.
- An exact offline smoke test caught an uncertified local `second_largest` semantic error, so ordinary code generation now routes through the primary MiniMax batch. A one-task MiniMax code response used a correct raw Python fence rather than the requested array; the decoder now accepts only a complete unambiguous Python fence/plain answer when exactly one task exists, while multi-task and malformed-JSON paths remain strict.
- A broader comparison/summary completeness instruction is rejected: it raised the 24-task call from 2,101 to 2,261 tokens, did not recover the omitted summary risk, and introduced a double-counting math error. The compact pre-change indexed prompt is frozen.

Open before submission:

- Public registry namespace/authentication and immutable tag.
- Clean pull plus exact-image mounted I/O rehearsal.
- Final organizer form save/submit confirmation.

Rejected as unsupported defaults:

- Blindly declaring Qwen3.5-2B final
- Trusting model-written confidence labels
- Fine-tuning generic synthetic data before base benchmarking
- Calling every task remotely
- Calling Gemma serverless without an available deployment
- Unconditionally sending `reasoning_effort="none"`
- Depending on unstable MTP/speculative support
- Treating exotic glyphs or a universal semantic input language as inherently token-efficient
- Comparing patches against verbose regeneration instead of direct compact answers
- Overfitting public practice or suspected hidden tasks

## 21. Current implementation and measured state (2026-07-13)

Implemented and tested:

- Strict input/output schema, duplicate-field rejection, complete task-ID coverage, atomic result writes, a 45-second deadline reserve, secret-safe telemetry, and bounded failure fallbacks.
- A conservative classifier and answer-contract parser for labels, sentence/bullet/numbered counts, word limits, NER types, and Python signatures.
- Certified deterministic paths for recognized multi-step arithmetic, bounded finite-domain logic, and exact AST-level debug repairs. On `dev-v1`, these cover 60/160 tasks: 20/20 math, 20/20 logic, and 20/20 debugging.
- Fireworks client enforcement of the injected base URL and exact runtime allowlist, with provider-reported `total_tokens` used for accounting and retries limited to explicit safe transient statuses.
- Three remote protocols: compact natural object answers, lossless indexed arrays whose real task IDs remain local, and category-specific typed HawkIR kernels with deterministic rendering.
- A hard development ledger capped at 48 calls and 100,000 provider-reported total tokens. It currently records 44 known calls and 35,486 provider-reported tokens; no organizer submission has been spent yet.
- Balanced remote sampling by category, including semantic-residue samples, so a limited experiment cannot accidentally select one contiguous category from a family-ordered bank.
- An isolated exact Poisson-binomial gate optimizer for up to 19 tasks plus a bounded fallback. It is deliberately not active in production until local/remote probabilities and token costs are calibrated.

Local model frontier:

- `Qwen3.5-4B-UD-Q3_K_XL.gguf` is rejected for memory risk and failed factual behavior.
- `Qwen3.5-2B-Q5_K_M.gguf` is selected only for code generation. Native cgroup measurements were 2.859 GiB steady and 3.583 GiB after 100 requests.
- The exact `linux/amd64` hybrid stress image answered four different code specifications in 36.963 seconds under `--cpus=2 --memory=4g`; all four executable suites passed, the container exited 0, and it was not OOM-killed.
- NER (`20/20 dev`, `0/20 cal`), typed sentiment HawkIR (`20/20 dev`, `6/20 cal`), factual (`0/4 dev` plus a failed probe), and summarization (`1/4 dev`) are explicitly untrusted and go remote.

Docker state:

- The core stdlib-only image is approximately 43.4 MB.
- The hybrid image is `linux/amd64`, has the correct `python3 -m app.main` entrypoint, and is 1,730,372,696 bytes uncompressed.
- It embeds the verified 1,435,238,656-byte Qwen model and a pinned llama.cpp image at digest `sha256:84d3d48839dc645bd85affa2738f447179fbda4e356c5b40942cf2a9463fe779`.
- A combined exact-image smoke test (certified math, logic, debug, plus one remote code task) produced 4/4 schema-valid answers in 1.9 seconds and 283 provider tokens; the code passed independent executable cases.

Frozen production architecture:

```text
input batch
  -> certified deterministic math / logic / debug
  -> one indexed MiniMax M3 call for all unresolved tasks, including code
  -> conservative NER and summary repair with local code only
  -> validate, merge, atomically write every task ID
```

Next decisive step:

1. Freeze source and build the final `linux/amd64` image once.
2. Push it to a public registry using an immutable tag.
3. Pull that tag cleanly and run it with only `/input`, `/output`, and injected environment variables.
4. Validate JSON, exact task-ID coverage, exit 0, runtime, architecture, and public pull access.
5. Submit that exact image reference. Do not resume prompt/model experimentation unless packaging exposes a hard failure.
