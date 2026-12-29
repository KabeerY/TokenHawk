# TokenHawk research notes

[Overview](../README.md) · [Architecture](ARCHITECTURE.md) · [Reproduction guide](TESTING.md)

**Engineering decision.** The strongest evidence for saving tokens came from changing the representation of the same batch. The evidence for eliminating the cloud entirely was weaker: a perfect manual review on retired questions did not transfer to the leaderboard.

## When does local inference save cloud tokens without sacrificing accuracy?

Track 1 of AMD Developer Hackathon ACT II ranked qualifying agents by total Fireworks tokens. The runtime had 2 vCPUs, 4 GB RAM and 10 minutes for a batch. The experiments below use three different kinds of evidence. Organizer scores describe submitted images, paired development runs compare design choices, and automated tests check software behavior.

## Submission history

| Docker Hub tag under `kabeer02/tokenhawk` | Routing policy | Reported accuracy | Fireworks tokens |
| --- | --- | ---: | ---: |
| `final-7c22f88` | Deterministic solvers, indexed MiniMax M3 batch, local Qwen summary repair | 89.5% (17/19) | 2,651 |
| `final-v3-84c9ddda` | Added a local Qwen LoRA sentiment route | Unverified | Unverified |
| `final-gemma4-43ea6fe` | Deterministic solvers and local Gemma 4 E2B | 73.7% (14/19) | 0 |

The two percentages are historical leaderboard observations. The counts assume the 19-task batch size. Final judging on refreshed tasks is outside this record. The [baseline packaging record](https://github.com/KabeerY/TokenHawk/blob/cc358ee/README.md) identifies the original image. The [v3 record](https://github.com/KabeerY/TokenHawk/blob/dcf5f94/README.md) attributes 89.5% to the previous submission. The Gemma score comes from the participant's leaderboard report.

The two scored runs differed by **15.8 percentage points**. Several variables changed together, including model, solver coverage and fallback policy. We cannot isolate the effect of any one change or identify which errors a remote call would have fixed.

## What reduced remote token usage?

Run `python3 -m scripts.compare_runs` to recompute the table totals and the indexed savings. The [paired records](data/paired-runs.json) retain model IDs, input fingerprints, counts, failure stages and usage extracted from five saved reports. The script checks matching input and model for the savings calculation and counts failed calls. It does not replay model answers or regrade them.

We used identical task fingerprints within each comparison. Counts include prompt and completion tokens reported by Fireworks, including failed responses where usage was available.

### Response format

One 12-task MiniMax M3 calibration batch covered factual questions, sentiment, summaries and named entities, with three tasks per category.

| Protocol | Calls | Prompt | Completion | Total | Local rubric passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Natural language with IDs | 1 | 584 | 421 | 1,005 | 3/12 |
| Indexed array | 1 | 460 | 371 | 831 | 9/12 |
| Category-specific HawkIR | 4 | 1,094 | 837 | 1,931 | 3/12 |

The [indexed protocol](../app/protocols.py) kept task IDs locally and mapped answers back by position. It saved **174 tokens (17.3%)** relative to the ID-based call. HawkIR split the batch into four calls. One failed during rendering and another during parsing. The local rubric relies partly on phrase matching, so valid paraphrases can fail. The instructions and generated answer lengths also varied. This is one comparison of complete protocols, so the 174-token difference cannot be attributed to ID removal alone.

### Code generation

On the same four Python tasks, MiniMax M3 and Kimi K2.7 Code each passed all four executable test suites. MiniMax used 492 tokens and Kimi used 622. The hybrid retained MiniMax in the shared batch. Four examples give limited evidence about other coding tasks.

## Which work could stay local?

- **Deterministic solving.** On 160 development cases, the [solvers](../app/deterministic.py) answered 60 and abstained on 100. All 60 matched the local rubric. Coverage was 37.5%: 20 math, 20 logic and 20 debugging tasks. The [development regression](../tests/test_research.py) reruns this check. Each category uses one generated family in this split. The solvers parse arithmetic, check finite constraints and repair recognized Python syntax tree patterns.
- **CPU inference.** Qwen3.5-4B Q3 reached 99.75% of a 4 GiB memory limit in a short probe. Qwen3.5-2B Q5 reached 3.583 GiB after 100 requests. Despite passing four code stress suites after prompt tuning, it failed a separate code smoke case. The original hybrid sent ordinary code generation to MiniMax.
- **Fine-tuning.** The initial generator produced 768 verified examples split into 480 train, 144 development and 144 calibration records. A 30-step rank-16 LoRA pilot on a T4 took 431.9 seconds. Evaluation loss rose from 0.1156 at step 10 to 0.1282 at step 30. The pilot missed its acceptance criteria. The [preserved pilot code](../finetune/README.md) documents this earlier experiment. Exact v3 training provenance still needs verification.
- **Sentiment specialization.** The later [v3 configuration](../docker/Dockerfile.lora-v3) enabled the adapter for sentiment only. It passed 20/20 calibration and 20/20 held-out sentiment rubrics. On ten retired organizer prompts, the baseline and v3 both passed manual review with 1,205 and 1,003 tokens respectively. These were local evaluations.
- **Local-only inference.** The [Gemma configuration](../docker/Dockerfile.gemma-zero) made no Fireworks calls. It passed 10/10 retired examples in manual review. A 24-task stress run returned all outputs in 306 seconds without an out-of-memory kill. That run measured completion and reliability. The leaderboard result illustrates the limits of using retired examples to predict generalization.

## Verification and remaining questions

The [evaluation manifest](../eval/manifests/v1.json) records splits by task family. Cases used for debugging should be treated as development data afterward. The [model manifest](../models/manifest.json) preserves historical model measurements. Full experiment reports remain outside Git. The [test guide](TESTING.md) documents the distinction between generated task counts, rubric scores and judged batches.

The [batch optimizer](../app/optimizer.py) estimates the probability of clearing an accuracy threshold under an independence assumption. Given local and remote correctness estimates and marginal costs, it evaluates escalation subsets with a Poisson-binomial tail probability. It can search exactly for up to 19 tasks within the state budget, then falls back to a greedy heuristic. It remained experimental because the required per-task probability estimates lacked calibration. A single malformed response could also make many errors correlated.

A follow-up study could hold the model and solver versions fixed, vary only the fallback policy, and evaluate entire unseen batches. Report pass rate, total tokens, latency, peak memory and the number of answers that escalation improves or worsens.
