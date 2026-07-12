# Local model candidates

Model weights are development/runtime assets and are intentionally ignored by Git.
Every downloaded file must be recorded in `manifest.json` with its exact byte size
and SHA-256 before it is eligible for a release image.

Evaluation order:

1. `Qwen3.5-4B-UD-Q3_K_XL.gguf` from
   `unsloth/Qwen3.5-4B-GGUF` (2,436,420,768 bytes). This was the primary
   candidate, but exact-limit testing rejected it: llama.cpp consumed 99.75% of
   the 4 GiB cgroup after one request even at a 2K context, and the first factual
   probe hallucinated the requested nearby lake.
2. `Qwen3.5-2B-Q5_K_M.gguf` from
   `unsloth/Qwen3.5-2B-GGUF` (about 1.44 GB). Download only if the 4B candidate
   misses the memory/runtime frontier or if a paired benchmark can still change the
   release decision.

The upstream post-trained checkpoints are Apache-2.0 `Qwen/Qwen3.5-4B` and
`Qwen/Qwen3.5-2B`. Vision projector files are not required for this text-only track.
The initial runtime candidate is `ggml-org/llama.cpp` release `b9637`; release images
must pin a digest or copy a verified binary rather than track `latest`.
