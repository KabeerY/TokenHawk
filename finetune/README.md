# Qwen3.5-2B · LoRA pilot

**Question.** Could a small CPU model earn a larger share of the hybrid batch by learning narrow answer formats? The first pilot missed its promotion checks. A later v3 adapter was used for sentiment only. It is a different artifact.

## Rebuild the pilot data

From the repository root, with Python 3.11+ and no GPU:

```bash
python3 -m finetune.generate_dataset --output-dir artifacts/pilot
```

This writes train, development and calibration JSONL files and a manifest. The [reference hashes](pilot-manifest.json) were regenerated from the preserved generator with seed `20260713`. The [rebuild test](../tests/test_research.py) compares bytes, counts and SHA-256 values. They establish reproducibility of this generator, not the identity of an upload to a past notebook.

| Synthetic task | Train | Dev | Calibration | Target checks |
| --- | ---: | ---: | ---: | --- |
| Named entities | 160 | 48 | 48 | Typed source spans |
| Sentiment | 160 | 48 | 48 | Label and evidence |
| Summary repair | 64 | 16 | 16 | Content and formatting constraints |
| Code generation | 96 | 32 | 32 | Signature, examples and edge cases |
| **Total** | **480** | **144** | **144** | **768** |

The [verifier](verification.py) checks split separation and target consistency. Use `--smoke` on the generator for a separate 80-record fixture. The trainer's `--smoke` flag instead limits optimization to 30 steps.

## Training record

The [training script](train_unsloth.py) verifies the uploaded splits, masks non-response tokens and trains rank-16 LoRA on a 16-bit base. The pilot used a Tesla T4, Torch 2.8.0+cu128, Transformers 5.2.0, TRL 0.22.2 and Unsloth 2026.7.2. These are historical environment notes. GPU dependencies are separate from the runtime and CI.

```bash
# Optional, in a compatible CUDA training environment with model access
python3 -m finetune.train_unsloth --smoke \
  --train artifacts/pilot/train.jsonl --dev artifacts/pilot/dev.jsonl \
  --manifest artifacts/pilot/manifest.json \
  --output-dir outputs/pilot --gguf-dir outputs/pilot-gguf
```

The training phase took 431.9 seconds. Training loss reached 0.07849 while evaluation loss rose from 0.1156 at step 10 to 0.1282 at step 30. The bundled export encountered the optional multi-token prediction head. Converting manually with llama.cpp `--no-mtp` and then quantizing to Q5_K_M produced a loadable model. The command above does not automate that workaround.

The diagnostic subset scored 10/12 for entities, 10/12 for sentiment and 0/1 on exact summary format. Code scored at most 5/8 after crediting one implementation rejected by a narrow test harness. These small samples informed a stop decision.

## Where v3 fits

The [v3 Docker recipe](../docker/Dockerfile.lora-v3) applies a separate GGUF adapter only for sentiment. Other categories do not inherit that scale. Its checksum and limited evaluation results are in the [model manifest](../models/manifest.json). The pilot script cannot establish the exact v3 recipe. Neither adapter weights nor training outputs ship in this repository.
