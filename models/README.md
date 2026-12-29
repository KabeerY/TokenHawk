# Historical model inventory

The [manifest](manifest.json) records model sources, SHA-256 digests, sizes and selected development measurements. Its status labels describe individual selection decisions. For example, `selected_code_only` records an early Qwen experiment. The original scored hybrid routed ordinary code generation to MiniMax after a later smoke failure.

| Recipe | Local assets under `models/` | Runtime intent |
| --- | --- | --- |
| [Root](../Dockerfile) | None | Model-free batch runner |
| [Hybrid](../docker/Dockerfile.hybrid) | `Qwen3.5-2B-Q5_K_M.gguf` | Indexed Fireworks batch and optional summary repair |
| [LoRA v3](../docker/Dockerfile.lora-v3) | Same Qwen file plus `tokenhawk-v3-lora.gguf` | Add a sentiment-only local route |
| [Gemma](../docker/Dockerfile.gemma-zero) | `gemma-4-E2B_q4_0-it.gguf` | Local-only challenger |

The three specialist recipes use the repository root as their build context. For example, with the required Qwen file verified locally:

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.hybrid -t tokenhawk:hybrid-review .
```

Check applicable model terms before obtaining or redistributing assets. Filenames alone cannot establish identity. Compare `shasum -a 256 models/<filename>` with the manifest before building. No weights or adapters are published here. The [pilot](../finetune/README.md) is insufficient to reconstruct the exact v3 adapter.

These recipes build against the current source. Rebuilding one does not reproduce an immutable historical image. See [submission history](../docs/RESEARCH.md#submission-history) for the original tags and evidence boundaries.
