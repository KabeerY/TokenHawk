# TokenHawk

TokenHawk is a verification-first, token-efficient general-purpose agent for AMD Developer Hackathon ACT II, Track 1.

The submitted container reads `/input/tasks.json`, writes `/output/results.json`, and uses only runtime-injected Fireworks configuration. Local inference, deterministic solvers, and validators are used to minimize scored remote tokens while preserving a strong margin above the accuracy gate.

## Development status

The complete hybrid path runs in a `linux/amd64` image under the judge's 2 CPU / 4 GiB limits. Certified deterministic paths handle recognized math, logic, and debugging tasks; one lossless indexed MiniMax M3 batch solves the remaining residue, including ordinary code generation. A failure-driven v3 LoRA is enabled only for measured sentiment tasks; ambiguous labels or incoherent evidence fail closed to MiniMax. The base Qwen3.5-2B Q5 model remains available for zero-scored summary-format repair. Strict summary contracts and nested named-event entities are repaired locally without another scored call.

The original frozen candidate passed all three manual rubric audits with complete schema-valid output and no fallbacks:

- Organizer retired set: 10/10, 1,205 provider tokens, 3.6 seconds.
- Representative batch: 19/19, 1,173 provider tokens, 2.8 seconds.
- Independent eight-category stress set: 22/24, 2,101 provider tokens, 5.2 seconds; this normalizes to about 1,663 tokens for 19 tasks.

The v3 sentiment challenger preserved a 20/20 calibration score and a 20/20 held-out score. Its exact `linux/amd64` image passed all 10 retired organizer tasks manually under 2 CPU / 4 GiB while reducing the Fireworks residue from 1,205 to 1,003 provider tokens. The previously submitted organizer image independently scored 89.5% (17/19) at 2,651 tokens; that immutable rollback tag remains available.

The local literal phrase matcher intentionally under-scores valid paraphrases, so final audits use its objective format/code checks plus manual semantic review. The client selects M3 only from the injected allowlist, sends that exact injected model ID through the injected base URL, and disables M3 reasoning only after live endpoint compatibility measurement.

## Submitted image

The immutable public v3 challenger image is:

```text
docker.io/kabeer02/tokenhawk:final-v3-84c9ddda
```

Rollback image: `docker.io/kabeer02/tokenhawk:final-7c22f88`.

It has a public `linux/amd64` manifest and can be pulled without Docker Hub
credentials:

```bash
docker pull --platform linux/amd64 \
  docker.io/kabeer02/tokenhawk:final-v3-84c9ddda
```

The image contains the runtime and local model required for evaluation. At
startup it reads `/input/tasks.json`; before exiting successfully it writes
`/output/results.json`. Fireworks credentials, the proxy base URL, and allowed
model IDs are supplied only through the organizer-injected environment.

## Local test

```bash
python3 -m pytest
```

The suite currently contains 309 deterministic tests. No Fireworks credentials
are needed for it.

Docker smoke testing uses the same resource envelope as judging:

```bash
docker buildx build --platform linux/amd64 -f Dockerfile.lora-v3 \
  -t tokenhawk:lora-v3 --load .
docker run --rm --platform linux/amd64 --cpus=2 --memory=4g \
  -v "$PWD/input:/input:ro" \
  -v "$PWD/output:/output" \
  -e FIREWORKS_API_KEY \
  -e FIREWORKS_BASE_URL \
  -e ALLOWED_MODELS \
  tokenhawk:lora-v3
```

The final image reads `FIREWORKS_API_KEY`, `FIREWORKS_BASE_URL`, and `ALLOWED_MODELS` from the environment; secrets are never committed or baked into the image.

For a development experiment, copy `.env.example` to the ignored
`.env.local`, fill it locally, and source it without printing values:

```bash
set -a
source .env.local
set +a
```

Then use `scripts/run_remote_experiment.py` with `--balanced-limit` and an
explicit `--execute`. The user-authorized append-only ledger enforces a global ceiling of 48
calls and 100,000 provider-reported total tokens. Do not use `--limit 19` on a
family-ordered bank; it would select one category instead of a representative
batch.

See `docs/EXPERIMENT_PLAN.md` for the gated experiment and submission policy once generated.
