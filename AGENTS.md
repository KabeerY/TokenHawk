# Working on TokenHawk

Run from the repository root on Python 3.11+. Start with `python3 -m scripts.demo --json`. Use `python3 -m pytest` after installing `requirements-dev.txt`. Neither requires model assets or credentials.

- The public contract is an ordered JSON batch. Preserve input IDs, duplicate rejection, explicit fallback accounting and atomic writes. See [architecture](docs/ARCHITECTURE.md).
- Keep the runtime in `app/` independent of training, evaluation fixtures and private reports. Solver changes should include an accepted example and a nearby case that must abstain.
- Never use leaderboard examples as an answer lookup. Keep development rubrics, manual review and organizer observations separate in [research notes](docs/RESEARCH.md).
- `scripts.compare_runs` recomputes totals from saved counts. Live experiments and `app.main` with credentials can spend tokens. Use the offline demo unless a live run is explicitly requested.
- Keep secrets, GGUF files, notebooks with private outputs, generated datasets and full logs out of Git. Preserve submitted image tags and sealed manifests. Version new experiments separately.
