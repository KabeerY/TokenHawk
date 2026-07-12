"""Securely create the ignored development Fireworks environment file."""

from __future__ import annotations

import argparse
import getpass
import os
from pathlib import Path
import shlex
import tempfile
from urllib.parse import urlsplit


def _validate(
    api_key: str, base_url: str, models: tuple[str, ...]
) -> tuple[str, str, tuple[str, ...]]:
    if not api_key or api_key != api_key.strip() or any(
        character in api_key for character in "\r\n\x00"
    ):
        raise ValueError("invalid API key")
    parsed = urlsplit(base_url)
    if (
        base_url != base_url.strip()
        or parsed.scheme != "https"
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("base URL must be a plain HTTPS URL")
    if not models or len(models) != len(set(models)):
        raise ValueError("models must be non-empty and unique")
    if any(
        not model
        or model != model.strip()
        or "," in model
        or any(character in model for character in "\r\n\x00")
        for model in models
    ):
        raise ValueError("invalid model ID")
    return api_key, base_url, models


def write_env_file(
    path: Path,
    *,
    api_key: str,
    base_url: str,
    models: tuple[str, ...],
) -> None:
    api_key, base_url, models = _validate(api_key, base_url, models)
    destination = path.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(
        (
            f"FIREWORKS_API_KEY={shlex.quote(api_key)}",
            f"FIREWORKS_BASE_URL={shlex.quote(base_url)}",
            f"ALLOWED_MODELS={shlex.quote(','.join(models))}",
            "",
        )
    )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        os.chmod(destination, 0o600)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--output", type=Path, default=Path(".env.local"))
    args = parser.parse_args()
    api_key = getpass.getpass("Paste Fireworks API key (hidden), then press Enter: ")
    try:
        write_env_file(
            args.output,
            api_key=api_key,
            base_url=args.base_url,
            models=tuple(args.model),
        )
    finally:
        api_key = ""
    print(f"Saved secure environment to {args.output} (key hidden).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
