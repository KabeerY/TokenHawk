#!/usr/bin/env python3
"""Seal TokenHawk's versioned internal evaluation suite."""

from __future__ import annotations

import argparse
import json

from eval.seal import public_manifest, seal_evaluation_suite


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("target", nargs="?", default="artifacts/eval/v1")
    args = parser.parse_args()
    path = seal_evaluation_suite(args.target)
    print(json.dumps(public_manifest(path), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
