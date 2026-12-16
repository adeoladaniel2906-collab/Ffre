"""Command-line entry point for ORACLE."""

from __future__ import annotations

import argparse
import json
import sys

from oracle import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oracle",
        description="Observation-grounded world modeling and predictive simulation.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("doctor", help="Check the core installation")
    inspect_parser = subparsers.add_parser("inspect", help="Validate a world-state JSON document")
    inspect_parser.add_argument("file", help="Path to a world-state JSON document")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "doctor":
        print(json.dumps({"status": "ok", "version": __version__, "core": "available"}, indent=2))
        return 0

    if args.command == "inspect":
        try:
            with open(args.file, encoding="utf-8") as stream:
                document = json.load(stream)
            if not isinstance(document, dict):
                raise TypeError("Top-level JSON value must be an object")
            required = {"timestamp_s", "objects"}
            missing = required.difference(document)
            if missing:
                raise ValueError(f"Missing required fields: {', '.join(sorted(missing))}")
            if not isinstance(document["objects"], list):
                raise TypeError("'objects' must be a JSON array")
            print(json.dumps({
                "status": "parsed",
                "timestamp_s": document["timestamp_s"],
                "object_count": len(document["objects"]),
            }, indent=2))
            return 0
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            print(f"oracle: {exc}", file=sys.stderr)
            return 2

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
