#!/usr/bin/env python3
"""Starter skeleton for task-tracker-cli."""

import argparse
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tasks", description="JSON-backed CLI task tracker")
    parser.add_argument("--db", default="tasks.json", help="Path to JSON task database")
    parser.parse_args(argv)
    print("Not implemented yet", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
