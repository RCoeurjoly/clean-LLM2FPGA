"""Replay fixed 1M inputs through USER1 and compare every predicted token."""

import argparse
import csv
import json
import os
import socket
import sys
from pathlib import Path

from pipeline.rtl.infer import transactions, user1


def verify(scan, cases, report):
    if not cases:
        raise ValueError("no board test inputs")
    models = ("tied", "torchao", "fp32")
    write = csv.writer(report, delimiter="\t", lineterminator="\n").writerow
    fields = ["case", "position", "input", "fpga", *models]
    write([*fields, "result", "seconds", "ack", "status"])
    matches = total = 0
    for name, case in cases.items():
        ids = case["input"]
        if any(len(case[k]) != len(ids) for k in models):
            raise ValueError(f"incomplete reference for {name}")
        # A single requested output forces the complete input history, even
        # after a mismatch. Each call resets the context at position zero.
        for i, (request, actual, elapsed, ack, status) in enumerate(
            transactions(scan, ids, 1)
        ):
            expected = [case[k][i] for k in models]
            passed = actual == case["tied"][i]
            matches += passed
            total += 1
            result = "PASS" if passed else "FAIL"
            row = [name, i + 1, request, actual, *expected, result]
            write([*row, f"{elapsed:.3f}", hex(ack), hex(status)])
            report.flush()
    return matches, total


def main(argv=None):
    parser = argparse.ArgumentParser(prog="board-verify", description=__doc__)
    parser.add_argument("--port", type=int, default=6666, help="local OpenOCD Tcl port")
    parser.add_argument(
        "--all", action="store_true", help="also run six calibration windows"
    )
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("use an OpenOCD port between 1 and 65535")
    cases = json.loads(Path(os.environ["BOARD_REFERENCE"]).read_text())
    if not args.all:
        cases = {k: cases[k] for k in ("once", "edges")}
    try:
        with socket.create_connection(("127.0.0.1", args.port), timeout=10) as conn:
            matches, total = verify(user1(conn), cases, sys.stdout)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"board-verify failed with {error}\n")
    print(f"{matches}/{total} predictions match the tied INT8 model", file=sys.stderr)
    if matches != total:
        parser.exit(1)


if __name__ == "__main__":
    main()
