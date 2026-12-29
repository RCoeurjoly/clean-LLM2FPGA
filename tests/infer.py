"""Generate text on a configured YPCB through OpenOCD."""

import argparse
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager

from tokenizers import Tokenizer

BUSY = 1 << 23
REJECTED = 1 << 22


def transactions(scan, prompt, steps):
    """Yield each prediction with both USER1 replies that establish freshness."""
    count = len(prompt) + steps - 1
    if not prompt or steps < 1 or count > 32 or any(not 0 <= t < 50257 for t in prompt):
        raise ValueError("use valid GPT-2 IDs and 1 to 32 total input positions")

    def status():
        value = scan(0)
        if value >> 24 != 0xA1:
            raise RuntimeError(f"unexpected USER1 status {value:#010x}")
        return value

    # Each scan returns the response to the preceding update.
    scan(0)
    value = status()
    if value & BUSY:
        raise RuntimeError("accelerator is busy")
    token = prompt[0]
    for position in range(count):
        request = prompt[position] if position < len(prompt) else token
        started = time.monotonic()
        scan((0x10000 if position else 0x30000) | request)
        # An accepted launch latches busy with the previous length and token,
        # even on restart. A lost launch can leave a plausible idle result.
        ack = status()
        if ack != ((value & ~REJECTED) | BUSY):
            raise RuntimeError(
                f"invalid USER1 acknowledgement at position {position}, status {ack:#010x}"
            )
        deadline = started + 60
        while (value := status()) == ack:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"no prediction at position {position}")
            time.sleep(0.05)
        token = value & 0xFFFF
        if value >> 16 != 0xA100 + position + 1 or token >= 50257:
            raise RuntimeError(
                f"invalid prediction at position {position}, status {value:#010x}"
            )
        yield request, token, time.monotonic() - started, ack, value


def predictions(scan, prompt, steps):
    """Yield every input, prediction and elapsed time, including prefill."""
    for request, token, elapsed, _, _ in transactions(scan, prompt, steps):
        yield request, token, elapsed


def generate(scan, prompt, steps, *, trace=None):
    """Send successive prompt IDs and then feed the greedy result back."""
    count = len(prompt) + steps - 1
    result = list(prompt)
    for position, (request, token, elapsed) in enumerate(
        predictions(scan, prompt, steps)
    ):
        if trace is not None:
            print(
                f"{position + 1}/{count}  {request} -> {token}  {elapsed:.3f} s",
                file=trace,
                flush=True,
            )
        if position + 1 >= len(prompt):
            result.append(token)
    return result


@contextmanager
def openocd(port):
    """Reuse a local server or run OpenOCD privately on the JTAG-HS3."""
    try:
        conn = socket.create_connection(("127.0.0.1", port or 6666), timeout=10)
    except ConnectionRefusedError as error:
        if port is not None:
            raise ConnectionError(
                f"Cannot reach OpenOCD at 127.0.0.1:{port}"
            ) from error
    else:
        with conn:
            yield conn
        return

    # OpenOCD's Tcl pipe uses the same framing as its TCP server.
    command = [
        os.environ.get("BOARD_OPENOCD", "openocd"),
        "-f",
        "interface/ftdi/digilent_jtag_hs3.cfg",
        "-c",
        "transport select jtag; adapter speed 1000",
        "-f",
        "cpld/xilinx-xc7.cfg",
        "-c",
        "gdb_port disabled; telnet_port disabled; tcl_port pipe; init; log_output /dev/null",
    ]
    conn, child = socket.socketpair()
    with conn, child, subprocess.Popen(command, stdin=child, stdout=child) as server:
        child.close()
        conn.settimeout(10)
        try:
            yield conn
        finally:
            server.terminate()


def user1(conn):
    def command(text):
        conn.sendall(text.encode() + b"\x1a")
        reply = bytearray()
        while not reply.endswith(b"\x1a"):
            data = conn.recv(512)
            if not data or len(reply) > 4096:
                raise ConnectionError("invalid OpenOCD Tcl reply")
            reply.extend(data)
        return reply[:-1].decode().strip()

    def scan(value):
        return int(command(f"drscan xc7.tap 32 0x{value:08x}"), 16)

    command("irscan xc7.tap 0x09")
    if scan(0) & 0x0FFFFFFF != 0x03751093:
        raise RuntimeError("expected an XC7K480T on xc7.tap")
    command("irscan xc7.tap 0x02")
    return scan


def main(argv=None):
    parser = argparse.ArgumentParser(prog="board-infer", description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument(
        "-n", type=int, default=4, help="number of greedy output tokens"
    )
    parser.add_argument(
        "--port", type=int, help="require an existing local OpenOCD Tcl server"
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="print token IDs and elapsed time to stderr",
    )
    args = parser.parse_args(argv)
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("use an OpenOCD port between 1 and 65535")
    tokenizer = Tokenizer.from_file(os.environ["BOARD_TOKENIZER"])
    ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    try:
        with openocd(args.port) as conn:
            output = generate(
                user1(conn), ids, args.n, trace=sys.stderr if args.trace else None
            )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"board-infer failed with {error}\n")
    print(tokenizer.decode(output, skip_special_tokens=False))


if __name__ == "__main__":
    main()
