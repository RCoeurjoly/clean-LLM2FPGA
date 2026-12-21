"""Compare the configuration payload decoded by bitread with fasm2frames."""

from functools import cache
import gzip
import json
from pathlib import Path
import re
import struct
import sys


def read_frames(stream):
    for line in stream:
        if not line.startswith(".frame "):
            raise ValueError(f"expected a frame header, got {line!r}")
        address = int(line.split()[1], 16)
        payload = bytearray()
        for row in stream:
            if not row.strip():
                break
            payload.extend(bytes.fromhex(row))
        yield address, payload


def verify(assembled, decoded):
    expected = {}
    for line in assembled:
        address, data = line.split()
        address = int(address, 16)
        words = data.split(",")
        if address in expected or not 0 <= address < 2**32 or len(words) != 101:
            raise ValueError(f"invalid assembled frame {address:#x}")
        expected[address] = bytes.fromhex("".join(w.removeprefix("0x") for w in words))

    count = len(expected)
    if not any(map(any, expected.values())):
        raise ValueError("empty configuration")
    seen = set()
    for address, payload in read_frames(decoded):
        if address in seen or len(payload) != 101 * 4:
            raise ValueError(f"duplicate or truncated decoded frame {address:#x}")
        seen.add(address)
        # xc7frames2bit also fills unused part frames with zeroes.
        if payload != expected.pop(address, bytes(101 * 4)):
            raise ValueError(f"configuration differs at frame {address:#x}")
    if expected:
        raise ValueError(f"missing {len(expected)} decoded frames")
    return count, len(seen)


def lanes(words):
    """Yosys implements each 4096 x 36 ROM bank as four 4096 x 9 slices."""
    for i in range(0, len(words), 4096):
        for shift in range(0, 36, 9):
            bits = (f"{(w >> shift) & 511:09b}"[::-1] for w in words[i : i + 4096])
            yield "".join(bits).ljust(36864, "0")


def vocabulary_sites(sites, words):
    """Associate each address bank and 9-bit lane with its physical tile."""
    mapped = sum(name.startswith("model.mem_2.mem.") for name in sites)
    if mapped != 4 * ((len(words) + 4095) // 4096):
        raise ValueError("vocabulary image and mapped bank count disagree")
    images = {}
    for bank, bits in enumerate(lanes(words)):
        site = sites.get(f"model.mem_2.mem.0.{bank}")
        if not site or not site.startswith("RAMB36_") or site in images:
            raise ValueError(f"invalid placement for vocabulary slice {bank}")
        images[site] = bits
    return images


def location(feature):
    """Translate a RAMB18 INIT or INITP bit to a RAMB36 bit in address order."""
    _, half, name = feature.split(".")
    field, row, bit = re.fullmatch(r"(INITP?)_([0-9A-F]+)\[(\d+)\]", name).groups()
    i = 2 * (256 * int(row, 16) + int(bit)) + int(half[-1])
    return 9 * i + 8 if field == "INITP" else i + i // 8


def layout(db, kind):
    indices = [None] * 36864
    for line in (db / f"segbits_{kind}.block_ram.db").read_text().splitlines():
        name, pos = line.split()
        frame, bit = map(int, pos.split("_"))
        indices[location(name)] = frame * 320 + bit
    return indices


@cache
def definitions(db, kind):
    """Decode both positive and negated requirements in an X-Ray tile DB."""
    features = {}
    for line in (db / f"segbits_{kind.lower()}.db").read_text().splitlines():
        name, *positions = line.split()
        rules = []
        for pos in positions:
            frame, bit = map(int, pos.lstrip("!").split("_"))
            rules.append((frame, bit, not pos.startswith("!")))
        features[name.split(".", 1)[1]] = rules
    return features


def enabled(db, tile, frames):
    region = tile["bits"]["CLB_IO_CLK"]
    base = int(region["baseaddr"], 16)

    def bit(i, k):
        word = frames[base + i][region["offset"] + k // 32]
        return (word >> (k % 32)) & 1

    return {
        feature
        for feature, rules in definitions(db, tile["type"]).items()
        if rules and all(bit(i, k) == value for i, k, value in rules)
    }


def check_controls(config, clocks):
    if "BSCAN.JTAG_CHAIN_1" not in config:
        raise ValueError("missing USER1 configuration")
    if len(clocks) != 1 or "MMCME2_ADV.DIVCLK_DIVCLK_NO_COUNT[0]" not in clocks[0]:
        raise ValueError("expected one active MMCM with DIVCLK_DIVIDE=1")
    features = clocks[0]
    for port, count in (("CLKFBOUT", 8), ("CLKOUT0", 40)):
        prefix = f"MMCME2_ADV.{port}_CLKOUT"
        if prefix + "1_OUTPUT_ENABLE[0]" not in features or any(
            prefix + f"2_{name}[0]" in features
            for name in ("NO_COUNT", "FRAC_EN", "EDGE")
        ):
            raise ValueError(f"unexpected MMCM mode on {port}")
        for edge in ("HIGH", "LOW"):
            actual = sum(
                1 << i for i in range(6) if prefix + f"1_{edge}_TIME[{i}]" in features
            )
            if actual != count:
                raise ValueError(f"invalid {port} {edge} count {actual}")


def check_init(cell, site, bits):
    """Compare the exact placed RAMB18 or RAMB36, including parity lanes."""
    m = re.fullmatch(r"RAMB(18|36)_X\d+Y(\d+)", site)
    if not m or len(bits) != 36864 or cell["type"] != f"RAMB{m[1]}E1":
        raise ValueError(f"{cell['type']} cannot occupy {site}")
    data = "".join(bits[i : i + 8] for i in range(0, len(bits), 9))
    for field, content in (("INIT", data), ("INITP", bits[8::9])):
        if m[1] == "18":
            content = content[int(m[2]) % 2 :: 2]
        for i in range(0, len(content), 256):
            param = f"{field}_{i // 256:02X}"
            # nextpnr uses zero for unspecified initialization bits.
            expected = cell["parameters"][param].replace("x", "0")[::-1]
            if content[i : i + 256] != expected:
                raise ValueError(f"{site} {param} differs from the mapped netlist")


def check_mode(params, site, features):
    """Check active widths and clocking of the board's synchronous memories."""
    full = site.startswith("RAMB36_")
    halves = (0, 1) if full else (int(site.split("Y")[1]) % 2,)
    required = {"IN_USE", "ZINV_CLKARDCLK"}
    forbidden = {"DOA_REG", "DOB_REG"}
    if int(params.get("READ_WIDTH_B", "0"), 2):
        raise ValueError(f"unexpected second read port at {site}")
    for field in ("READ_WIDTH_A", "WRITE_WIDTH_A", "WRITE_WIDTH_B"):
        width = int(params[field], 2)
        if not width:
            continue
        if field.endswith("_B"):
            required.add("ZINV_CLKBWRCLK")
        if full:
            # The half widths alone lose the low bit of a 1- or 9-bit
            # width. Check the extra RAMB36-wide mode bit as well.
            odd = f"RAMB36.BRAM36_{field}_1"
            if (odd in features) != (width in (1, 9)):
                raise ValueError(f"{site} {field} odd-width mode differs")
            width = max(1, width // 2)
        if width == 36:
            # Simple dual port uses both sets of data lines on this half.
            direction = field.split("_")[0]
            required.update((f"SDP_{direction}_WIDTH_36", f"{direction}_WIDTH_B_18"))
            if direction == "WRITE":
                required.add("WRITE_WIDTH_A_18")
        else:
            required.add(f"{field}_{width}")
            forbidden.add(f"SDP_{field[:-2]}_36")
    for half in halves:
        prefix = f"RAMB18_Y{half}."
        active = {f.removeprefix(prefix) for f in features if f.startswith(prefix)}
        errors = (required - active) | (forbidden & active)
        if errors:
            raise ValueError(f"{site} half {half} mode differs at {sorted(errors)}")


def verify_board(db, decoded, image, netlist, placement):
    """Read the configuration frames independently of the routed FASM."""
    sites = json.loads(placement.read_text())["brams"]
    with gzip.open(netlist) as stream:
        cells = {
            name: cell
            for name, cell in json.load(stream)["modules"]["ypcb"]["cells"].items()
            if cell["type"] in ("RAMB36E1", "RAMB18E1")
        }
    if (
        not cells
        or sites.keys() != cells.keys()
        or len(set(sites.values())) != len(cells)
    ):
        raise ValueError("BRAM placement differs from the mapped netlist")
    placed = {site: cells[name] for name, site in sites.items()}
    words = [int(line, 16) for line in image.read_text().splitlines()]
    row_words, remainder = divmod(len(words), 50257)
    if remainder or row_words < 8 or row_words % 4:
        raise ValueError("truncated vocabulary")
    expected = vocabulary_sites(sites, words)
    count = len(expected)
    grid = json.loads((db / "xc7k480t/tilegrid.json").read_text())
    maps = {kind: layout(db, kind.lower()) for kind in ("BRAM_L", "BRAM_R")}
    frames = {addr: struct.unpack(">101I", data) for addr, data in read_frames(decoded)}

    config = set()
    clocks = []

    def segment(region):
        base = int(region["baseaddr"], 16)
        offset = region["offset"]
        return "".join(
            f"{word:032b}"[::-1]
            for i in range(region["frames"])
            for word in frames[base + i][offset : offset + region["words"]]
        )

    for tile in grid.values():
        if tile["type"] == "CFG_CENTER_MID":
            config = enabled(db, tile, frames)
        if tile["type"] == "CMT_TOP_R_LOWER_B":
            features = enabled(db, tile, frames)
            if "MMCME2_ADV.IN_USE" in features:
                clocks.append(features)
        if "BLOCK_RAM" not in tile["bits"]:
            continue
        mapped = placed.keys() & tile["sites"].keys()
        if not mapped:
            continue
        payload = segment(tile["bits"]["BLOCK_RAM"])
        bits = "".join(map(payload.__getitem__, maps[tile["type"]]))
        features = enabled(db, tile, frames)
        for site in mapped:
            cell = placed.pop(site)
            check_init(cell, site, bits)
            check_mode(cell["parameters"], site, features)
            if site in expected:
                if int(
                    cell["parameters"]["READ_WIDTH_A"], 2
                ) != 9 or bits != expected.pop(site):
                    raise ValueError(f"incorrect vocabulary lane at {site}")
    if placed:
        raise ValueError(f"unknown BRAM sites {sorted(placed)}")
    print(f"Verified data, parity and modes for all {len(cells)} placed BRAM cells")
    if expected:
        raise ValueError(f"{len(expected)} vocabulary slices missing")
    print(f"Verified {len(words)} vocabulary words in {count} decoded RAMB36 images")
    check_controls(config, clocks)
    print("Verified USER1 and the MMCM ratio of 16 / 80 for 10 MHz from 50 MHz")


if __name__ == "__main__":
    with open(sys.argv[1]) as assembled, open(sys.argv[2]) as decoded:
        count, total = verify(assembled, decoded)
    print(f"Verified {count} assembled frames and {total - count} zero-filled frames")
    with open(sys.argv[2]) as decoded:
        verify_board(Path(sys.argv[3]), decoded, *map(Path, sys.argv[4:]))
