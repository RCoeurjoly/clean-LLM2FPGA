"""Compare the configuration payload decoded by bitread with fasm2frames."""

from functools import cache, reduce
import gzip
import json
from operator import and_, or_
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


def rom_sites(sites, name, words, width, drivers=()):
    """Reconstruct each read-only BRAM from the logical Cider image."""
    prefix = f"model.{name}.mem.0."
    kind = sites.get(prefix + "0", "").split("_")[0]
    if kind not in ("RAMB18", "RAMB36") or width not in (1, 9, 18, 36) or not words:
        raise ValueError(f"invalid ROM geometry for {name}")
    depth = int(kind[4:]) * 1024 // width
    if width == 1:
        depth = depth // 9 * 8
    if name == "mem_2":
        if (depth, width) != (4096, 9):
            raise ValueError("expected four 9-bit lanes per vocabulary word")
        packed = [f"{w:036b}"[::-1] for w in words]
    else:
        # Yosys removes columns that are constant across all addresses.
        varying = reduce(or_, words) ^ reduce(and_, words)
        for i, driver in enumerate(drivers):
            if not (varying >> i & 1) and driver != str(words[0] >> i & 1):
                raise ValueError(f"{name} constant bit {i} differs from the netlist")
        columns = [i for i in range(varying.bit_length()) if varying >> i & 1]
        packed = ["".join(str(w >> i & 1) for i in columns) for w in words]
    # High address bits select pages. Slice each physical row into ports.
    rows = ["".join(packed[i::depth]) for i in range(depth)]
    images = {}
    for offset in range(0, len(rows[0]), width):
        site = sites.get(prefix + str(offset // width), "")
        if not site.startswith(kind + "_") or site in images:
            raise ValueError(f"invalid placement for {name} at bit {offset}")
        data = "".join(row[offset : offset + width].ljust(width, "0") for row in rows)
        # A one-bit port skips the parity bit after every eight data lanes.
        if width == 1:
            data = "".join(data[i : i + 8] + "0" for i in range(0, len(data), 8))
        images[site] = data
    if len(images) != sum(k.startswith(f"model.{name}.mem.") for k in sites):
        raise ValueError(f"image and mapped bank count disagree for {name}")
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
    required = {"MMCME2_ADV.IN_USE", "MMCME2_ADV.DIVCLK_DIVCLK_NO_COUNT[0]"}
    for pin in ("PSEN", "PSINCDEC", "PWRDWN", "RST"):
        required.add(f"MMCME2_ADV.ZINV_{pin}")
    if len(clocks) != 1 or not required <= clocks[0]:
        raise ValueError("invalid MMCM controls or input divider")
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
    parity = bits[8::9]
    if m[1] == "18":
        half = int(m[2]) % 2
        data, parity = data[half::2], parity[half::2]
        bits = "".join(data[8 * i : 8 * i + 8] + p for i, p in enumerate(parity))
    for field, content in (("INIT", data), ("INITP", parity)):
        for i in range(0, len(content), 256):
            param = f"{field}_{i // 256:02X}"
            # nextpnr uses zero for unspecified initialization bits.
            expected = cell["parameters"][param].replace("x", "0")[::-1]
            if content[i : i + 256] != expected:
                raise ValueError(f"{site} {param} differs from the mapped netlist")
    return bits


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


def verify_board(db, decoded, rtl, netlist, placement):
    """Read the configuration frames independently of the routed FASM."""
    sites = json.loads(placement.read_text())["brams"]
    with gzip.open(netlist) as stream:
        design = json.load(stream)["modules"]["ypcb"]
    # A constant one is registered because model_memory clears reads on reset.
    ones = {
        cell["connections"]["Q"][0]
        for cell in design["cells"].values()
        if cell["type"] == "FDRE" and cell["connections"]["D"] == ["1"]
    }
    cells = {
        name: cell
        for name, cell in design["cells"].items()
        if cell["type"] in ("RAMB36E1", "RAMB18E1")
    }
    if (
        not cells
        or sites.keys() != cells.keys()
        or len(set(sites.values())) != len(cells)
    ):
        raise ValueError("BRAM placement differs from the mapped netlist")
    placed = {site: cells[name] for name, site in sites.items()}
    ports = json.loads((rtl / "interface.json").read_text())["memories"]
    shapes = {p["name"]: (p["total_size"], p["data_width"]) for p in ports}
    expected = {}
    total = 0
    # The causal mask is the byte-wide constant ROM. Normalization
    # parameters can map to distributed memory.
    constants = json.loads((rtl / "constants.json").read_text())
    (mask,) = (
        int(name.removeprefix("mem_")) for name in constants if shapes[name][1] == 8
    )
    for i in (2, 3, *range(6, 25), mask):
        name = f"mem_{i}"
        path = rtl / "images" / (name + ".hex")
        words = [int(line, 16) for line in path.read_text().splitlines()]
        size, bits = shapes[name]
        if len(words) != size or any(w < 0 or w >= 1 << bits for w in words):
            raise ValueError(f"invalid parameter image for {name}")
        net = design["netnames"].get(f"model.kernel.{name}_read_data", {})
        drivers = ["1" if b in ones else b for b in net.get("bits", [None] * bits)]
        if len(drivers) != bits:
            raise ValueError(f"mapped read width differs for {name}")
        if i == 2:
            row_words, remainder = divmod(len(words), 50257)
            if remainder or row_words < 8 or row_words % 4:
                raise ValueError("truncated vocabulary")
        total += len(words)
        width = int(cells[f"model.{name}.mem.0.0"]["parameters"]["READ_WIDTH_A"], 2)
        for site, data in rom_sites(sites, name, words, width, drivers).items():
            expected[site] = width, data
    del design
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
            data = check_init(cell, site, bits)
            check_mode(cell["parameters"], site, features)
            if site in expected:
                width = int(cell["parameters"]["READ_WIDTH_A"], 2)
                if (width, data) != expected.pop(site):
                    raise ValueError(f"incorrect parameter image at {site}")
    if placed:
        raise ValueError(f"unknown BRAM sites {sorted(placed)}")
    print(f"Verified data, parity and modes for all {len(cells)} placed BRAM cells")
    if expected:
        raise ValueError(f"{len(expected)} parameter slices missing")
    print(f"Verified BRAM storage for {total} ROM words in {count} decoded images")
    check_controls(config, clocks)
    print("Verified USER1 and the MMCM ratio of 16 / 80 for 10 MHz from 50 MHz")


if __name__ == "__main__":
    with open(sys.argv[1]) as assembled, open(sys.argv[2]) as decoded:
        count, total = verify(assembled, decoded)
    print(f"Verified {count} assembled frames and {total - count} zero-filled frames")
    with open(sys.argv[2]) as decoded:
        verify_board(Path(sys.argv[3]), decoded, *map(Path, sys.argv[4:]))
