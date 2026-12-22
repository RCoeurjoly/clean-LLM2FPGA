"""Check a fully mapped Yosys stat -json against the XC7K480T."""

import json
from pathlib import Path
import re
import sys


LIMITS = {
    "bram18": 1910,
    "dsp": 1920,
    "lut": 298600,
    "memory_lut": 108600,
    "ff": 597200,
    "carry4": 74650,
}

# Count only primitives supported by the pinned XC7 packer. In particular
# its distributed RAM pass rejects all four RAM*X1S sizes.
MEMORY_LUTS = {
    "SRL16E": 1,
    "SRLC32E": 1,
    "RAM32M": 4,
    "RAM64M": 4,
    "RAM32X1D": 2,
    "RAM64X1D": 2,
    "RAM128X1D": 4,
}


def resources(cells):
    logic = {"INV", "LUT1", "LUT2", "LUT3", "LUT4", "LUT5", "LUT6"}
    registers = {"FDRE", "FDSE", "FDCE", "FDPE"}
    other = {
        "IBUF",
        "OBUF",
        "BUFG",
        "MMCME2_ADV",
        "BSCANE2",
        "MUXF7",
        "MUXF8",
        "RAMB18E1",
        "RAMB36E1",
        "DSP48E1",
        "CARRY4",
    }
    unknown = cells.keys() - (logic | registers | other | MEMORY_LUTS.keys())
    if unknown:
        raise ValueError(f"unsupported or unaccounted XC7 cells {sorted(unknown)}")
    memory = sum(cost * cells.get(t, 0) for t, cost in MEMORY_LUTS.items())
    used = {
        "bram18": 2 * cells.get("RAMB36E1", 0) + cells.get("RAMB18E1", 0),
        "dsp": cells.get("DSP48E1", 0),
        "lut": memory + sum(cells.get(t, 0) for t in logic),
        "memory_lut": memory,
        "ff": sum(cells.get(t, 0) for t in registers),
        "carry4": cells.get("CARRY4", 0),
    }
    for name, count in used.items():
        if count > LIMITS[name]:
            raise ValueError(f"{name} requires {count}, device has {LIMITS[name]}")
    return used


def check_bram_sites(fasm, expected):
    # A full RAMB36 uses both physical RAMB18 halves. Count unique enables
    # after placement, including the unused capacity in partially filled tiles.
    pattern = re.compile(r"(BRAM_[LR]_X\d+Y\d+)\.RAMB18_Y([01])\.IN_USE$")
    halves = {m.groups() for line in fasm if (m := pattern.match(line))}
    if len(halves) != expected:
        raise ValueError(f"expected {expected} RAMB18 halves, routed {len(halves)}")
    return len({tile for tile, half in halves})


def check_placement(placement, used):
    """Count a physical LUT only once when its O5 and O6 share a site."""
    packed = placement["packed"]
    bram = 2 * packed.get("RAMB36E1_RAMB36E1", 0) + packed.get("RAMB18E1_RAMB18E1", 0)
    if bram != used["bram18"] or packed.get("DSP48E1_DSP48E1", 0) != used["dsp"]:
        raise ValueError("the mapped and placed BRAM or DSP counts disagree")
    lut, ff = placement["lut_sites"], packed["SLICE_FFX"]
    slices = placement["slices"]
    if not 0 < slices <= LIMITS["lut"] // 4:
        raise ValueError(f"invalid slice count {slices}")
    if not 0 < lut <= min(packed["SLICE_LUTX"], 4 * slices) or not 0 < ff <= 8 * slices:
        raise ValueError("inconsistent physical LUT or flip-flop count")
    return {"lut": lut, "ff": ff, "slices": slices}


if __name__ == "__main__":
    part, stats, *route = sys.argv[1:]
    stat = json.loads(Path(stats).read_text())
    design = stat["design"]
    cells = design["num_cells_by_type"]
    if (
        list(stat["modules"]) != ["\\ypcb"]
        or design["num_memories"]
        or design["num_processes"]
    ):
        raise ValueError("expected the fully mapped YPCB top")
    used = resources(cells)
    if not cells.get("BSCANE2") or not cells.get("MMCME2_ADV") or used["bram18"] < 1572:
        raise ValueError("missing board interface, clock or on-chip vocabulary")
    report = {"part": part, "used": used, "available": LIMITS}
    report["bram_cells"] = {
        name: cells.get(name, 0) for name in ("RAMB36E1", "RAMB18E1")
    }
    if route:
        fasm_file, placement = route
        with open(fasm_file) as fasm:
            report["occupied_bram_tiles"] = check_bram_sites(fasm, used["bram18"])
        report["placed"] = check_placement(
            json.loads(Path(placement).read_text()), used
        )
    print(json.dumps(report, indent=2))
