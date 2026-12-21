"""Frame comparison must reject incomplete and corrupt payloads."""

import io
import unittest

from tools.verify_frames import lanes, location, verify


def frame(address, value, count=101):
    return f"0x{address:08x} " + ",".join([f"0x{value:08x}"] * count) + "\n"


def decoded(address, value, count=101):
    return f".frame 0x{address:08x}\n" + f"{value:08x} " * count + "\n\n"


class FrameTests(unittest.TestCase):
    def test_exact_vocabulary_lane_placement(self):
        from tools.verify_frames import vocabulary_sites

        # A placer is free to reorder the sites but not the address or lane.
        sites = {f"model.mem_2.mem.0.{i}": f"RAMB36_X0Y{3 - i}" for i in range(4)}
        actual = vocabulary_sites(sites, [1 | (2 << 9) | (3 << 18) | (4 << 27)])
        self.assertEqual(
            [int(actual[f"RAMB36_X0Y{i}"][:9][::-1], 2) for i in range(4)],
            [4, 3, 2, 1],
        )
        sites.pop("model.mem_2.mem.0.2")
        with self.assertRaises(ValueError):
            vocabulary_sites(sites, [0])

    def test_require_the_whole_model_specific_vocabulary(self):
        from tools.verify_frames import vocabulary_sites

        sites = {f"model.mem_2.mem.0.{i}": f"RAMB36_X0Y{i}" for i in range(8)}
        self.assertEqual(len(vocabulary_sites(sites, [0] * 4097)), 8)
        with self.assertRaises(ValueError):
            vocabulary_sites(sites, [0] * 4096)

    def test_mode_bits_for_shared_vocabulary_and_cache(self):
        from tools.verify_frames import check_mode

        def mode(read, write, features):
            params = {
                "READ_WIDTH_A": f"{read:032b}",
                "WRITE_WIDTH_A": f"{write:032b}",
                "WRITE_WIDTH_B": "0",
            }
            check_mode(params, "RAMB36_X3Y10", features)

        both = {
            f"RAMB18_Y{half}.{field}"
            for half in (0, 1)
            for field in ("IN_USE", "ZINV_CLKARDCLK")
        }
        rom = both | {
            "RAMB18_Y0.READ_WIDTH_A_4",
            "RAMB18_Y1.READ_WIDTH_A_4",
            "RAMB36.BRAM36_READ_WIDTH_A_1",
        }
        mode(9, 0, rom)
        for field in rom:
            with self.assertRaises(ValueError):
                mode(9, 0, rom - {field})
        with self.assertRaises(ValueError):
            mode(9, 0, rom | {"RAMB18_Y0.DOA_REG"})
        cache = both | {
            f"RAMB18_Y{half}.{direction}_WIDTH_A_1"
            for half in (0, 1)
            for direction in ("READ", "WRITE")
        }
        mode(2, 2, cache)
        with self.assertRaises(ValueError):
            mode(2, 2, cache | {"RAMB36.BRAM36_WRITE_WIDTH_A_1"})

    def test_simple_dual_port_mode_on_upper_half(self):
        from tools.verify_frames import check_mode

        params = {
            "READ_WIDTH_A": "100100",
            "WRITE_WIDTH_A": "0",
            "WRITE_WIDTH_B": "100100",
        }
        features = {
            "RAMB18_Y1." + field
            for field in (
                "IN_USE",
                "ZINV_CLKARDCLK",
                "ZINV_CLKBWRCLK",
                "SDP_READ_WIDTH_36",
                "SDP_WRITE_WIDTH_36",
                "READ_WIDTH_B_18",
                "WRITE_WIDTH_A_18",
                "WRITE_WIDTH_B_18",
            )
        }
        check_mode(params, "RAMB18_X0Y7", features)
        for field in features:
            with self.assertRaises(ValueError):
                check_mode(params, "RAMB18_X0Y7", features - {field})

    def test_require_the_board_clock_dividers_and_user1(self):
        from tools.verify_frames import check_controls

        chain = {"BSCAN.JTAG_CHAIN_1"}
        used = {"MMCME2_ADV.IN_USE", "MMCME2_ADV.DIVCLK_DIVCLK_NO_COUNT[0]"}
        for port, count in (("CLKFBOUT", 8), ("CLKOUT0", 40)):
            prefix = f"MMCME2_ADV.{port}_CLKOUT1_"
            used.add(prefix + "OUTPUT_ENABLE[0]")
            for edge in ("HIGH", "LOW"):
                for bit in range(6):
                    if count & (1 << bit):
                        used.add(f"{prefix}{edge}_TIME[{bit}]")
        check_controls(chain, [used])
        for jtag, clocks in (
            (set(), [used]),
            (chain, []),
            (chain, [used, used]),
            (chain, [used - {"MMCME2_ADV.CLKOUT0_CLKOUT1_HIGH_TIME[5]"}]),
            (chain, [used | {"MMCME2_ADV.CLKFBOUT_CLKOUT2_FRAC_EN[0]"}]),
        ):
            with self.assertRaises(ValueError):
                check_controls(jtag, clocks)

    def test_compare_netlist_initializers_at_the_placed_sites(self):
        from tools.verify_frames import check_init

        # Two adjacent bytes with the high data bit of the high half set.
        bits = ("100000001" + "000000010").ljust(36864, "0")

        def cell(size, data, parity):
            params = {}
            for name, count, value in (("INIT", 64, data), ("INITP", 8, parity)):
                for i in range(count * size // 18):
                    params[f"{name}_{i:02X}"] = f"{value if i == 0 else 0:0256b}"
            return {"type": f"RAMB{size}E1", "parameters": params}

        check_init(cell(36, 0x8001, 1), "RAMB36_X0Y1", bits)
        lower = cell(18, 1, 1)
        upper = cell(18, 128, 0)
        check_init(lower, "RAMB18_X0Y2", bits)
        check_init(upper, "RAMB18_X0Y3", bits)
        with self.assertRaises(ValueError):
            check_init(lower, "RAMB18_X0Y3", bits)
        with self.assertRaises(ValueError):
            check_init(lower, "RAMB36_X0Y1", bits)
        with self.assertRaises(ValueError):
            check_init(upper, "RAMB18_X0Y3", bits[:-1] + "1")

    def test_interleaved_ramb36_data_and_parity(self):
        # A RAMB36 uses even data bits of the lower half and odd bits
        # of the upper half, with one additional bit per byte.
        self.assertEqual(location("BRAM_L.RAMB18_Y0.INIT_00[000]"), 0)
        self.assertEqual(location("BRAM_L.RAMB18_Y1.INIT_00[003]"), 7)
        self.assertEqual(location("BRAM_L.RAMB18_Y0.INITP_00[000]"), 8)
        self.assertEqual(location("BRAM_L.RAMB18_Y1.INITP_07[255]"), 36863)
        self.assertEqual(location("BRAM_R.RAMB18_Y0.INIT_01[000]"), 576)
        words = [1 | (256 << 9) | (511 << 27), 2 << 18]
        banks = list(lanes(words))
        self.assertEqual(
            [x[:9] for x in banks], ["100000000", "000000001", "000000000", "111111111"]
        )
        self.assertEqual(banks[2][9:18], "010000000")
        self.assertEqual(len(banks[0]), 36864)

    def test_padding_is_allowed_and_order_is_irrelevant(self):
        actual = decoded(0, 0) + decoded(2, 1) + decoded(1, 2)
        expected = frame(1, 2) + frame(2, 1)
        self.assertEqual(verify(io.StringIO(expected), io.StringIO(actual)), (2, 3))

    def test_require_exact_data_and_complete_unique_frames(self):
        for expected, actual in (
            (frame(1, 1), decoded(1, 2)),
            (frame(1, 1), decoded(1, 1, 100)),
            (frame(1, 1, 100), decoded(1, 1)),
            (frame(1, 1), decoded(1, 1) + decoded(2, 1)),
            (frame(1, 1), decoded(1, 1) * 2),
            (frame(1, 1) * 2, decoded(1, 1)),
            (frame(1, 1) + frame(2, 0), decoded(1, 1)),
            (frame(1, 0), decoded(1, 0)),
            ("", ""),
        ):
            with self.assertRaises(ValueError):
                verify(io.StringIO(expected), io.StringIO(actual))
