"""Exercise the host with delayed USER1 scans, without a JTAG adapter."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import unittest
from unittest.mock import Mock, patch

from tools.infer import generate, main, user1
from tools.verify_board import main as verify_main
from tools.verify_board import verify


class InterfaceTests(unittest.TestCase):
    def test_comparison_checks_every_step_on_fixed_inputs(self):
        # A wrong first prediction must neither change the second input nor
        # disappear behind a correct final prediction.
        cases = {
            "once": {
                "input": [7454, 2402],
                "tied": [2402, 257],
                "torchao": [42, 257],
                "fp32": [42, 257],
            },
            "edges": {"input": [50256], "tied": [0], "torchao": [3], "fp32": [1]},
        }
        replies = [0xA1000000, 0xA101002A, 0xA1020101, 0xA1020101, 0xA1010000]
        scan = Mock(side_effect=[value for reply in replies for value in (0, reply)])
        report = StringIO()
        self.assertEqual(verify(scan, cases, report), (2, 3))
        self.assertEqual(
            [arg.args[0] for arg in scan.call_args_list if arg.args[0]],
            [0x30000 | 7454, 0x10000 | 2402, 0x30000 | 50256],
        )
        self.assertIn("once\t1\t7454\t42\t2402\t42\t42\tFAIL", report.getvalue())
        self.assertIn("edges\t1\t50256\t0\t0\t3\t1\tPASS", report.getvalue())

    def test_comparison_rejects_empty_or_incomplete_vectors(self):
        for invalid in [
            {},
            {"x": {"input": [1], "tied": [], "torchao": [2], "fp32": [2]}},
        ]:
            with self.assertRaises(ValueError):
                verify(self.fail, invalid, StringIO())

    @patch.dict("os.environ", BOARD_REFERENCE="reference.json")
    @patch("tools.verify_board.Path.read_text")
    @patch("tools.verify_board.socket.create_connection")
    def test_comparison_exit_status_uses_only_the_tied_model(self, connect, read):
        case = {"input": [0], "tied": [1], "torchao": [2], "fp32": [3]}
        read.return_value = json.dumps(dict(once=case, edges=case, calibration=case))
        conn = connect.return_value.__enter__.return_value
        start = ["", "23751093", ""]
        passed = ["0", "a1000000", "0", "a1010001"]
        failed = ["0", "a1000000", "0", "a1010002"]
        conn.recv.side_effect = [(s + "\x1a").encode() for s in start + 2 * passed]
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            verify_main([])
        self.assertIn("2/2 predictions match", output.getvalue())
        conn.recv.side_effect = [
            (s + "\x1a").encode() for s in start + 2 * passed + failed
        ]
        with (
            redirect_stdout(output),
            redirect_stderr(output),
            self.assertRaises(SystemExit) as result,
        ):
            verify_main(["--all"])
        self.assertEqual(result.exception.code, 1)
        self.assertIn("2/3 predictions match", output.getvalue())

    @patch("tools.infer.time.sleep")
    @patch("tools.infer.socket.create_connection")
    def test_trace_reports_progress_separately_from_text(self, connect, _sleep):
        conn = connect.return_value.__enter__.return_value
        # Replay the ID, initial handshake and first two predictions
        # captured through USER1 on the XC7K480T.
        handshake = ["", "23751093", "", "00000000", "a1000000"]
        first = ["a1000000", "a1800000", "a1010962"]
        second = ["a1010962", "a1810962", "a1020101"]
        for flags in ([], ["--trace"]):
            conn.recv.side_effect = [
                (s + "\x1a").encode() for s in handshake + first + second
            ]
            output, trace = StringIO(), StringIO()
            with redirect_stdout(output), redirect_stderr(trace):
                main(["Once", "-n", "2", *flags])
            self.assertEqual(output.getvalue(), "Once upon a\n")
            if flags:
                self.assertRegex(trace.getvalue(), r"1/2  7454 -> 2402  \d+\.\d{3} s")
                self.assertRegex(trace.getvalue(), r"2/2  2402 -> 257  \d+\.\d{3} s")
            else:
                self.assertEqual(trace.getvalue(), "")

    @patch("tools.infer.socket.create_connection", side_effect=ConnectionRefusedError)
    def test_cli_reports_a_missing_openocd_server(self, connect):
        message = StringIO()
        with redirect_stderr(message), self.assertRaises(SystemExit) as result:
            main(["Once", "--port", "6668"])
        self.assertEqual(result.exception.code, 1)
        self.assertIn("OpenOCD", message.getvalue())
        self.assertIn("127.0.0.1:6668", message.getvalue())
        connect.assert_called_once_with(("127.0.0.1", 6668), timeout=10)

    def test_selects_user1_only_on_a_matching_device(self):
        conn = Mock()
        conn.recv.side_effect = [
            b"\x1a",
            b"1375",
            b"1093\x1a",
            b"\x1a",
            b"a1010962\x1a",
        ]
        scan = user1(conn)
        self.assertEqual(scan(0x31D1E), 0xA1010962)
        self.assertEqual(
            [call.args[0] for call in conn.sendall.call_args_list],
            [
                b"irscan xc7.tap 0x09\x1a",
                b"drscan xc7.tap 32 0x00000000\x1a",
                b"irscan xc7.tap 0x02\x1a",
                b"drscan xc7.tap 32 0x00031d1e\x1a",
            ],
        )
        conn.recv.side_effect = [b"\x1a", b"ffffffff\x1a"]
        with self.assertRaises(RuntimeError):
            user1(conn)

    def test_prefill_and_greedy_feedback(self):
        # The second prompt ID must win over the first prediction (42).
        replies = [0xA1000000, 0xA101002A, 0xA1020101, 0xA1030280]
        scan = Mock(side_effect=[value for reply in replies for value in (0, reply)])
        self.assertEqual(generate(scan, [7454, 2402], 2), [7454, 2402, 257, 640])
        self.assertEqual(
            [arg.args[0] for arg in scan.call_args_list if arg.args[0]],
            [0x30000 | 7454, 0x10000 | 2402, 0x10000 | 257],
        )

    def test_out_of_bounds_requests_never_get_sent(self):
        for prompt, steps in [
            ([], 1),
            ([0], 0),
            ([-1], 1),
            ([50257], 1),
            ([0] * 32, 2),
        ]:
            with self.assertRaises(ValueError):
                generate(self.fail, prompt, steps)

    def test_rejects_bad_responses(self):
        for status in [0, 0xA1400000, 0xA1020000, 0xA101FFFF]:
            with self.assertRaises(RuntimeError):
                generate(Mock(return_value=status), [1], 1)
