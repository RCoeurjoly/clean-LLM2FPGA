"""Replay USER1 replies without a JTAG adapter."""

import csv
import unittest
from io import StringIO
from unittest.mock import Mock, patch

from pipeline.rtl.infer import generate
from pipeline.rtl.verify_board import verify

ONCE = {"input": [7454], "tied": [2402], "torchao": [2402], "fp32": [2402]}


class User1Tests(unittest.TestCase):
    def test_lost_restart_cannot_pass_on_the_previous_winner(self):
        report = StringIO()
        with self.assertRaises(RuntimeError):
            verify(lambda _: 0xA1010962, {"lost": ONCE}, report)
        self.assertNotIn("PASS", report.getvalue())

    def test_acknowledged_restart_can_repeat_the_same_winner(self):
        idle = 0xA1010962
        scan = Mock(side_effect=[idle, idle, idle, 0xA1810962, idle])
        report = StringIO()
        self.assertEqual(verify(scan, {"again": ONCE}, report), (1, 1))
        report.seek(0)
        row = next(csv.DictReader(report, delimiter="\t"))
        self.assertEqual((row["ack"], row["status"]), ("0xa1810962", "0xa1010962"))

    def test_continuation_requires_its_own_accepted_launch(self):
        idle = 0xA1010962
        first = [0, 0xA1000000, 0xA1000000, 0xA1800000, idle]

        def replay(*busy):
            replies = [*first, idle, *busy, 0xA1020101]
            return generate(Mock(side_effect=replies), [7454], 2)

        ack = 0xA1810962
        self.assertEqual(replay(ack, ack), [7454, 2402, 257])
        # Missing, rejected, wrong previous result, or changed while busy.
        for replies in ((), (0xA1C10962,), (0xA1800000,), (ack, 0xA1C10962)):
            with self.subTest(replies=replies), self.assertRaises(RuntimeError):
                replay(*replies)

    def test_stuck_busy_times_out(self):
        scan = Mock(side_effect=[0, 0xA1000000, 0xA1000000, 0xA1800000, 0xA1800000])
        with (
            patch("time.monotonic", side_effect=[0, 61]),
            self.assertRaises(TimeoutError),
        ):
            generate(scan, [7454], 1)
