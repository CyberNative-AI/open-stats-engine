"""Invented data for the literal list of single products accepted by legacy for."""

import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from ose import commands, missing  # noqa: E402,F401
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


class LegacyForTest(unittest.TestCase):
    def setUp(self):
        self.it = Interp(out=io.StringIO())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invented.do"
            path.write_text("quietly input measured active share_up share_down clay sand\n"
                            "2 1 3 5 7 11\n0 0 . 7 . 2\n. 1 9 0 5 3\nend\n")
            self.it.run_file(path, echo=False)

    def test_all_witnessed_placeholder_positions(self):
        self.it.exec_line("for @ in any down up: gen scaled_@=measured*share_@")
        self.it.exec_line("for @ in any sand clay: gen scale_@ = measured * @")
        self.it.exec_line("for @ in any clay sand: gen @_active=@*active")
        self.it.exec_line("for @ in any up down: gen share_@_active=share_@*active")
        expected = {
            "scaled_down": [10, 0, None],
            "scaled_up": [6, None, None],
            "scale_sand": [22, 0, None],
            "scale_clay": [14, None, None],
            "clay_active": [7, None, 5],
            "sand_active": [11, 0, 3],
            "share_up_active": [3, None, 9],
            "share_down_active": [5, 0, 0],
        }
        self.assertEqual(self.it.ds.names()[6:], list(expected))
        for name, values in expected.items():
            observed = self.it.ds.var(name)
            self.assertEqual(observed.type, "float")
            self.assertEqual([None if x >= missing.SYSMISS else x for x in observed.data], values)
        self.assertEqual(self.it.ds.var("measured").data.tolist(), [2, 0, missing.SYSMISS])
        self.assertEqual(self.it.ds.N, 3)
        expanded = [line for line in self.it.transcript.getvalue().splitlines() if line.startswith("->")]
        self.assertEqual(expanded, [
            "->  gen scaled_down=measured*share_down",
            "->  gen scaled_up=measured*share_up",
            "->  gen scale_sand = measured * sand",
            "->  gen scale_clay = measured * clay",
            "->  gen clay_active=clay*active",
            "->  gen sand_active=sand*active",
            "->  gen share_up_active=share_up*active",
            "->  gen share_down_active=share_down*active",
        ])

    def test_ambiguous_and_unwitnessed_forms_refuse_without_generating(self):
        for line in (
            'for @ in any down "up": gen output_@=measured*share_@',
            "for @ in any down down: gen output_@=measured*share_@",
            "for @ in any down up: gen output_=measured*share_@",
            "for @ in any down up: gen output_@@=measured*share_@",
            "for @ in any down up: gen output_@=share_@*share_@",
            "for @ in any down up: gen output_@=measured*active",
            "for @ in any down up: gen output_@=measured*share_@ \\ display 1",
            "for @ in any down up: gen output_@=measured*share_@ if active",
            "for @ in any down up: drop share_@",
            "for @ in varlist down up: gen output_@=measured*share_@",
            "for X in any down up: gen output_X=measured*share_X",
            "for @ in any down abcdefghijklmnopqrstuvwxyz: gen output_@=measured*share_@",
        ):
            with self.subTest(line=line):
                original = self.it.ds.names()
                with self.assertRaises(Unsupported) as error:
                    self.it.exec_line(line)
                self.assertEqual(error.exception.cmd, "for")
                self.assertEqual(self.it.ds.names(), original)
                self.assertNotIn("->", self.it.transcript.getvalue())


if __name__ == "__main__":
    unittest.main()
