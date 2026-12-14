# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Whole-operator ranking of the fmoe winner (``--rank-draws``).

The best config of each block_m from the kernel-time pass, and the default
heuristic, run the whole fused_moe on routings 0 .. draws-1; the lowest mean
wins and a win by the heuristic writes no row. ``run_config`` is replaced: each
check sees the table and the routings it would have been called with.
"""

import contextlib
import importlib.util
import io
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

KEYS = [
    "gfx",
    "cu_num",
    "token",
    "model_dim",
    "inter_dim",
    "expert",
    "topk",
    "act_type",
    "dtype",
    "q_dtype_a",
    "q_dtype_w",
    "q_type",
    "use_g1u1",
    "doweight_stage1",
]
RESULT_LIST = [
    "block_m",
    "ksplit",
    "us1",
    "kernelName1",
    "err1",
    "us2",
    "kernelName2",
    "err2",
    "us",
    "run_1stage",
    "xbf16",
    "flat",
    "tflops",
    "bw",
    "nt",
]

needs_torch = unittest.skipUnless(
    importlib.util.find_spec("torch") is not None, "the fmoe tuner needs torch"
)


def ok(us):
    return {"e2e_us": us, "status": "ok"}


@needs_torch
class TestHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pandas as pd

        from aiter.tuning.moe import whole_op

        cls.pd = pd
        cls.whole_op = whole_op

    def test_best_per_block_m_keeps_the_fastest_of_each(self):
        ranked = self.pd.DataFrame(
            {
                "block_m": [16, 16, 32, 64, 32],
                "kernelName1": ["a", "b", "c", "d", "e"],
                "us": [10.0, 8.0, 9.0, 12.0, 9.5],
            }
        )
        best = self.whole_op.best_per_block_m(ranked)
        self.assertEqual(best["kernelName1"].tolist(), ["b", "c", "d"])
        self.assertEqual(best["us"].tolist(), [8.0, 9.0, 12.0])

    def test_pick_skips_failed_runs_and_keeps_the_first_of_a_tie(self):
        pick = self.whole_op.pick
        failed = {"e2e_us": 1.0, "status": "mismatch (routing 2)"}
        self.assertEqual(pick([ok(5.0), failed, ok(4.0), ok(4.0)]), 2)
        self.assertEqual(pick([ok(-1), ok(0), ok(math.inf), ok(math.nan)]), None)
        self.assertIsNone(pick([]))

    def test_table_frame_writes_what_fused_moe_reads(self):
        import torch

        from aiter import ActivationType, QuantType

        row = {
            "act_type": ActivationType.Silu,
            "dtype": torch.bfloat16,
            "q_type": QuantType.No,
            "flat": None,
            "run_1stage": False,
            "kernelName1": "k1",
        }
        cols = list(row)
        frame = self.whole_op.table_frame(cols, [row])
        self.assertEqual(
            frame.iloc[0].tolist(),
            ["ActivationType.Silu", "torch.bfloat16", "QuantType.No", 0, 0, "k1"],
        )
        empty = self.whole_op.table_frame(cols, [])
        self.assertTrue(empty.empty)
        self.assertEqual(list(empty.columns), cols)


@needs_torch
class TestRankByWholeOp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pandas as pd
        import torch

        from aiter import ActivationType, QuantType
        from aiter.tuning.moe import fused_moe
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        cls.pd = pd
        cls.fused_moe = fused_moe
        cls.gemm_moe_tune = gemm_moe_tune
        bf16 = torch.bfloat16
        cls.key = (
            "gfx950",
            256,
            64,
            4096,
            384,
            128,
            8,
            ActivationType.Silu,
            bf16,
            bf16,
            bf16,
            QuantType.No,
            True,
            False,
        )

    def tuner_and_args(self, *argv):
        tuner = self.gemm_moe_tune.FmoeTuner("rankFmoe", KEYS, RESULT_LIST, "rank")
        with mock.patch.object(sys, "argv", ["gemm_moe_tune.py", *argv]):
            return tuner, tuner.parse_args()

    def ranked(self):
        def row(block_m, k1, us):
            values = dict(zip(KEYS, self.key))
            values.update(
                block_m=block_m,
                ksplit=0,
                us1=us / 2,
                kernelName1=k1,
                err1="0.0%",
                us2=us / 2,
                kernelName2=f"{k1}_s2",
                err2="0.0%",
                us=us,
                run_1stage=0,
                xbf16=0,
                flat=0,
                tflops=1.0,
                bw=1.0,
                nt=0,
            )
            return values

        return self.pd.DataFrame(
            [row(16, "a", 10.0), row(32, "b", 11.0), row(16, "c", 12.0)]
        )

    def rank(self, e2e, draws=3):
        """e2e: the run_config result for each table, by its first kernelName1
        ("default" for the empty table). Returns (winner, calls)."""
        tuner, args = self.tuner_and_args()
        calls = []

        def run(bench_args, shape, table):
            frame = self.pd.read_csv(table)
            name = "default" if frame.empty else frame.iloc[0]["kernelName1"]
            calls.append((name, list(bench_args.bench_routings), shape, frame))
            return e2e[name]

        ranked = self.ranked()
        best_one = ranked.iloc[0].copy()
        with (
            mock.patch.object(tuner, "_run_config_with_table", side_effect=run),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            winner = tuner._rank_by_whole_op(self.key, ranked, best_one, draws, args)
        self.assertIsNone(args.bench_routings)
        return winner, calls

    def test_block_m_winners_and_the_heuristic_run_on_every_routing(self):
        winner, calls = self.rank({"a": ok(20.0), "b": ok(19.0), "default": ok(25.0)})
        self.assertEqual([c[0] for c in calls], ["a", "b", "default"])
        self.assertTrue(all(c[1] == [0, 1, 2] for c in calls))
        self.assertEqual(winner["kernelName1"], "b")

    def test_the_tables_hold_one_tuned_row_or_none(self):
        _, calls = self.rank({"a": ok(20.0), "b": ok(19.0), "default": ok(25.0)})
        shape = calls[0][2]
        self.assertEqual(list(shape.columns), KEYS)
        self.assertEqual(shape.iloc[0]["act_type"], "ActivationType.Silu")
        self.assertEqual(shape.iloc[0]["dtype"], "torch.bfloat16")
        table = calls[0][3]
        self.assertEqual(len(table), 1)
        self.assertEqual(table.iloc[0]["kernelName2"], "a_s2")
        self.assertEqual(table.iloc[0]["block_m"], 16)
        self.assertEqual(table.iloc[0]["q_type"], "QuantType.No")
        self.assertTrue(calls[2][3].empty)
        self.assertEqual(list(calls[2][3].columns), list(table.columns))

    def test_a_heuristic_win_writes_no_row(self):
        winner, _ = self.rank({"a": ok(20.0), "b": ok(19.0), "default": ok(18.0)})
        self.assertIsNone(winner)

    def test_a_failed_run_never_wins(self):
        failed = {"e2e_us": 1.0, "status": "mismatch (routing 1)"}
        winner, _ = self.rank({"a": failed, "b": ok(19.0), "default": ok(25.0)})
        self.assertEqual(winner["kernelName1"], "b")

    def test_nothing_runs_keeps_the_kernel_time_winner(self):
        failed = {"e2e_us": -1, "status": "error: x"}
        winner, _ = self.rank({"a": failed, "b": failed, "default": failed})
        self.assertEqual(winner["kernelName1"], "a")

    def test_draws(self):
        tuner, args = self.tuner_and_args()
        self.assertEqual(tuner._rank_draws(args), 3)
        tuner, args = self.tuner_and_args("--rank-draws", "1")
        self.assertEqual(tuner._rank_draws(args), 1)
        with contextlib.redirect_stdout(io.StringIO()):
            tuner, args = self.tuner_and_args("--ep-size", "8")
            self.assertEqual(tuner._rank_draws(args), 1)
            tuner, args = self.tuner_and_args()
            with mock.patch.object(self.fused_moe, "TUNE_MOE_EXPERT_BALANCE", True):
                self.assertEqual(tuner._rank_draws(args), 1)
            power = mock.Mock(measures_power=True)
            with mock.patch.object(tuner, "policy_for", return_value=power):
                self.assertEqual(tuner._rank_draws(args), 1)
            tuner.swiglu_limit = 7.0
            self.assertEqual(tuner._rank_draws(args), 1)

    def test_parser_rejects_draws_it_cannot_honour(self):
        for argv in (
            ("--rank-draws", "0"),
            ("--rank-draws", "2", "--ep-size", "8"),
            ("--rank-draws", "2", "--mxfp4-flydsl"),
        ):
            with self.subTest(argv=argv):
                err = io.StringIO()
                with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                    self.tuner_and_args(*argv)
                self.assertIn("--rank-draws", err.getvalue())


if __name__ == "__main__":
    unittest.main()
