# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Pick the fmoe winner by timing the whole operator on a few routings.

The first pass times every kernel on routing 0. The best config of each
block_m, and the default heuristic (no tuned row), then run the whole
``fused_moe`` on routings ``0 .. draws - 1``; the lowest mean wins. A win by
the heuristic writes no row.
"""

import math

import pandas as pd

RANK_DRAWS = 3
_STR_COLS = ("act_type", "dtype", "q_dtype_a", "q_dtype_w", "q_type")
_INT_COLS = ("run_1stage", "xbf16", "flat", "nt")


def best_per_block_m(ranked):
    """The lowest-``us`` row of each block_m, fastest first."""
    us = pd.to_numeric(ranked["us"], errors="coerce")
    order = ranked.assign(_us=us).sort_values("_us", kind="stable")
    return order.drop_duplicates("block_m").drop(columns="_us")


def shape_frame(keys, key):
    """One untuned row for ``run_config``: the shape ``key`` with ``keys``."""
    frame = pd.DataFrame([dict(zip(keys, key))])
    for col in _STR_COLS:
        if col in frame.columns:
            frame[col] = frame[col].astype(str)
    return frame


def table_frame(columns, rows):
    """A tuned table with ``rows`` that ``fused_moe`` reads like ``result_to_csv``'s."""
    frame = pd.DataFrame(rows, columns=columns)
    for col in _STR_COLS:
        if col in frame.columns:
            frame[col] = frame[col].astype(str)
    for col in _INT_COLS:
        if col in frame.columns:
            frame[col] = frame[col].fillna(0).astype(int)
    return frame


def pick(results):
    """Index of the lowest ``e2e_us`` among the ``ok`` results; the first wins a tie."""
    timed = [
        (r["e2e_us"], i)
        for i, r in enumerate(results)
        if r.get("status") == "ok" and math.isfinite(r["e2e_us"]) and r["e2e_us"] > 0
    ]
    return min(timed)[1] if timed else None
