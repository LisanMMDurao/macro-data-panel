"""Shared universe + split config for notebooks 02–06.

This module is the single source of truth for "what we train on, where we cut
train/val/test, and which horizon we forecast." All notebooks import from here
so changes propagate uniformly.
"""

from __future__ import annotations

import pandas as pd


# 10 BR equities + BOVA11 ETF + 5 US ETFs + 4 indices/macro = 20 series.
UNIVERSE: list[str] = [
    # BR equities (10)
    "yahoo:PETR4.SA", "yahoo:VALE3.SA", "yahoo:ITUB4.SA", "yahoo:BBDC4.SA",
    "yahoo:ABEV3.SA", "yahoo:B3SA3.SA", "yahoo:WEGE3.SA", "yahoo:BBAS3.SA",
    "yahoo:ITSA4.SA", "yahoo:JBSS3.SA",
    # BR ETF
    "yahoo:BOVA11.SA",
    # US ETFs (5)
    "yahoo:SPY", "yahoo:QQQ", "yahoo:DIA", "yahoo:IWM", "yahoo:EFA",
    # Indices / macro (4)
    "yahoo:^GSPC", "yahoo:^VIX", "fred:DGS10", "fred:VIXCLS",
]

TRAIN_END = pd.Timestamp("2022-12-31")
VAL_END = pd.Timestamp("2023-12-31")
HORIZON = 5
DATA_START = pd.Timestamp("2018-01-01")
DATA_END = pd.Timestamp.today().normalize()
