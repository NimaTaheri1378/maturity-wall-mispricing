from __future__ import annotations

import pandas as pd

from mwm.backtest import _build_weights


def test_refi_pressure_direction_longs_low_pressure_and_shorts_high_pressure():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-31"] * 20),
            "permno": range(20),
            "refi_pressure": range(20),
            "next_excess_ret": [0.0] * 20,
        }
    )
    weights = _build_weights(df, "refi_pressure", direction=-1.0)
    high = weights.loc[weights["refi_pressure"] >= 18, "side"]
    low = weights.loc[weights["refi_pressure"] <= 1, "side"]
    assert (high < 0).all()
    assert (low > 0).all()
