from __future__ import annotations

import pandas as pd

from mwm.diagnostics import _timing_audit


def test_timing_audit_flags_future_availability():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-31", "2020-02-29"]),
            "available_date_x": pd.to_datetime(["2020-01-31", "2020-03-31"]),
            "available_date_y": pd.to_datetime(["2020-01-31", "2020-02-29"]),
            "linkdt": pd.to_datetime(["2019-01-01", "2019-01-01"]),
            "yyyymm": [202001, 202002],
        }
    )
    audit = _timing_audit(df)
    comp = audit[audit["check"] == "compustat_six_month_availability"].iloc[0]
    assert comp["violations"] == 1
    assert not comp["passed"]
