from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import multitask_rate.data as data
from multitask_rate.glm import GLMDidNotConverge, _require_converged


CITY = [("test_city", "Test Province", "Test City")]


def _counts_with_absent_week() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "week": pd.to_datetime(["2015-01-05", "2015-01-19", "2015-01-26"]),
            "city": ["Test City"] * 3,
            "pathogen": ["IFV"] * 3,
            "n_tested": [100, 100, 100],
            "n_positive": [10, 20, 30],
        }
    )


def _climate() -> pd.DataFrame:
    weeks = pd.date_range("2015-01-05", periods=4, freq="7D")
    return pd.DataFrame(
        {
            "city_id": "test_city",
            "week": weeks,
            "temp_c": np.arange(4.0),
        }
    )


def test_build_panel_inserts_absent_city_week_before_lagging(monkeypatch):
    monkeypatch.setattr(
        data,
        "load_counts",
        lambda pathogens, counts_path=None, *, cities=None: _counts_with_absent_week().assign(
            city_id="test_city", province="Test Province"
        ),
    )
    monkeypatch.setattr(data, "load_climate", lambda clim_dir=None, *, cities=None: _climate())

    panel = data.build_panel(["IFV"], cities=CITY)

    assert panel["week"].tolist() == list(pd.date_range("2015-01-05", periods=4, freq="7D"))
    assert np.isnan(panel.loc[1, "x_IFV"])
    assert np.isnan(panel.loc[2, "x_IFV_L1"])


def test_week_grid_rejects_dates_off_the_common_seven_day_grid():
    weeks = pd.Series(pd.to_datetime(["2015-01-05", "2015-01-13"]))
    with pytest.raises(ValueError, match="7-day calendar grid"):
        data._complete_week_grid(weeks)


def test_smoothing_rejects_a_panel_that_skips_a_calendar_week():
    panel = pd.DataFrame(
        {
            "city_id": ["test_city"] * 3,
            "week": pd.to_datetime(["2015-01-05", "2015-01-19", "2015-01-26"]),
            "Y_IFV": [10, 20, 30],
            "N_IFV": [100, 100, 100],
            "valid_IFV": [True, True, True],
            "rate_IFV": [0.1, 0.2, 0.3],
        }
    )
    with pytest.raises(ValueError, match="complete 7-day"):
        data.apply_smooth_k_panel(panel, ["IFV"], k=3)


def test_smooth_three_is_trailing_and_does_not_cross_missing_values():
    panel = pd.DataFrame(
        {
            "city_id": ["test_city"] * 5,
            "week": pd.date_range("2015-01-05", periods=5, freq="7D"),
            "Y_IFV": [10, 20, 30, np.nan, 50],
            "N_IFV": [100, 100, 100, np.nan, 100],
            "valid_IFV": [True, True, True, False, True],
            "rate_IFV": [0.1, 0.2, 0.3, np.nan, 0.5],
        }
    )
    out = data.apply_smooth_k_panel(panel, ["IFV"], k=3)
    assert out.loc[2, "rate_smooth3_IFV"] == pytest.approx(0.2)
    assert np.isnan(out.loc[3, "rate_smooth3_IFV"])
    assert np.isnan(out.loc[4, "rate_smooth3_IFV"])


def test_nonconverged_glm_is_rejected_explicitly():
    assert _require_converged(
        SimpleNamespace(converged=True), method="test", target="IFV"
    ) is None
    with pytest.raises(GLMDidNotConverge, match="method=test target=IFV"):
        _require_converged(
            SimpleNamespace(converged=False), method="test", target="IFV"
        )
