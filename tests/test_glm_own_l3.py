"""Formula and design-column coverage for own-pathogen L1–L3 in linear GLMs."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from patsy import dmatrix

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from multitask_rate.data import LAGS  # noqa: E402
from multitask_rate.glm import (  # noqa: E402
    GLMDidNotConverge,
    _prepare_shared_frame,
    _require_converged,
    fit_binomial,
    formula,
    shared_formula,
    stack_own_lag_tasks,
)


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 4
    return pd.DataFrame(
        {
            "city_id": ["bj", "bj", "sh", "sh"],
            "week": pd.to_datetime(
                ["2010-01-04", "2010-01-11", "2010-01-04", "2010-01-11"]
            ),
            "year": [2010, 2010, 2010, 2010],
            "sin1": rng.normal(size=n),
            "cos1": rng.normal(size=n),
            "sin2": rng.normal(size=n),
            "cos2": rng.normal(size=n),
            "temp_c": rng.normal(size=n),
            "Y_IFV": [2.0, 3.0, 1.0, 4.0],
            "N_IFV": [40.0, 40.0, 40.0, 40.0],
            "Y_RSV": [1.0, 2.0, 3.0, 1.0],
            "N_RSV": [40.0, 40.0, 40.0, 40.0],
            "x_IFV_L1": [0.1, 0.2, 0.3, 0.4],
            "x_IFV_L2": [0.2, 0.3, 0.4, 0.5],
            "x_IFV_L3": [0.5, 0.6, 0.7, 0.8],
            "x_RSV_L1": [-0.1, -0.2, -0.3, -0.4],
            "x_RSV_L2": [-0.2, -0.3, -0.4, -0.5],
            "x_RSV_L3": [-0.5, -0.6, -0.7, -0.8],
        }
    )


def _train_frame(n: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    cities = np.resize(np.array(["bj", "sh", "gz", "cq", "wh"]), n)
    l1 = rng.normal(size=n)
    l2 = rng.normal(size=n)
    l3 = rng.normal(size=n)
    temp = rng.normal(size=n)
    eta = -1.2 + 0.7 * l1 + 0.2 * l2 - 0.5 * l3 + 0.05 * temp
    prob = 1.0 / (1.0 + np.exp(-eta))
    return pd.DataFrame(
        {
            "city_f": cities,
            "city_id": cities,
            "sin1": np.sin(np.linspace(0, 8, n)),
            "cos1": np.cos(np.linspace(0, 8, n)),
            "sin2": np.sin(np.linspace(0, 16, n)),
            "cos2": np.cos(np.linspace(0, 16, n)),
            "temp_c": temp,
            "x_IFV_L1": l1,
            "x_IFV_L2": l2,
            "x_IFV_L3": l3,
            "x_RSV_L1": rng.normal(size=n),
            "x_RSV_L2": rng.normal(size=n),
            "x_RSV_L3": rng.normal(size=n),
            "Y_IFV": rng.binomial(40, prob).astype(float),
            "N_IFV": np.full(n, 40.0),
            "year": 2012,
        }
    )


class OwnL3DesignTests(unittest.TestCase):
    def test_lags_are_three_weeks(self) -> None:
        self.assertEqual(LAGS, (1, 2, 3))

    def test_formula_own_l3_once_and_cross_not_duplicated(self) -> None:
        own = formula("IFV", ["temp_c"], ["IFV", "RSV"], multi=False)
        own_terms = own.split(" + ")
        self.assertEqual(own_terms.count("x_IFV_L1"), 1)
        self.assertEqual(own_terms.count("x_IFV_L2"), 1)
        self.assertEqual(own_terms.count("x_IFV_L3"), 1)
        self.assertNotIn("x_RSV_L3", own_terms)

        multi = formula("IFV", ["temp_c"], ["IFV", "RSV"], multi=True)
        multi_terms = multi.split(" + ")
        self.assertEqual(multi_terms.count("x_IFV_L3"), 1)
        for lag in LAGS:
            self.assertIn(f"x_RSV_L{lag}", multi_terms)
            self.assertEqual(multi_terms.count(f"x_IFV_L{lag}"), 1)

    def test_shared_formula_includes_own_l3(self) -> None:
        with_fe = shared_formula(["temp_c"], with_pathogen=True).split(" + ")
        no_fe = shared_formula(["temp_c"], with_pathogen=False).split(" + ")
        for lag in LAGS:
            self.assertEqual(with_fe.count(f"own_L{lag}"), 1)
            self.assertEqual(no_fe.count(f"own_L{lag}"), 1)
        self.assertIn("pathogen_f", with_fe)
        self.assertNotIn("pathogen_f", no_fe)

    def test_design_columns_include_own_and_cross_l3(self) -> None:
        frame = _train_frame()
        own_rhs = formula("IFV", ["temp_c"], ["IFV", "RSV"], multi=False)
        own_x = dmatrix(own_rhs, frame, return_type="dataframe")
        self.assertIn("x_IFV_L3", own_x.columns)
        self.assertNotIn("x_RSV_L3", own_x.columns)

        multi_rhs = formula("IFV", ["temp_c"], ["IFV", "RSV"], multi=True)
        multi_x = dmatrix(multi_rhs, frame, return_type="dataframe")
        self.assertEqual(list(multi_x.columns).count("x_IFV_L3"), 1)
        for lag in LAGS:
            self.assertIn(f"x_RSV_L{lag}", multi_x.columns)

        result, cols, _ = fit_binomial(
            frame, "IFV", ["temp_c"], ["IFV", "RSV"], multi=True
        )
        self.assertTrue(result.converged)
        self.assertEqual(cols.count("x_IFV_L3"), 1)
        self.assertIn("x_RSV_L3", cols)

    def test_stack_and_prepare_populate_own_l3(self) -> None:
        panel = _panel()

        def row_mask(frame: pd.DataFrame, pathogen: str) -> pd.Series:
            return pd.Series(True, index=frame.index)

        long = stack_own_lag_tasks(
            panel, ["IFV", "RSV"], ["temp_c"], {2010}, row_mask
        )
        ifv = long[long["pathogen"].eq("IFV")]
        rsv = long[long["pathogen"].eq("RSV")]
        self.assertTrue(np.allclose(ifv["own_L3"], panel["x_IFV_L3"]))
        self.assertTrue(np.allclose(rsv["own_L3"], panel["x_RSV_L3"]))
        self.assertIn("own_L1", long.columns)
        self.assertIn("own_L2", long.columns)

        prepared = _prepare_shared_frame(panel, "IFV")
        self.assertTrue(np.allclose(prepared["own_L3"], panel["x_IFV_L3"]))
        self.assertTrue((prepared["pathogen_f"] == "IFV").all())

        shared_x = dmatrix(
            shared_formula(["temp_c"], with_pathogen=True),
            long,
            return_type="dataframe",
        )
        self.assertIn("own_L3", shared_x.columns)
        self.assertTrue(np.allclose(shared_x["own_L3"].iloc[:4], panel["x_IFV_L3"]))

        staged_terms = shared_formula(["temp_c"], with_pathogen=False).split(" + ")
        self.assertIn("own_L3", staged_terms)

    def test_nonconvergence_reports_method_and_target(self) -> None:
        class _Result:
            converged = False

        with self.assertRaises(GLMDidNotConverge) as ctx:
            _require_converged(_Result(), method="linear_own", target="HMPV")
        message = str(ctx.exception)
        self.assertIn("method=linear_own", message)
        self.assertIn("target=HMPV", message)

        with self.assertRaises(GLMDidNotConverge) as pooled:
            _require_converged(_Result(), method="linear_multitask", target=None)
        self.assertIn("method=linear_multitask", str(pooled.exception))
        self.assertIn("target=pooled", str(pooled.exception))


if __name__ == "__main__":
    unittest.main()
