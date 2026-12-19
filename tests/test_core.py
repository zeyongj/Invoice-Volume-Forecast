import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from invoicecast.data import DelayModel, SyntheticConfig, generate_series, simulate_final  # noqa: E402
from invoicecast.evaluation import diebold_mariano, interval_score, mase_scale, smape  # noqa: E402
from invoicecast.forecaster import DelayAwareForecaster, conformal_quantiles, mature_only  # noqa: E402
from invoicecast.models import BASE_MODELS, safe_forecast  # noqa: E402
from invoicecast.nowcast import ChainLadderNowcaster, cumulative_paths  # noqa: E402


@pytest.fixture(scope="module")
def series():
    return generate_series(SyntheticConfig(n_months=34, seed=3))


def test_paths_end_at_observed(series):
    cp = cumulative_paths(series["observed"], series["batches"], series["as_of"])
    last = cp.sort_values("lag").groupby("month")["cum"].last()
    assert np.allclose(last.values, series["observed"].reindex(last.index).values)
    assert (cp["cum"] >= -1e-9).all()


def test_nowcast_beats_raw_on_average():
    err_nc, err_raw = [], []
    for s in range(12):
        r = generate_series(SyntheticConfig(n_months=30, seed=100 + s))
        t = ChainLadderNowcaster(n_boot=50).fit_predict(r["observed"], r["batches"], r["as_of"]).table
        m = t.index[-1]
        err_nc.append(abs(t.loc[m, "nowcast"] / r["final"][m] - 1))
        err_raw.append(abs(r["observed"][m] / r["final"][m] - 1))
    assert np.mean(err_nc) < np.mean(err_raw)


def test_mature_months_unchanged(series):
    t = ChainLadderNowcaster(n_boot=20).fit_predict(series["observed"], series["batches"], series["as_of"]).table
    old = t[t["lag"] >= 90]
    assert np.allclose(old["nowcast"], old["observed"])


@pytest.mark.parametrize("name", list(BASE_MODELS))
def test_models_return_positive_forecasts(name):
    y = simulate_final(SyntheticConfig(n_months=28, seed=5))
    f = safe_forecast(BASE_MODELS[name], y, 8)
    assert f.shape == (8,) and np.all(np.isfinite(f)) and np.all(f > 0)


def test_forecaster_end_to_end(series):
    m = DelayAwareForecaster().fit(series["observed"], series["as_of"], series["batches"])
    fc = m.predict(6)
    assert len(fc) == 6
    assert (fc["lo95"] <= fc["lo80"]).all() and (fc["lo80"] <= fc["forecast"]).all()
    assert (fc["forecast"] <= fc["hi80"]).all() and (fc["hi80"] <= fc["hi95"]).all()
    # the fused months sit between the model prior and the nowcast
    t = m.nowcast_table_
    lo = np.minimum(t["model_prior"], t["nowcast"]) - 1e-6
    hi = np.maximum(t["model_prior"], t["nowcast"]) + 1e-6
    assert ((t["fused"] >= lo) & (t["fused"] <= hi)).all()


def test_drop_uses_only_mature(series):
    y = mature_only(series["observed"], series["as_of"], 60)
    lags = [(series["as_of"] - p.end_time.normalize()).days for p in y.index]
    assert min(lags) >= 60


def test_metrics():
    assert smape([100], [100]) == 0
    assert interval_score([5], [4], [6], 0.05) == 2
    assert mase_scale(np.arange(30.0)) == 12.0
    lo, hi = conformal_quantiles(np.linspace(-1, 1, 99), 0.1)
    assert lo < 0 < hi


def test_dm_sign():
    rng = np.random.default_rng(0)
    e_good, e_bad = rng.normal(0, 1, 60), rng.normal(0, 3, 60)
    stat, p = diebold_mariano(e_good, e_bad)
    assert stat < 0 and p < 0.05
