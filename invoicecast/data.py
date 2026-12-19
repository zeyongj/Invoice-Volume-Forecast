"""Data loading, calendar features and a synthetic data generator.

All series in this repository are *synthetic*.  The generator below produces
monthly document counts with a decelerating trend, annual seasonality, a
business-day effect, multiplicative noise and a right-truncated reporting
(upload) process, which together mimic the statistical shape of a real
accounts-payable invoice series without reproducing any real values.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------


def load_monthly_counts(path: str) -> pd.Series:
    """Read a CSV with columns ``month`` (YYYY-MM) and ``count``.

    Returns a float series indexed by ``pd.Period`` (monthly), sorted, with
    duplicate months resolved by keeping the last value.
    """
    df = pd.read_csv(path, dtype={"month": str})
    idx = pd.PeriodIndex(df["month"].str.strip().str.replace(r"[^\d]", "-", regex=True), freq="M")
    s = pd.Series(df["count"].astype(float).values, index=idx, name="count")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def load_upload_batches(path: str) -> pd.DataFrame:
    """Read upload batches: ``month, invoices, upload_start, upload_end``.

    Each row says that ``invoices`` documents belonging to ``month`` were
    uploaded between ``upload_start`` and ``upload_end`` (inclusive).
    """
    b = pd.read_csv(path, dtype={"month": str})
    b["month"] = pd.PeriodIndex(b["month"], freq="M")
    b["upload_start"] = pd.to_datetime(b["upload_start"])
    b["upload_end"] = pd.to_datetime(b["upload_end"])
    return b


# ----------------------------------------------------------------------------
# Calendar
# ----------------------------------------------------------------------------


def business_days(index: pd.PeriodIndex, country: str | None = "CA", subdiv: str | None = None) -> pd.Series:
    """Number of weekdays minus public holidays in each month of ``index``.

    The ``holidays`` package is optional; without it only weekends are removed.
    """
    years = range(index.min().year - 1, index.max().year + 2)
    hol = np.array([], dtype="datetime64[D]")
    if country:
        try:
            import holidays

            cal = holidays.country_holidays(country, subdiv=subdiv, years=years)
            hol = np.array(sorted(np.datetime64(d, "D") for d in cal), dtype="datetime64[D]")
        except Exception:  # pragma: no cover - optional dependency
            pass
    out = []
    for p in index:
        s = np.datetime64(p.start_time.date(), "D")
        e = np.datetime64((p + 1).start_time.date(), "D")
        out.append(np.busday_count(s, e, holidays=hol))
    return pd.Series(np.asarray(out, dtype=float), index=index, name="business_days")


# ----------------------------------------------------------------------------
# Reporting (upload) delay
# ----------------------------------------------------------------------------


def logistic_completion(days: np.ndarray, mu: float, scale: float) -> np.ndarray:
    """Share of a month's documents uploaded ``days`` after the month ends.

    A logistic CDF in ``days``; negative days are before the month ends.
    """
    return 1.0 / (1.0 + np.exp(-(np.asarray(days, float) - mu) / scale))


@dataclass
class DelayModel:
    """Parametric reporting-delay process with month-to-month heterogeneity."""

    mu: float = 0.0        # median lag (days after month end)
    scale: float = 9.0     # spread of the logistic CDF
    mu_sd: float = 8.0     # month-level jitter of the median lag
    scale_sd: float = 0.25  # month-level log-jitter of the spread

    def draw(self, n: int, rng: np.random.Generator) -> list[tuple[float, float]]:
        mus = self.mu + rng.normal(0.0, self.mu_sd, n)
        scs = self.scale * np.exp(rng.normal(0.0, self.scale_sd, n))
        return list(zip(mus, scs))


# ----------------------------------------------------------------------------
# Synthetic generator
# ----------------------------------------------------------------------------


@dataclass
class SyntheticConfig:
    start: str = "2021-01"
    n_months: int = 38
    base_level: float = 5000.0
    growth_start: float = 0.14       # annual log growth at the start
    growth_end: float = 0.03         # annual log growth at the end (deceleration)
    break_frac: float = 0.70         # where the slowdown is centred (fraction of the sample)
    break_width: float = 3.0         # months over which growth changes
    season_amp: float = 0.04         # amplitude of annual seasonality (log scale)
    bday_elasticity: float = 0.6     # elasticity of volume w.r.t. business days
    noise_sd: float = 0.035          # multiplicative noise
    as_of_lag_days: int = 24         # data pulled this many days after the last month ends
    delay: DelayModel = None         # reporting delay process
    noise_ar: float = 0.0            # AR(1) coefficient of the noise (0 = white noise)
    harmonics: int = 2               # number of seasonal harmonics
    seed: int = 7

    def __post_init__(self):
        if self.delay is None:
            self.delay = DelayModel()


def simulate_final(cfg: SyntheticConfig, rng: np.random.Generator | None = None) -> pd.Series:
    """True (final) monthly counts for one synthetic series."""
    rng = rng or np.random.default_rng(cfg.seed)
    idx = pd.period_range(cfg.start, periods=cfg.n_months, freq="M")
    t = np.arange(cfg.n_months)
    centre = cfg.break_frac * cfg.n_months
    w = 1.0 / (1.0 + np.exp(-(t - centre) / cfg.break_width))
    g = (cfg.growth_start * (1 - w) + cfg.growth_end * w) / 12.0
    trend = np.cumsum(g)
    phase = rng.uniform(0, 2 * np.pi, max(cfg.harmonics, 2))
    month = idx.month.values
    season = cfg.season_amp * sum((0.5 ** j) * np.sin(2 * np.pi * (j + 1) * month / 12 + phase[j])
                                  for j in range(cfg.harmonics))
    bd = _bd_cached(idx)
    bd_eff = cfg.bday_elasticity * np.log(bd / bd.mean())
    eps = rng.normal(0, cfg.noise_sd, cfg.n_months)
    noise = np.empty_like(eps)
    for i, e in enumerate(eps):
        noise[i] = e + (cfg.noise_ar * noise[i - 1] if i else 0.0)
    final = np.round(cfg.base_level * np.exp(trend + season + bd_eff + noise))
    return pd.Series(final, index=idx, name="count")


_BD_CACHE = {}


def _bd_cached(idx: pd.PeriodIndex) -> np.ndarray:
    if "s" not in _BD_CACHE:
        _BD_CACHE["s"] = business_days(pd.period_range("2000-01", "2040-12", freq="M"))
    return _BD_CACHE["s"].reindex(idx).values


def simulate_reporting(final: pd.Series, as_of: pd.Timestamp, delay: DelayModel,
                       rng: np.random.Generator, first_lag: int = -35,
                       detailed_last: int | None = None) -> dict:
    """Simulate what is visible on ``as_of`` and the upload batches behind it.

    Months that start after ``as_of`` are dropped; a month still in progress
    on ``as_of`` is kept with the documents uploaded so far.  ``detailed_last`` keeps batch
    records only for the most recent months (older months then look like the
    real data, where only a few late batches are itemised).
    """
    final = final[final.index.map(lambda p: p.start_time <= as_of)]
    obs, comp, batches = [], [], []
    params = delay.draw(len(final), rng)
    keep_from = len(final) - detailed_last if detailed_last else 0
    for i, ((p, n), (mu, sc)) in enumerate(zip(final.items(), params)):
        me = p.end_time.normalize()
        lag_now = (as_of - me).days
        c = float(logistic_completion(lag_now, mu, sc))
        comp.append(c)
        seen = int(rng.binomial(int(n), c)) if c < 0.999 else int(n)
        obs.append(seen)
        if i < keep_from or lag_now <= first_lag:
            continue
        step = int(rng.integers(5, 15))
        pts = np.unique(np.r_[np.arange(first_lag, lag_now, step), lag_now])
        cum = np.minimum(np.round(n * logistic_completion(pts, mu, sc)), seen)
        cum = np.maximum.accumulate(cum)
        cum[-1] = seen
        for d0, d1, c0, c1 in zip(pts[:-1], pts[1:], cum[:-1], cum[1:]):
            k = int(c1 - c0)
            if k > 0:
                batches.append((str(p), k, (me + pd.Timedelta(days=int(d0))).date(),
                                (me + pd.Timedelta(days=int(d1))).date()))
    idx = final.index
    b = pd.DataFrame(batches, columns=["month", "invoices", "upload_start", "upload_end"])
    if len(b):
        b["month"] = pd.PeriodIndex(b["month"], freq="M")
        b["upload_start"] = pd.to_datetime(b["upload_start"])
        b["upload_end"] = pd.to_datetime(b["upload_end"])
    return {"observed": pd.Series(np.asarray(obs, float), index=idx, name="count"),
            "batches": b, "completion": pd.Series(comp, index=idx), "as_of": as_of}


def generate_series(cfg: SyntheticConfig) -> dict:
    """One synthetic series plus what would be visible ``as_of_lag_days`` after it ends."""
    rng = np.random.default_rng(cfg.seed)
    final = simulate_final(cfg, rng)
    as_of = final.index[-1].end_time.normalize() + pd.Timedelta(days=cfg.as_of_lag_days)
    rep = simulate_reporting(final, as_of, cfg.delay, rng)
    return {"final": final, **rep}
