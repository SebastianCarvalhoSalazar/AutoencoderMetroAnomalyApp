"""Investigación M1: perfil con efecto aleatorio por identidad de festivo."""
import numpy as np
import pandas as pd

from metro_anomaly.calendar import is_holiday
from metro_anomaly.detectors_mixtos import HolidayMixedProfileDetector, eb_effects, holiday_identity


def _with_christmas_drop(series_factory, factor=0.5):
    W = series_factory(start="2019-01-01", end="2024-01-31", seed=3)
    xmas = [d for d in W.index if (d.month, d.day) == (12, 25)]
    W.loc[xmas] *= factor  # Navidad: la mitad de un domingo típico
    return W, xmas


def test_identity_normalizes_observed_suffix():
    assert holiday_identity("2023-12-25") == "Navidad"
    assert holiday_identity("2024-01-08") == "Día de los Reyes Magos"  # trasladado al lunes ("(observado)" en la librería)
    assert holiday_identity("2023-12-26") is None


def test_eb_shrinks_toward_mean_with_few_observations():
    rng = np.random.default_rng(0)
    ids, rows = [], []
    for k, eff, n in (("a", 0.0, 6), ("b", 0.2, 6), ("c", -0.2, 6), ("d", 1.0, 1)):
        for _ in range(n):
            ids.append(k); rows.append(eff + rng.normal(0, 0.05, 2))
    mu, u, w = eb_effects(np.array(rows), ids)
    assert np.all(w["d"] < w["a"])  # una sola observación: menos peso propio
    assert np.all(np.abs(u["d"] - mu) < np.abs(1.0 - mu))  # encogida hacia la media


def test_learns_holiday_identity_effect_and_lowers_its_score(series_factory):
    from metro_anomaly.detectors import ProfileContextDetector
    W, xmas = _with_christmas_drop(series_factory)
    t = pd.Timestamp("2023-12-25")
    hist = W.loc["2022-01-01":"2023-11-30"]
    mixed = HolidayMixedProfileDetector().fit(hist, W)
    base = ProfileContextDetector(agg="peak_shift").fit(hist, W)
    assert mixed.n_obs_ > 0 and np.all(mixed.u_["Navidad"] < mixed.mu_)
    assert mixed.score(W.loc[[t]], W).day.iloc[0] < base.score(W.loc[[t]], W).day.iloc[0]


def test_non_holidays_match_current_model_expectation(series_factory):
    from metro_anomaly.detectors import ProfileContextDetector
    W, _ = _with_christmas_drop(series_factory)
    hist = W.loc["2022-01-01":"2023-11-30"]
    days = W.loc["2023-12-01":"2023-12-31"]
    days = days[~is_holiday(days.index)]
    a = HolidayMixedProfileDetector().fit(hist, W).expected_log(days.index, W)
    b = ProfileContextDetector(agg="peak_shift").fit(hist, W).expected_log(days.index, W)
    pd.testing.assert_frame_equal(a, b)


def test_is_causal(series_factory):
    W, _ = _with_christmas_drop(series_factory)
    hist = W.loc["2022-01-01":"2023-11-30"]
    days = W.loc["2023-12-01":"2023-12-31"]
    det = HolidayMixedProfileDetector().fit(hist, W)
    full = det.score(days, W).day
    for t in [pd.Timestamp("2023-12-08"), pd.Timestamp("2023-12-25")]:  # ambos festivos
        poisoned = W.copy(); poisoned.loc[t + pd.Timedelta(days=1):] *= 5
        assert det.score(days.loc[[t]], poisoned).day.iloc[0] == full.loc[t]
        assert det.score(days.loc[[t]], W.loc[:t]).day.iloc[0] == full.loc[t]
    # el ajuste no lee festivos posteriores a la historia
    poisoned = W.copy(); poisoned.loc["2023-12-01":] *= 5
    assert HolidayMixedProfileDetector().fit(hist, poisoned).u_["Navidad"].tolist() == det.u_["Navidad"].tolist()
