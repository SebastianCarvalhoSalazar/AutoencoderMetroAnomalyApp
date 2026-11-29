"""Investigación M1 (docs/investigacion_mixtos/PLAN.md): perfil contextual con efecto aleatorio por identidad de festivo.

Igual que ``ProfileContextDetector`` salvo en los festivos oficiales, cuyo valor esperado es

    ref(d, h) + u_k(d),h + nivel(d)

- ``ref``: mediana del desplazado (log1p − nivel) en los domingos no festivos con las 19 horas de [d − 56, d − 1]
  (≥ 4 domingos; si no, el perfil ``domingo_festivo`` del modelo).
- ``u_k``: efecto de la identidad de festivo k (Navidad, Año Nuevo, …) por empírico de Bayes: media de δ = y − ref en los
  festivos pasados de esa identidad, encogida hacia la media de todos los festivos según n_k y las varianzas dentro y entre
  identidades. Festivos desde ``hol_start`` hasta el fin de la historia, sin los que tocan el periodo COVID.

Causal: el ajuste solo usa festivos ≤ fin de la historia y la referencia de un día solo usa días < ese día.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar import holiday_name, is_holiday
from .data import SCORED_HOURS
from .detectors import ProfileContextDetector, level_series

REF_DAYS = 56
MIN_SUNDAYS = 4
COVID = (pd.Timestamp("2020-03-01"), pd.Timestamp("2021-12-31"))


def holiday_identity(date) -> str | None:
    n = holiday_name(date)
    if not n:
        return None
    return n.split(";")[0].replace(" (observado)", "").strip()


def eb_effects(delta: np.ndarray, ids: list) -> tuple[np.ndarray, dict, dict]:
    """Empírico de Bayes por columna (hora). ``delta``: obs × horas; ``ids``: identidad de cada obs.
    Devuelve (mu, {k: u_k}, {k: w_k})."""
    ids = np.asarray(ids, dtype=object)
    mu = delta.mean(axis=0)
    keys = sorted(set(ids))
    n = np.array([(ids == k).sum() for k in keys], dtype=float)
    m = np.vstack([delta[ids == k].mean(axis=0) for k in keys])
    multi = [k for k, nk in zip(keys, n) if nk >= 2]
    if multi:
        ss = sum(((delta[ids == k] - delta[ids == k].mean(axis=0)) ** 2).sum(axis=0) for k in multi)
        sigma2 = ss / sum((ids == k).sum() - 1 for k in multi)
    else:
        sigma2 = delta.var(axis=0, ddof=1) if len(delta) > 1 else np.zeros(delta.shape[1])
    if len(keys) >= 3:
        tau2 = np.maximum(0.0, m.var(axis=0, ddof=1) - (sigma2[None, :] / n[:, None]).mean(axis=0))
    else:
        tau2 = np.zeros(delta.shape[1])
    u, w = {}, {}
    for i, k in enumerate(keys):
        den = n[i] * tau2 + sigma2
        wk = np.where(den > 0, n[i] * tau2 / np.where(den > 0, den, 1.0), 0.0)
        u[k], w[k] = mu + wk * (m[i] - mu), wk
    return mu, u, w


class HolidayMixedProfileDetector(ProfileContextDetector):
    name = "perfil_mixto_festivos"

    def __init__(self, agg="peak_shift", hol_start="2019-01-01", **kw):
        super().__init__(agg=agg, **kw)
        self.hol_start = pd.Timestamp(hol_start)
        self.mu_, self.u_, self.w_, self.n_obs_ = None, {}, {}, 0

    # ------------------------------------------------------------------ referencia de domingos
    def _ref(self, dates, context) -> pd.DataFrame:
        """ref(d, h) para cada d de ``dates`` (NaN si hay < MIN_SUNDAYS domingos válidos)."""
        dates = pd.DatetimeIndex(dates)
        out = pd.DataFrame(np.nan, index=dates, columns=SCORED_HOURS)
        if len(dates) == 0:
            return out
        C = context[SCORED_HOURS]
        lo, hi = dates.min() - pd.Timedelta(days=REF_DAYS), dates.max() - pd.Timedelta(days=1)
        S = C.loc[lo:hi]
        S = S[(S.index.dayofweek == 6) & ~is_holiday(S.index) & S.notna().all(axis=1).to_numpy()]
        if S.empty:
            return out
        Y = np.log1p(S).sub(level_series(context, S.index, self.exclude_season), axis=0).dropna(how="any")
        for d in dates:
            w = Y.loc[d - pd.Timedelta(days=REF_DAYS): d - pd.Timedelta(days=1)]
            if len(w) >= MIN_SUNDAYS:
                out.loc[d] = w.median().to_numpy()
        return out

    def _ref_or_profile(self, dates, context) -> pd.DataFrame:
        ref = self._ref(dates, context)
        fallback = self.med_["domingo_festivo"].to_numpy()
        return ref.apply(lambda r: r if r.notna().all() else pd.Series(fallback, index=SCORED_HOURS), axis=1)

    # ------------------------------------------------------------------ ajuste
    def _finish_fit(self, hist, context):
        hist_end = hist.index.max()
        C = context[SCORED_HOURS].loc[self.hol_start:hist_end]
        C = C[C.notna().all(axis=1)]
        hol = C.index[is_holiday(C.index)]
        hol = pd.DatetimeIndex([f for f in hol if not (f - pd.Timedelta(days=REF_DAYS) <= COVID[1] and f >= COVID[0])])
        self.mu_, self.u_, self.w_, self.n_obs_ = None, {}, {}, 0
        if len(hol):
            y = np.log1p(C.loc[hol]).sub(level_series(context, hol, self.exclude_season), axis=0)
            delta = (y - self._ref_or_profile(hol, context).to_numpy()).dropna(how="any")
            if len(delta):
                ids = [holiday_identity(f) for f in delta.index]
                self.mu_, self.u_, self.w_ = eb_effects(delta.to_numpy(), ids)
                self.n_obs_ = len(delta)
        return super()._finish_fit(hist, context)

    # ------------------------------------------------------------------ valor esperado
    def expected_log(self, dates, context):
        e = super().expected_log(dates, context)
        if self.mu_ is None:
            return e
        dates = pd.DatetimeIndex(dates)
        hol = dates[is_holiday(dates)]
        if len(hol) == 0:
            return e
        ref = self._ref_or_profile(hol, context)
        lvl = level_series(context, hol, self.exclude_season)
        for d in hol:
            u = self.u_.get(holiday_identity(d), self.mu_)
            e.loc[d] = ref.loc[d].to_numpy() + u + lvl.loc[d]
        return e
