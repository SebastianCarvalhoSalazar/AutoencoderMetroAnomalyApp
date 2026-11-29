"""M1 — Perfil con efecto aleatorio por identidad de festivo (diseño pre-registrado en docs/investigacion_mixtos/PLAN.md;
no cambiar sin registrar la desviación en docs/BITACORA.md).

Salida: reports/investigacion_mixtos/m1.json y m1.md; corridas en reports/runs/{dev,holdout,ext2019}/ (ignoradas por git).
Uso: python scripts/investigacion_mixtos/m1_festivos.py [--reusar]
"""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from metro_anomaly.calendar import holiday_name
from metro_anomaly.detectors_mixtos import HolidayMixedProfileDetector
from metro_anomaly.evaluation import budget_threshold, metrics, paired_recall_diff, rolling_evaluate

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "investigacion_mixtos"
RUNS = ROOT / "reports" / "runs"
NAME = "perfil_mixto_festivos__peak_shift__s0.pkl"
BASE = "perfil_contextual__peak_shift__s0.pkl"
HOL_START = {"dev": "2019-01-01", "holdout": "2019-01-01", "ext2019": "2022-01-01"}  # réplica: solo festivos de DEV


def _run_eval():
    spec = importlib.util.spec_from_file_location("run_eval", ROOT / "scripts" / "run_eval.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def load(period, name):
    with open(RUNS / period / name, "rb") as fh:
        return pickle.load(fh)


def main(reusar=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rev = _run_eval()
    sel = yaml.safe_load(open(ROOT / "configs" / "seleccion.yaml"))
    thr_b = sel["baselines_umbral"]["perfil_contextual/peak_shift"]
    base = {p: load(p, BASE) for p in ("dev", "holdout", "ext2019")}

    # 0. Comprobación previa (si falla, se detiene)
    thr_rep = budget_threshold(base["dev"].real["score"])
    mb = {p: metrics(base[p], thr_b) for p in ("holdout", "ext2019")}
    ok = (abs(thr_rep - thr_b) < 1e-9 and round(mb["holdout"]["tasa_alertas_festivos"], 3) == 0.111
          and round(mb["ext2019"]["tasa_alertas_festivos"], 3) == 0.067)
    print("reproducción:", ok, thr_rep, mb["holdout"]["tasa_alertas_festivos"], mb["ext2019"]["tasa_alertas_festivos"], flush=True)
    if not ok:
        raise SystemExit("No se reproduce el vigente: se detiene (criterio del pre-registro).")

    W = rev.load_W()
    res = {}
    for p in ("dev", "holdout", "ext2019"):
        f = RUNS / p / NAME
        if reusar and f.exists():
            res[p] = load(p, NAME)
            continue
        fac = lambda hs=HOL_START[p]: HolidayMixedProfileDetector(agg="peak_shift", hol_start=hs)  # noqa: E731
        r = rolling_evaluate(fac, W, seed=0, **rev.PERIODS[p])
        r.meta = {"period": p, "detector": "perfil_mixto_festivos", "agg": "peak_shift", "seed": 0, "hol_start": HOL_START[p]}
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "wb") as fh:
            pickle.dump(r, fh)
        res[p] = r
        print(p, "ok", len(r.real), flush=True)

    thr = budget_threshold(res["dev"].real["score"])
    m = {p: metrics(res[p], thr) for p in ("dev", "holdout", "ext2019")}
    mdev_b = metrics(base["dev"], thr_b)
    diff = paired_recall_diff(res["holdout"], thr, base["holdout"], thr_b, "moderada", n_boot=2000, seed=0)
    h, e = m["holdout"], m["ext2019"]
    crit = {"c1_festivos_holdout_le_10pct": h["tasa_alertas_festivos"] <= 0.10,
            "c2_recall_moderado_sin_perdida": diff["ic_sup"] >= 0,
            "c3_D1_tasa_2_10pct_y_D4_T5_ge_095": 0.02 <= h["tasa_alertas"] <= 0.10 and h["recall_T5_perfil_festivo"] >= 0.95,
            "c4_replica_2019_festivos_le_vigente_y_D6": e["tasa_alertas_festivos"] <= round(mb["ext2019"]["tasa_alertas_festivos"], 3) and e["tasa_alertas"] <= 0.15}
    verdict = "CUMPLE" if all(crit.values()) else "NO CUMPLE"

    # Descriptivo: festivos en ambos modelos
    def fest(r_m, r_b, t_m):
        a, b = r_m.real[r_m.real["festivo"]], r_b.real[r_b.real["festivo"]]
        return pd.DataFrame({"festivo": [holiday_name(d) for d in a.index], "score_vigente": b["score"].reindex(a.index).round(2),
                             "alerta_vigente": b["score"].reindex(a.index) > thr_b, "score_m1": a["score"].round(2),
                             "alerta_m1": a["score"] > t_m}, index=a.index.date)
    F = {p: fest(res[p], base[p], thr) for p in ("holdout", "ext2019")}
    eff = {}
    for t in ("2023-12-01", "2024-01-01"):
        d = HolidayMixedProfileDetector(agg="peak_shift").fit(W.loc["2022-01-01": pd.Timestamp(t) - pd.Timedelta(days=1)], W)
        for k in ("Navidad", "Año Nuevo"):
            if k in d.u_:
                eff[f"{k} (ajuste {t[:7]})"] = {"u_medio": round(float(np.mean(d.u_[k])), 3), "mu_medio": round(float(np.mean(d.mu_)), 3),
                                               "peso_propio_medio": round(float(np.mean(d.w_[k])), 3), "n_obs_festivos": d.n_obs_}
    keys = ["tasa_alertas", "tasa_alertas_festivos", "recall_severa", "recall_moderada", "recall_leve", "recall_moderada_media",
            "recall_T5_perfil_festivo"]
    tab = pd.DataFrame({f"vigente {p}": {k: (mb.get(p) or mdev_b)[k] for k in keys} for p in ("holdout", "ext2019")} |
                       {f"M1 {p}": {k: m[p][k] for k in keys} for p in ("holdout", "ext2019")}).round(3)
    out = {"veredicto": verdict, "criterios": crit, "umbral_m1": thr, "umbral_vigente": thr_b, "metricas_m1": m,
           "metricas_vigente": {**mb, "dev": mdev_b}, "diferencia_recall_moderado": diff, "efectos": eff,
           "festivos": {p: F[p].reset_index().astype(str).to_dict(orient="records") for p in F},
           "reproduccion": {"ok": ok, "umbral": thr_rep}, "diseno": "docs/investigacion_mixtos/PLAN.md"}
    (OUT / "m1.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    md = ["# M1 — Efectos mixtos para festivos (generado por `scripts/investigacion_mixtos/m1_festivos.py`)", "",
          f"Diseño y criterio pre-registrados en `docs/investigacion_mixtos/PLAN.md`. **Veredicto: {verdict}.**", "",
          f"Reproducción del vigente: {ok}. Umbral M1 (p95 de DEV) = {thr:.4f}; vigente = {thr_b:.4f}.", "",
          "Criterios: " + ", ".join(f"{k} = {'sí' if v else 'no'}" for k, v in crit.items()), "",
          f"Diferencia de recall moderado (M1 − vigente), holdout: {diff['diferencia']:+.4f} [{diff['ic_inf']:+.4f}; {diff['ic_sup']:+.4f}] (n = {diff['n']})", "",
          tab.to_markdown(), "", f"DEV: festivos M1 = {m['dev']['tasa_alertas_festivos']:.3f}; vigente = {mdev_b['tasa_alertas_festivos']:.3f}", "",
          "## Festivos del holdout", "", F["holdout"].to_markdown(), "", "## Festivos de 2019 (réplica)", "", F["ext2019"].to_markdown(), "",
          "## Efectos estimados (media sobre las 19 horas, escala log)", "", pd.DataFrame(eff).T.to_markdown(), ""]
    (OUT / "m1.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main("--reusar" in sys.argv)
