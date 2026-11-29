import numpy as np
import pandas as pd

from metro_anomaly import calendar as C


def test_fixed_and_moved_holidays():
    # 2023-01-01 (Año Nuevo, domingo); 2023-01-09 (Reyes trasladado a lunes); 2023-07-20 (fijo)
    d = pd.to_datetime(["2023-01-01", "2023-01-06", "2023-01-09", "2023-07-20", "2023-07-21"])
    assert C.is_holiday(d).tolist() == [True, False, True, True, False]


def test_easter_based_holidays_2024():
    # Semana Santa 2024: jueves 28/03 y viernes 29/03
    assert C.is_holiday(pd.to_datetime(["2024-03-28", "2024-03-29", "2024-03-27"])).tolist() == [True, True, False]


def test_day_type():
    d = pd.to_datetime(["2023-03-15", "2023-03-18", "2023-03-19", "2023-03-20", "2023-12-24", "2023-12-25", "2022-12-24"])
    # mié, sáb, dom, lun festivo (San José), 24/12/2023 domingo (especial), Navidad, 24/12/2022 sábado (especial)
    assert C.day_type(d).tolist() == ["habil", "sabado", "domingo_festivo", "domingo_festivo", "especial", "domingo_festivo", "especial"]


def test_calendar_features_shape_and_values():
    d = pd.date_range("2023-01-01", "2023-12-31")
    f = C.calendar_features(d)
    assert len(f) == 365 and f.filter(like="dow_").sum(axis=1).eq(1).all()
    assert f.loc["2023-01-08", "vispera_festivo"] == 1 and f.loc["2023-01-10", "post_festivo"] == 1
    assert np.isfinite(f.to_numpy()).all()


def test_holiday_name():
    assert C.holiday_name("2023-12-25") is not None and C.holiday_name("2023-12-26") is None


def test_holiday_names_are_spanish_whatever_the_locale(monkeypatch):
    for lang in ("C.UTF-8", "en_US.UTF-8", ""):
        monkeypatch.setenv("LANG", lang)
        C._co.cache_clear()
        assert C.holiday_name("2023-12-25") == "Navidad"
        assert C.holiday_name("2024-01-08") == "Día de los Reyes Magos (observado)"
    C._co.cache_clear()


def test_holy_week_and_season():
    # Pascua 2023: 9 de abril -> Semana Santa (lunes a sábado) del 3 al 8 de abril
    d = pd.to_datetime(["2023-04-02", "2023-04-03", "2023-04-08", "2023-04-09", "2023-12-19", "2023-12-20", "2024-01-10", "2024-01-11"])
    assert C.is_holy_week(d).tolist() == [False, True, True, False, False, False, False, False]
    assert C.is_season(d).tolist() == [False, True, True, False, False, True, True, False]
    assert C.day_type_ext(pd.to_datetime(["2023-04-05", "2023-04-08", "2023-04-06", "2023-03-29"])).tolist() == [
        "habil_temporada", "sabado_temporada", "domingo_festivo", "habil"]


def test_event_note():
    assert "Elecciones territoriales" in C.event_note("2023-10-29")
    assert "Semana Santa" in C.event_note("2023-04-05")
    assert C.event_note("2023-03-15") is None


def test_event_note_early_closure():
    assert C.EARLY_CLOSURE_NOTE in C.event_note("2023-12-24")
    assert C.EARLY_CLOSURE_NOTE in C.event_note("2022-12-31")
    assert C.EARLY_CLOSURE_NOTE not in (C.event_note("2023-12-25") or "")
