"""QuantLab V2.9 - Collecte 16 ans Euronext PEA (2010-2026) + Macro US/BCE & Audit.

Sources 100 % gratuites, zero cle API, aucune modification des versions V1.7 a V2.8 :
- ETF PEA long historique (depuis 2010) : CW8.PA, MSE.PA, CAC.PA, JPN.PA, AEEM.PA (lancement fin 2010)
- ETF PEA etendus (lancement 2013-2014) : ESE.PA, PUST.PA, RS2K.PA (eligibilite dynamique >= 252 seances)
- Proxy monetaire EUR €STR (depuis 2010) : XEON.DE (proxy historique documente de l'ETF PEA CSH2.PA,
  avec frais de gestion TER explicite 0,10 %/an et frais de courtage BoursoBank sur la poche defensive)
- Indicateurs macro gratuits (strictement < t) : ^VIX, ^TNX, ^IRX + taux officiel BCE eurofxref-hist.zip

REGLE ANTI-LOOK-AHEAD FUSEAU HORAIRE :
Euronext Paris cloture a 17h30 CET/CEST ; les marches US cloturent a 16h00 ET (22h00 CET/CEST).
Tout alignement macro US/BCE sur la date Euronext t utilise strictement `allow_exact_matches=False`
(derniere cloture US/BCE strictement anterieure a t, soit <= t - 1).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
PRIVE = ROOT / "PRIVE"
V28_ECB_ZIP = WORK / "QuantLab_PEA_Bourso_V2_8" / "PRIVE" / "eurofxref-hist.zip"

PEA_CORE_16Y = ["CW8.PA", "MSE.PA", "CAC.PA", "JPN.PA", "AEEM.PA"]
PEA_EXTENDED = ["ESE.PA", "PUST.PA", "RS2K.PA"]
PEA_BENCH = "CW8.PA"
PEA_REGIONAL_ALL = ["MSE.PA", "CAC.PA", "JPN.PA", "AEEM.PA", "ESE.PA", "PUST.PA", "RS2K.PA"]
PEA_SATELLITE_POOL = ["ESE.PA", "PUST.PA", "MSE.PA", "CAC.PA", "JPN.PA", "AEEM.PA"]
PEA_ALL_ETFS = PEA_CORE_16Y + PEA_EXTENDED
ESTR_PROXY = "XEON.DE"
ESTR_ANNUAL_TER = 0.0010  # 0,10 % TER annuel explicite (proxy CSH2.PA)
MACRO_SYMBOLS = ["^VIX", "^TNX", "^IRX"]
ELIGIBILITY_MIN_SESSIONS = 252

ETF_META = {
    "CW8.PA": {"name": "Amundi MSCI World UCITS ETF PEA", "region": "Monde", "pea": True, "tier": "core_16y"},
    "MSE.PA": {"name": "Amundi EURO STOXX 50 UCITS ETF PEA", "region": "Zone Euro", "pea": True, "tier": "core_16y"},
    "CAC.PA": {"name": "Amundi CAC 40 UCITS ETF PEA", "region": "France", "pea": True, "tier": "core_16y"},
    "JPN.PA": {"name": "Amundi PEA MSCI Japan UCITS ETF", "region": "Japon", "pea": True, "tier": "core_16y"},
    "AEEM.PA": {"name": "Amundi PEA MSCI Emerging Markets UCITS ETF", "region": "Emergents", "pea": True, "tier": "core_16y"},
    "ESE.PA": {"name": "BNP Paribas Easy S&P 500 UCITS ETF PEA", "region": "USA Large Cap", "pea": True, "tier": "extended_2013"},
    "PUST.PA": {"name": "Amundi PEA Nasdaq-100 UCITS ETF", "region": "USA Tech", "pea": True, "tier": "extended_2014"},
    "RS2K.PA": {"name": "Amundi PEA Russell 2000 UCITS ETF", "region": "USA Small Cap", "pea": True, "tier": "extended_2014"},
    "XEON.DE": {
        "name": "Xtrackers II EUR Overnight Rate Swap (Proxy historique CSH2.PA -0,10 % TER)",
        "region": "Monetaire EUR €STR",
        "pea": False,
        "tier": "estr_proxy",
    },
}

START_FETCH = "2009-09-01"  # Tampon pre-2010 pour 63j EUR/USD & 20j VIX sans NaN au 2010-01-04
COMMON_START = "2010-01-04"
ECB_HIST_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"


def default_end_date() -> str:
    """Date de fin exclusive dynamique (aujourd'hui UTC + 1 jour)."""
    return (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat()


def safe_filename(symbol: str) -> str:
    return f"yf_{symbol.replace('^', 'IDX_').replace('.', '_')}.csv"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def verify_plan_freeze() -> str:
    expected = (ROOT / "PLAN_V29.sha256").read_text(encoding="utf-8").strip().split()[0]
    actual = sha256_file(ROOT / "PLAN_V29.md")
    if actual != expected:
        raise ValueError(f"PLAN_V29.md modifie : attendu {expected}, observe {actual}")
    return actual


def fetch_yf_symbol(
    symbol: str,
    is_macro: bool = False,
    force: bool = False,
    end_date: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    PRIVE.mkdir(parents=True, exist_ok=True)
    out_csv = PRIVE / safe_filename(symbol)
    meta_repairs = {"repaired_ohlc_rows": 0, "dropped_invalid_rows": 0}

    if out_csv.exists() and not force:
        df = pd.read_csv(out_csv, parse_dates=["date"]).set_index("date").sort_index()
        return df, meta_repairs

    eff_end = end_date if end_date is not None else default_end_date()
    ticker = yf.Ticker(symbol)
    hist = ticker.history(
        start=START_FETCH,
        end=eff_end,
        interval="1d",
        auto_adjust=False,
        actions=True,
    )
    if hist.empty:
        raise RuntimeError(f"Historique vide pour {symbol}")

    idx = pd.DatetimeIndex(hist.index)
    target_tz = "America/New_York" if is_macro else "Europe/Paris"
    if idx.tz is not None:
        idx = idx.tz_convert(target_tz).tz_localize(None)
    idx = idx.normalize()

    cols = {
        "open": hist["Open"].to_numpy(dtype=float),
        "high": hist["High"].to_numpy(dtype=float),
        "low": hist["Low"].to_numpy(dtype=float),
        "close": hist["Close"].to_numpy(dtype=float),
        "adj_close": hist["Adj Close"].to_numpy(dtype=float) if "Adj Close" in hist.columns else hist["Close"].to_numpy(dtype=float),
        "volume": hist["Volume"].to_numpy(dtype=float) if "Volume" in hist.columns else np.zeros(len(hist)),
        "dividends": hist["Dividends"].to_numpy(dtype=float) if "Dividends" in hist.columns else np.zeros(len(hist)),
        "stock_splits": hist["Stock Splits"].to_numpy(dtype=float) if "Stock Splits" in hist.columns else np.zeros(len(hist)),
    }
    df = pd.DataFrame(cols, index=idx)
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()

    valid_close = np.isfinite(df["close"]) & np.isfinite(df["adj_close"])
    if not is_macro or symbol == "^VIX":
        valid_close &= (df["close"] > 0) & (df["adj_close"] > 0)
    dropped = int((~valid_close).sum())
    if dropped > 0:
        df = df[valid_close].copy()
        meta_repairs["dropped_invalid_rows"] = dropped

    repaired = 0
    for col_name in ("open", "high", "low"):
        bad = ~np.isfinite(df[col_name])
        if not is_macro or symbol == "^VIX":
            bad |= df[col_name] <= 0
        if bad.any():
            repaired += int(bad.sum())
            df.loc[bad, col_name] = df.loc[bad, "close"]

    hi_fix = df["high"] < df[["open", "close"]].max(axis=1)
    lo_fix = df["low"] > df[["open", "close"]].min(axis=1)
    if hi_fix.any() or lo_fix.any():
        repaired += int((hi_fix | lo_fix).sum())
        df["high"] = np.maximum(df["high"], np.maximum(df["open"], df["close"]))
        df["low"] = np.minimum(df["low"], np.minimum(df["open"], df["close"]))

    df["volume"] = np.where(np.isfinite(df["volume"]) & (df["volume"] >= 0), df["volume"], 0.0)
    df["dividends"] = np.where(np.isfinite(df["dividends"]) & (df["dividends"] >= 0), df["dividends"], 0.0)
    df["stock_splits"] = np.where(np.isfinite(df["stock_splits"]) & (df["stock_splits"] >= 0), df["stock_splits"], 0.0)
    meta_repairs["repaired_ohlc_rows"] = repaired

    df.to_csv(out_csv)
    return df, meta_repairs


def fetch_ecb_fx(force: bool = False) -> tuple[pd.DataFrame, str]:
    PRIVE.mkdir(parents=True, exist_ok=True)
    zip_path = PRIVE / "eurofxref-hist.zip"
    csv_path = PRIVE / "ecb_usd_eur_v29.csv"

    source_used = "cache_local"
    if force or not zip_path.exists():
        try:
            req = urllib.request.Request(
                ECB_HIST_URL,
                headers={"User-Agent": "QuantLab-PEA-V2.9"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read()
            zip_path.write_bytes(raw)
            source_used = "ecb_live_download"
        except Exception:
            if V28_ECB_ZIP.exists():
                shutil.copyfile(V28_ECB_ZIP, zip_path)
                source_used = "v28_cache_readonly_copy"
            elif not zip_path.exists():
                raise

    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        raw_csv = zf.read(csv_names[0]).decode("utf-8")

    raw_df = pd.read_csv(io.StringIO(raw_csv))
    raw_df = raw_df[["Date", "USD"]].dropna()
    raw_df["date"] = pd.to_datetime(raw_df["Date"])
    raw_df["usd_per_eur"] = pd.to_numeric(raw_df["USD"], errors="coerce")
    raw_df = raw_df.dropna(subset=["usd_per_eur"]).sort_values("date")
    fx_df = raw_df[["date", "usd_per_eur"]].drop_duplicates("date", keep="last").set_index("date")
    fx_df["eur_per_usd"] = 1.0 / fx_df["usd_per_eur"]
    fx_df.to_csv(csv_path)
    return fx_df, source_used


def align_causal_macro(
    euronext_dates: pd.DatetimeIndex,
    macro_series: pd.Series,
    col_name: str,
) -> tuple[pd.Series, dict]:
    """Aligne une serie US/BCE sur les dates Euronext t avec STRICTEMENT date < t."""
    left = pd.DataFrame({"date": pd.DatetimeIndex(euronext_dates).sort_values()})
    right = (
        macro_series.dropna()
        .sort_index()
        .rename(col_name)
        .reset_index()
        .rename(columns={macro_series.index.name or "index": "macro_date"})
    )
    if "date" in right.columns and "macro_date" not in right.columns:
        right = right.rename(columns={"date": "macro_date"})
    merged = pd.merge_asof(
        left,
        right,
        left_on="date",
        right_on="macro_date",
        direction="backward",
        allow_exact_matches=False,
    )
    gaps_days = (merged["date"] - merged["macro_date"]).dt.days
    audit = {
        "series": col_name,
        "euronext_rows": int(len(left)),
        "missing_after_align": int(merged[col_name].isna().sum()),
        "min_lag_calendar_days": int(gaps_days.min()) if gaps_days.notna().any() else None,
        "median_lag_calendar_days": float(gaps_days.median()) if gaps_days.notna().any() else None,
        "max_lag_calendar_days": int(gaps_days.max()) if gaps_days.notna().any() else None,
        "us_holiday_ffill_days": int((gaps_days > 3).sum()),
        "strict_causal_lt_t": bool((merged["macro_date"] < merged["date"]).dropna().all()),
    }
    if not audit["strict_causal_lt_t"]:
        raise AssertionError(f"Violation causale sur {col_name} !")
    s = pd.Series(merged[col_name].to_numpy(dtype=float), index=euronext_dates, name=col_name)
    return s, audit


def load_aligned_dataset(
    end_date_inclusive: str | None = None,
    etf_frames: dict[str, pd.DataFrame] | None = None,
    macro_frames: dict[str, pd.DataFrame] | None = None,
    fx_frame: pd.DataFrame | None = None,
) -> dict:
    """Charge et aligne les ETF PEA sur 16 ans (2010-2026) avec eligibilite dynamique stricte.

    - Aucun backfill avant la vraie date de lancement d'un ETF (NaN avant inception).
    - `eligible[sym]` vaut True a partir du moment ou `sym` possede >= 252 seances reelles observees
      (inclus les seances pre-2010 si presentes dans le CSV) et des cours valides.
    - Pour `XEON.DE`, le prix ajuste net de TER (`0,10 %/an`) est calcule de facon causale et deterministe.
    """
    if etf_frames is None:
        etf_frames = {}
        for sym in PEA_ALL_ETFS + [ESTR_PROXY]:
            p = PRIVE / safe_filename(sym)
            etf_frames[sym] = pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()
    if macro_frames is None:
        macro_frames = {}
        for sym in MACRO_SYMBOLS:
            p = PRIVE / safe_filename(sym)
            macro_frames[sym] = pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()
    if fx_frame is None:
        fx_frame = pd.read_csv(PRIVE / "ecb_usd_eur_v29.csv", parse_dates=["date"]).set_index("date").sort_index()

    # Calendrier Euronext ancre sur CW8.PA depuis COMMON_START (2010-01-04)
    cal_idx = etf_frames[PEA_BENCH].index
    cal_idx = cal_idx[cal_idx >= pd.Timestamp(COMMON_START)]
    if end_date_inclusive is not None:
        cal_idx = cal_idx[cal_idx <= pd.Timestamp(end_date_inclusive)]
    cal_idx = pd.DatetimeIndex(cal_idx).sort_values()

    opens = pd.DataFrame(index=cal_idx, dtype=float)
    closes = pd.DataFrame(index=cal_idx, dtype=float)
    adj_closes = pd.DataFrame(index=cal_idx, dtype=float)
    volumes = pd.DataFrame(index=cal_idx, dtype=float)
    dividends = pd.DataFrame(index=cal_idx, dtype=float)
    eligible = pd.DataFrame(False, index=cal_idx, columns=PEA_ALL_ETFS + [ESTR_PROXY], dtype=bool)
    first_real_dates = {}
    first_eligible_dates = {}
    missing_after_inception = {}

    for sym in PEA_ALL_ETFS + [ESTR_PROXY]:
        src_df = etf_frames[sym]
        first_dt = src_df.index.min()
        first_real_dates[sym] = first_dt.strftime("%Y-%m-%d")

        # Nombre cumule d'observations reelles observees jusqu'a chaque date du calendrier
        real_dates_arr = src_df.index.to_numpy()
        obs_counts = np.searchsorted(real_dates_arr, cal_idx.to_numpy(), side="right")

        raw = src_df.reindex(cal_idx)
        after_inc = cal_idx >= first_dt
        miss_after = int(raw.loc[after_inc, "close"].isna().sum())
        missing_after_inception[sym] = miss_after

        # Forward-fill causal UNIQUEMENT apres inception (jamais avant le lancement -> NaN conserve)
        c_ff = raw["close"].ffill()
        a_ff = raw["adj_close"].ffill()
        o_ff = raw["open"].where(raw["open"].notna(), c_ff)
        v_ff = raw["volume"].fillna(0.0)
        d_ff = raw["dividends"].fillna(0.0)

        c_ff = c_ff.where(after_inc, np.nan)
        a_ff = a_ff.where(after_inc, np.nan)
        o_ff = o_ff.where(after_inc, np.nan)

        if sym == ESTR_PROXY:
            # Application explicite du TER annuel 0,10 % (proxy CSH2.PA) de maniere causale
            day_k = np.arange(len(cal_idx), dtype=float)
            ter_factor = (1.0 - ESTR_ANNUAL_TER) ** (day_k / 252.0)
            opens[sym] = o_ff * ter_factor
            closes[sym] = c_ff * ter_factor
            adj_closes[sym] = a_ff * ter_factor
        else:
            opens[sym] = o_ff
            closes[sym] = c_ff
            adj_closes[sym] = a_ff

        volumes[sym] = v_ff
        dividends[sym] = d_ff

        if sym == ESTR_PROXY:
            elig_s = after_inc & closes[sym].notna()
        else:
            elig_s = (obs_counts >= ELIGIBILITY_MIN_SESSIONS) & closes[sym].notna() & adj_closes[sym].notna()
        eligible[sym] = elig_s
        if bool(elig_s.any()):
            first_eligible_dates[sym] = cal_idx[elig_s][0].strftime("%Y-%m-%d")
        else:
            first_eligible_dates[sym] = None

    # Alignement strictement causal (< t) pour macro US et BCE
    vix_s, vix_aud = align_causal_macro(cal_idx, macro_frames["^VIX"]["close"], "vix_lag1")
    tnx_s, tnx_aud = align_causal_macro(cal_idx, macro_frames["^TNX"]["close"], "tnx_lag1")
    irx_s, irx_aud = align_causal_macro(cal_idx, macro_frames["^IRX"]["close"], "irx_lag1")
    fx_s, fx_aud = align_causal_macro(cal_idx, fx_frame["usd_per_eur"], "usd_eur_lag1")

    # Series pre-2010 alignees pour les variations causales (20j VIX, 63j FX) sans NaN en debut 2010
    vix_chg20_raw = macro_frames["^VIX"]["close"].pct_change(20)
    fx_ret63_raw = fx_frame["usd_per_eur"].pct_change(63)
    vix_chg20_s, _ = align_causal_macro(cal_idx, vix_chg20_raw, "vix_chg20_lag1")
    fx_ret63_s, _ = align_causal_macro(cal_idx, fx_ret63_raw, "fx_ret63_lag1")

    macro_df = pd.DataFrame(
        {
            "vix_lag1": vix_s,
            "vix_chg20_lag1": vix_chg20_s,
            "tnx_lag1": tnx_s,
            "irx_lag1": irx_s,
            "yc_slope_lag1": tnx_s - irx_s,
            "usd_eur_lag1": fx_s,
            "fx_ret63_lag1": fx_ret63_s,
        },
        index=cal_idx,
    )

    return {
        "dates": cal_idx,
        "open": opens,
        "close": closes,
        "adj_close": adj_closes,
        "volume": volumes,
        "dividends": dividends,
        "eligible": eligible,
        "macro": macro_df,
        "first_real_dates": first_real_dates,
        "first_eligible_dates": first_eligible_dates,
        "missing_after_inception": missing_after_inception,
        "macro_audit": {
            "^VIX": vix_aud,
            "^TNX": tnx_aud,
            "^IRX": irx_aud,
            "ECB_USD_EUR": fx_aud,
        },
    }


def collect_and_audit(force: bool = False, end_date: str | None = None) -> dict:
    plan_hash = verify_plan_freeze()
    PRIVE.mkdir(parents=True, exist_ok=True)

    etf_frames = {}
    macro_frames = {}
    repairs = {}

    for sym in PEA_ALL_ETFS + [ESTR_PROXY]:
        df, rep = fetch_yf_symbol(sym, is_macro=False, force=force, end_date=end_date)
        etf_frames[sym] = df
        repairs[sym] = rep

    for sym in MACRO_SYMBOLS:
        df, rep = fetch_yf_symbol(sym, is_macro=True, force=force, end_date=end_date)
        macro_frames[sym] = df
        repairs[sym] = rep

    fx_df, fx_source = fetch_ecb_fx(force=force)

    aligned = load_aligned_dataset(
        etf_frames=etf_frames,
        macro_frames=macro_frames,
        fx_frame=fx_df,
    )
    cal_idx = aligned["dates"]

    rows = []
    for sym in PEA_ALL_ETFS + [ESTR_PROXY]:
        df = etf_frames[sym]
        sub = df.loc[df.index >= pd.Timestamp(COMMON_START)]
        splits = sub.loc[sub["stock_splits"] > 0, "stock_splits"]
        divs = sub.loc[sub["dividends"] > 0, "dividends"]
        ret_daily = sub["adj_close"].pct_change().dropna()
        rows.append(
            {
                "symbol": sym,
                "category": (
                    "PEA_BENCH" if sym == PEA_BENCH else (
                        "ESTR_PROXY" if sym == ESTR_PROXY else (
                            "PEA_CORE_16Y" if sym in PEA_CORE_16Y else "PEA_EXTENDED"
                        )
                    )
                ),
                "name": ETF_META[sym]["name"],
                "region": ETF_META[sym]["region"],
                "timezone": "Europe/Paris",
                "first_date_in_file": df.index.min().strftime("%Y-%m-%d"),
                "first_date_since_2010": sub.index.min().strftime("%Y-%m-%d"),
                "first_eligible_252d": aligned["first_eligible_dates"][sym],
                "last_date": sub.index.max().strftime("%Y-%m-%d"),
                "rows_since_2010": int(len(sub)),
                "missing_after_inception": int(aligned["missing_after_inception"][sym]),
                "repaired_ohlc_rows": int(repairs[sym]["repaired_ohlc_rows"]),
                "dividend_events": int(len(divs)),
                "split_events": int(len(splits)),
                "last_close_eur": round(float(sub["close"].iloc[-1]), 4),
                "min_close_eur": round(float(sub["close"].min()), 4),
                "max_close_eur": round(float(sub["close"].max()), 4),
                "max_abs_daily_ret_pct": round(float(ret_daily.abs().max() * 100.0), 2),
                "strict_causal_lag": (
                    "Euronext_Close_t (-0.10%/an TER)" if sym == ESTR_PROXY else "Euronext_Close_t"
                ),
            }
        )

    for sym in MACRO_SYMBOLS:
        df = macro_frames[sym]
        sub = df.loc[df.index >= pd.Timestamp(COMMON_START)]
        ma = aligned["macro_audit"][sym]
        rows.append(
            {
                "symbol": sym,
                "category": "MACRO_US",
                "name": f"Indicateur US gratuit ({sym})",
                "region": "USA Macro",
                "timezone": "America/New_York",
                "first_date_in_file": df.index.min().strftime("%Y-%m-%d"),
                "first_date_since_2010": sub.index.min().strftime("%Y-%m-%d"),
                "first_eligible_252d": COMMON_START,
                "last_date": sub.index.max().strftime("%Y-%m-%d"),
                "rows_since_2010": int(len(sub)),
                "missing_after_inception": int(ma["missing_after_align"]),
                "repaired_ohlc_rows": int(repairs[sym]["repaired_ohlc_rows"]),
                "dividend_events": 0,
                "split_events": 0,
                "last_close_eur": round(float(sub["close"].iloc[-1]), 4),
                "min_close_eur": round(float(sub["close"].min()), 4),
                "max_close_eur": round(float(sub["close"].max()), 4),
                "max_abs_daily_ret_pct": 0.0,
                "strict_causal_lag": f"Strict < t (min {ma['min_lag_calendar_days']}j, ffill feries US={ma['us_holiday_ffill_days']})",
            }
        )

    fx_sub = fx_df.loc[fx_df.index >= pd.Timestamp(COMMON_START)]
    fx_aud = aligned["macro_audit"]["ECB_USD_EUR"]
    rows.append(
        {
            "symbol": "ECB_USD_EUR",
            "category": "MACRO_BCE",
            "name": "Taux officiel BCE USD/EUR",
            "region": "Zone Euro / USA",
            "timezone": "Europe/Frankfurt",
            "first_date_in_file": fx_df.index.min().strftime("%Y-%m-%d"),
            "first_date_since_2010": fx_sub.index.min().strftime("%Y-%m-%d"),
            "first_eligible_252d": COMMON_START,
            "last_date": fx_sub.index.max().strftime("%Y-%m-%d"),
            "rows_since_2010": int(len(fx_sub)),
            "missing_after_inception": int(fx_aud["missing_after_align"]),
            "repaired_ohlc_rows": 0,
            "dividend_events": 0,
            "split_events": 0,
            "last_close_eur": round(float(fx_sub["usd_per_eur"].iloc[-1]), 4),
            "min_close_eur": round(float(fx_sub["usd_per_eur"].min()), 4),
            "max_close_eur": round(float(fx_sub["usd_per_eur"].max()), 4),
            "max_abs_daily_ret_pct": round(float(fx_sub["usd_per_eur"].pct_change().dropna().abs().max() * 100.0), 2),
            "strict_causal_lag": f"Strict < t (min {fx_aud['min_lag_calendar_days']}j, source={fx_source})",
        }
    )

    audit_df = pd.DataFrame(rows)
    audit_df.to_csv(ROOT / "audit_v29.csv", index=False)

    tracked_files = {}
    for fname in sorted(
        [safe_filename(s) for s in PEA_ALL_ETFS + [ESTR_PROXY] + MACRO_SYMBOLS]
        + ["eurofxref-hist.zip", "ecb_usd_eur_v29.csv"]
    ):
        fpath = PRIVE / fname
        tracked_files[fname] = {
            "bytes": int(fpath.stat().st_size),
            "sha256": sha256_file(fpath),
        }

    manifest = {
        "version": "V2.9",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "plan_v29_sha256": plan_hash,
        "common_start": cal_idx.min().strftime("%Y-%m-%d"),
        "latest_date": cal_idx.max().strftime("%Y-%m-%d"),
        "aligned_euronext_sessions": int(len(cal_idx)),
        "estr_proxy": ESTR_PROXY,
        "estr_annual_ter": ESTR_ANNUAL_TER,
        "files": tracked_files,
    }
    (PRIVE / "manifest_v29.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    audit_summary = {
        "generated_utc": manifest["generated_utc"],
        "plan_v29_sha256": plan_hash,
        "common_start": manifest["common_start"],
        "latest_date": manifest["latest_date"],
        "aligned_euronext_sessions": manifest["aligned_euronext_sessions"],
        "ecb_source": fx_source,
        "first_eligible_dates": aligned["first_eligible_dates"],
        "macro_alignment_audit": aligned["macro_audit"],
        "symbols": rows,
    }
    (ROOT / "audit_v29.json").write_text(
        json.dumps(audit_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return audit_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="QuantLab V2.9 - Collecte 16 ans PEA & Macro.")
    parser.add_argument("--force", action="store_true", help="Re-telecharge toutes les series.")
    parser.add_argument("--end-date", type=str, default=None, help="Date de fin exclusive YYYY-MM-DD.")
    args = parser.parse_args()
    summary = collect_and_audit(force=args.force, end_date=args.end_date)
    print(
        f"Collecte V2.9 OK : {summary['aligned_euronext_sessions']} seances Euronext alignees "
        f"({summary['common_start']} -> {summary['latest_date']}), {len(summary['symbols'])} series auditees."
    )
    for sym, edate in summary["first_eligible_dates"].items():
        print(f"  eligibilite >=252j {sym:8s} : {edate}")


if __name__ == "__main__":
    main()
