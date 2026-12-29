"""QuantLab V4.0 - Collecteur Multi-Actifs (Panel US-20Y + Panel EU-UCITS + ^VIX) & Audit d'Integrite.

- Telecharge et met en cache via yfinance (auto_adjust=False, actions=True) :
    * Panel US-20Y (9 actifs, 2007 -> aujourd'hui) :
        Actions      : SPY, EFA, EEM
        Or/Commod.   : GLD, DBC
        Obligations  : TLT, IEF
        Cash Yield   : SHV (US T-Bills courts)
        Crypto dyn.  : BTC-USD (depuis 2014-09-17, eligible >= 200 seances, zero backfill)
    * Panel EU-UCITS (11 actifs EUR, 2010 -> aujourd'hui, ZERO frais FX) :
        Actions EUR  : CW8.PA, MSE.PA, JPN.PA, AEEM.PA (eligible >= 200 seances)
        Or EUR       : 4GLD.DE
        Commod. EUR  : EXXY.DE
        Oblig. EUR   : XGLE.DE, SXRM.DE
        Cash EURSTR  : XEON.DE (-0,10 %/an TER conservateur applique dans le moteur)
        Crypto EUR   : BTC-EUR, ETH-EUR (depuis 2018-01-01, eligible >= 200 seances, zero backfill)
    * Macro : ^VIX (strictement decale t-1 pour EU-UCITS : aucune fuite US -> EU meme jour !)
- Verifie l'integrite OHLCV, la coherence Total Return (Adj Close vs Close + Dividends/Splits),
  les dates d'eligibilite dynamique (>= 200 seances) et les jours feries d'echange.
- Ecrit PRIVE/*.csv, PRIVE/manifest_v40.json (SHA-256), audit_v40.csv et audit_v40.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
PRIVE = ROOT / "PRIVE"
MANIFEST_PATH = PRIVE / "manifest_v40.json"
AUDIT_CSV_PATH = ROOT / "audit_v40.csv"
AUDIT_JSON_PATH = ROOT / "audit_v40.json"

MIN_ELIGIBLE_DAYS = 200
UTC = timezone.utc


def default_end_date() -> str:
    """Date de fin exclusive dynamique (demain UTC) pour que le bot Cloud avance chaque jour."""
    return (datetime.now(UTC).date() + timedelta(days=1)).isoformat()

US_START_DATE = "2007-01-01"
EU_START_DATE = "2010-01-01"
CRYPTO_EU_START_DATE = "2018-01-01"

US_PANEL_META = {
    "SPY": {"name": "SPDR S&P 500 ETF", "asset_class": "Equities", "role": "risky", "currency": "USD", "start": US_START_DATE},
    "EFA": {"name": "iShares MSCI EAFE ETF", "asset_class": "Equities", "role": "risky", "currency": "USD", "start": US_START_DATE},
    "EEM": {"name": "iShares MSCI Emerging Markets", "asset_class": "Equities", "role": "risky", "currency": "USD", "start": US_START_DATE},
    "GLD": {"name": "SPDR Gold Shares", "asset_class": "Gold", "role": "risky", "currency": "USD", "start": US_START_DATE},
    "DBC": {"name": "Invesco DB Commodity Index", "asset_class": "Commodities", "role": "risky", "currency": "USD", "start": US_START_DATE},
    "TLT": {"name": "iShares 20+ Year Treasury Bond", "asset_class": "Bonds", "role": "risky", "currency": "USD", "start": US_START_DATE},
    "IEF": {"name": "iShares 7-10 Year Treasury Bond", "asset_class": "Bonds", "role": "risky", "currency": "USD", "start": US_START_DATE},
    "SHV": {"name": "iShares Short Treasury Bond", "asset_class": "CashYield", "role": "cash", "currency": "USD", "start": US_START_DATE},
    "BTC-USD": {"name": "Bitcoin USD (Dynamic Satellite)", "asset_class": "Crypto", "role": "risky", "currency": "USD", "start": "2014-09-17"},
}

EU_PANEL_META = {
    "CW8.PA": {"name": "Amundi MSCI World UCITS EUR", "asset_class": "Equities", "role": "risky", "currency": "EUR", "start": EU_START_DATE},
    "MSE.PA": {"name": "Amundi Euro Stoxx 50 UCITS EUR", "asset_class": "Equities", "role": "risky", "currency": "EUR", "start": EU_START_DATE},
    "JPN.PA": {"name": "Amundi MSCI Japan UCITS EUR", "asset_class": "Equities", "role": "risky", "currency": "EUR", "start": EU_START_DATE},
    "AEEM.PA": {"name": "Amundi MSCI Emerging UCITS EUR", "asset_class": "Equities", "role": "risky", "currency": "EUR", "start": EU_START_DATE},
    "4GLD.DE": {"name": "Xetra-Gold Physical EUR ETC", "asset_class": "Gold", "role": "risky", "currency": "EUR", "start": EU_START_DATE},
    "EXXY.DE": {"name": "iShares Diversified Commodity EUR", "asset_class": "Commodities", "role": "risky", "currency": "EUR", "start": EU_START_DATE},
    "XGLE.DE": {"name": "Xtrackers Eurozone Gov Bond EUR", "asset_class": "Bonds", "role": "risky", "currency": "EUR", "start": EU_START_DATE},
    "SXRM.DE": {"name": "iShares USD Treasury 7-10y EUR", "asset_class": "Bonds", "role": "risky", "currency": "EUR", "start": EU_START_DATE},
    "XEON.DE": {"name": "Xtrackers II EUR Overnight (€STR)", "asset_class": "CashYield", "role": "cash", "currency": "EUR", "start": EU_START_DATE},
    "BTC-EUR": {"name": "Bitcoin EUR (Dynamic Satellite)", "asset_class": "Crypto", "role": "risky", "currency": "EUR", "start": CRYPTO_EU_START_DATE},
    "ETH-EUR": {"name": "Ethereum EUR (Dynamic Satellite)", "asset_class": "Crypto", "role": "risky", "currency": "EUR", "start": CRYPTO_EU_START_DATE},
}

PANEL_CONFIG = {
    "US": {
        "label": "US-20Y Global (2007-2026)",
        "currency": "USD",
        "master": "SPY",
        "cash_symbol": "SHV",
        "cash_ter_drag_annual": 0.0,  # SHV Adj Close est deja net de frais ETF
        "btc_symbol": "BTC-USD",
        "bench_eq": "SPY",
        "bench_bond": "IEF",
        "meta": US_PANEL_META,
        "tickers": list(US_PANEL_META.keys()),
        "risky_tickers": [k for k, v in US_PANEL_META.items() if v["role"] == "risky"],
        "crypto_tickers": [k for k, v in US_PANEL_META.items() if v["asset_class"] == "Crypto"],
    },
    "EU": {
        "label": "EU-UCITS EUR (2010-2026)",
        "currency": "EUR",
        "master": "CW8.PA",
        "cash_symbol": "XEON.DE",
        "cash_ter_drag_annual": 0.0010,  # -0,10 %/an TER conservateur exige par le plan
        "btc_symbol": "BTC-EUR",
        "bench_eq": "CW8.PA",
        "bench_bond": "XGLE.DE",
        "meta": EU_PANEL_META,
        "tickers": list(EU_PANEL_META.keys()),
        "risky_tickers": [k for k, v in EU_PANEL_META.items() if v["role"] == "risky"],
        "crypto_tickers": [k for k, v in EU_PANEL_META.items() if v["asset_class"] == "Crypto"],
    },
}

MACRO_TICKERS = {
    "^VIX": {"filename": "VIX.csv", "start": US_START_DATE, "name": "CBOE Volatility Index"},
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ticker_to_filename(symbol: str) -> str:
    if symbol in MACRO_TICKERS:
        return MACRO_TICKERS[symbol]["filename"]
    clean = symbol.replace("^", "").replace(".", "_").replace("-", "_")
    return f"{clean}.csv"


def verify_plan_freeze() -> str:
    plan_md = ROOT / "PLAN_V40.md"
    plan_sha = ROOT / "PLAN_V40.sha256"
    if not plan_md.is_file() or not plan_sha.is_file():
        raise FileNotFoundError("PLAN_V40.md ou PLAN_V40.sha256 introuvable !")
    expected = plan_sha.read_text(encoding="utf-8").strip().split()[0]
    actual = sha256_file(plan_md)
    if actual != expected:
        raise ValueError(f"PLAN_V40.md modifie par rapport au gel ({actual} != {expected}) !")
    return actual


def _normalize_yf_df(raw: pd.DataFrame) -> pd.DataFrame:
    cols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]
    if raw is None or raw.empty:
        return pd.DataFrame(columns=cols)
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.reset_index()
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    dt = pd.to_datetime(df[date_col], utc=True).dt.tz_convert(None)
    df["Date"] = dt.dt.strftime("%Y-%m-%d")
    if "Adj Close" not in df.columns:
        df["Adj Close"] = df["Close"]
    if "Dividends" not in df.columns:
        df["Dividends"] = 0.0
    if "Stock Splits" not in df.columns:
        df["Stock Splits"] = 0.0
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    for c in cols[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[cols].copy()


def _audit_and_clean_ticker(df: pd.DataFrame, symbol: str, is_macro: bool = False) -> tuple[pd.DataFrame, dict]:
    raw_rows = int(len(df))
    dup_dates = int(df["Date"].duplicated().sum()) if raw_rows > 0 else 0
    df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").reset_index(drop=True)

    # Remplissage propre des colonnes actions/volume
    df["Dividends"] = df["Dividends"].fillna(0.0).clip(lower=0.0)
    df["Stock Splits"] = df["Stock Splits"].fillna(0.0).clip(lower=0.0)
    df["Volume"] = df["Volume"].fillna(0.0).clip(lower=0.0)

    # Filtrage prix strictement finis et positifs
    req_cols = ["Close"] if is_macro else ["Open", "High", "Low", "Close", "Adj Close"]
    finite_pos = np.ones(len(df), dtype=bool)
    for c in req_cols:
        vals = df[c].to_numpy(dtype=float)
        finite_pos &= np.isfinite(vals) & (vals > 0.0)
    non_pos_or_nan = int((~finite_pos).sum())
    df = df.loc[finite_pos].copy().reset_index(drop=True)

    if is_macro:
        for c in ("Open", "High", "Low", "Adj Close"):
            bad = ~np.isfinite(df[c].to_numpy(dtype=float)) | (df[c].to_numpy(dtype=float) <= 0.0)
            if np.any(bad):
                df.loc[bad, c] = df.loc[bad, "Close"]

    o = df["Open"].to_numpy(dtype=float)
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    ac = df["Adj Close"].to_numpy(dtype=float)
    div = df["Dividends"].to_numpy(dtype=float)
    spl = df["Stock Splits"].to_numpy(dtype=float)

    oc_min = np.minimum(o, c)
    oc_max = np.maximum(o, c)
    tol = 1e-8
    raw_ohlc_violations = int(np.sum((l > oc_min + tol) | (h < oc_max - tol) | (l > h + tol)))
    if raw_ohlc_violations > 0:
        df["Low"] = np.minimum(l, oc_min)
        df["High"] = np.maximum(h, oc_max)

    # Controle Total Return (Adj Close vs Close + Dividends)
    # Sous yfinance auto_adjust=False, Close et Dividends sont deja ajustes des splits ;
    # le rendement journalier Total Return est (Close[t] + Div[t]) / Close[t-1] - 1.
    n_div = int(np.sum(div > 0.0))
    n_spl = int(np.sum(spl > 0.0))
    tr_diffs_bps: list[float] = []
    if len(df) >= 2 and not is_macro:
        r_adj = ac[1:] / ac[:-1] - 1.0
        r_tr = (c[1:] + div[1:]) / c[:-1] - 1.0
        valid_r = np.isfinite(r_adj) & np.isfinite(r_tr)
        if np.any(valid_r):
            diff_bps = np.abs(r_adj[valid_r] - r_tr[valid_r]) * 10000.0
            tr_diffs_bps = diff_bps.tolist()

    med_tr_diff_bps = round(float(np.median(tr_diffs_bps)), 3) if tr_diffs_bps else 0.0
    p99_tr_diff_bps = round(float(np.percentile(tr_diffs_bps, 99)), 3) if tr_diffs_bps else 0.0
    max_tr_diff_bps = round(float(np.max(tr_diffs_bps)), 3) if tr_diffs_bps else 0.0

    # Verification post-nettoyage OHLC
    l2 = df["Low"].to_numpy(dtype=float)
    h2 = df["High"].to_numpy(dtype=float)
    o2 = df["Open"].to_numpy(dtype=float)
    c2 = df["Close"].to_numpy(dtype=float)
    post_violations = int(np.sum((l2 > np.minimum(o2, c2) + 1e-10) | (h2 < np.maximum(o2, c2) - 1e-10) | (l2 > h2 + 1e-10)))

    audit_row = {
        "symbol": symbol,
        "raw_rows": raw_rows,
        "clean_rows": int(len(df)),
        "duplicate_dates_removed": dup_dates,
        "invalid_rows_removed": non_pos_or_nan,
        "raw_ohlc_violations_repaired": raw_ohlc_violations,
        "post_ohlc_violations": post_violations,
        "first_date": str(df["Date"].iloc[0]) if len(df) else "",
        "last_date": str(df["Date"].iloc[-1]) if len(df) else "",
        "n_dividends": n_div,
        "n_splits": n_spl,
        "tr_median_diff_bps": med_tr_diff_bps,
        "tr_p99_diff_bps": p99_tr_diff_bps,
        "tr_max_diff_bps": max_tr_diff_bps,
    }
    return df, audit_row


def _download_single(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    raw = yf.download(
        symbol,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=False,
        actions=True,
        progress=False,
        threads=False,
    )
    return _normalize_yf_df(raw)


def _compute_alignment_audit(panel_id: str, frames: dict[str, pd.DataFrame]) -> dict:
    cfg = PANEL_CONFIG[panel_id]
    master_sym = cfg["master"]
    master_dates = pd.DatetimeIndex(pd.to_datetime(frames[master_sym]["Date"])).sort_values().unique()
    n_master = len(master_dates)
    per_ticker = {}
    for sym in cfg["tickers"]:
        df = frames[sym].copy()
        df["dt"] = pd.to_datetime(df["Date"])
        df = df.set_index("dt").sort_index()
        first_dt = df.index[0]
        # Jours du calendrier maitre >= first_dt
        active_cal = master_dates[master_dates >= first_dt]
        observed = active_cal.isin(df.index)
        n_active = int(len(active_cal))
        n_obs = int(observed.sum())
        n_ffill = int(n_active - n_obs)
        # Eligibilite dynamique >= MIN_ELIGIBLE_DAYS seances alignees non-NaN
        elig_date = active_cal[MIN_ELIGIBLE_DAYS - 1].date().isoformat() if n_active >= MIN_ELIGIBLE_DAYS else ""
        per_ticker[sym] = {
            "panel": panel_id,
            "asset_class": cfg["meta"][sym]["asset_class"],
            "role": cfg["meta"][sym]["role"],
            "master_sessions": n_master,
            "active_sessions": n_active,
            "observed_sessions": n_obs,
            "holiday_ffill_sessions": n_ffill,
            "ffill_ratio": round(n_ffill / max(n_active, 1), 6),
            "eligible_date_200d": elig_date,
            "pre_listing_nan_sessions": int(n_master - n_active),
        }
    return {
        "panel": panel_id,
        "master_symbol": master_sym,
        "master_sessions": n_master,
        "start_date": master_dates[0].date().isoformat(),
        "end_date": master_dates[-1].date().isoformat(),
        "tickers": per_ticker,
    }


def collect_all_data(force: bool = False, end_date: str | None = None) -> dict:
    verify_plan_freeze()
    PRIVE.mkdir(parents=True, exist_ok=True)
    effective_end = end_date if end_date is not None else default_end_date()

    # Liste unique de tous les tickers a collecter
    specs: list[tuple[str, str, str, bool]] = []
    for sym, meta in US_PANEL_META.items():
        specs.append((sym, "US", meta["start"], False))
    for sym, meta in EU_PANEL_META.items():
        specs.append((sym, "EU", meta["start"], False))
    for sym, meta in MACRO_TICKERS.items():
        specs.append((sym, "MACRO", meta["start"], True))

    frames: dict[str, pd.DataFrame] = {}
    audit_rows: list[dict] = []
    manifest_files: dict[str, dict] = {}

    for sym, panel_tag, start_d, is_macro in specs:
        fname = ticker_to_filename(sym)
        fpath = PRIVE / fname
        if fpath.is_file() and not force:
            df_raw = pd.read_csv(fpath)
            df_clean, arow = _audit_and_clean_ticker(df_raw, sym, is_macro=is_macro)
        else:
            df_dl = _download_single(sym, start_d, effective_end)
            if df_dl.empty:
                raise RuntimeError(f"Echec telechargement yfinance pour {sym} ({start_d} -> {effective_end})")
            df_clean, arow = _audit_and_clean_ticker(df_dl, sym, is_macro=is_macro)
            df_clean.to_csv(fpath, index=False)

        frames[sym] = df_clean
        arow["panel"] = panel_tag
        arow["file"] = fname
        arow["sha256"] = sha256_file(fpath)
        audit_rows.append(arow)
        manifest_files[fname] = {
            "symbol": sym,
            "panel": panel_tag,
            "rows": int(len(df_clean)),
            "first_date": arow["first_date"],
            "last_date": arow["last_date"],
            "sha256": arow["sha256"],
        }

    # Audit d'alignement calendaire & jours feries pour US et EU
    align_us = _compute_alignment_audit("US", frames)
    align_eu = _compute_alignment_audit("EU", frames)

    # Enrichir audit_rows avec eligibilite & ffill
    for arow in audit_rows:
        sym = arow["symbol"]
        if arow["panel"] == "US":
            info = align_us["tickers"][sym]
            arow.update({
                "asset_class": info["asset_class"],
                "eligible_date_200d": info["eligible_date_200d"],
                "holiday_ffill_sessions": info["holiday_ffill_sessions"],
                "pre_listing_nan_sessions": info["pre_listing_nan_sessions"],
            })
        elif arow["panel"] == "EU":
            info = align_eu["tickers"][sym]
            arow.update({
                "asset_class": info["asset_class"],
                "eligible_date_200d": info["eligible_date_200d"],
                "holiday_ffill_sessions": info["holiday_ffill_sessions"],
                "pre_listing_nan_sessions": info["pre_listing_nan_sessions"],
            })
        else:
            arow.update({
                "asset_class": "Macro",
                "eligible_date_200d": arow["first_date"],
                "holiday_ffill_sessions": 0,
                "pre_listing_nan_sessions": 0,
            })

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(AUDIT_CSV_PATH, index=False)

    manifest_obj = {
        "version": "V4.0",
        "generated_utc": datetime.now(UTC).isoformat(),
        "end_date_exclusive": effective_end,
        "min_eligible_days": MIN_ELIGIBLE_DAYS,
        "vix_eu_lag_rule": "strictly_prior_date_t_minus_1",
        "files": manifest_files,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    audit_summary = {
        "version": "V4.0",
        "generated_utc": manifest_obj["generated_utc"],
        "min_eligible_days": MIN_ELIGIBLE_DAYS,
        "panels": {"US": align_us, "EU": align_eu},
        "tickers": audit_rows,
        "total_files": len(manifest_files),
        "post_ohlc_violations_total": int(sum(r["post_ohlc_violations"] for r in audit_rows)),
        "vix_lag_rule": "Strictly prior trading date (< date[t]) for EU-UCITS (zero same-day US->EU leakage).",
    }
    AUDIT_JSON_PATH.write_text(json.dumps(audit_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit_summary


def load_aligned_panel(
    panel_id: str,
    prive_dir: Path = PRIVE,
    raw_frames_override: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """Charge un panel aligne (US ou EU) avec OHLC ajuste Total-Return, ffill causal
    uniquement apres premiere cotation (zero backfill), eligibilite >= 200 seances,
    et ^VIX strictement decale (< date[t])."""
    if panel_id not in PANEL_CONFIG:
        raise ValueError(f"Panel inconnu : {panel_id}")
    cfg = PANEL_CONFIG[panel_id]
    tickers = cfg["tickers"]

    def _read_sym(sym: str) -> pd.DataFrame:
        if raw_frames_override is not None and sym in raw_frames_override:
            return raw_frames_override[sym].copy()
        p = prive_dir / ticker_to_filename(sym)
        if not p.is_file():
            raise FileNotFoundError(f"Fichier donnees absent : {p}. Lancez collecte_v40.py.")
        return pd.read_csv(p)

    master_df = _read_sym(cfg["master"])
    dates = pd.DatetimeIndex(pd.to_datetime(master_df["Date"])).sort_values().unique()
    n_days = len(dates)

    open_df = pd.DataFrame(index=dates, columns=tickers, dtype=float)
    high_df = pd.DataFrame(index=dates, columns=tickers, dtype=float)
    low_df = pd.DataFrame(index=dates, columns=tickers, dtype=float)
    close_df = pd.DataFrame(index=dates, columns=tickers, dtype=float)
    raw_close_df = pd.DataFrame(index=dates, columns=tickers, dtype=float)
    eligible_df = pd.DataFrame(False, index=dates, columns=tickers, dtype=bool)
    observed_df = pd.DataFrame(False, index=dates, columns=tickers, dtype=bool)
    eligible_dates: dict[str, str] = {}

    for sym in tickers:
        df = _read_sym(sym)
        df["dt"] = pd.to_datetime(df["Date"])
        df = df.drop_duplicates(subset=["dt"], keep="last").set_index("dt").sort_index()
        # Ajustement Total Return causal par barre (Adj Close / Close)
        c_raw = df["Close"].to_numpy(dtype=float)
        ac = df["Adj Close"].to_numpy(dtype=float)
        ratio = np.where((c_raw > 0.0) & np.isfinite(ac) & (ac > 0.0), ac / c_raw, 1.0)
        df_adj = pd.DataFrame(
            {
                "Open": df["Open"].to_numpy(dtype=float) * ratio,
                "High": df["High"].to_numpy(dtype=float) * ratio,
                "Low": df["Low"].to_numpy(dtype=float) * ratio,
                "Close": ac,
                "RawClose": c_raw,
            },
            index=df.index,
        )
        # Reindexation strictement causale : forward-fill UNIQUEMENT apres premiere date reelle
        # (jamais de backfill !)
        first_dt = df_adj.index[0]
        aligned = df_adj.reindex(dates)
        obs_mask = dates.isin(df_adj.index)
        observed_df[sym] = obs_mask

        # Forward-fill uniquement sur la plage >= first_dt
        active_mask = dates >= first_dt
        aligned_active = aligned.loc[active_mask].ffill()
        # Si first_dt n'etait pas un jour de bourse du calendrier maitre (ex: crypto samedi/dimanche),
        # on prend le dernier cours connu <= date[t] de facon strictement causale via merge_asof !
        if aligned_active["Close"].isna().any():
            cal_frame = pd.DataFrame({"dt": dates[active_mask]})
            src_frame = df_adj.reset_index().rename(columns={"dt": "dt"}).sort_values("dt")
            merged = pd.merge_asof(cal_frame, src_frame, on="dt", direction="backward")
            merged = merged.set_index("dt")
            aligned_active = merged

        open_df.loc[active_mask, sym] = aligned_active["Open"].to_numpy(dtype=float)
        high_df.loc[active_mask, sym] = aligned_active["High"].to_numpy(dtype=float)
        low_df.loc[active_mask, sym] = aligned_active["Low"].to_numpy(dtype=float)
        close_df.loc[active_mask, sym] = aligned_active["Close"].to_numpy(dtype=float)
        raw_close_df.loc[active_mask, sym] = aligned_active["RawClose"].to_numpy(dtype=float)

        # Jours feries d'une place unique (~observed apres premiere cotation) :
        # remplissage plat causal Open=High=Low=Close=prev_Close (aucun ecart Open[t-1] != Close[t-1]
        # ni amplitude intraday artificielle sur bourse fermee).
        holiday_mask = active_mask & (~obs_mask)
        if np.any(holiday_mask):
            prev_c = close_df.loc[holiday_mask, sym]
            open_df.loc[holiday_mask, sym] = prev_c
            high_df.loc[holiday_mask, sym] = prev_c
            low_df.loc[holiday_mask, sym] = prev_c

        # Comptage strict des seances alignees valides -> eligibilite >= 200
        valid_ser = close_df[sym].notna()
        cum_cnt = valid_ser.cumsum()
        elig_mask = valid_ser & (cum_cnt >= MIN_ELIGIBLE_DAYS)
        eligible_df[sym] = elig_mask
        elig_idx = dates[elig_mask.to_numpy(dtype=bool)]
        eligible_dates[sym] = elig_idx[0].date().isoformat() if len(elig_idx) else ""

    # Alignement ^VIX strictement decale : VIX_lag1[t] = derniere cloture ^VIX a date STRICTEMENT < date[t]
    vix_df = _read_sym("^VIX")
    vix_df["dt"] = pd.to_datetime(vix_df["Date"])
    vix_df = vix_df.drop_duplicates(subset=["dt"], keep="last").sort_values("dt")[["dt", "Close"]].rename(columns={"Close": "vix"})
    cal_df = pd.DataFrame({"dt": dates})
    # allow_exact_matches=False garantit que la cloture ^VIX du jour t n'est JAMAIS vue au jour t !
    vix_lag = pd.merge_asof(cal_df, vix_df, on="dt", direction="backward", allow_exact_matches=False)
    vix_lag_ser = pd.Series(vix_lag["vix"].to_numpy(dtype=float), index=dates, name="VIX_lag1")

    # Pour reference analytique US uniquement (non utilise en EU), VIX <= date[t]
    vix_same = pd.merge_asof(cal_df, vix_df, on="dt", direction="backward", allow_exact_matches=True)
    vix_same_ser = pd.Series(vix_same["vix"].to_numpy(dtype=float), index=dates, name="VIX_same_day")

    return {
        "panel_id": panel_id,
        "config": cfg,
        "dates": dates,
        "date_strs": [d.date().isoformat() for d in dates],
        "n_days": n_days,
        "tickers": tickers,
        "risky_tickers": cfg["risky_tickers"],
        "crypto_tickers": cfg["crypto_tickers"],
        "cash_symbol": cfg["cash_symbol"],
        "btc_symbol": cfg["btc_symbol"],
        "open": open_df,
        "high": high_df,
        "low": low_df,
        "close": close_df,
        "raw_close": raw_close_df,
        "eligible": eligible_df,
        "observed": observed_df,
        "eligible_dates": eligible_dates,
        "vix_lag1": vix_lag_ser,
        "vix_same_day": vix_same_ser,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="QuantLab V4.0 - Collecteur multi-actifs US-20Y + EU-UCITS + ^VIX.")
    parser.add_argument("--force", action="store_true", help="Re-telecharger tous les fichiers depuis yfinance.")
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="Date de fin exclusive YYYY-MM-DD (defaut dynamique : demain UTC).",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    summary = collect_all_data(force=args.force, end_date=args.end_date)
    us = summary["panels"]["US"]
    eu = summary["panels"]["EU"]
    print(f"Collecte V4.0 terminee : {summary['total_files']} fichiers verifies (violations OHLC post={summary['post_ohlc_violations_total']}).")
    print(f"  Panel US-20Y   : {us['start_date']} -> {us['end_date']} ({us['master_sessions']} seances, BTC-USD eligible {us['tickers']['BTC-USD']['eligible_date_200d']})")
    print(f"  Panel EU-UCITS : {eu['start_date']} -> {eu['end_date']} ({eu['master_sessions']} seances, AEEM {eu['tickers']['AEEM.PA']['eligible_date_200d']}, BTC-EUR {eu['tickers']['BTC-EUR']['eligible_date_200d']})")


if __name__ == "__main__":
    main()
