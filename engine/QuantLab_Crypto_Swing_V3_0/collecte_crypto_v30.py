"""QuantLab V3.0 - Collecteur Crypto Spot EUR (2018 -> aujourd'hui) & Audit Kraken Public.

- Telecharge et met en cache les bougies journalieres OHLCV EUR (365 j/an, UTC) via yfinance
  pour les 8 paires spot liquides :
    * Univers coeur 2018+ : BTC-EUR, ETH-EUR, BNB-EUR, XRP-EUR, ADA-EUR, LINK-EUR, LTC-EUR
    * Ajout dynamique 2020+ : SOL-EUR (zero backfill, eligible uniquement apres >= 100 jours reels)
- Audite l'integrite OHLCV (Low <= min(O,C) <= max(O,C) <= High, prix finis > 0, zero doublon).
- Interroge l'API publique Kraken Ticker (zero cle API) pour mesurer les spreads bid/ask reels EUR
  et croiser les prix avec yfinance (repli gracieux si hors ligne / rate-limit).
- Ecrit les CSV dans PRIVE/, le manifeste SHA-256 PRIVE/manifest_crypto_v30.json,
  audit_crypto_v30.csv et audit_crypto_v30.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parent
PRIVE = ROOT / "PRIVE"
MANIFEST_PATH = PRIVE / "manifest_crypto_v30.json"
AUDIT_CSV_PATH = ROOT / "audit_crypto_v30.csv"
AUDIT_JSON_PATH = ROOT / "audit_crypto_v30.json"

START_DATE = "2018-01-01"
DEFAULT_END_DATE = "2026-12-29"  # exclusif yfinance -> derniere bougie cloturee 2026-12-28
MIN_ELIGIBLE_DAYS = 100
BENCH_SYMBOL = "BTC-EUR"

CRYPTO_PAIRS = [
    "BTC-EUR",
    "ETH-EUR",
    "BNB-EUR",
    "XRP-EUR",
    "ADA-EUR",
    "LINK-EUR",
    "LTC-EUR",
    "SOL-EUR",
]

CRYPTO_META = {
    "BTC-EUR": {"name": "Bitcoin", "short": "BTC", "cohort": "core_2018", "kraken": "XXBTZEUR"},
    "ETH-EUR": {"name": "Ethereum", "short": "ETH", "cohort": "core_2018", "kraken": "XETHZEUR"},
    "BNB-EUR": {"name": "BNB", "short": "BNB", "cohort": "core_2018", "kraken": None},
    "XRP-EUR": {"name": "XRP", "short": "XRP", "cohort": "core_2018", "kraken": None},
    "ADA-EUR": {"name": "Cardano", "short": "ADA", "cohort": "core_2018", "kraken": None},
    "LINK-EUR": {"name": "Chainlink", "short": "LINK", "cohort": "core_2018", "kraken": None},
    "LTC-EUR": {"name": "Litecoin", "short": "LTC", "cohort": "core_2018", "kraken": None},
    "SOL-EUR": {"name": "Solana", "short": "SOL", "cohort": "dynamic_2020", "kraken": "SOLEUR"},
}

KRAKEN_TICKER_URL = "https://api.kraken.com/0/public/Ticker"
KRAKEN_PAIRS_QUERY = "XXBTZEUR,XETHZEUR,SOLEUR"
UTC = timezone.utc


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_plan_freeze() -> str:
    plan_md = ROOT / "PLAN_V30.md"
    plan_sha = ROOT / "PLAN_V30.sha256"
    if not plan_md.is_file() or not plan_sha.is_file():
        raise FileNotFoundError("PLAN_V30.md ou PLAN_V30.sha256 introuvable !")
    expected = plan_sha.read_text(encoding="utf-8").strip().split()[0]
    actual = sha256_file(plan_md)
    if actual != expected:
        raise ValueError(f"PLAN_V30.md modifie par rapport au gel ({actual} != {expected}) !")
    return actual


def _normalize_yf_df(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.reset_index()
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df["Date"] = pd.to_datetime(df[date_col], utc=True).dt.tz_convert(None).dt.strftime("%Y-%m-%d")
    cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    for c in cols[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[cols].copy()
    return df


def _audit_and_clean_ohlcv(df: pd.DataFrame, symbol: str) -> tuple[pd.DataFrame, dict]:
    raw_rows = int(len(df))
    dup_dates = int(df["Date"].duplicated().sum()) if raw_rows > 0 else 0
    df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").reset_index(drop=True)

    # Verification stricte des prix finis et positifs
    price_cols = ["Open", "High", "Low", "Close"]
    finite_pos = np.ones(len(df), dtype=bool)
    for c in price_cols:
        vals = df[c].to_numpy(dtype=float)
        finite_pos &= np.isfinite(vals) & (vals > 0.0)
    non_positive_or_nan = int((~finite_pos).sum())
    df = df.loc[finite_pos].copy().reset_index(drop=True)
    df["Volume"] = df["Volume"].fillna(0.0).clip(lower=0.0)

    # Audit OHLCV : Low <= min(O, C) <= max(O, C) <= High
    o = df["Open"].to_numpy(dtype=float)
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    oc_min = np.minimum(o, c)
    oc_max = np.maximum(o, c)
    tol = 1e-10
    raw_ohlc_violations = int(np.sum((l > oc_min + tol) | (h < oc_max - tol) | (l > h + tol)))

    if raw_ohlc_violations > 0:
        # Enveloppe minimale defensive si micro-glitch de flux fournisseur (jambe tracee dans l'audit)
        df["Low"] = np.minimum(l, oc_min)
        df["High"] = np.maximum(h, oc_max)

    # Re-verification post-nettoyage (doit etre exactement 0)
    o2 = df["Open"].to_numpy(dtype=float)
    h2 = df["High"].to_numpy(dtype=float)
    l2 = df["Low"].to_numpy(dtype=float)
    c2 = df["Close"].to_numpy(dtype=float)
    post_violations = int(np.sum((l2 > np.minimum(o2, c2) + tol) | (h2 < np.maximum(o2, c2) - tol)))

    first_date = str(df["Date"].iloc[0]) if len(df) else None
    last_date = str(df["Date"].iloc[-1]) if len(df) else None
    elig_idx = MIN_ELIGIBLE_DAYS - 1
    eligible_date = str(df["Date"].iloc[elig_idx]) if len(df) >= MIN_ELIGIBLE_DAYS else None

    if first_date and last_date:
        expected_cal_days = (date.fromisoformat(last_date) - date.fromisoformat(first_date)).days + 1
        missing_cal_days = max(0, expected_cal_days - len(df))
    else:
        expected_cal_days = 0
        missing_cal_days = 0

    audit_row = {
        "symbol": symbol,
        "name": CRYPTO_META[symbol]["name"],
        "cohort": CRYPTO_META[symbol]["cohort"],
        "rows": int(len(df)),
        "first_date": first_date,
        "last_date": last_date,
        "eligible_date_100d": eligible_date,
        "expected_cal_days": int(expected_cal_days),
        "missing_cal_days": int(missing_cal_days),
        "raw_duplicates": dup_dates,
        "dropped_invalid_rows": non_positive_or_nan,
        "raw_ohlc_violations": raw_ohlc_violations,
        "post_ohlc_violations": post_violations,
        "last_close_eur": round(float(df["Close"].iloc[-1]), 6) if len(df) else None,
    }
    return df, audit_row


def fetch_kraken_spread_crosscheck(yf_last_closes: dict[str, float], offline: bool = False) -> dict:
    """Interroge l'API publique Kraken Ticker (zero cle API) avec repli gracieux."""
    checked_utc = datetime.now(UTC).isoformat()
    if offline:
        return {
            "status": "offline_skipped",
            "checked_utc": checked_utc,
            "url": f"{KRAKEN_TICKER_URL}?pair={KRAKEN_PAIRS_QUERY}",
            "pairs": {},
            "avg_half_spread_bps": None,
            "note": "Requete Kraken ignoree (--offline).",
        }
    try:
        resp = requests.get(
            KRAKEN_TICKER_URL,
            params={"pair": KRAKEN_PAIRS_QUERY},
            headers={"User-Agent": "QuantLab-V30/1.0 (Educational Paper Bot)"},
            timeout=12,
        )
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("error"):
            return {
                "status": "api_error_fallback",
                "checked_utc": checked_utc,
                "url": f"{KRAKEN_TICKER_URL}?pair={KRAKEN_PAIRS_QUERY}",
                "error": payload["error"],
                "pairs": {},
                "avg_half_spread_bps": None,
                "note": "Erreur API Kraken geree sans blocage.",
            }

        res = payload.get("result", {})
        pair_map = {"XXBTZEUR": "BTC-EUR", "XETHZEUR": "ETH-EUR", "SOLEUR": "SOL-EUR"}
        out_pairs: dict[str, dict] = {}
        half_spreads = []
        for k_pair, yf_sym in pair_map.items():
            # Kraken peut renvoyer la cle canonique ou un alias
            info = res.get(k_pair)
            if info is None:
                for rk, rv in res.items():
                    if k_pair.replace("X", "").replace("Z", "") in rk.replace("X", "").replace("Z", ""):
                        info = rv
                        break
            if not info:
                continue
            ask = float(info["a"][0])
            bid = float(info["b"][0])
            last = float(info["c"][0])
            mid = 0.5 * (ask + bid)
            spread_bps = ((ask - bid) / mid) * 10000.0 if mid > 0 else 0.0
            half_spread_bps = 0.5 * spread_bps
            half_spreads.append(half_spread_bps)
            yf_px = yf_last_closes.get(yf_sym)
            diff_pct = ((last / yf_px) - 1.0) * 100.0 if (yf_px and yf_px > 0) else None
            out_pairs[yf_sym] = {
                "kraken_pair": k_pair,
                "bid_eur": round(bid, 4),
                "ask_eur": round(ask, 4),
                "mid_eur": round(mid, 4),
                "last_eur": round(last, 4),
                "spread_eur": round(ask - bid, 6),
                "spread_bps": round(spread_bps, 2),
                "half_spread_bps": round(half_spread_bps, 2),
                "yf_last_close_eur": round(yf_px, 4) if yf_px is not None else None,
                "diff_vs_yf_pct": round(diff_pct, 3) if diff_pct is not None else None,
            }

        avg_hs = round(float(np.mean(half_spreads)), 2) if half_spreads else None
        return {
            "status": "ok",
            "checked_utc": checked_utc,
            "url": f"{KRAKEN_TICKER_URL}?pair={KRAKEN_PAIRS_QUERY}",
            "pairs": out_pairs,
            "avg_half_spread_bps": avg_hs,
            "model_half_spread_bps": 5.0,
            "note": (
                f"Demi-spread reel moyen Kraken = {avg_hs:.2f} bps vs hypothese conservatrice moteur = 5,00 bps."
                if avg_hs is not None
                else "Aucune paire Kraken retournee."
            ),
        }
    except Exception as exc:
        return {
            "status": "offline_fallback",
            "checked_utc": checked_utc,
            "url": f"{KRAKEN_TICKER_URL}?pair={KRAKEN_PAIRS_QUERY}",
            "error": f"{type(exc).__name__}: {exc}",
            "pairs": {},
            "avg_half_spread_bps": None,
            "note": "Kraken indisponible/hors ligne — repli gracieux active.",
        }


def collect_all(
    end_date: str | None = None,
    force: bool = False,
    offline: bool = False,
) -> dict:
    """Telecharge (ou relit le cache) des 8 paires crypto EUR + manifeste SHA-256 + Kraken."""
    verify_plan_freeze()
    PRIVE.mkdir(parents=True, exist_ok=True)

    if end_date is None:
        # En mode cloud live sans --end-date : jusqu'a demain UTC (yfinance end exclusif)
        # En mode reproductible local, --end-date peut etre passe explicitement.
        today_utc = datetime.now(UTC).date()
        end_date = (today_utc + timedelta(days=1)).isoformat()

    audit_rows: list[dict] = []
    manifest_files: dict[str, dict] = {}
    yf_last_closes: dict[str, float] = {}

    for sym in CRYPTO_PAIRS:
        csv_path = PRIVE / f"{sym}.csv"
        if force or not csv_path.is_file():
            if offline and csv_path.is_file():
                df_raw = pd.read_csv(csv_path)
            else:
                raw = yf.download(
                    sym,
                    start=START_DATE,
                    end=end_date,
                    interval="1d",
                    auto_adjust=False,
                    progress=False,
                    threads=False,
                )
                df_raw = _normalize_yf_df(raw)
                if df_raw.empty:
                    raise RuntimeError(f"Aucune donnee yfinance recue pour {sym} ({START_DATE} -> {end_date})")
        else:
            df_raw = pd.read_csv(csv_path)

        df_clean, row_audit = _audit_and_clean_ohlcv(df_raw, sym)
        # Filtre de securite sur end_date (strictement < end_date)
        df_clean = df_clean[df_clean["Date"] < end_date].reset_index(drop=True)
        # Recalcul audit apres filtre end_date
        df_clean, row_audit = _audit_and_clean_ohlcv(df_clean, sym)

        if row_audit["post_ohlc_violations"] != 0:
            raise ValueError(f"Violations OHLCV persistantes sur {sym}")

        df_clean.to_csv(csv_path, index=False, lineterminator="\n")
        audit_rows.append(row_audit)
        yf_last_closes[sym] = float(df_clean["Close"].iloc[-1])
        manifest_files[csv_path.name] = {
            "symbol": sym,
            "sha256": sha256_file(csv_path),
            "rows": row_audit["rows"],
            "first_date": row_audit["first_date"],
            "last_date": row_audit["last_date"],
            "eligible_date_100d": row_audit["eligible_date_100d"],
        }

    kraken_check = fetch_kraken_spread_crosscheck(yf_last_closes, offline=offline)

    manifest = {
        "version": "V3.0",
        "generated_utc": datetime.now(UTC).isoformat(),
        "start_date": START_DATE,
        "end_date_exclusive": end_date,
        "min_eligible_days": MIN_ELIGIBLE_DAYS,
        "files": manifest_files,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(AUDIT_CSV_PATH, index=False, lineterminator="\n")

    btc_row = next(r for r in audit_rows if r["symbol"] == BENCH_SYMBOL)
    audit_summary = {
        "version": "V3.0",
        "generated_utc": manifest["generated_utc"],
        "start_date": START_DATE,
        "end_date_exclusive": end_date,
        "dataset_span": {
            "start": btc_row["first_date"],
            "end": btc_row["last_date"],
            "days": btc_row["rows"],
        },
        "min_eligible_days": MIN_ELIGIBLE_DAYS,
        "pairs_count": len(audit_rows),
        "total_post_ohlc_violations": int(sum(r["post_ohlc_violations"] for r in audit_rows)),
        "assets": audit_rows,
        "kraken_crosscheck": kraken_check,
    }
    AUDIT_JSON_PATH.write_text(json.dumps(audit_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit_summary


def load_aligned_crypto_dataset(prive_dir: Path = PRIVE) -> dict:
    """Charge les 8 CSV crypto EUR alignes sur le calendrier quotidien BTC-EUR (zero backfill pre-listing)."""
    btc_csv = prive_dir / f"{BENCH_SYMBOL}.csv"
    if not btc_csv.is_file():
        raise FileNotFoundError(f"Donnees crypto absentes : {btc_csv}. Lancer collecte_crypto_v30.py d'abord.")

    btc_df = pd.read_csv(btc_csv)
    dates = pd.to_datetime(btc_df["Date"])
    idx = pd.DatetimeIndex(dates)

    opens = pd.DataFrame(index=idx, columns=CRYPTO_PAIRS, dtype=float)
    highs = pd.DataFrame(index=idx, columns=CRYPTO_PAIRS, dtype=float)
    lows = pd.DataFrame(index=idx, columns=CRYPTO_PAIRS, dtype=float)
    closes = pd.DataFrame(index=idx, columns=CRYPTO_PAIRS, dtype=float)
    volumes = pd.DataFrame(index=idx, columns=CRYPTO_PAIRS, dtype=float)
    eligible = pd.DataFrame(False, index=idx, columns=CRYPTO_PAIRS, dtype=bool)
    first_real_dates: dict[str, str] = {}
    eligible_dates: dict[str, str | None] = {}

    for sym in CRYPTO_PAIRS:
        df = pd.read_csv(prive_dir / f"{sym}.csv")
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date").reindex(idx)

        valid_day = (
            df["Open"].notna()
            & df["High"].notna()
            & df["Low"].notna()
            & df["Close"].notna()
            & (df["Close"] > 0.0)
        )
        cum_real_days = valid_day.cumsum()

        # Zero backfill avant premiere cotation : on laisse NaN avant la premiere date reelle
        first_valid_pos = int(np.argmax(valid_day.to_numpy())) if valid_day.any() else len(idx)
        first_real_dates[sym] = idx[first_valid_pos].date().isoformat() if first_valid_pos < len(idx) else ""

        # En cas de tres rare trou isole APRES cotation (ex: 1 jour manquant yfinance), ffill strictement causal
        o_s = df["Open"].copy()
        h_s = df["High"].copy()
        l_s = df["Low"].copy()
        c_s = df["Close"].copy()
        v_s = df["Volume"].fillna(0.0).copy()
        if first_valid_pos < len(idx):
            c_post = c_s.iloc[first_valid_pos:].ffill()
            c_s.iloc[first_valid_pos:] = c_post
            o_s.iloc[first_valid_pos:] = o_s.iloc[first_valid_pos:].fillna(c_post)
            h_s.iloc[first_valid_pos:] = h_s.iloc[first_valid_pos:].fillna(c_post)
            l_s.iloc[first_valid_pos:] = l_s.iloc[first_valid_pos:].fillna(c_post)

        opens[sym] = o_s
        highs[sym] = h_s
        lows[sym] = l_s
        closes[sym] = c_s
        volumes[sym] = v_s

        # Eligibilite dynamique stricte : >= 100 bougies reelles observees ET prix fini > 0
        elig_s = (cum_real_days >= MIN_ELIGIBLE_DAYS) & c_s.notna() & (c_s > 0.0)
        eligible[sym] = elig_s
        elig_positions = np.where(elig_s.to_numpy())[0]
        eligible_dates[sym] = idx[int(elig_positions[0])].date().isoformat() if len(elig_positions) > 0 else None

    audit = json.loads(AUDIT_JSON_PATH.read_text(encoding="utf-8")) if AUDIT_JSON_PATH.is_file() else {}
    return {
        "dates": idx,
        "symbols": list(CRYPTO_PAIRS),
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
        "eligible": eligible,
        "first_real_dates": first_real_dates,
        "eligible_dates": eligible_dates,
        "audit": audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="QuantLab V3.0 - Collecte Crypto Spot EUR & Kraken audit")
    parser.add_argument("--end-date", type=str, default=None, help="Date de fin exclusive YYYY-MM-DD (defaut: demain UTC)")
    parser.add_argument("--force", action="store_true", help="Forcer le re-telechargement depuis yfinance")
    parser.add_argument("--offline", action="store_true", help="Ignorer les requetes reseau Kraken")
    args = parser.parse_args()

    summary = collect_all(end_date=args.end_date, force=args.force, offline=args.offline)
    span = summary["dataset_span"]
    print(f"Collecte V3.0 OK : {summary['pairs_count']} paires EUR | {span['start']} -> {span['end']} ({span['days']} jours)")
    for row in summary["assets"]:
        print(
            f"  {row['symbol']:<9} rows={row['rows']:<4} first={row['first_date']} "
            f"elig100={row['eligible_date_100d']} raw_ohlc_viol={row['raw_ohlc_violations']} "
            f"last={row['last_close_eur']}"
        )
    kr = summary["kraken_crosscheck"]
    print(f"Kraken Public Ticker : status={kr['status']} | {kr.get('note', '')}")
    for sym, info in kr.get("pairs", {}).items():
        print(
            f"  {sym:<9} bid={info['bid_eur']} ask={info['ask_eur']} "
            f"spread={info['spread_bps']} bps (half={info['half_spread_bps']} bps) "
            f"diff_vs_yf={info['diff_vs_yf_pct']}%"
        )


if __name__ == "__main__":
    main()
