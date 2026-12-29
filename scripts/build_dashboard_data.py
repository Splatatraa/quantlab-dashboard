"""Genere data/live_dashboard.json pour le site web public GitHub Pages.

SECURITE & CONFIDENTIALITE :
- Exporte UNIQUEMENT des donnees de simulation paper trading basees sur des sources publiques gratuites
  (Yahoo Finance, Kraken Public API, BCE).
- Zéro donnee personnelle, zéro chemin local Windows, zéro donnee Market History, zéro secret.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLOUD_SRC = ROOT.parent / "QuantLab_Cloud_Repo"
OUT_JSON = ROOT / "data" / "live_dashboard.json"

FORBIDDEN_PATTERNS = [
    r"[A-Za-z]:\\Users",
    r"[A-Za-z]:\\[^\"']+\\Bot trading",
    r"GH_TOKEN",
    r"TELEGRAM_BOT_TOKEN",
    r"DISCORD_WEBHOOK",
]


def _r(val, digits=2):
    if val is None:
        return None
    try:
        return round(float(val), digits)
    except (TypeError, ValueError):
        return None


def _downsample_curve(dates: list[str], series: dict[str, list], max_points: int = 260) -> dict:
    n = len(dates)
    if n <= max_points:
        return {
            "dates": dates,
            "series": {k: [_r(x, 2) for x in v] for k, v in series.items()},
        }
    step = max(1, n // max_points)
    idxs = list(range(0, n, step))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)
    return {
        "dates": [dates[i] for i in idxs],
        "series": {k: [_r(v[i], 2) for i in idxs] for k, v in series.items()},
    }


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_payload(src_root: Path) -> dict:
    v40_dir = src_root / "QuantLab_AllWeather_V4_0"
    v30_dir = src_root / "QuantLab_Crypto_Swing_V3_0"
    v29_dir = src_root / "QuantLab_PEA_LowTurnover_V2_9"

    p40 = _load_json(v40_dir / "paper_v40_state.json")
    p30 = _load_json(v30_dir / "paper_crypto_v30_state.json")
    p29 = _load_json(v29_dir / "paper_v29_state.json")

    val40 = _load_json(v40_dir / "validation_v40.json") if (v40_dir / "validation_v40.json").exists() else {}
    val30 = _load_json(v30_dir / "validation_crypto_v30.json") if (v30_dir / "validation_crypto_v30.json").exists() else {}

    # --- V3.0 Crypto 100 EUR ---
    v30_accounts = {}
    all_trades = []
    for strat, acc in p30["accounts"].items():
        trades = acc.get("recent_trades", [])
        clean_trades = []
        for tr in trades:
            item = {
                "bot": strat,
                "suite": "Crypto V3.0",
                "symbol": tr["symbol"],
                "entry_date": tr["entry_date"],
                "exit_date": tr["exit_date"],
                "hold_days": int(tr.get("hold_days", 0)),
                "qty": _r(tr.get("qty"), 6),
                "entry_price": _r(tr.get("entry_price_eur"), 4),
                "exit_price": _r(tr.get("exit_price_eur"), 4),
                "reason": tr.get("exit_reason") or tr.get("entry_reason", ""),
                "fees_eur": _r(tr.get("fees_eur"), 4),
                "net_pnl_eur": _r(tr.get("net_pnl_eur"), 2),
                "net_return_pct": _r(tr.get("net_return_pct"), 2),
            }
            clean_trades.append(item)
            if strat != "BTC_BH":
                all_trades.append(item)

        clean_pos = []
        for pos in acc.get("open_positions", []):
            clean_pos.append({
                "symbol": pos["symbol"],
                "name": pos.get("name", pos["symbol"]),
                "entry_date": pos.get("entry_date"),
                "qty": _r(pos.get("qty"), 6),
                "entry_price": _r(pos.get("entry_price_eur"), 4),
                "last_close": _r(pos.get("last_close_eur"), 4),
                "value_eur": _r(pos.get("value_eur"), 2),
                "pnl_eur": _r(pos.get("unrealized_pnl_eur"), 2),
                "pnl_pct": _r(pos.get("unrealized_pct"), 2),
                "stop_price": _r(pos.get("stop_price_eur"), 4),
                "stop_kind": pos.get("stop_kind"),
                "stop_dist_pct": _r(pos.get("stop_dist_pct"), 2),
            })

        v30_accounts[strat] = {
            "strategy": strat,
            "initial_eur": _r(acc.get("initial_capital_eur"), 2),
            "equity_eur": _r(acc.get("final_equity_eur"), 2),
            "pnl_eur": _r(acc.get("net_pnl_eur"), 2),
            "return_pct": _r(100.0 * float(acc.get("net_return_2026", 0.0)), 2),
            "sharpe": _r(acc.get("sharpe"), 2),
            "max_dd_pct": _r(100.0 * abs(float(acc.get("max_dd", 0.0))), 2),
            "calmar": _r(acc.get("calmar"), 2),
            "cash_eur": _r(acc.get("cash_eur"), 2),
            "fees_eur": _r(acc.get("total_fees_eur"), 2),
            "closed_trades": int(acc.get("closed_trades", 0)),
            "win_rate_pct": _r(100.0 * float(acc.get("win_rate", 0.0)), 1),
            "profit_factor": _r(acc.get("profit_factor"), 2),
            "avg_hold_days": _r(acc.get("avg_hold_days"), 1),
            "open_positions": clean_pos,
            "recent_trades": list(reversed(clean_trades))[:40],
        }

    # Extract V3.0 5-Year Virgin OOS 2022-2026 summary
    v30_oos = []
    if val30 and "windows" in val30 and "oos_2022_2026" in val30["windows"]:
        w_oos = val30["windows"]["oos_2022_2026"]
        pro = w_oos.get("spot_pro", {}).get("100", {})
        std = w_oos.get("spot_standard", {}).get("100", {})
        st_map = {r["strategy"]: r for r in w_oos.get("stats_vs_btc", [])}
        for s_name, row in pro.items():
            m = row.get("metrics", row)
            m_std = std.get(s_name, {}).get("metrics", std.get(s_name, {}))
            st = st_map.get(s_name, {})
            v30_oos.append({
                "strategy": s_name,
                "final_pro": _r(m.get("final_equity"), 2),
                "final_std": _r(m_std.get("final_equity"), 2),
                "cagr_pct": _r(100.0 * float(m.get("cagr", 0.0)), 2),
                "sharpe": _r(m.get("sharpe"), 2),
                "max_dd_pct": _r(100.0 * abs(float(m.get("max_dd", 0.0))), 1),
                "trades": int(m.get("closed_trades", 0)),
                "win_rate_pct": _r(100.0 * float(m.get("win_rate", 0.0)), 1),
                "profit_factor": _r(m.get("profit_factor"), 2),
                "p_holm": _r(st.get("p_holm"), 3),
                "dsr_25": _r(st.get("dsr_n25"), 3),
                "verdict": st.get("verdict", "Reference"),
            })

    kraken = p30.get("kraken_crosscheck", {})
    kraken_clean = {
        "status": kraken.get("status", "unknown"),
        "checked_utc": kraken.get("checked_utc"),
        "avg_half_spread_bps": _r(kraken.get("avg_half_spread_bps"), 2),
        "model_half_spread_bps": _r(kraken.get("model_half_spread_bps"), 2),
        "pairs": [
            {
                "symbol": pair,
                "bid": _r(info.get("bid"), 2),
                "ask": _r(info.get("ask"), 2),
                "spread_bps": _r(info.get("spread_bps"), 2),
            }
            for pair, info in (kraken.get("pairs") or {}).items()
        ],
    }

    # --- V4.0 All-Weather Multi-Asset ---
    v40_caps = {}
    for cap_str in ("100", "1000"):
        cap_accs = {}
        for strat, acc in p40["accounts_by_capital"][cap_str].items():
            clean_pos = []
            for pos in acc.get("open_positions", []):
                if float(pos.get("weight", 0.0)) < 0.0005 and float(pos.get("value", 0.0)) < 0.05:
                    continue
                clean_pos.append({
                    "symbol": pos["symbol"],
                    "name": pos.get("name", pos["symbol"]),
                    "asset_class": pos.get("asset_class", ""),
                    "qty": _r(pos.get("qty"), 5),
                    "last_close": _r(pos.get("last_close"), 2),
                    "value_eur": _r(pos.get("value"), 2),
                    "weight_pct": _r(100.0 * float(pos.get("weight", 0.0)), 1),
                    "pnl_eur": _r(pos.get("unrealized_pnl"), 2),
                })
            clean_pos.sort(key=lambda x: x["weight_pct"], reverse=True)

            recent = []
            for tr in reversed(acc.get("recent_trades", [])):
                item = {
                    "bot": strat,
                    "suite": "All-Weather V4.0",
                    "symbol": tr["symbol"],
                    "asset_class": tr.get("asset_class", ""),
                    "side": tr.get("side", ""),
                    "entry_date": tr["date"],
                    "exit_date": tr["date"],
                    "hold_days": 0,
                    "qty": _r(tr.get("qty"), 5),
                    "entry_price": _r(tr.get("price"), 2),
                    "exit_price": _r(tr.get("price"), 2),
                    "notional_eur": _r(tr.get("notional"), 2),
                    "reason": tr.get("reason", "REBAL"),
                    "fees_eur": _r(tr.get("fee"), 4),
                    "net_pnl_eur": None,
                    "net_return_pct": None,
                }
                recent.append(item)
                if cap_str == "1000" and strat in ("CARVER_TREND_HRP", "CARVER_HRP_META") and len(recent) <= 20:
                    all_trades.append(item)

            cap_accs[strat] = {
                "strategy": strat,
                "initial_eur": _r(acc.get("initial_capital_eur"), 2),
                "equity_eur": _r(acc.get("final_equity_eur"), 2),
                "pnl_eur": _r(float(acc.get("final_equity_eur", 0.0)) - float(acc.get("initial_capital_eur", 0.0)), 2),
                "return_pct": _r(100.0 * float(acc.get("net_return_2026", 0.0)), 2),
                "sharpe": _r(acc.get("sharpe"), 2),
                "max_dd_pct": _r(100.0 * abs(float(acc.get("max_dd", 0.0))), 2),
                "turnover": _r(acc.get("ann_turnover"), 2),
                "fees_eur": _r(acc.get("total_fees_eur"), 2),
                "orders": int(acc.get("orders", 0)),
                "open_positions": clean_pos,
                "recent_trades": recent[:30],
            }
        v40_caps[cap_str] = {
            "accounts": cap_accs,
            "curves": _downsample_curve(
                p40["curves_by_capital"][cap_str]["dates"],
                p40["curves_by_capital"][cap_str]["series"],
            ),
        }

    # Extract V4.0 Institutional CPCV/PBO + Long-term benchmarks
    v40_institutional = {"us_20y": [], "eu_16y": [], "cpcv": {}}
    if val40 and "panels" in val40:
        for pkey, target_k, win_k in (
            ("US_20Y", "us_20y", "full_2008_2026"),
            ("EU_UCITS", "eu_16y", "full_2011_2026"),
        ):
            pblock = val40["panels"].get(pkey, {})
            cpcv = pblock.get("cpcv_pbo", {})
            v40_institutional["cpcv"][target_k] = {
                "pbo_pct": _r(100.0 * float(cpcv.get("pbo", 0.0)), 2),
                "splits": int(cpcv.get("n_splits", 70)),
                "mean_is_sr": _r(cpcv.get("mean_is_sharpe"), 2),
                "mean_oos_sr": _r(cpcv.get("mean_oos_sharpe"), 2),
            }
            wblock = pblock.get("windows", {}).get(win_k, {})
            perf_map = wblock.get("pro_015", {}).get("1000", {})
            st_map = {r["strategy"]: r for r in wblock.get("stats_vs_60_40", [])}
            for s_name, row in perf_map.items():
                m = row.get("metrics", row)
                st = st_map.get(s_name, {})
                v40_institutional[target_k].append({
                    "strategy": s_name,
                    "final_1000": _r(m.get("final_equity"), 2),
                    "cagr_pct": _r(100.0 * float(m.get("cagr", 0.0)), 2),
                    "vol_pct": _r(100.0 * float(m.get("ann_vol", 0.0)), 1),
                    "sharpe": _r(m.get("sharpe"), 2),
                    "max_dd_pct": _r(100.0 * abs(float(m.get("max_dd", 0.0))), 1),
                    "calmar": _r(m.get("calmar"), 2),
                    "hlz_tstat": _r(st.get("hlz_tstat"), 2),
                    "dsr_30": _r(st.get("dsr_n30"), 3),
                })

    # --- V2.9 PEA Low-Turnover ---
    v29_accounts = {}
    v29_curves = {"1000": {"dates": [], "series": {}}, "10000": {"dates": [], "series": {}}}
    for key, acc in p29["accounts"].items():
        cap_key = "10000" if key.endswith("_10000") else "1000"
        strat = acc["strategy"]
        init_cap = float(acc.get("initial_capital_eur", 1000.0))
        final_eq = float(acc.get("final_equity_eur", init_cap))
        v29_accounts[key] = {
            "account_id": key,
            "strategy": strat,
            "capital_bucket": cap_key,
            "initial_eur": _r(init_cap, 2),
            "equity_eur": _r(final_eq, 2),
            "pnl_eur": _r(final_eq - init_cap, 2),
            "return_pct": _r(100.0 * float(acc.get("net_return_2026", 0.0)), 2),
            "cash_eur": _r(acc.get("cash_available_eur"), 2),
            "pending_t2_eur": _r(acc.get("pending_t2_eur"), 2),
            "fees_eur": _r(acc.get("total_fees_eur"), 2),
            "positions": acc.get("positions", {}),
            "order_plan": acc.get("order_plan", {}),
        }
        curve = acc.get("curve", {})
        if isinstance(curve, dict) and curve.get("dates") and curve.get("nav"):
            v29_curves[cap_key]["dates"] = curve["dates"]
            v29_curves[cap_key]["series"][strat] = curve["nav"]

    for cap_key in ("1000", "10000"):
        if v29_curves[cap_key]["dates"]:
            v29_curves[cap_key] = _downsample_curve(
                v29_curves[cap_key]["dates"], v29_curves[cap_key]["series"]
            )

    sig29 = p29.get("latest_signals", {})
    v29_signals = {
        "as_of": sig29.get("as_of_euronext_date"),
        "is_month_end": bool(sig29.get("is_month_end_rebalance_day", False)),
        "next_rebalance": sig29.get("next_rebalance_date"),
        "next_settlement_t2": sig29.get("next_settlement_t2_date"),
        "cw8_close": _r(sig29.get("cw8_close_eur"), 2),
        "cw8_sma200": _r(sig29.get("cw8_sma200_eur"), 2),
        "cw8_vol_pct": _r(100.0 * float(sig29.get("cw8_vol_blend", 0.0)), 2),
        "xeon_close": _r(sig29.get("xeon_net_ter_close_eur"), 2),
        "vix_lag1": _r(sig29.get("vix_lag1"), 2),
        "yc_slope": _r(sig29.get("yc_slope_lag1"), 3),
        "ml_p_stress_pct": _r(100.0 * float(sig29.get("ml_p_stress", 0.0)), 1),
        "ml_cw8_target_pct": _r(100.0 * float(sig29.get("ml_raw_cw8_weight", 0.0)), 1),
        "vol_cw8_target_pct": _r(100.0 * float(sig29.get("vol_overlay_raw_cw8_weight", 0.0)), 1),
    }

    # Sort master trade feed newest first
    all_trades.sort(key=lambda x: (x.get("exit_date", ""), x.get("entry_date", "")), reverse=True)

    payload = {
        "meta": {
            "app": "QuantLab Cloud Live Dashboard",
            "mode": "SIMULATION PAPER TRADING — 0 EUR REEL",
            "verdict": "NO-GO ARGENT REEL · OBSERVATION PROSPECTIVE",
            "built_utc": datetime.now(timezone.utc).isoformat(),
            "as_of_crypto": p30.get("as_of_date"),
            "as_of_allweather": p40.get("as_of_date"),
            "as_of_pea": sig29.get("as_of_euronext_date"),
        },
        "v30_crypto": {
            "as_of": p30.get("as_of_date"),
            "clock": {
                "valid": bool(p30.get("live_clock_check", {}).get("valid")),
                "decision": p30.get("live_clock_check", {}).get("decision"),
                "drift_s": _r(p30.get("live_clock_check", {}).get("drift_seconds"), 2),
            },
            "ledger": {
                "ok": bool(p30.get("ledger_chain", {}).get("ok")),
                "entries": int(p30.get("ledger_chain", {}).get("entries", 0)),
                "head": str(p30.get("ledger_chain", {}).get("head_sha256", ""))[:16],
            },
            "kraken": kraken_clean,
            "accounts": v30_accounts,
            "curves_2026": _downsample_curve(
                p30["curves_2026"]["dates"], p30["curves_2026"]["series"]
            ),
            "oos_2022_2026": v30_oos,
        },
        "v40_allweather": {
            "as_of": p40.get("as_of_date"),
            "clock": {
                "valid": bool(p40.get("live_clock_check", {}).get("valid")),
                "decision": p40.get("live_clock_check", {}).get("decision"),
                "drift_s": _r(p40.get("live_clock_check", {}).get("drift_seconds"), 2),
            },
            "ledger": {
                "ok": bool(p40.get("ledger_chain", {}).get("ok")),
                "entries": int(p40.get("ledger_chain", {}).get("entries", 0)),
                "head": str(p40.get("ledger_chain", {}).get("head_sha256", ""))[:16],
            },
            "crypto_bear_gate": {
                "active": bool(p40.get("crypto_bear_gate", {}).get("active", False)),
                "btc_close_eur": _r(p40.get("crypto_bear_gate", {}).get("btc_close_eur"), 2),
                "btc_sma200_eur": _r(p40.get("crypto_bear_gate", {}).get("btc_sma200_eur"), 2),
                "label": p40.get("crypto_bear_gate", {}).get("status_label", ""),
            },
            "class_weights_hrp": {k: _r(100.0 * float(v), 1) for k, v in p40.get("live_class_weights", {}).items()},
            "class_weights_meta": {k: _r(100.0 * float(v), 1) for k, v in p40.get("live_class_weights_meta", {}).items()},
            "capitals": v40_caps,
            "institutional": v40_institutional,
        },
        "v29_pea": {
            "as_of": sig29.get("as_of_euronext_date"),
            "clock": {
                "valid": bool(p29.get("live_clock_check", {}).get("valid")),
                "decision": p29.get("live_clock_check", {}).get("decision"),
                "drift_s": _r(p29.get("live_clock_check", {}).get("drift_seconds"), 2),
            },
            "ledger": {
                "ok": bool(p29.get("ledger_chain", {}).get("ok")),
                "entries": int(p29.get("ledger_chain", {}).get("entries", 0)),
                "head": str(p29.get("ledger_chain", {}).get("head_sha256", ""))[:16],
            },
            "signals": v29_signals,
            "accounts": v29_accounts,
            "curves_2026": v29_curves,
        },
        "master_trades": all_trades[:120],
    }

    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
    for pat in FORBIDDEN_PATTERNS:
        if re.search(pat, serialized, flags=re.IGNORECASE):
            raise RuntimeError(f"Privacy guard triggered on pattern: {pat}")
    return payload


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Export clean public JSON for QuantLab Web Dashboard.")
    parser.add_argument("--src", type=str, default=str(DEFAULT_CLOUD_SRC))
    parser.add_argument("--out", type=str, default=str(OUT_JSON))
    args = parser.parse_args()

    payload = build_payload(Path(args.src))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    print(f"Dashboard JSON OK -> {out_path} ({out_path.stat().st_size:,} bytes, {len(payload['master_trades'])} trades)")


if __name__ == "__main__":
    main()
