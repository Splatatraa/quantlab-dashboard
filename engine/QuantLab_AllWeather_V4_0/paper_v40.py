"""QuantLab V4.0 - Bot Paper Trading Multi-Actifs All-Weather EU-UCITS (100 EUR & 1 000 EUR virtuels).

SECURITE ABSOLUE :
- SIMULATION FICTIVE — AUCUN ORDRE REEL, ZERO cle API courtier, ZERO connexion broker.
- Suit les comptes virtuels EU-UCITS EUR (frais Pro 0,15 %/cote, fractionnaire, zero FX)
  sur 100 EUR et 1 000 EUR depuis 2026-01-01 :
    * CARVER_TREND_HRP     (Carver EWMAC+Donchian + HRP + Vol Target 10 % + Deadband 15 % + Porte Ours Crypto + XEON)
    * CARVER_HRP_META      (Ablation Triple-Barrier Meta-Labeling L2=25 purgee 20j au-dessus de CARVER_TREND_HRP)
    * PORTFOLIO_60_40_EUR  (Temoin 60 % CW8.PA / 40 % XGLE.DE reequilibre annuellement)
    * CW8_BH               (Temoin 100 % MSCI World UCITS EUR)
- Affiche en clair la repartition live par classe d'actifs (Actions / Or / Obligations / Commodities / €STR / Crypto)
  avec badge explicite `Crypto: 0.0% (BEAR GATE ACTIVE: BTC < SMA200)` en marche baissier crypto.
- Controle horloge NTP strict via QuantLab_Cloture_V2_2/horloge.py (lecture seule) avec
  reprise de watermark apres ABSTENTION_HORLOGE.
- Journal append-only chaine SHA-256 : PRIVE/paper_v40_ledger.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
PRIVE = ROOT / "PRIVE"
ALERTS_DIR = ROOT / "alerts"
V22_DIR = WORK / "QuantLab_Cloture_V2_2"
V28_DIR = WORK / "QuantLab_PEA_Bourso_V2_8"

for p in (str(ROOT), str(V22_DIR), str(V28_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import carver_hrp_v40 as eng
import collecte_v40 as col
import cpcv_pbo_v40 as st40
import horloge as h22
import notify_v28 as not28

UTC = timezone.utc
GENESIS_HASH = "0" * 64

LEDGER_PATH = PRIVE / "paper_v40_ledger.jsonl"
STATE_PATH = ROOT / "paper_v40_state.json"
REPORT_PATH = ALERTS_DIR / "dernier_rapport_allweather_v40.md"

PAPER_START_DATE = "2026-01-01"
TRACKED_CAPITALS = [100.0, 1000.0]
FEE_PROFILE = "pro_015"

TRACKED_STRATEGIES = [
    "CARVER_TREND_HRP",
    "CARVER_HRP_META",
    "PORTFOLIO_60_40_EUR",
    "CW8_BH",
]


def _canonical_json(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")


def verify_chain(journal_path: Path = LEDGER_PATH) -> tuple[bool, int, str]:
    if not journal_path.exists():
        return True, 0, GENESIS_HASH
    prev_hash = GENESIS_HASH
    count = 0
    for idx, ln in enumerate(journal_path.read_text(encoding="utf-8").splitlines()):
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if rec.get("seq") != idx or rec.get("prev_sha256") != prev_hash:
            return False, count, prev_hash
        body = {k: v for k, v in rec.items() if k != "sha256"}
        recalc = hashlib.sha256(_canonical_json(body)).hexdigest()
        if rec.get("sha256") != recalc:
            return False, count, prev_hash
        prev_hash = rec["sha256"]
        count += 1
    return True, count, prev_hash


def append_chained_entry(journal_path: Path, payload: dict) -> dict:
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    ok, count, prev_hash = verify_chain(journal_path)
    if not ok:
        raise ValueError(f"Rupture de chaine SHA-256 dans {journal_path}")
    entry = {"seq": count, "prev_sha256": prev_hash, **payload}
    entry["sha256"] = hashlib.sha256(_canonical_json(entry)).hexdigest()
    with journal_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def check_live_clock() -> dict:
    """Controle horloge NTP strict via QuantLab_Cloture_V2_2/horloge.py (lecture seule)."""
    try:
        clk = h22.measure()
    except Exception as exc:
        return {
            "valid": False,
            "decision": "ABSTENTION_HORLOGE",
            "reason": f"Sonde horloge indisponible ({type(exc).__name__})",
            "drift_seconds": None,
            "probes": [],
            "utc_checked": datetime.now(UTC).isoformat(),
        }
    valide = bool(clk.get("valid", False))
    probes = clk.get("probes", [])
    skews = [abs(float(p["skew"])) for p in probes if "skew" in p and p["skew"] is not None]
    max_skew = round(max(skews), 2) if skews else None
    if not valide:
        return {
            "valid": False,
            "decision": "ABSTENTION_HORLOGE",
            "reason": (
                f"Derive horloge locale detectee (ecart max={max_skew} s > 30 s ou sonde hors ligne) — "
                "mode live en abstention securitaire (conforme sur GitHub Actions Ubuntu)."
            ),
            "drift_seconds": max_skew,
            "probes": probes,
            "utc_checked": datetime.now(UTC).isoformat(),
        }
    return {
        "valid": True,
        "decision": "HORLOGE_CONFORME",
        "reason": f"Horloge NTP conforme (ecart max={max_skew} s <= 30 s).",
        "drift_seconds": max_skew,
        "probes": probes,
        "utc_checked": datetime.now(UTC).isoformat(),
    }


def _read_watermarks(journal_path: Path) -> dict:
    acct_last: dict[str, str] = {}
    valid_clock_last: str | None = None
    abstention_dates: set[str] = set()
    if not journal_path.exists():
        return {
            "account_last_date": acct_last,
            "valid_clock_last_date": valid_clock_last,
            "abstention_dates": abstention_dates,
        }
    for ln in journal_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        acct = str(rec.get("account", ""))
        d_iso = str(rec.get("date", ""))
        if not d_iso:
            continue
        if acct == "SYSTEM_CLOCK_GATE" or rec.get("event") == "CLOCK_CHECK":
            if str(rec.get("clock_decision", "")) == "HORLOGE_CONFORME":
                if valid_clock_last is None or d_iso > valid_clock_last:
                    valid_clock_last = d_iso
            else:
                abstention_dates.add(d_iso)
        else:
            prev = acct_last.get(acct)
            if prev is None or d_iso > prev:
                acct_last[acct] = d_iso
    return {
        "account_last_date": acct_last,
        "valid_clock_last_date": valid_clock_last,
        "abstention_dates": abstention_dates,
    }


def render_daily_report_md(state: dict) -> str:
    clk = state["live_clock_check"]
    as_of = state["as_of_date"]
    gate = state["crypto_bear_gate"]
    cls_w = state["live_class_weights"]

    crypto_line = (
        f"Crypto: {cls_w['Crypto']*100:.1f}% (BEAR GATE ACTIVE: BTC < SMA200)"
        if gate["active"]
        else f"Crypto: {cls_w['Crypto']*100:.1f}% (Porte ouverte : BTC >= SMA200)"
    )

    lines = [
        "# QUANTLAB V4.0 — RAPPORT QUOTIDIEN ALL-WEATHER MULTI-ACTIFS EUR (100 € & 1 000 €)",
        "",
        "> **SIMULATION FICTIVE — AUCUN ORDRE RÉEL**",
        "> Paper trading 100 % gratuit sur univers EU-UCITS EUR (zéro frais de change, zéro clé API courtier, zéro levier).",
        "",
        f"- **Date de clôture Euronext/Xetra :** `{as_of}` (suivi YTD depuis `{state['paper_start_date']}`)",
        f"- **Mode d'exécution :** `{state['mode']}` · Profil frais : `Pro 0,15 % / côté` (XEON.DE net `-0,10 %/an` TER)",
        f"- **Contrôle horloge NTP (`horloge.py`) :** `{clk['decision']}` — {clk['reason']}",
        f"- **Intégrité ledger SHA-256 :** `{state['ledger_chain']['entries']} entrées` (`ok={state['ledger_chain']['ok']}`, head=`{state['ledger_chain']['head_sha256'][:12]}...`)",
        f"- **Porte Ours Crypto (`BTC-EUR < SMA200`) :** `{'ACTIVE' if gate['active'] else 'OUVERTE'}` "
        f"(`BTC-EUR = {gate['btc_close_eur']:.2f} €` vs `SMA200 = {gate['btc_sma200_eur']:.2f} €`)",
        "",
        "## 1. Répartition Live par Classe d'Actifs (`CARVER_TREND_HRP`)",
        "",
        f"- **Actions EUR (`CW8/MSE/JPN/AEEM`) :** `{cls_w['Equities']*100:.1f} %`",
        f"- **Or Physique EUR (`4GLD.DE`) :** `{cls_w['Gold']*100:.1f} %`",
        f"- **Obligations Souveraines (`XGLE/SXRM`) :** `{cls_w['Bonds']*100:.1f} %`",
        f"- **Matières Premières (`EXXY.DE`) :** `{cls_w['Commodities']*100:.1f} %`",
        f"- **Trésorerie €STR (`XEON.DE` + espèces) :** `{cls_w['CashYield']*100:.1f} %`",
        f"- **{crypto_line}**",
        "",
    ]

    for sub_idx, cap_str in (("2a", "100"), ("2b", "1000")):
        accts = state["accounts_by_capital"][cap_str]
        lines.extend([
            f"## {sub_idx}. Portefeuilles Virtuels {int(cap_str):,} € (YTD 2026 — EU-UCITS EUR)".replace(",", " "),
            "",
            "| Stratégie / Témoin | Départ | Valeur actuelle | PnL net (€) | Perf. 2026 | Sharpe | Max DD | Turnover/an | Frais (€) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for strat in TRACKED_STRATEGIES:
            a = accts[strat]
            pnl = a["final_equity_eur"] - a["initial_capital_eur"]
            sh_s = f"{a['sharpe']:.2f}" if a["sharpe"] is not None else "—"
            lines.append(
                f"| **{strat}** | {a['initial_capital_eur']:.2f} € | **{a['final_equity_eur']:.2f} €** | "
                f"{pnl:+.2f} € | {a['net_return_2026']*100:+.2f} % | {sh_s} | {a['max_dd']*100:.1f} % | "
                f"{a['ann_turnover']:.2f}× | {a['total_fees_eur']:.2f} € |"
            )
        lines.append("")

    # Positions ouvertes 1 000 EUR
    lines.extend(["## 3. Positions Actuelles (`1 000 €` · `CARVER_TREND_HRP` & `CARVER_HRP_META`)", ""])
    for strat in ("CARVER_TREND_HRP", "CARVER_HRP_META"):
        ops = state["accounts_by_capital"]["1000"][strat]["open_positions"]
        lines.append(f"### `{strat}`")
        if not ops:
            lines.append("- 100 % en trésorerie non investie.")
        else:
            lines.append("| Actif | Classe | Poids | Qté | Clôture (€) | Valeur (€) | PnL latent (€) |")
            lines.append("|---|---|---:|---:|---:|---:|---:|")
            for o in ops:
                lines.append(
                    f"| `{o['symbol']}` | {o['asset_class']} | {o['weight']*100:.1f} % | {o['qty']:.6f} | "
                    f"{o['last_close']:.2f} | {o['value']:.2f} € | {o['unrealized_pnl']:+.2f} € |"
                )
        lines.append("")

    lines.extend([
        "---",
        "*Avertissement : QuantLab V4.0 est un moteur de recherche & paper trading éducatif. Aucun ordre réel n'est transmis.*",
        "",
    ])
    return "\n".join(lines)


def run_paper_v40(
    mode: str = "live",
    reset: bool = False,
    notify: bool = False,
    ledger_path: Path = LEDGER_PATH,
    state_path: Path = STATE_PATH,
    report_path: Path = REPORT_PATH,
    panel_override: dict | None = None,
    precomp_override: dict | None = None,
    clock_override: dict | None = None,
) -> dict:
    col.verify_plan_freeze()
    panel = panel_override if panel_override is not None else col.load_aligned_panel("EU")
    precomp = precomp_override if precomp_override is not None else eng.precompute_panel_analytics(panel, include_meta=True)
    clk = clock_override if clock_override is not None else check_live_clock()

    as_of_iso = panel["date_strs"][-1]
    if reset and ledger_path.exists():
        ledger_path.unlink()

    ok_init, _, _ = verify_chain(ledger_path)
    if not ok_init:
        raise ValueError(f"Chaine SHA-256 corrompue dans {ledger_path} !")

    accounts_by_cap: dict[str, dict] = {}
    curves_by_cap: dict[str, dict] = {}
    results_1000: dict[str, dict] = {}

    for cap in TRACKED_CAPITALS:
        cap_key = str(int(cap))
        accounts_by_cap[cap_key] = {}
        c_dates: list[str] = []
        c_series: dict[str, list[float]] = {}

        for strat in TRACKED_STRATEGIES:
            res = eng.run_strategy_backtest(
                panel=panel,
                precomp=precomp,
                strategy=strat,
                start_date=PAPER_START_DATE,
                end_date=as_of_iso,
                initial_capital=cap,
                fee_profile=FEE_PROFILE,
            )
            m = st40.compute_series_metrics(
                res["nav"], cap, res["total_fees"], res["orders"], res["ann_turnover"]
            )
            c_dates = res["dates"]
            c_series[strat] = [round(float(x), 2) for x in res["nav"]]
            if cap == 1000.0:
                results_1000[strat] = res

            accounts_by_cap[cap_key][strat] = {
                "account_id": f"{strat}_{cap_key}EUR",
                "strategy": strat,
                "initial_capital_eur": cap,
                "final_equity_eur": res["final_equity"],
                "net_return_2026": m["net_return"],
                "cagr": m["cagr"],
                "sharpe": m["sharpe"],
                "sortino": m["sortino"],
                "max_dd": m["max_dd"],
                "calmar": m["calmar"],
                "ann_turnover": m["ann_turnover"],
                "total_fees_eur": round(res["total_fees"], 2),
                "orders": res["orders"],
                "last_class_weights": res["last_class_weights"],
                "btc_bear_gate_active": res["btc_bear_gate_active_last"],
                "open_positions": res["open_positions"],
                "recent_trades": res["recent_trades"],
                "cash_uninvested_eur": res["cash_uninvested"],
            }

        curves_by_cap[cap_key] = {"dates": c_dates, "series": c_series}

    # Journalisation append-only chainee SHA-256 avec idempotence & reprise watermark apres ABSTENTION_HORLOGE
    wm = _read_watermarks(ledger_path)
    acct_last = wm["account_last_date"]
    valid_clock_last = wm["valid_clock_last_date"]
    abstention_dates = wm["abstention_dates"]

    appended_count = 0
    if mode == "replay" or not ledger_path.exists() or len(acct_last) == 0:
        # En mode live, bloquer l'ecriture des comptes si horloge invalide (mais permettre replay explicite)
        if mode == "live" and not clk["valid"]:
            if as_of_iso not in abstention_dates:
                append_chained_entry(
                    ledger_path,
                    {
                        "date": as_of_iso,
                        "account": "SYSTEM_CLOCK_GATE",
                        "event": "CLOCK_CHECK",
                        "mode": mode,
                        "clock_decision": clk["decision"],
                        "drift_seconds": clk["drift_seconds"],
                        "reason": clk["reason"],
                    },
                )
                appended_count += 1
        else:
            # Ecriture des instantanes mensuels + derniere date (ou incrementale)
            for cap_key in ("100", "1000"):
                for strat in TRACKED_STRATEGIES:
                    acct_id = f"{strat}_{cap_key}EUR"
                    last_logged = acct_last.get(acct_id)
                    c_dates = curves_by_cap[cap_key]["dates"]
                    c_vals = curves_by_cap[cap_key]["series"][strat]
                    # Consigner les fins de mois + derniere date strictement > last_logged
                    for i, d_iso in enumerate(c_dates):
                        is_last = (i == len(c_dates) - 1)
                        is_month_end = (i + 1 < len(c_dates)) and (c_dates[i][:7] != c_dates[i + 1][:7])
                        if not (is_last or is_month_end):
                            continue
                        if last_logged is not None and d_iso <= last_logged:
                            continue
                        append_chained_entry(
                            ledger_path,
                            {
                                "date": d_iso,
                                "account": acct_id,
                                "event": "NAV_SNAPSHOT",
                                "mode": mode,
                                "strategy": strat,
                                "capital_init_eur": float(cap_key),
                                "nav_eur": c_vals[i],
                                "btc_bear_gate": bool(precomp["btc_bear_gate"].loc[pd.Timestamp(d_iso)]),
                            },
                        )
                        appended_count += 1
            if mode == "live" and clk["valid"] and (valid_clock_last is None or as_of_iso > valid_clock_last):
                append_chained_entry(
                    ledger_path,
                    {
                        "date": as_of_iso,
                        "account": "SYSTEM_CLOCK_GATE",
                        "event": "CLOCK_CHECK",
                        "mode": mode,
                        "clock_decision": clk["decision"],
                        "drift_seconds": clk["drift_seconds"],
                        "reason": clk["reason"],
                    },
                )
                appended_count += 1
    else:
        # Mode live incremental (ledger deja initialise)
        if not clk["valid"]:
            if as_of_iso not in abstention_dates:
                append_chained_entry(
                    ledger_path,
                    {
                        "date": as_of_iso,
                        "account": "SYSTEM_CLOCK_GATE",
                        "event": "CLOCK_CHECK",
                        "mode": mode,
                        "clock_decision": clk["decision"],
                        "drift_seconds": clk["drift_seconds"],
                        "reason": clk["reason"],
                    },
                )
                appended_count += 1
        else:
            # Reprise de watermark : rattraper toute date > acct_last[acct_id] jusqu'a as_of_iso
            for cap_key in ("100", "1000"):
                for strat in TRACKED_STRATEGIES:
                    acct_id = f"{strat}_{cap_key}EUR"
                    last_logged = acct_last.get(acct_id)
                    c_dates = curves_by_cap[cap_key]["dates"]
                    c_vals = curves_by_cap[cap_key]["series"][strat]
                    for i, d_iso in enumerate(c_dates):
                        if last_logged is not None and d_iso <= last_logged:
                            continue
                        append_chained_entry(
                            ledger_path,
                            {
                                "date": d_iso,
                                "account": acct_id,
                                "event": "NAV_SNAPSHOT",
                                "mode": mode,
                                "strategy": strat,
                                "capital_init_eur": float(cap_key),
                                "nav_eur": c_vals[i],
                                "btc_bear_gate": bool(precomp["btc_bear_gate"].loc[pd.Timestamp(d_iso)]),
                            },
                        )
                        appended_count += 1
            if valid_clock_last is None or as_of_iso > valid_clock_last:
                append_chained_entry(
                    ledger_path,
                    {
                        "date": as_of_iso,
                        "account": "SYSTEM_CLOCK_GATE",
                        "event": "CLOCK_CHECK",
                        "mode": mode,
                        "clock_decision": clk["decision"],
                        "drift_seconds": clk["drift_seconds"],
                        "reason": clk["reason"],
                    },
                )
                appended_count += 1

    ok_fin, n_fin, head_fin = verify_chain(ledger_path)
    if not ok_fin:
        raise ValueError("Echec verification finale chaine SHA-256 !")

    btc_close_last = float(precomp["btc_close"].iloc[-1])
    btc_sma200_last = float(precomp["btc_sma200"].iloc[-1])
    btc_gate_last = bool(precomp["btc_bear_gate"].iloc[-1])

    cth_cls = results_1000["CARVER_TREND_HRP"]["last_class_weights"]
    meta_cls = results_1000["CARVER_HRP_META"]["last_class_weights"]

    state = {
        "version": "V4.0",
        "generated_utc": datetime.now(UTC).isoformat(),
        "mode": mode,
        "paper_start_date": PAPER_START_DATE,
        "as_of_date": as_of_iso,
        "fee_profile": FEE_PROFILE,
        "tracked_strategies": TRACKED_STRATEGIES,
        "tracked_capitals": [int(c) for c in TRACKED_CAPITALS],
        "live_clock_check": clk,
        "crypto_bear_gate": {
            "active": btc_gate_last,
            "symbol": "BTC-EUR",
            "btc_close_eur": round(btc_close_last, 2),
            "btc_sma200_eur": round(btc_sma200_last, 2),
            "status_label": (
                "Crypto: 0.0% (BEAR GATE ACTIVE: BTC < SMA200)"
                if btc_gate_last
                else "Crypto autorisee (<= 15 % : BTC >= SMA200)"
            ),
        },
        "live_class_weights": cth_cls,
        "live_class_weights_meta": meta_cls,
        "ledger_chain": {
            "ok": ok_fin,
            "entries": n_fin,
            "appended_this_run": appended_count,
            "head_sha256": head_fin,
        },
        "accounts_by_capital": accounts_by_cap,
        "curves_by_capital": curves_by_cap,
    }

    report_md = render_daily_report_md(state)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")
    state["report_markdown"] = report_md

    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if notify:
        not28.notify_if_configured(report_path)

    return state


def main() -> None:
    parser = argparse.ArgumentParser(description="QuantLab V4.0 - Bot Paper Trading Multi-Actifs EU-UCITS.")
    parser.add_argument("--mode", choices=["live", "replay"], default="live")
    parser.add_argument("--reset", action="store_true", help="Reinitialiser le journal SHA-256 (replay).")
    parser.add_argument("--notify", action="store_true", help="Envoyer l'alerte Telegram/Discord si configuree.")
    args = parser.parse_args()

    st = run_paper_v40(mode=args.mode, reset=args.reset, notify=args.notify)
    a100 = st["accounts_by_capital"]["100"]
    a1000 = st["accounts_by_capital"]["1000"]
    print(f"Paper V4.0 ({args.mode}) au {st['as_of_date']} | Horloge={st['live_clock_check']['decision']} | Ledger={st['ledger_chain']['entries']} entrees (OK)")
    print(f"  100 EUR   : CARVER_TREND_HRP={a100['CARVER_TREND_HRP']['final_equity_eur']:.2f} EUR | CARVER_HRP_META={a100['CARVER_HRP_META']['final_equity_eur']:.2f} EUR | 60/40={a100['PORTFOLIO_60_40_EUR']['final_equity_eur']:.2f} EUR | CW8={a100['CW8_BH']['final_equity_eur']:.2f} EUR")
    print(f"  1 000 EUR : CARVER_TREND_HRP={a1000['CARVER_TREND_HRP']['final_equity_eur']:.2f} EUR | CARVER_HRP_META={a1000['CARVER_HRP_META']['final_equity_eur']:.2f} EUR | 60/40={a1000['PORTFOLIO_60_40_EUR']['final_equity_eur']:.2f} EUR | CW8={a1000['CW8_BH']['final_equity_eur']:.2f} EUR")
    print(f"  Gate      : {st['crypto_bear_gate']['status_label']}")


if __name__ == "__main__":
    main()
