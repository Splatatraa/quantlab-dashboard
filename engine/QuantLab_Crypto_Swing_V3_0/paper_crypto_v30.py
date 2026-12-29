"""QuantLab V3.0 - Bot Paper Trading Crypto Spot EUR (100 EUR virtuels, suivi quotidien 2026+).

SECURITE ABSOLUE :
- SIMULATION FICTIVE — AUCUN ORDRE REEL, ZERO cle API exchange, ZERO connexion courtier.
- Suit 4 comptes virtuels de 100,00 EUR cote a cote depuis le 2026-01-01 (frais Spot Pro 0,15 %/cote) :
    * DONCHIAN_DAILY       (100 EUR — Daily Turtle Breakout, max 3 slots, stop 2,5x ATR14)
    * WEEKLY_MOMENTUM_TOP2 (100 EUR — Rotation Lundi 00:00 UTC Top-2, stop -15 %)
    * ML_CRYPTO_SWING_WF   (100 EUR — Logistique L2=25 purgee 7j, stop 2,5x ATR14)
    * BTC_BH               (100 EUR — Temoin Buy & Hold Bitcoin EUR)
- Controle horloge NTP strict via QuantLab_Cloture_V2_2/horloge.py (lecture seule) :
    en --mode live, toute derive > 30 s ou sonde hors ligne impose ABSTENTION_HORLOGE.
- Journal append-only chaine SHA-256 : PRIVE/paper_crypto_v30_ledger.jsonl (strictement idempotent par watermark).
- Etat complet : paper_crypto_v30_state.json
- Rapport quotidien lisible : alerts/dernier_rapport_crypto_v30.md (+ alerte optionnelle notify_v28.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
PRIVE = ROOT / "PRIVE"
ALERTS_DIR = ROOT / "alerts"
V22_DIR = WORK / "QuantLab_Cloture_V2_2"
V28_DIR = WORK / "QuantLab_PEA_Bourso_V2_8"

for p in (str(ROOT), str(V22_DIR), str(V28_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import collecte_crypto_v30 as col
import crypto_engine_v30 as eng
import horloge as h22
import notify_v28 as not28
import stats_crypto_v30 as st30

UTC = timezone.utc
GENESIS_HASH = "0" * 64

LEDGER_PATH = PRIVE / "paper_crypto_v30_ledger.jsonl"
STATE_PATH = ROOT / "paper_crypto_v30_state.json"
REPORT_PATH = ALERTS_DIR / "dernier_rapport_crypto_v30.md"

PAPER_START_DATE = "2026-01-01"
INITIAL_CAPITAL_EUR = 100.0
FEE_PROFILE = "spot_pro"

TRACKED_STRATEGIES = [
    "DONCHIAN_DAILY",
    "WEEKLY_MOMENTUM_TOP2",
    "ML_CRYPTO_SWING_WF",
    "BTC_BH",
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
            "system_last_date": valid_clock_last,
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
            decision = str(rec.get("clock_decision", ""))
            if decision == "HORLOGE_CONFORME":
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
        "system_last_date": valid_clock_last,
        "abstention_dates": abstention_dates,
    }


def render_daily_report_md(state: dict) -> str:
    clk = state["live_clock_check"]
    accts = state["accounts"]
    kr = state.get("kraken_crosscheck", {})
    as_of = state["as_of_date"]

    lines = [
        "# BOT CRYPTO SPOT EUR 100 € — TABLEAU DE BORD QUOTIDIEN (QUANTLAB V3.0)",
        "",
        "> **SIMULATION FICTIVE — AUCUN ORDRE RÉEL**",
        "> Paper trading 100 % gratuit sur données publiques (`yfinance` + API publique Kraken Ticker).",
        "> Zéro compte exchange, zéro clé API, zéro levier, zéro vente à découvert.",
        "",
        f"- **Date bougie clôturée UTC :** `{as_of}` (suivi YTD depuis `{state['paper_start_date']}`)",
        f"- **Mode d'exécution :** `{state['mode']}` · Profil frais : `Spot Pro (0,15 % / côté)`",
        f"- **Contrôle horloge NTP (`horloge.py`) :** `{clk['decision']}` — {clk['reason']}",
        f"- **Intégrité ledger SHA-256 :** `{state['ledger_chain']['entries']} entrées` (`ok={state['ledger_chain']['ok']}`, head=`{state['ledger_chain']['head_sha256'][:12]}...`)",
        "",
        "## 1. Classement des 4 portefeuilles virtuels 100 € (2026 Live)",
        "",
        "| Bot / Témoin | Capital départ | Valeur actuelle | PnL net (€) | Perf. 2026 | Max DD | Trades clos | Win Rate | Frais (€) | Pos. ouvertes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for strat in TRACKED_STRATEGIES:
        a = accts[strat]
        pnl = a["final_equity_eur"] - a["initial_capital_eur"]
        lines.append(
            f"| **{strat}** | {a['initial_capital_eur']:.2f} € | **{a['final_equity_eur']:.2f} €** | "
            f"{pnl:+.2f} € | {a['net_return_2026']*100:+.2f} % | {a['max_dd']*100:.1f} % | "
            f"{a['closed_trades']} | {a['win_rate']*100:.1f} % | {a['total_fees_eur']:.2f} € | "
            f"{len(a['open_positions'])} |"
        )

    lines.extend(["", "## 2. Positions ouvertes & niveaux de Stop-Loss actifs", ""])
    any_pos = False
    for strat in ("DONCHIAN_DAILY", "WEEKLY_MOMENTUM_TOP2", "ML_CRYPTO_SWING_WF"):
        ops = accts[strat]["open_positions"]
        if not ops:
            lines.append(f"- **`{strat}`** : 100 % en espèces EUR (`{accts[strat]['cash_eur']:.2f} €`) — en attente de signal.")
        else:
            any_pos = True
            for p in ops:
                stop_str = (
                    f"`{p['stop_price_eur']:.4f} €` ({p['stop_dist_pct']:+.1f} %, `{p['stop_kind']}`)"
                    if p["stop_price_eur"] is not None
                    else "aucun"
                )
                lines.append(
                    f"- **`{strat}` → `{p['symbol']}`** : qté `{p['qty']:.6f}` · entrée `{p['entry_date']}` à `{p['entry_price_eur']:.4f} €` "
                    f"· clôture `{p['last_close_eur']:.4f} €` · valeur **`{p['value_eur']:.2f} €`** (`{p['unrealized_pnl_eur']:+.2f} €` / `{p['unrealized_pct']:+.1f} %`) "
                    f"· Stop actif : {stop_str}"
                )
    if not any_pos:
        lines.append("- *Toutes les stratégies actives sont actuellement en protection Cash EUR (régime baissier/neutre).*")

    lines.extend(["", "## 3. Derniers trades clôturés (bots actifs 2026)", ""])
    all_recent = []
    for strat in ("DONCHIAN_DAILY", "WEEKLY_MOMENTUM_TOP2", "ML_CRYPTO_SWING_WF"):
        for tr in accts[strat]["recent_trades"]:
            all_recent.append({"bot": strat, **tr})
    all_recent.sort(key=lambda x: (x["exit_date"], x["entry_date"]), reverse=True)
    if all_recent:
        lines.extend([
            "| Bot | Paire | Entrée | Sortie | Jours | Prix entrée | Prix sortie | Raison sortie | Frais € | PnL net € |",
            "|---|---|---|---|---:|---:|---:|---|---:|---:|",
        ])
        for tr in all_recent[:12]:
            lines.append(
                f"| `{tr['bot']}` | `{tr['symbol']}` | {tr['entry_date']} | {tr['exit_date']} | {tr['hold_days']} | "
                f"{tr['entry_price_eur']:.4f} | {tr['exit_price_eur']:.4f} | `{tr['exit_reason']}` | "
                f"{tr['fees_eur']:.3f} | **{tr['net_pnl_eur']:+.2f} €** |"
            )
    else:
        lines.append("- Aucun trade clôturé sur la période.")

    lines.extend(["", "## 4. Contrôle live des spreads EUR (Kraken Public API)", ""])
    if kr.get("status") == "ok" and kr.get("pairs"):
        lines.append(f"- {kr.get('note', '')} (relevé UTC : `{kr.get('checked_utc', '')}`)")
        for sym, info in kr["pairs"].items():
            lines.append(
                f"  - **`{sym}`** : Bid `{info['bid_eur']}` € / Ask `{info['ask_eur']}` € · "
                f"Spread = `{info['spread_bps']:.2f} bps` (demi-spread `{info['half_spread_bps']:.2f} bps`) · "
                f"Écart vs clôture yfinance : `{info['diff_vs_yf_pct']:+.2f} %`"
            )
    else:
        lines.append(f"- Statut Kraken : `{kr.get('status', 'indisponible')}` ({kr.get('note', '')})")

    lines.extend([
        "",
        "---",
        "*Avertissement : QuantLab V3.0 est un bot de paper trading éducatif et ludique. Aucun ordre réel n'est transmis.*",
        "",
    ])
    return "\n".join(lines)


def run_paper_crypto_v30(
    mode: str = "live",
    reset: bool = False,
    notify: bool = False,
    ledger_path: Path = LEDGER_PATH,
    state_path: Path = STATE_PATH,
    report_path: Path = REPORT_PATH,
    dataset_override: dict | None = None,
    clock_override: dict | None = None,
) -> dict:
    col.verify_plan_freeze()
    dataset = dataset_override if dataset_override is not None else col.load_aligned_crypto_dataset()
    precomp = eng.precompute_indicators(dataset, include_ml=True)
    clk = clock_override if clock_override is not None else check_live_clock()

    as_of_iso = dataset["dates"][-1].date().isoformat()
    if reset and ledger_path.exists():
        ledger_path.unlink()

    ok_init, n_init, _ = verify_chain(ledger_path)
    if not ok_init:
        raise ValueError(f"Chaine SHA-256 corrompue dans {ledger_path} !")

    # Rejeu deterministe complet depuis PAPER_START_DATE -> as_of_iso
    results_map: dict[str, dict] = {}
    accounts_state: dict[str, dict] = {}
    curve_dates: list[str] = []
    curve_series: dict[str, list[float]] = {}

    for strat in TRACKED_STRATEGIES:
        res = eng.run_strategy_backtest(
            dataset=dataset,
            precomp=precomp,
            strategy=strat,
            start_date=PAPER_START_DATE,
            end_date=as_of_iso,
            initial_capital=INITIAL_CAPITAL_EUR,
            fee_profile=FEE_PROFILE,
        )
        results_map[strat] = res
        m = st30.compute_series_metrics(res["nav"], INITIAL_CAPITAL_EUR, res["total_fees_eur"], res["orders"])
        ts = res["trade_stats"]
        curve_dates = res["dates"]
        curve_series[strat] = [round(float(x), 2) for x in res["nav"]]

        accounts_state[strat] = {
            "account_id": f"{strat}_100EUR",
            "strategy": strat,
            "initial_capital_eur": INITIAL_CAPITAL_EUR,
            "final_equity_eur": res["final_equity"],
            "net_pnl_eur": round(res["final_equity"] - INITIAL_CAPITAL_EUR, 2),
            "net_return_2026": m["net_return"],
            "cagr": m["cagr"],
            "sharpe": m["sharpe"],
            "max_dd": m["max_dd"],
            "calmar": m["calmar"],
            "cash_eur": res["cash_end"],
            "total_fees_eur": round(res["total_fees_eur"], 2),
            "orders": res["orders"],
            "closed_trades": ts["closed_trades"],
            "win_rate": ts["win_rate"],
            "profit_factor": ts["profit_factor"],
            "expectancy_eur": ts["expectancy_eur"],
            "avg_hold_days": ts["avg_hold_days"],
            "avg_exposure": res["avg_exposure"],
            "open_positions": res["open_positions"],
            "recent_trades": res["trades"][-25:],
        }

    # Journalisation SHA-256 : rejeu propre si vide/replay, sinon append strictement incremental par watermark
    new_entries_written = 0
    if n_init == 0 or mode == "replay":
        if ledger_path.exists():
            ledger_path.unlink()
        for strat in TRACKED_STRATEGIES:
            acct_id = f"{strat}_100EUR"
            for ev in results_map[strat]["events"]:
                append_chained_entry(
                    ledger_path,
                    {"mode": f"{mode}_2026", "account": acct_id, **ev},
                )
                new_entries_written += 1
        append_chained_entry(
            ledger_path,
            {
                "mode": mode,
                "account": "SYSTEM_CLOCK_GATE",
                "date": as_of_iso,
                "event": "CLOCK_CHECK",
                "symbol": "CRYPTO_EUR",
                "qty": 0.0,
                "price_eur": round(float(dataset["close"]["BTC-EUR"].iloc[-1]), 2),
                "gross_eur": 0.0,
                "fee_eur": 0.0,
                "cash_after_eur": 0.0,
                "clock_decision": clk["decision"],
                "donchian_nav": accounts_state["DONCHIAN_DAILY"]["final_equity_eur"],
                "weekly_mom_nav": accounts_state["WEEKLY_MOMENTUM_TOP2"]["final_equity_eur"],
                "ml_nav": accounts_state["ML_CRYPTO_SWING_WF"]["final_equity_eur"],
                "btc_nav": accounts_state["BTC_BH"]["final_equity_eur"],
            },
        )
        new_entries_written += 1
    else:
        wm = _read_watermarks(ledger_path)
        valid_last = wm["valid_clock_last_date"]
        abstention_dates = wm["abstention_dates"]
        # En mode live : si horloge non conforme -> pas de nouveaux ordres live ajoutes au ledger,
        # sans empoisonner valid_clock_last_date afin qu'une reprise HORLOGE_CONFORME enregistre
        # proprement les trades de la journee sans jamais dupliquer ni abandonner d'ordres.
        if clk["valid"]:
            for strat in TRACKED_STRATEGIES:
                acct_id = f"{strat}_100EUR"
                cutoffs = [c for c in (wm["account_last_date"].get(acct_id), valid_last) if c]
                watermark = max(cutoffs) if cutoffs else ""
                for ev in results_map[strat]["events"]:
                    if ev["date"] > watermark:
                        append_chained_entry(
                            ledger_path,
                            {"mode": "live_incremental", "account": acct_id, **ev},
                        )
                        new_entries_written += 1

            should_log_gate = valid_last is None or as_of_iso > valid_last
        else:
            should_log_gate = (
                (valid_last is None or as_of_iso > valid_last)
                and (as_of_iso not in abstention_dates)
            )

        if should_log_gate:
            append_chained_entry(
                ledger_path,
                {
                    "mode": mode,
                    "account": "SYSTEM_CLOCK_GATE",
                    "date": as_of_iso,
                    "event": "CLOCK_CHECK",
                    "symbol": "CRYPTO_EUR",
                    "qty": 0.0,
                    "price_eur": round(float(dataset["close"]["BTC-EUR"].iloc[-1]), 2),
                    "gross_eur": 0.0,
                    "fee_eur": 0.0,
                    "cash_after_eur": 0.0,
                    "clock_decision": clk["decision"],
                    "donchian_nav": accounts_state["DONCHIAN_DAILY"]["final_equity_eur"],
                    "weekly_mom_nav": accounts_state["WEEKLY_MOMENTUM_TOP2"]["final_equity_eur"],
                    "ml_nav": accounts_state["ML_CRYPTO_SWING_WF"]["final_equity_eur"],
                    "btc_nav": accounts_state["BTC_BH"]["final_equity_eur"],
                },
            )
            new_entries_written += 1

    ok_c, n_c, head_c = verify_chain(ledger_path)
    if not ok_c:
        raise ValueError("Chaine SHA-256 invalide apres ecriture !")

    kraken_info = dataset.get("audit", {}).get("kraken_crosscheck", {})
    state = {
        "version": "V3.0",
        "mode": mode,
        "generated_utc": datetime.now(UTC).isoformat(),
        "paper_start_date": PAPER_START_DATE,
        "as_of_date": as_of_iso,
        "initial_capital_eur": INITIAL_CAPITAL_EUR,
        "fee_profile": FEE_PROFILE,
        "tracked_strategies": TRACKED_STRATEGIES,
        "live_clock_check": clk,
        "kraken_crosscheck": kraken_info,
        "accounts": accounts_state,
        "curves_2026": {
            "dates": curve_dates,
            "series": curve_series,
        },
        "ledger_chain": {
            "ok": ok_c,
            "entries": n_c,
            "new_entries_written": new_entries_written,
            "head_sha256": head_c,
            "path": str(ledger_path.relative_to(ROOT)).replace("\\", "/") if ledger_path.is_relative_to(ROOT) else str(ledger_path),
        },
    }

    report_md = render_daily_report_md(state)
    state["report_markdown"] = report_md

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if notify:
        not28.notify_if_configured(ticket_path=report_path, dry_run=False)

    return state


def main() -> None:
    parser = argparse.ArgumentParser(description="QuantLab V3.0 - Bot Paper Trading Crypto EUR 100 EUR")
    parser.add_argument("--mode", choices=("live", "replay"), default="live")
    parser.add_argument("--reset", action="store_true", help="Reinitialiser le ledger SHA-256 avant rejeu")
    parser.add_argument("--notify", action="store_true", help="Envoyer le rapport via notify_v28.py si secrets definis")
    args = parser.parse_args()

    st = run_paper_crypto_v30(mode=args.mode, reset=args.reset, notify=args.notify)
    print(
        f"Paper Crypto V3.0 ({st['mode']}) OK | as_of={st['as_of_date']} | "
        f"clock={st['live_clock_check']['decision']} | "
        f"ledger={st['ledger_chain']['entries']} (+{st['ledger_chain']['new_entries_written']})"
    )
    for strat in TRACKED_STRATEGIES:
        a = st["accounts"][strat]
        print(
            f"  {strat:<22} {a['final_equity_eur']:>7.2f} EUR ({a['net_return_2026']*100:>+6.2f}%) | "
            f"DD={a['max_dd']*100:>5.1f}% | Trades={a['closed_trades']:>2} | Open={len(a['open_positions'])}"
        )


if __name__ == "__main__":
    main()
