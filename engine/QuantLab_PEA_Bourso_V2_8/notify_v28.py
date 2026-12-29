"""QuantLab V2.8 - Notification optionnelle (Telegram / Discord) pour ticket PEA BoursoBank.

SECURITE ABSOLUE :
- Ne transmet JAMAIS aucun ordre reel, aucune connexion courtier, aucune cle BoursoBank.
- Si les variables d'environnement TELEGRAM_BOT_TOKEN+TELEGRAM_CHAT_ID ou DISCORD_WEBHOOK_URL
  ne sont pas explicitement definies par l'utilisateur, ce script est un no-op silencieux (exit 0).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
DEFAULT_TICKET = ROOT / "alerts" / "dernier_ticket_bourso.md"


def send_telegram(text: str, token: str, chat_id: str) -> dict:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text[:3900],
        "disable_web_page_preview": True,
    }
    resp = requests.post(url, json=payload, timeout=15)
    resp.raise_for_status()
    return {"channel": "telegram", "status": resp.status_code, "sent": True}


def send_discord(text: str, webhook_url: str) -> dict:
    payload = {"content": text[:1900]}
    resp = requests.post(webhook_url, json=payload, timeout=15)
    resp.raise_for_status()
    return {"channel": "discord", "status": resp.status_code, "sent": True}


def notify_if_configured(ticket_path: Path = DEFAULT_TICKET, dry_run: bool = False) -> dict:
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    discord_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()

    if not ((tg_token and tg_chat) or discord_url):
        return {"configured": False, "sent": [], "reason": "no_webhook_env_vars_set"}

    if not ticket_path.is_file():
        return {"configured": True, "sent": [], "reason": f"ticket_missing:{ticket_path.name}"}

    text = ticket_path.read_text(encoding="utf-8").strip()
    results = []

    if tg_token and tg_chat:
        if dry_run:
            results.append({"channel": "telegram", "sent": False, "dry_run": True})
        else:
            results.append(send_telegram(text, tg_token, tg_chat))

    if discord_url:
        if dry_run:
            results.append({"channel": "discord", "sent": False, "dry_run": True})
        else:
            results.append(send_discord(text, discord_url))

    return {"configured": True, "sent": results, "reason": "ok"}


def main() -> None:
    parser = argparse.ArgumentParser(description="QuantLab V2.8 - Envoi optionnel du ticket PEA.")
    parser.add_argument("--ticket", type=str, default=str(DEFAULT_TICKET))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    res = notify_if_configured(Path(args.ticket), dry_run=args.dry_run)
    if not res["configured"]:
        print("Notification V2.8 : aucun secret Telegram/Discord configure (no-op silencieux).")
    else:
        print(f"Notification V2.8 : {res}")


if __name__ == "__main__":
    main()
