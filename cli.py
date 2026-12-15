"""Terminal chat client for the HER backend (standard library only, so it runs anywhere, including Termux).

    python cli.py                      # talks to http://127.0.0.1:8000
    HER_URL=http://host:8000 APP_TOKEN=... python cli.py --user ani

Commands inside the chat: /state  /history  /quit
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request


def call(base: str, path: str, token: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", "X-App-Token": token},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        detail = json.loads(exc.read() or b"{}").get("detail", exc.reason)
        raise SystemExit(f"Server said {exc.code}: {detail}")
    except urllib.error.URLError as exc:
        raise SystemExit(f"Cannot reach {base}: {exc.reason}. Is the server running?")


def bars(emotions: dict[str, float]) -> str:
    return "\n".join(f"  {k:<11} {'#' * round(v * 20):<20} {v:.2f}" for k, v in emotions.items())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", default="default")
    ap.add_argument("--url", default=os.getenv("HER_URL", "http://127.0.0.1:8000"))
    args = ap.parse_args()
    token = os.getenv("APP_TOKEN", "")
    print("HER (simulated emotions, not real feelings). Type /state, /history or /quit.")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        if text == "/quit":
            return
        if text == "/state":
            s = call(args.url, f"/state/{args.user}", token)
            print(f"mood: {s['mood']} (simulated)\n{bars(s['emotions'])}")
        elif text == "/history":
            for h in call(args.url, f"/state/{args.user}/history?limit=5", token)["history"]:
                moved = ", ".join(f"{k} {v:+.2f}" for k, v in h["deltas"].items()) or "no change"
                print(f"  {h['at']}  tone={h['tone']}  {moved}{'' if h['appraisal_ok'] else '  (appraisal failed)'}")
        else:
            r = call(args.url, "/chat", token, {"message": text, "user_id": args.user})
            print(f"her> {r['reply']}\n     [simulated mood: {r['mood']}]")


if __name__ == "__main__":
    sys.exit(main())
