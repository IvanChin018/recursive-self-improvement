#!/usr/bin/env python3
"""
AurumDesk entry point.

Usage:
  python run_desk.py                 # paper trading (default) + live dashboard
  python run_desk.py --cycles 50     # run N cycles then exit (smoke test)
  python run_desk.py --config my.yaml
  python run_desk.py --status        # print last dashboard snapshot & exit
  python run_desk.py --report        # print journal performance report & exit
  python run_desk.py --no-dashboard  # disable the web dashboard
  python run_desk.py --dashboard 0.0.0.0:8765   # bind LAN-visible port
  python run_desk.py serve           # dashboard ONLY, desk paused (view state
                                     # saved by a running/previous desk session)

On a Windows PC with an MT5 (demo) terminal running and the MetaTrader5
package installed, the desk automatically attaches to it and paper-trades on
real broker data. Everywhere else it falls back to a realistic synthetic
metals feed so you can validate the whole pipeline first.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser(description="AurumDesk AI metals trading desk")
    ap.add_argument("command", nargs="?", default=None,
                    help="'serve' = dashboard only (desk paused)")
    ap.add_argument("--config", default=None, help="path to settings.yaml")
    ap.add_argument("--cycles", type=int, default=0,
                    help="run N cycles and exit (0 = forever)")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--dashboard", default=None, metavar="HOST:PORT",
                    help="dashboard bind address (default 127.0.0.1:8765)")
    ap.add_argument("--no-dashboard", action="store_true",
                    help="disable the live web dashboard")
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(root)                      # state/logs/ relative paths are stable
    cfg_path = args.config or os.path.join(root, "config", "settings.yaml")

    if args.status:
        p = os.path.join(root, "state", "overseer.json")
        print(json.dumps(json.load(open(p)) if os.path.exists(p) else {}, indent=1))
        return 0

    if args.report:
        from aurumdesk.agents.journal import JournalAgent
        from aurumdesk.bus import Bus
        from aurumdesk.config import load_config
        cfg = load_config(cfg_path)
        ja = JournalAgent(Bus(), cfg, cfg["overseer"].get("log_dir", "logs"))
        st = ja.compute_stats()
        print(json.dumps(st, indent=1))
        return 0

    from aurumdesk.desk import Desk
    from aurumdesk.config import load_config
    cfg = load_config(cfg_path)
    desk = Desk(cfg)

    # resolve dashboard address
    dash_addr: str | None = "" if args.no_dashboard else None
    if args.dashboard:
        dash_addr = args.dashboard

    if args.command == "serve":
        # Dashboard-only mode: build the desk (loads persisted broker/journal
        # state) but do NOT run the trading loop.  Quotes/candles come from a
        # light data pump so charts stay alive; no signals/risk/orders fire.
        desk.setup(dashboard=dash_addr if dash_addr is not None else
                   f"{cfg.get('dashboard', {}).get('host', '127.0.0.1')}:"
                   f"{cfg.get('dashboard', {}).get('port', 8765)}")
        print("Dashboard-only server (desk logic PAUSED). Ctrl+C to stop.")
        import threading as _th
        stop = _th.Event()
        try:
            while not stop.is_set():
                try:
                    desk.market.safe_tick()      # keep quotes/candles fresh
                    snap = desk.gateway.account(desk.bus.get("market.quotes", {}))
                    if snap is not None:
                        desk.bus.set("account.snapshot", snap, max_age_sec=None)
                except Exception as exc:
                    print("pump:", exc)
                stop.wait(5.0)
        except KeyboardInterrupt:
            pass
        desk.shutdown()
        return 0

    if args.cycles > 0:
        desk.setup(dashboard=dash_addr)
        for i in range(args.cycles):
            desk.cycle()
            if i % 10 == 0:
                d = desk.bus.get("desk.dashboard", {})
                print(f"cycle {i+1}/{args.cycles}: "
                      f"eq={d.get('equity', 0):.2f} pos={d.get('n_positions', 0)} "
                      f"N={d.get('n_trades', 0)} src={d.get('source')}", flush=True)
        desk.shutdown()
        d = desk.bus.get("desk.dashboard", {})
        print("FINAL:", json.dumps(d, indent=1, default=str))
        return 0

    print("AurumDesk live loop — Ctrl+C to stop gracefully.")
    desk.run_forever(dashboard=dash_addr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
