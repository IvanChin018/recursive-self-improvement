"""
AurumDesk live web dashboard — zero-dependency (stdlib only).

Runs INSIDE the desk process, on a daemon thread, so it sees the exact same
blackboard/bus state the agents are using in real time.  Open your browser at
http://127.0.0.1:8765 while the desk runs.

Endpoints
  GET  /              -> single-page HTML dashboard
  GET  /app.js        -> dashboard logic (SSE-fed)
  GET  /style.css     -> dark trading-desk theme
  GET  /api/snapshot  -> full JSON state (agents, positions, quotes, signals...)
  GET  /api/chart     -> candlestick data for one symbol/timeframe
  POST /api/command   -> {"cmd": "halt" | "resume"}   manual kill switch
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs


def _f(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default


class DashboardState:
    """Thread-safe snapshot builder + event ring buffer fed from the bus."""

    def __init__(self, desk):
        self.desk = desk
        self.events: deque = deque(maxlen=400)
        self._lock = threading.Lock()
        self.started_t = time.time()
        topics = ("alert", "signal", "proposals", "risk.decisions",
                  "order.filled", "trade.closed", "broker.exit",
                  "alloc.actions", "candle_close", "data.updated",
                  "macro.updated", "regime.changed")
        for t in topics:
            desk.bus.subscribe(t, self._on_msg)

    def _on_msg(self, topic, payload) -> None:
        if topic == "signal":
            try:
                p = payload.__dict__ if hasattr(payload, "__dict__") else payload
                summary = f"{p.get('symbol', '?')} {p.get('direction', '')} " \
                          f"score={_f(p.get('score')):+.2f}"
            except Exception:
                summary = "signal"
        elif topic == "proposals":
            try:
                summary = ", ".join(f"{p.symbol} {p.side.value}@{p.confidence:.2f}"
                                    for p in payload[:4]) or "none"
            except Exception:
                summary = "proposals"
        elif topic == "risk.decisions":
            try:
                summary = ", ".join(f"{d.verdict.value}:{d.lots}L" for d in payload[:4]) or "none"
            except Exception:
                summary = "risk decisions"
        elif topic == "order.filled":
            o = payload.get("order", payload)
            summary = f"{getattr(o, 'symbol', '?')} {getattr(o, 'lots', 0)} lots " \
                      f"@ {_f(getattr(o, 'avg_fill_price', 0)):.2f}"
        elif topic == "trade.closed":
            summary = f"{payload.get('symbol', '?')} pnl={_f(payload.get('pnl')):+.2f} " \
                      f"R={_f(payload.get('r')):+.2f}"
        elif topic == "broker.exit":
            summary = f"{payload.get('symbol', '?')} {payload.get('reason', '')} " \
                      f"pnl={_f(payload.get('pnl')):+.2f}"
        elif topic == "alloc.actions":
            try:
                summary = "; ".join(f"{a.get('action', '?')} {a.get('symbol', '')}"
                                    for a in payload[:4]) or "none"
            except Exception:
                summary = "mgmt actions"
        elif topic == "candle_close":
            summary = f"{payload.get('symbol', '')} {payload.get('tf', '')}"
        elif topic == "data.updated":
            summary = f"source={payload.get('source', '?')}"
        elif topic == "macro.updated":
            summary = f"bias={_f(getattr(payload, 'macro_bias', 0)):+.2f}"
        elif topic == "regime.changed":
            summary = f"{payload.get('symbol', '')} -> {payload.get('new', '')}"
        else:  # alert
            summary = f"[{payload.get('level', 'info')}] {payload.get('agent', '')}: " \
                      f"{str(payload.get('msg', ''))[:120]}"
        with self._lock:
            self.events.appendleft({"t": time.time(), "topic": topic,
                                    "summary": summary})

    # ---------------- snapshot ---------------- #
    def snapshot(self) -> dict:
        desk = self.desk
        bus = desk.bus
        now = time.time()
        dash = bus.get("desk.dashboard", {}, allow_stale=True) or {}
        snap = bus.get("account.snapshot", None, allow_stale=True)
        quotes = bus.get("market.quotes", {}, allow_stale=True) or {}
        stale = bus.get("market.stale_symbols", [], allow_stale=True) or []
        regimes = bus.get("regime.map", {}, allow_stale=True) or {}
        ml_votes = bus.get("ml.votes", {}, allow_stale=True) or {}
        stats = bus.get("journal.stats", {}, allow_stale=True) or {}
        macro = bus.get("macro.context", None, allow_stale=True)
        pending = bus.get("pending.proposals", [], allow_stale=True) or []
        last_props = bus.get("proposals.last", [], allow_stale=True) or []
        fx_rates = bus.get("market.fx_rates", {}, allow_stale=True) or {}

        # ---- agent cards ---- #
        hb_timeout = desk.cfg["overseer"].get("heartbeat_timeout_sec", 120)
        agents_out = []
        for a in getattr(desk, "pipeline", []):
            age = now - a.last_tick_t if a.last_tick_t else None
            if a.ticks == 0:
                status = ("starting" if (now - getattr(a, "_born_t", now)) < 3 * hb_timeout
                          else "down")
            elif age is not None and age < hb_timeout:
                status = "alive"
            else:
                status = "stale"
            agents_out.append({
                "name": a.name, "status": status, "ticks": a.ticks,
                "errors": a.errors, "last_error": a.last_error,
                "last_age_sec": round(age, 1) if age is not None else None,
            })

        # ---- positions ---- #
        pos_out = []
        if snap is not None:
            for p in snap.open_positions:
                q = quotes.get(p.symbol)
                px = q.mid if q else p.open_price
                risk_dist = abs(p.open_price - p.sl) if p.sl else 0.0
                r_now = ((px - p.open_price) * p.direction_sign / risk_dist
                         if risk_dist > 0 else 0.0)
                pos_out.append({
                    "ticket": p.ticket, "symbol": p.symbol, "side": p.side.value,
                    "lots": p.lots, "open_price": round(p.open_price, 3),
                    "sl": round(p.sl, 3), "tp": round(p.tp, 3),
                    "cur": round(px, 3), "profit": round(p.profit, 2),
                    "swap": round(p.swap, 2), "r": round(r_now, 2),
                    "strategy": p.strategy_tag,
                    "age_min": round((now - p.opened_t) / 60.0, 1),
                })

        # ---- quotes ---- #
        quote_out = {}
        for s, q in quotes.items():
            quote_out[s] = {"bid": round(q.bid, 3), "ask": round(q.ask, 3),
                            "spread": round(q.spread, 3),
                            "age": round(now - q.t, 1)}

        # ---- per-symbol analyst view ---- #
        tech_scores = getattr(desk.tech, "last_scores", {}) or {}
        sym_view = {}
        for s in desk.cfg["symbols"]:
            ri = regimes.get(s)
            mv = ml_votes.get(s)
            sym_view[s] = {
                "regime": getattr(ri, "regime", "?") if ri else "?",
                "regime_conf": round(_f(getattr(ri, "confidence", 0)), 2) if ri else 0,
                "tech_score": round(_f(tech_scores.get(s)), 3),
                "ml": (f"{mv.direction.value} {mv.conviction:.2f}" if mv else "-"),
                "stale": s in stale,
            }

        weights = {k: round(_f(v), 3)
                   for k, v in getattr(desk.strategy, "weights", {}).items()}

        prop_out = []
        for p in list(last_props)[-10:]:
            prop_out.append({
                "id": p.id, "symbol": p.symbol, "side": p.side.value,
                "conf": round(p.confidence, 2), "rr": round(p.rr, 2),
                "entry": round(p.entry_ref, 3), "sl": round(p.stop_loss, 3),
                "tp": round(p.take_profit, 3), "strategies": p.strategies,
                "age_sec": round(now - p.created_t, 0),
            })

        with self._lock:
            ev = list(self.events)[:120]

        return {
            "server_time": now,
            "uptime_sec": round(now - self.started_t, 0),
            "mode": desk.cfg.get("mode", "paper"),
            "backend": bus.get("broker.backend", "?"),
            "source": bus.get("market.source", "?"),
            "halted": bool(bus.get("risk.halted", False)),
            "kill_reason": bus.get("risk.kill_reason", ""),
            "size_mult": round(_f(bus.get("risk.size_mult", 1.0), 1.0), 3),
            "block_new_entries": bool(bus.get("compliance.block_new_entries", False)),
            "poll_seconds": desk.cfg.get("poll_seconds", 20),
            "agents": agents_out,
            "account": {
                "balance": round(_f(getattr(snap, "balance", dash.get("balance"))), 2),
                "equity": round(_f(getattr(snap, "equity", dash.get("equity"))), 2),
                "margin_used": round(_f(getattr(snap, "margin_used", 0)), 2),
                "margin_free": round(_f(getattr(snap, "margin_free", 0)), 2),
                "realized_today": round(_f(getattr(snap, "realized_today",
                                                    dash.get("realized_today"))), 2),
                "leverage": round(_f(getattr(snap, "leverage_used", 0)), 2),
            },
            "positions": pos_out,
            "quotes": quote_out,
            "symbols": sym_view,
            "stale_symbols": stale,
            "fx_rates": {k: round(_f(v), 5) for k, v in fx_rates.items()},
            "stats": {
                "n_trades": stats.get("n_trades", 0),
                "win_rate": round(_f(stats.get("win_rate")), 3),
                "expectancy_r": round(_f(stats.get("expectancy_r")), 3),
                "avg_win_r": round(_f(stats.get("avg_win_r")), 2),
                "avg_loss_r": round(_f(stats.get("avg_loss_r")), 2),
                "total_pnl": round(_f(stats.get("total_pnl")), 2),
                "today_pnl": round(_f(stats.get("today_pnl")), 2),
                "sharpe": round(_f(stats.get("sharpe")), 2),
                "max_dd_pct": round(_f(stats.get("max_dd_pct")), 2),
                "per_strategy": {k: {kk: (round(_f(vv), 3)
                                         if isinstance(vv, (int, float)) else vv)
                                     for kk, vv in v.items()}
                                 for k, v in (stats.get("per_strategy") or {}).items()},
                "per_symbol": {k: round(_f(v), 2)
                               for k, v in (stats.get("per_symbol") or {}).items()},
            },
            "strategy_weights": weights,
            "macro": {
                "bias": round(_f(getattr(macro, "macro_bias", 0)), 3),
                "dxy": round(_f(getattr(macro, "dxy", 0)), 3),
                "us10y": round(_f(getattr(macro, "us10y", 0)), 3),
                "vix": round(_f(getattr(macro, "vix", 0)), 1),
                "blackout_until": round(_f(getattr(macro, "news_blackout_until", 0)), 0),
                "ok": bool(getattr(macro, "ok", True)),
            },
            "proposals": prop_out,
            "pending_count": len(pending),
            "violations": int(_f(bus.get("compliance.violation_count", 0))),
            "events": ev,
        }

    def chart(self, symbol: str, tf: str, n: int = 150) -> dict:
        store = self.desk.market.store
        try:
            from ..models import Timeframe
            series = store.get(symbol, Timeframe(tf))
        except Exception as exc:
            return {"error": str(exc)}
        if series is None or len(series.t) == 0:
            return {"error": "no data"}
        nn = max(5, min(int(n), 400, len(series.t)))
        return {
            "symbol": symbol, "tf": tf,
            "t": list(series.t[-nn:]), "o": list(series.o[-nn:]),
            "h": list(series.h[-nn:]), "l": list(series.l[-nn:]),
            "c": list(series.c[-nn:]),
        }


# ------------------------------------------------------------------ #
#  HTTP handler
# ------------------------------------------------------------------ #
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):      # keep console clean
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, default=str)
        raw = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        st = self.server.dash_state                          # type: ignore
        path = urlparse(self.path).path
        if path == "/":
            self._send(200, INDEX_HTML, "text/html; charset=utf-8")
        elif path == "/app.js":
            self._send(200, APP_JS, "application/javascript; charset=utf-8")
        elif path == "/style.css":
            self._send(200, STYLE_CSS, "text/css; charset=utf-8")
        elif path == "/api/snapshot":
            try:
                self._send(200, st.snapshot())
            except Exception as exc:
                self._send(500, {"error": str(exc)})
        elif path == "/api/chart":
            qs = parse_qs(urlparse(self.path).query)
            sym = qs.get("symbol", ["XAUUSD"])[0]
            tf = qs.get("tf", ["M15"])[0]
            n = int(qs.get("n", ["150"])[0])
            try:
                self._send(200, st.chart(sym, tf, n))
            except Exception as exc:
                self._send(500, {"error": str(exc)})
        elif path == "/api/stream":
            self._sse(st)
        else:
            self._send(404, {"error": "not found"})

    def _sse(self, st):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self._cors()
        self.end_headers()
        try:
            while not getattr(self.server, "shutting_down", False):
                try:
                    data = json.dumps(st.snapshot(), default=str)
                    self.wfile.write(b"data: " + data.encode() + b"\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    break
                time.sleep(2.0)
        except Exception:
            pass

    def do_POST(self):
        st = self.server.dash_state                          # type: ignore
        path = urlparse(self.path).path
        if path != "/api/command":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            self._send(400, {"error": "bad json"})
            return
        cmd = str(body.get("cmd", "")).lower()
        desk = st.desk
        if cmd == "halt":
            desk.bus.set("risk.halted", True)
            desk.bus.set("risk.kill_reason", "manual halt (dashboard)")
            desk.bus.publish("alert", {"level": "warn", "agent": "Dashboard",
                                       "msg": "operator halted new entries"})
            self._send(200, {"ok": True, "halted": True})
        elif cmd == "resume":
            desk.bus.set("risk.halted", False)
            desk.bus.set("risk.kill_reason", "")
            desk.bus.publish("alert", {"level": "info", "agent": "Dashboard",
                                       "msg": "operator resumed trading"})
            self._send(200, {"ok": True, "halted": False})
        else:
            self._send(400, {"error": f"unknown cmd {cmd!r}"})


# ------------------------------------------------------------------ #
#  Public entry point
# ------------------------------------------------------------------ #
def start_server(desk, host: str = "127.0.0.1", port: int = 8765):
    state = DashboardState(desk)
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.dash_state = state                                  # type: ignore
    httpd.daemon_threads = True

    def _serve():
        try:
            httpd.serve_forever()
        except Exception:
            pass

    th = threading.Thread(target=_serve, name="DashboardHTTP", daemon=True)
    th.start()
    return httpd


# ------------------------------------------------------------------ #
#  Static assets (inlined so the folder stays self-contained)
# ------------------------------------------------------------------ #
INDEX_HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>AurumDesk - Live AI Trading Desk</title>
<link rel="stylesheet" href="/style.css"/></head>
<body>
<header>
  <div class="brand">AURUM<span>DESK</span> <em>live</em></div>
  <div id="topline" class="topline">connecting...</div>
  <div class="hdr-right">
    <button id="btnHalt" class="btn danger" title="Block all new entries immediately">HALT</button>
    <button id="btnResume" class="btn ok" title="Re-enable new entries">RESUME</button>
    <span id="conn" class="pill">&#9679;</span>
  </div>
</header>

<section id="kpis" class="kpis"></section>

<main>
  <div class="col wide">
    <div class="card">
      <div class="card-h"><h2>Agents</h2><span class="hint">all pipeline members, live heartbeats</span></div>
      <div id="agents" class="agents"></div>
    </div>

    <div class="card">
      <div class="card-h"><h2>Chart</h2>
        <span>
          <select id="selSym"></select>
          <select id="selTf">
            <option>M5</option><option selected>M15</option><option>H1</option><option>H4</option><option>D1</option>
          </select>
        </span>
      </div>
      <canvas id="chart" height="300"></canvas>
      <div id="chartInfo" class="hint"></div>
    </div>

    <div class="card">
      <div class="card-h"><h2>Open Positions</h2><span id="posCount" class="hint"></span></div>
      <table id="positions"><thead><tr>
        <th>Ticket</th><th>Symbol</th><th>Side</th><th>Lots</th><th>Open</th><th>Now</th>
        <th>SL</th><th>TP</th><th>R</th><th>P&amp;L</th><th>Strategy</th><th>Age</th></tr></thead>
        <tbody></tbody></table>
    </div>

    <div class="card">
      <div class="card-h"><h2>Proposals &amp; Signals</h2></div>
      <table id="props"><thead><tr>
        <th>Symbol</th><th>Side</th><th>Conf</th><th>RR</th><th>Entry</th><th>SL</th><th>TP</th>
        <th>Books</th><th>Age</th></tr></thead><tbody></tbody></table>
    </div>

    <div class="card">
      <div class="card-h"><h2>Performance</h2><span class="hint">journal stats</span></div>
      <div id="perf" class="grid2"></div>
      <table id="perStrat"><thead><tr><th>Book</th><th>N</th><th>Win%</th><th>Total P&amp;L</th></tr></thead><tbody></tbody></table>
    </div>
  </div>

  <div class="col narrow">
    <div class="card">
      <div class="card-h"><h2>Market Watch</h2></div>
      <table id="watch"><thead><tr><th>Symbol</th><th>Bid/Ask</th><th>Tech</th><th>Regime</th><th>ML</th></tr></thead>
      <tbody></tbody></table>
    </div>
    <div class="card">
      <div class="card-h"><h2>Strategy Weights</h2></div>
      <div id="weights"></div>
    </div>
    <div class="card">
      <div class="card-h"><h2>Macro</h2></div>
      <div id="macro"></div>
    </div>
    <div class="card">
      <div class="card-h"><h2>Event Stream</h2></div>
      <ul id="events" class="events"></ul>
    </div>
  </div>
</main>
<script src="/app.js"></script>
</body></html>
"""

STYLE_CSS = """
:root{--bg:#0b0e14;--panel:#121722;--panel2:#0e1320;--tx:#d8dee9;--dim:#7c8698;
--green:#2ecc71;--red:#ff5c5c;--amber:#f5b942;--blue:#4da3ff;--line:#1e2636}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);font:13px/1.45 "Segoe UI",Roboto,Helvetica,Arial,sans-serif}
header{display:flex;align-items:center;gap:16px;padding:10px 18px;background:linear-gradient(90deg,#0e1320,#131a2a);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5}
.brand{font-weight:800;letter-spacing:2px;font-size:17px}
.brand span{color:var(--amber)}
.brand em{font-style:normal;font-size:10px;color:var(--dim);border:1px solid var(--line);padding:1px 6px;border-radius:8px;margin-left:4px}
.topline{flex:1;color:var(--dim);font-family:Consolas,monospace;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.hdr-right{display:flex;gap:8px;align-items:center}
.btn{cursor:pointer;border:1px solid var(--line);background:var(--panel);color:var(--tx);padding:5px 14px;border-radius:6px;font-weight:700}
.btn.danger:hover{background:#3a1414}.btn.ok:hover{background:#12351f}
.pill{color:#333}
.pill.on{color:var(--green)}.pill.off{color:var(--red)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;padding:14px 18px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.kpi .l{color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:1px}
.kpi .v{font-size:19px;font-weight:700;font-family:Consolas,monospace}
.pos{color:var(--green)}.neg{color:var(--red)}.warn{color:var(--amber)}
main{display:grid;grid-template-columns:2.2fr 1fr;gap:14px;padding:0 18px 24px}
@media(max-width:1100px){main{grid-template-columns:1fr}}
.col{display:flex;flex-direction:column;gap:14px;min-width:0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;overflow:auto}
.card-h{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px}
.card-h h2{margin:0;font-size:13px;text-transform:uppercase;letter-spacing:1.5px;color:var(--amber)}
.hint{color:var(--dim);font-size:11px}
table{width:100%;border-collapse:collapse;font-size:12px}
th{color:var(--dim);text-align:left;font-weight:600;padding:4px 6px;border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:4px 6px;border-bottom:1px solid #141a28;font-family:Consolas,monospace;white-space:nowrap}
.agents{display:grid;grid-template-columns:repeat(auto-fill,minmax(215px,1fr));gap:8px}
.agent{background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:8px 10px}
.agent b{display:block;font-size:12px}
.agent .st{font-size:11px}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;vertical-align:1px}
.dot.alive{background:var(--green);box-shadow:0 0 6px var(--green)}
.dot.stale{background:var(--amber)}.dot.down{background:var(--red)}.dot.starting{background:var(--dim)}
ul.events{list-style:none;margin:0;padding:0;max-height:420px;overflow:auto}
ul.events li{padding:3px 0;border-bottom:1px dashed #161d2c;font-size:11.5px;font-family:Consolas,monospace}
ul.events .tm{color:var(--dim);margin-right:6px}
ul.events .tp{color:var(--blue);margin-right:6px}
ul.events .alert .tp{color:var(--red)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:4px 18px;margin-bottom:8px}
.grid2 div{display:flex;justify-content:space-between;border-bottom:1px dashed #161d2c;padding:2px 0}
.wbar{display:flex;align-items:center;gap:8px;margin:3px 0}
.wbar .nm{width:120px;color:var(--dim);font-size:11px}
.wbar .tr{flex:1;background:#0d1220;border-radius:4px;height:10px;overflow:hidden}
.wbar .fl{height:100%;background:linear-gradient(90deg,var(--blue),var(--amber))}
.wbar .vv{width:42px;text-align:right;font-family:Consolas,monospace;font-size:11px}
.badge{padding:1px 7px;border-radius:10px;font-size:11px;font-weight:700}
.badge.buy{background:#12351f;color:var(--green)}.badge.sell{background:#3a1414;color:var(--red)}
.badge.halt{background:#3a1414;color:var(--red)}.badge.armed{background:#12351f;color:var(--green)}
canvas{width:100%;display:block;background:var(--panel2);border-radius:8px}
select{background:var(--panel2);color:var(--tx);border:1px solid var(--line);border-radius:6px;padding:3px 6px}
"""

APP_JS = r"""
"use strict";
let S=null, es=null, failStreak=0;
const $=id=>document.getElementById(id);
const fmt=(x,d=2)=>(x===null||x===undefined||isNaN(x))?"-":Number(x).toFixed(d);
const cls=x=>x>0?"pos":(x<0?"neg":"");
const hhmm=t=>new Date(t*1000).toLocaleTimeString([], {hour12:false});

function kpi(l,v,c){return `<div class="kpi"><div class="l">${l}</div><div class="v ${c||''}">${v}</div></div>`;}

function render(){
  const a=S.account,st=S.stats;
  $("topline").innerHTML =
    `${S.mode.toUpperCase()} . src=${S.source} . be=${S.backend} . ` +
    (S.halted?`<span class="badge halt">HALTED${S.kill_reason?": "+S.kill_reason:""}</span>`
             :`<span class="badge armed">ARMED</span>`) +
    ` . size x${fmt(S.size_mult,2)} . pend=${S.pending_count} . viol=${S.violations}`;
  const floating=S.positions.reduce((s,p)=>s+p.profit,0);
  $("kpis").innerHTML =
    kpi("Equity","$"+fmt(a.equity))+kpi("Balance","$"+fmt(a.balance))+
    kpi("Today","$"+fmt(a.realized_today),cls(a.realized_today))+
    kpi("Floating","$"+fmt(floating),cls(floating))+
    kpi("Positions",S.positions.length)+
    kpi("Win rate",(st.win_rate*100).toFixed(0)+"%")+
    kpi("Expectancy",fmt(st.expectancy_r,2)+"R",cls(st.expectancy_r))+
    kpi("Trades",st.n_trades)+
    kpi("Max DD",fmt(st.max_dd_pct,1)+"%","warn");

  $("agents").innerHTML=S.agents.map(g=>{
    const err=g.errors?` . <span style="color:var(--red)">${g.errors} err</span>`:"";
    const age=g.last_age_sec===null?"no ticks yet":`${g.last_age_sec}s ago`;
    return `<div class="agent"><b>${g.name.replace("Agent","")}</b>
      <span class="st"><span class="dot ${g.status}"></span>${g.status} . ${g.ticks} ticks . ${age}${err}</span>
      ${g.last_error?`<div class="hint" title="${g.last_error}">${g.last_error.slice(0,60)}</div>`:""}</div>`;}).join("");

  document.querySelector("#positions tbody").innerHTML=S.positions.map(p=>
    `<tr><td>${p.ticket}</td><td>${p.symbol}</td>
     <td><span class="badge ${p.side.toLowerCase()==='buy'?'buy':'sell'}">${p.side}</span></td>
     <td>${fmt(p.lots,2)}</td><td>${fmt(p.open_price,2)}</td><td>${fmt(p.cur,2)}</td>
     <td>${fmt(p.sl,2)}</td><td>${fmt(p.tp,2)}</td>
     <td class="${cls(p.r)}">${fmt(p.r,2)}</td><td class="${cls(p.profit)}">$${fmt(p.profit)}</td>
     <td>${p.strategy||""}</td><td>${fmt(p.age_min,0)}m</td></tr>`).join("")
    ||`<tr><td colspan="12" class="hint">flat - no open positions</td></tr>`;
  $("posCount").textContent=`${S.positions.length} open`;

  document.querySelector("#props tbody").innerHTML=S.proposals.map(p=>
    `<tr><td>${p.symbol}</td>
     <td><span class="badge ${p.side.toLowerCase()==='buy'?'buy':'sell'}">${p.side}</span></td>
     <td>${fmt(p.conf,2)}</td><td>${fmt(p.rr,2)}</td><td>${fmt(p.entry,2)}</td>
     <td>${fmt(p.sl,2)}</td><td>${fmt(p.tp,2)}</td><td>${(p.strategies||[]).join(", ")}</td>
     <td>${fmt(p.age_sec,0)}s</td></tr>`).join("")
    ||`<tr><td colspan="9" class="hint">no recent proposals</td></tr>`;

  document.querySelector("#watch tbody").innerHTML=Object.entries(S.symbols).map(([sym,v])=>{
    const q=S.quotes[sym]||{};
    return `<tr><td>${sym}${v.stale?' !':''}</td><td>${fmt(q.bid,2)}/${fmt(q.ask,2)}</td>
      <td class="${cls(v.tech_score)}">${fmt(v.tech_score,2)}</td>
      <td>${v.regime}</td><td>${v.ml}</td></tr>`;}).join("");

  $("weights").innerHTML=Object.entries(S.strategy_weights).map(([k,w])=>
    `<div class="wbar"><span class="nm">${k}</span>
      <div class="tr"><div class="fl" style="width:${Math.min(100,w/2.2*100)}%"></div></div>
      <span class="vv">${fmt(w,2)}</span></div>`).join("");

  $("perf").innerHTML=[["Total P&L","$"+fmt(st.total_pnl),cls(st.total_pnl)],
    ["Sharpe",fmt(st.sharpe,2),""],["Avg win",fmt(st.avg_win_r,2)+"R","pos"],
    ["Avg loss","-"+fmt(st.avg_loss_r,2)+"R","neg"],["Uptime",fmt(S.uptime_sec/60,0)+" min",""]]
    .map(r=>`<div><span>${r[0]}</span><span class="${r[2]}">${r[1]}</span></div>`).join("");
  document.querySelector("#perStrat tbody").innerHTML=
    Object.entries(st.per_strategy||{}).map(([k,v])=>
      `<tr><td>${k}</td><td>${v.n}</td><td>${(v.win_rate*100).toFixed(0)}%</td>
       <td class="${cls(v.total_pnl)}">$${fmt(v.total_pnl)}</td></tr>`).join("");

  const m=S.macro, bo=m.blackout_until>Date.now()/1000;
  $("macro").innerHTML=[["Bias",fmt(m.bias,2),cls(m.bias)],["DXY",fmt(m.dxy,2),""],
    ["US10Y",fmt(m.us10y,2),""],["VIX",fmt(m.vix,1),""],
    ["Blackout",bo?"ACTIVE":"clear",bo?"neg":"pos"]]
    .map(r=>`<div><span>${r[0]}</span><span class="${r[2]}">${r[1]}</span></div>`).join("");

  $("events").innerHTML=S.events.map(e=>
    `<li class="${e.topic==='alert'?'alert':''}"><span class="tm">${hhmm(e.t)}</span>
      <span class="tp">${e.topic}</span>${e.summary}</li>`).join("");

  $("btnHalt").style.opacity=S.halted?".5":"1";
  $("btnResume").style.opacity=S.halted?"1":".5";
}

async function loadChart(){
  const sym=$("selSym").value||"XAUUSD", tf=$("selTf").value||"M15";
  try{
    const r=await fetch(`/api/chart?symbol=${sym}&tf=${tf}&n=160`);
    const d=await r.json();
    if(d.error){$("chartInfo").textContent=d.error;return;}
    drawCandles(d);
    $("chartInfo").textContent=`${sym} ${tf} . ${d.c.length} bars . last ${fmt(d.c[d.c.length-1],2)}`;
  }catch(e){$("chartInfo").textContent="chart error: "+e;}
}

function drawCandles(d){
  const cv=$("chart"),ctx=cv.getContext("2d");
  const W=cv.width=cv.clientWidth*devicePixelRatio,H=cv.height=300*devicePixelRatio;
  ctx.clearRect(0,0,W,H);
  const pad=10*devicePixelRatio, lo=Math.min(...d.l), hi=Math.max(...d.h);
  const rng=(hi-lo)||1, n=d.c.length, bw=(W-2*pad)/n;
  const y=p=>pad+(hi-p)/rng*(H-2*pad);
  ctx.strokeStyle="#1e2636";ctx.lineWidth=1;
  for(let g=0;g<=4;g++){const yy=pad+g*(H-2*pad)/4;
    ctx.beginPath();ctx.moveTo(0,yy);ctx.lineTo(W,yy);ctx.stroke();
    ctx.fillStyle="#7c8698";ctx.font=(10*devicePixelRatio)+"px Consolas";
    ctx.fillText(fmt(hi-g*rng/4,2),4*devicePixelRatio,yy-3*devicePixelRatio);}
  for(let i=0;i<n;i++){
    const up=d.c[i]>=d.o[i];
    ctx.strokeStyle=ctx.fillStyle=up?"#2ecc71":"#ff5c5c";
    const x=pad+i*bw+bw/2;
    ctx.beginPath();ctx.moveTo(x,y(d.h[i]));ctx.lineTo(x,y(d.l[i]));ctx.stroke();
    const yo=y(d.o[i]),yc=y(d.c[i]);
    ctx.fillRect(x-Math.max(1,bw*0.32),Math.min(yo,yc),Math.max(2,bw*0.64),
                 Math.max(devicePixelRatio,Math.abs(yc-yo)));
  }
}

function fillSymbols(){
  const sel=$("selSym");
  if(sel.options.length===0&&S){
    sel.innerHTML=Object.keys(S.symbols).map(s=>`<option>${s}</option>`).join("");
  }
}

function connect(){
  if(es)es.close();
  es=new EventSource("/api/stream");
  es.onopen=()=>{failStreak=0;$("conn").className="pill on";};
  es.onerror=()=>{$("conn").className="pill off";if(++failStreak>5){es.close();setTimeout(connect,4000);}};
  es.onmessage=m=>{S=JSON.parse(m.data);fillSymbols();render();loadChart();};
}

$("btnHalt").onclick=async()=>{await fetch("/api/command",{method:"POST",headers:{"Content-Type":"application/json"},body:'{"cmd":"halt"}'});};
$("btnResume").onclick=async()=>{await fetch("/api/command",{method:"POST",headers:{"Content-Type":"application/json"},body:'{"cmd":"resume"}'});};
$("selTf").onchange=loadChart;
$("selSym").onchange=loadChart;
connect();
"""
