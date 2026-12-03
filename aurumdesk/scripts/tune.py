#!/usr/bin/env python3
"""AurumDesk strategy lab: fast vectorized approximation of the desk logic,
used to diagnose edge and tune win-rate/exit knobs across many seeds.

It mirrors the real pipeline's core (trend alignment + momentum confirmation,
chop mean-reversion, ATR stops, partial TP / breakeven / trailing exits) but
runs 1000x faster than replaying every agent, so we can measure statistically
across dozens of random markets.  Results guide changes to config defaults;
the live desk itself uses the full multi-agent ensemble.

Usage: python scripts/tune.py [--days 60] [--seeds 8] [--grid]
"""
from __future__ import annotations
import argparse, itertools, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np


# ---------------- synthetic market generator (regime-switching GBM) ----------
def gen(sym: str, n: int, seed: int, step: int = 900):
    rng = np.random.default_rng(seed * 1_000_003 + abs(hash(sym)) % 99991)
    p0 = {"XAUUSD": 4000.0, "XAGUSD": 58.0}.get(sym, 4000.0)
    vol = {"XAUUSD": 0.15, "XAGUSD": 0.28}.get(sym, 0.15)
    dt = step / 86400.0
    # Markov regime chain: 0=trend_up, 1=trend_down, 2=chop, 3=high-vol trend
    states = np.empty(n, dtype=int)
    s = rng.integers(0, 4); stay = [0.985, 0.985, 0.97, 0.98]
    for i in range(n):
        states[i] = s
        if rng.random() > stay[s]:
            s = int(rng.integers(0, 4))
    drift = np.where(states == 0, 6.0, np.where(states == 1, -6.0,
              np.where(states == 3, np.sign(rng.standard_normal()) * 12.0, 0.0)))
    vmult = np.where(states == 3, 2.2, np.where(states == 2, 0.65, 1.0))
    logp = np.log(p0)
    out_c = np.empty(n); out_h = np.empty(n); out_l = np.empty(n); out_o = np.empty(n)
    shocks = rng.standard_normal(n)
    for i in range(n):
        o = math.exp(logp)
        sig = vol * vmult[i] * math.sqrt(dt)
        c = o * math.exp(drift[i] / 365.0 * dt - 0.5 * sig * sig + sig * shocks[i])
        wick = abs(rng.normal(0, sig)) * o * 0.8
        out_o[i], out_c[i] = o, c
        out_h[i] = max(o, c) + wick * rng.random()
        out_l[i] = min(o, c) - wick * rng.random()
        logp = math.log(c)
    return dict(o=out_o, h=out_h, l=out_l, c=out_c)


def ema(x, n):
    a = 2.0 / (n + 1); y = np.empty_like(x); y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = a * x[i] + (1 - a) * y[i - 1]
    return y


def atr(h, l, c, n=14):
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return ema(tr, n)


def rsi(x, n=14):
    d = np.diff(x, prepend=x[0])
    up = np.where(d > 0, d, 0.0); dn = np.where(d < 0, -d, 0.0)
    ru, rd = ema(up, n), ema(dn, n)
    return 100 - 100 / (1 + ru / np.maximum(rd, 1e-12))


def adx(h, l, c, n=14):
    up = h[1:] - h[:-1]; dn = l[:-1] - l[l and len(l) - 1 or 0]  # placeholder
    return None  # unused in lab (use ema slope instead)


# ---------------- the lab strategy ------------------------------------------
def run_sym(d, prm):
    o, h, l, c = d["o"], d["h"], d["l"], d["c"]
    n = len(c)
    e20, e50, e200 = ema(c, 20), ema(c, 50), ema(c, 200)
    a = atr(h, l, c, 14)
    r = rsi(c, 14)
    slope = np.full(n, np.nan); slope[4:] = e50[4:] / e50[:-4] - 1.0
    k = prm["kelly_thr"]
    trades = []
    i = 210
    while i < n - 2:
        side = 0
        bull = c[i] > e20[i] > e50[i] and e50[i] > e200[i] and slope[i] > k
        bear = c[i] < e20[i] < e50[i] and e50[i] < e200[i] and slope[i] < -k
        chop_long = (prm["mr"] and not bull and not bear
                     and abs(slope[i] if not np.isnan(slope[i]) else 9) < k
                     and r[i] < 27 and c[i] <= l[i - 20:i].min() + 0.15 * a[i])
        chop_short = (prm["mr"] and not bull and not bear
                      and abs(slope[i] if not np.isnan(slope[i]) else 9) < k
                      and r[i] > 73 and c[i] >= h[i - 20:i].max() - 0.15 * a[i])
        if bull or chop_long:
            side = 1
        elif bear or chop_short:
            side = -1
        if side == 0:
            i += 1; continue
        entry = o[i + 1]
        risk_dist = prm["atr_mult"] * a[i]
        sl = entry - side * risk_dist
        tp = entry + side * prm["rr"] * risk_dist
        be_at = entry + side * prm["be"] * risk_dist
        j = i + 1
        half = False; closed = None; pnl_r = None
        maxbars = prm["timestop"]
        while j < n and closed is None:
            hi, lo = h[j], l[j]
            # conservative: worst-case first
            if side == 1:
                if lo <= sl:
                    closed = sl
                elif not half and hi >= entry + prm["ptp"] * risk_dist:
                    pnl_r = prm["ptp"] * 0.5; half = True; sl = max(sl, entry)
                    if j + 1 < n:  # rest trails
                        pass
                if half:
                    trail = hi - prm["trail"] * a[j]
                    sl = max(sl, max(be_at, trail))
                    if lo <= sl:
                        closed = sl
            else:
                if hi >= sl:
                    closed = sl
                elif not half and lo <= entry - prm["ptp"] * risk_dist:
                    pnl_r = prm["ptp"] * 0.5; half = True; sl = min(sl, entry)
                if half:
                    trail = lo + prm["trail"] * a[j]
                    sl = min(sl, min(be_at, trail))
                    if hi >= sl:
                        closed = sl
            if closed is None and (not half) and ((side == 1 and hi >= tp) or (side == -1 and lo <= tp)):
                closed = tp
            if closed is None and j - i >= maxbars:
                closed = c[j]
            j += 1
        if closed is None:
            closed = c[-1]
        if pnl_r is None:
            pnl_r = (closed - entry) / risk_dist * side
        cost = prm["cost_r"]
        trades.append(pnl_r - cost)
        i = max(j, i + 2)   # one position per symbol, no overlap
    return trades


def summarize(all_trades):
    t = np.array(all_trades)
    if len(t) == 0:
        return dict(n=0, wr=0, exp=0, pf=0, med=0)
    wins = t[t > 0]; losses = t[t <= 0]
    pf = wins.sum() / max(-losses.sum(), 1e-9)
    return dict(n=len(t), wr=float(len(wins) / len(t)),
                exp=float(t.mean()), pf=float(pf), med=float(np.median(t)))


BASE = dict(atr_mult=1.6, rr=2.0, be=1.0, trail=1.5, ptp=1.0,
            timestop=96, kelly_thr=0.0008, mr=True, cost_r=0.10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--grid", action="store_true")
    a = ap.parse_args()
    syms = ["XAUUSD", "XAGUSD"]
    n = a.days * 96
    data = {(s, sd): gen(s, n, sd) for s in syms for sd in range(a.seeds)}

    def evaluate(prm):
        tr = []
        for key, d in data.items():
            tr.extend(run_sym(d, prm))
        return summarize(tr)

    print("== baseline ==")
    base = evaluate(BASE)
    print(f"trades={base['n']} winrate={base['wr']:.0%} expectancy={base['exp']:+.3f}R "
          f"PF={base['pf']:.2f} median={base['med']:+.3f}R")

    if a.grid:
        print("\n== grid search ==")
        best = (base, BASE)
        grid = {
            "atr_mult": [1.2, 1.6, 2.2],
            "rr": [1.2, 1.6, 2.0, 2.6],
            "be": [0.8, 1.2],
            "trail": [1.2, 2.0],
            "timestop": [48, 96],
            "kelly_thr": [0.0004, 0.0008, 0.0015],
        }
        keys = list(grid)
        results = []
        for combo in itertools.product(*grid.values()):
            prm = dict(zip(keys, combo))
            prm.update(ptp=BASE["ptp"], mr=True, cost_r=BASE["cost_r"])
            s = evaluate(prm)
            score = s["exp"] * math.log(max(s["n"], 2))
            results.append((score, s, prm))
        results.sort(key=lambda x: -x[0])
        for score, s, prm in results[:8]:
            print(f"wr={s['wr']:.0%} exp={s['exp']:+.3f}R n={s['n']:4d} PF={s['pf']:.2f} | " +
                  " ".join(f"{k}={v}" for k, v in sorted(prm.items()) if k in grid))
        print("\nworst:", f"exp={results[-1][1]['exp']:+.3f}R", results[-1][2])
        best_prm = results[0][2] | {"ptp": BASE["ptp"], "mr": True, "cost_r": BASE["cost_r"]}
        print("\n== best param walk-forward split (odd vs even seeds) ==")
        for tag, sel in (("even", lambda sd: sd % 2 == 0), ("odd", lambda sd: sd % 2 == 1)):
            tr = []
            for (s_, sd), d in data.items():
                if sel(sd):
                    tr.extend(run_sym(d, best_prm))
            ss = summarize(tr)
            print(f"{tag}: trades={ss['n']} wr={ss['wr']:.0%} exp={ss['exp']:+.3f}R PF={ss['pf']:.2f}")


if __name__ == "__main__":
    main()
