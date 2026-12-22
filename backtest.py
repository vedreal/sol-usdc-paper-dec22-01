#!/usr/bin/env python3
# Local validation harness for the hourly SOL/USDC paper bot.
# Drives main.Bot through a next-bar-open fills simulator versus buy-and-hold.
"""Local validation: drive main.Bot end-to-end through a fills simulator.

Fill model mirrors the kit description: orders decided on bar k fill at bar
k+1's open, paying fee_bps + slippage_bps + constant-product impact
(notional/depth summed over hops). Sell proceeds do not fund same-reply buys
(the Bot already respects that via cash on hand). Positions are flattened at
the last close paying the same costs. Buy-and-hold = equal weight all symbols
bought on the first batch, held to the flatten.

Scenarios: (a) synthetic correlated multi-regime paths, 72 bars (the final
window length), many seeds; (b) the kit dev window if present, full length
and every rolling 72-bar slice. Prints return / max drawdown / trades for the
bot and buy-and-hold, plus parameter variants on the synthetic set.
"""

import gzip
import json
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main as botmod

SYMBOLS = ["FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF"]
FEE, SLIP = 0.0010, 0.0005
CAPITAL = 10_000_000_000  # $10,000 in micro-USDC


def simulate(bars, meta, strategy="bot"):
    """bars: {sym: [(open_raw, close_raw, depth_usd_float), ...]} equal length."""
    n = len(next(iter(bars.values())))
    hello = {
        "type": "hello", "protocol": "agent-fun/bars-replay/v1", "seed": "1",
        "symbols": [{"symbol": s, "mint": "x" * 32,
                     "price_scale": meta[s][0], "qty_scale": meta[s][1]} for s in SYMBOLS],
        "capital": {"quote": "USDC", "quote_scale": 6, "quote_units": str(CAPITAL)},
        "bar_interval": "1h", "first_close_ms": 0,
        "caps": {"max_open_positions": 10, "max_orders_per_bar": 16,
                 "max_weight_bps": 2500, "shorts": False, "leverage": False},
        "fees": {"fee_bps": 10, "slippage_bps": 5, "min_notional_quote_units": "1000000"},
        "latency_bars": 1,
    }
    bot = botmod.Bot(hello) if strategy == "bot" else None
    cash = float(CAPITAL)
    qty = {s: 0.0 for s in SYMBOLS}  # raw qty units (float in the simulator)
    pending = []
    trades = 0
    equity_curve = []

    def value(sym, q, price_raw):
        ps, qs = meta[sym]
        return q * price_raw * 10 ** 6 / 10 ** (qs + ps)

    for seq in range(n):
        # fills of orders decided last bar, at this bar's open
        for order in pending:
            sym = order["symbol"]
            open_raw, _, depth = bars[sym][seq]
            if order["side"] == "buy":
                notional = min(float(order["notional_quote_units"]), cash)
                if notional < 1_000_000:
                    continue
                impact = (notional / 1e6) / depth if depth > 0 else 0.0
                eff = notional * (1 - FEE) / (1 + SLIP + impact)
                ps, qs = meta[sym]
                qty[sym] += eff * 10 ** (qs + ps) / (open_raw * 10 ** 6)
                cash -= notional
                trades += 1
            else:
                sell_q = min(float(order["qty"]), qty[sym])
                if sell_q <= 0:
                    continue
                gross = value(sym, sell_q, open_raw)
                impact = (gross / 1e6) / depth if depth > 0 else 0.0
                cash += gross * (1 - FEE - SLIP - impact)
                qty[sym] -= sell_q
                trades += 1
        pending = []

        equity = cash + sum(value(s, qty[s], bars[s][seq][1]) for s in SYMBOLS)
        equity_curve.append(equity)
        if seq == n - 1:
            break
        batch = {
            "type": "batch", "seq": seq, "t": seq * 3600000,
            "bars": [{"symbol": s, "t": seq * 3600000,
                      "o": str(bars[s][seq][0]), "h": str(bars[s][seq][1]),
                      "l": str(bars[s][seq][1]), "c": str(bars[s][seq][1]),
                      "v": None, "o_depth": ["0"], "c_depth": ["0"]} for s in SYMBOLS],
            "fills": [],
            "account": {
                "cash_quote_units": str(int(cash)),
                "positions": [{"symbol": s, "qty": str(int(qty[s])),
                               "cost_quote_units": "0"} for s in SYMBOLS if qty[s] > 0],
                "equity_quote_units": str(int(equity)),
            },
        }
        if strategy == "bot":
            pending = bot.on_batch(batch)
        elif seq == 0:  # buy-and-hold: equal weight, first batch
            pending = [{"side": "buy", "symbol": s,
                        "notional_quote_units": str(CAPITAL // len(SYMBOLS))}
                       for s in SYMBOLS]

    # flatten at last close with costs
    final = cash
    for s in SYMBOLS:
        if qty[s] > 0:
            gross = value(s, qty[s], bars[s][-1][1])
            impact = (gross / 1e6) / bars[s][-1][2] if bars[s][-1][2] > 0 else 0.0
            final += gross * (1 - FEE - SLIP - impact)
    peak, max_dd = 0.0, 0.0
    for e in equity_curve + [final]:
        peak = max(peak, e)
        max_dd = max(max_dd, 1 - e / peak if peak else 0)
    return {"ret": final / CAPITAL - 1, "max_dd": max_dd, "trades": trades}


# ------------------------------------------------------------------ synthetic
# Hourly vols / betas roughly matching the dev window's character: memecoins
# hot, SOL/JITOSOL/WETH calmer, everything correlated through one factor.
VOL = {"FARTCOIN": 0.016, "JITOSOL": 0.007, "POPCAT": 0.015, "RAY": 0.011,
       "SOL": 0.007, "WETH": 0.0055, "WIF": 0.014}
BETA = {"FARTCOIN": 1.5, "JITOSOL": 1.0, "POPCAT": 1.4, "RAY": 1.2,
        "SOL": 1.0, "WETH": 0.8, "WIF": 1.35}
DEPTH = {"FARTCOIN": 3.4e6, "JITOSOL": 1.9e6, "POPCAT": 1.6e6, "RAY": 3.1e6,
         "SOL": 9.2e6, "WETH": 2.8e6, "WIF": 2.6e6}
REGIMES = {  # (factor drift per hour, factor vol multiplier)
    "bull": (0.0028, 1.0), "bear": (-0.0028, 1.15), "chop": (0.0, 0.8),
    "crash_recovery": (None, 1.6), "melt_up": (0.005, 1.2),
    "slow_bleed": (-0.0012, 0.7), "v_shape": (None, 1.3),
    "whipsaw": (0.0, 1.5),
}


def synthetic(regime, seed, n=72):
    import zlib
    rng = random.Random(zlib.crc32(f"{regime}:{seed}".encode()))
    drift, vol_mult = REGIMES[regime]
    # Persistent idiosyncratic trends per asset (winners keep winning a while),
    # which is the phenomenon cross-sectional momentum exists to harvest.
    idio_drift = {s: rng.gauss(0, 0.0016) for s in SYMBOLS}
    prices = {s: 100.0 for s in SYMBOLS}
    bars = {s: [] for s in SYMBOLS}
    meta = {s: (6, 6) for s in SYMBOLS}
    for t in range(n):
        if regime == "crash_recovery":
            d = -0.009 if t < 18 else (0.0045 if t < 48 else 0.001)
        elif regime == "v_shape":
            d = -0.005 if t < 30 else 0.0055
        elif regime == "whipsaw":
            d = 0.004 if (t // 9) % 2 == 0 else -0.004
        else:
            d = drift
        factor = rng.gauss(d, 0.006 * vol_mult)
        for s in SYMBOLS:
            if rng.random() < 0.02:  # occasional idiosyncratic jump
                jump = rng.gauss(0, 0.03)
            else:
                jump = 0.0
            r = BETA[s] * factor + idio_drift[s] + rng.gauss(0, VOL[s] * 0.55) + jump
            open_p = prices[s]
            prices[s] = max(0.01, prices[s] * math.exp(r))
            bars[s].append((int(open_p * 1e6), int(prices[s] * 1e6), DEPTH[s]))
    return bars, meta


def run_synthetic(seeds=40):
    rows = {}
    for regime in REGIMES:
        bot_r, bh_r, wins, dds, trades = [], [], 0, [], []
        for seed in range(seeds):
            bars, meta = synthetic(regime, seed)
            b = simulate(bars, meta, "bot")
            h = simulate(bars, meta, "bh")
            bot_r.append(b["ret"]); bh_r.append(h["ret"])
            wins += b["ret"] > h["ret"]; dds.append(b["max_dd"]); trades.append(b["trades"])
        rows[regime] = (statistics.mean(bot_r), statistics.mean(bh_r), wins / seeds,
                        statistics.mean(dds), statistics.mean(trades))
        print(f"{regime:16s} bot {rows[regime][0]*100:+7.2f}%  B&H {rows[regime][1]*100:+7.2f}%  "
              f"beat {wins}/{seeds}  avgDD {rows[regime][3]*100:5.2f}%  trades {rows[regime][4]:.1f}")
    all_bot = statistics.mean(v[0] for v in rows.values())
    all_bh = statistics.mean(v[1] for v in rows.values())
    beat = statistics.mean(v[2] for v in rows.values())
    print(f"{'OVERALL':16s} bot {all_bot*100:+7.2f}%  B&H {all_bh*100:+7.2f}%  beat-rate {beat*100:.0f}%")
    return all_bot, all_bh, beat


# ------------------------------------------------------------------ dev window
DEV_META = {"FARTCOIN": (10, 6), "JITOSOL": (7, 9), "POPCAT": (11, 9),
            "RAY": (9, 6), "SOL": (7, 9), "WETH": (6, 8), "WIF": (10, 6)}


def run_dev(kit_dir):
    bars = {}
    for s in SYMBOLS:
        path = os.path.join(kit_dir, "dataset", "bars", s + ".ndjson.gz")
        rows = [json.loads(line) for line in gzip.open(path, "rt")]
        bars[s] = [(int(r["o"]), int(r["c"]),
                    sum(1.0 / (int(d) / 1e6) for d in r["c_depth"]) ** -1
                    if r["c_depth"] else 1e12) for r in rows]
    n = len(bars[SYMBOLS[0]])
    b, h = simulate(bars, DEV_META, "bot"), simulate(bars, DEV_META, "bh")
    print(f"dev full {n} bars   bot {b['ret']*100:+.2f}% (DD {b['max_dd']*100:.2f}%, "
          f"{b['trades']} trades)  B&H {h['ret']*100:+.2f}%")
    wins, bot_r, bh_r = 0, [], []
    for start in range(0, n - 72 + 1):
        sliced = {s: bars[s][start:start + 72] for s in SYMBOLS}
        b = simulate(sliced, DEV_META, "bot"); h = simulate(sliced, DEV_META, "bh")
        bot_r.append(b["ret"]); bh_r.append(h["ret"]); wins += b["ret"] > h["ret"]
    print(f"dev rolling 72h x{len(bot_r)}  bot mean {statistics.mean(bot_r)*100:+.2f}%  "
          f"B&H mean {statistics.mean(bh_r)*100:+.2f}%  beat {wins}/{len(bot_r)}")


if __name__ == "__main__":
    print("== synthetic 72-bar regimes ==")
    run_synthetic()
    kit = sys.argv[1] if len(sys.argv) > 1 else None
    if kit and os.path.isdir(kit):
        print("== kit dev window ==")
        run_dev(kit)
