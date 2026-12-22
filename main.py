#!/usr/bin/env python3
# Hourly SOL/USDC paper trading bot (7-asset Solana basket).
# Strategy: diversified starter basket, then volatility-normalised
# cross-sectional momentum with regime gross, turnover bands and trailing stops.
"""Hourly Solana trading bot for agent-fun/bars-replay/v1 (hello / batch / orders).

Strategy, in one paragraph: the final window is only about three days of hourly
bars, so the bot cannot wait for a slow signal and cannot churn (each side pays
fee + slippage + pool impact, roughly 25 bps). It starts diversified across all
seven assets (matching buy-and-hold while it has no information), then every bar
scores each asset with volatility-normalised multi-horizon momentum plus an EMA
trend term, recentred cross-sectionally against the median asset and penalised
for rolling over from its 24h high or stretching far above its EMA, sets gross exposure from market breadth and the median asset's
momentum, concentrates into the strongest few names (25% cap each, inverse-vol
tilt), and only trades when the gap to target is large enough to be worth the
cost. A volatility-scaled trailing stop exits held names that break down, a gross
floor keeps the bot invested in a broad strong advance, and a drawdown guard
cuts exposure after equity falls from its peak. A late-window band relaxation
guards the minimum-trades rule. Sell
proceeds do not fund buys in the same reply, so rotations complete over two
bars automatically because the target persists. Deterministic, standard
library only, no lookahead: only bars already received are ever used.
"""

import json
import math
import sys

# ---------------------------------------------------------------- parameters
PARAMS = {
    "top_k": 4,               # names held when fully invested (4 x 25% cap)
    "score_floor": 0.05,     # minimum score to be eligible at all
    "softmax_temp": 0.8,     # concentration of weights among the top names
    "vol_tilt": 0.5,          # exponent of the inverse-volatility tilt
    "rebalance_band": 0.055,  # min |target-current| (fraction of equity) to trade
    "exit_band": 0.012,       # smaller band for full exits to zero
    "cooldown_bars": 5,       # min bars between trades in one name (exits exempt)
    "gross_min": 0.0,
    "gross_max": 1.0,
    "vol_target": 0.016,      # target hourly portfolio volatility
    "dd_soft": 0.06,          # drawdown from peak: halve gross
    "dd_hard": 0.11,          # drawdown from peak: quarter gross
    "buy_slippage_bps": 250,
    "sell_slippage_bps": 500,
    "min_trade_frac": 0.004,  # ignore trades under 0.4% of equity ($40)
    "decision_every": 5,      # sells/rotations only every N bars (exits exempt)
    "ew_blend": 0.30,         # share of weight given to equal-weight eligible names
    "trend_cap_base": 0.65,   # gross cap when the median 24h return is zero
    "trend_cap_slope": 0.04,  # median 24h return that moves the cap by 1.0
    "rel_strength": 0.5,     # score -= this * median score (cross-sectional)
    "dd_high_penalty": 3.0,   # penalty per unit drawdown from 24h high beyond 2%
    "extension_damp": 0.15,   # mean-reversion damp when price stretched above EMA
    "trail_stop_vols": 5.0,   # exit held name this many hourly vols below its peak
    "trail_stop_min": 0.055,  # ...but never tighter than 5.5%
    "bull_floor": 0.90,       # gross floor in a broad, strong advance
}


def _logret(closes, h):
    """Log return over the last h bars, or None if not enough clean history."""
    if len(closes) <= h:
        return None
    a, b = closes[-1 - h], closes[-1]
    if a <= 0 or b <= 0 or not (math.isfinite(a) and math.isfinite(b)):
        return None
    return math.log(b / a)


def _volatility(closes, window=24):
    rets = []
    for i in range(max(1, len(closes) - window), len(closes)):
        a, b = closes[i - 1], closes[i]
        if a > 0 and b > 0 and math.isfinite(a) and math.isfinite(b):
            rets.append(math.log(b / a))
    if len(rets) < 3:
        return 0.01
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / max(1, len(rets) - 1)
    return min(0.08, max(0.002, math.sqrt(var)))


def _ema(values, span):
    if not values:
        return None
    alpha = 2.0 / (span + 1.0)
    out = values[0]
    for v in values[1:]:
        out += alpha * (v - out)
    return out


def asset_score(closes):
    """Volatility-normalised momentum score; roughly a t-statistic, 0 = flat.

    Horizons are weighted toward the recent past because the whole final
    window is ~72 bars. A small mean-reversion bonus rewards a sharp drop
    that has just turned up (capitulation bounce), which hourly crypto does
    often; it can lift a name into eligibility but rarely to the top alone.
    """
    if len(closes) < 3 or closes[-1] <= 0:
        return None, 0.01
    vol = _volatility(closes)
    total, weight = 0.0, 0.0
    for h, w in ((2, 0.18), (4, 0.27), (8, 0.30), (16, 0.17), (32, 0.08)):
        r = _logret(closes, h)
        if r is None:
            continue
        total += w * (r / (vol * math.sqrt(h)))
        weight += w
    if weight == 0:
        return None, vol
    score = total / weight
    ema = _ema(closes[-25:], min(12, len(closes)))
    if ema and ema > 0:
        score += 0.35 * math.log(closes[-1] / ema) / (vol * 3.0)
    r4, r1 = _logret(closes, 4), _logret(closes, 1)
    if r4 is not None and r1 is not None and r4 < -3.0 * vol and r1 > 0:
        score += 0.25
    # A single violent hour against the position direction is information,
    # not noise, at this horizon: penalise a fresh crash bar.
    if r1 is not None and r1 < -2.5 * vol:
        score -= 0.4
    # Drawdown from the 24h high: a name already rolling over from its high
    # is where hourly momentum entries go to die; penalise beyond a 2% dip.
    window = closes[-24:]
    high = max(window)
    if high > 0:
        dd_high = 1.0 - closes[-1] / high
        if dd_high > 0.02:
            score -= PARAMS["dd_high_penalty"] * (dd_high - 0.02)
    # Extension damp: stretched far above its EMA, forward hourly returns
    # mean-revert; shave the score so size goes to less extended names.
    if ema and ema > 0:
        stretch = math.log(closes[-1] / ema) / (vol * 3.0)
        if stretch > 1.0:
            score -= PARAMS["extension_damp"] * (stretch - 1.0)
    return score, vol


def target_weights(history, symbols, drawdown, params=None, incumbents=(), force_exit=()):
    params = PARAMS if params is None else params
    """Target portfolio weights {symbol: fraction of equity} for this bar.

    history: {symbol: [closes oldest..newest]} using only bars <= now.
    incumbents: symbols currently held; they get a small score bonus
    (hysteresis) so a name is not sold and rebought on ranking noise, which
    at ~25 bps a side is the fastest way to bleed a 72-bar window dry.
    """
    n_bars = max((len(history.get(s, [])) for s in symbols), default=0)
    if n_bars < 3:
        # No information yet: hold the diversified basket buy-and-hold holds,
        # so a straight rip in the first hours is not missed. Signals take
        # over from bar 3 and can exit within hours if the tape is falling.
        return {s: 1.0 / len(symbols) for s in symbols}

    scored = []
    for s in symbols:
        score, vol = asset_score(history.get(s, []))
        if score is not None and math.isfinite(score):
            if s in incumbents:
                score += 0.18
            scored.append((s, score, vol))
    if not scored:
        return {}

    # --- regime: breadth + median momentum set gross exposure -------------
    breadth = sum(1 for _, sc, _ in scored if sc > 0) / len(scored)
    med_score = sorted(sc for _, sc, _ in scored)[len(scored) // 2]
    # Cross-sectional tilt: in a broad tape every score is positive and the
    # ranking is what matters; recentring sharpens selection without
    # changing the regime read above (breadth/median use raw scores).
    if params.get("rel_strength"):
        scored = [(s, sc - params["rel_strength"] * med_score, v) for s, sc, v in scored]
    # breadth 0 -> ~0.05 gross, 0.5 -> ~0.55, 1 -> 1.0; median score shifts it.
    gross = 0.02 + 1.05 * breadth ** 1.6 + 0.18 * max(-1.0, min(1.0, med_score))
    # Absolute market trend: median 12h return across assets. A slow bleed
    # can keep breadth near half on bounces while the tape falls; this term
    # is what actually pulls gross down in that regime, and pushes it to
    # full in a broad advance so buy-and-hold is not chased from behind.
    r12 = [r for s in symbols if (r := _logret(history.get(s, []), 12)) is not None]
    if r12:
        med_r12 = sorted(r12)[len(r12) // 2]
        gross += 0.35 * max(-1.0, min(1.0, med_r12 / 0.035))
    gross = max(params["gross_min"], min(params["gross_max"], gross))
    # Longer-trend cap: short-horizon breadth whipsaws to full exposure on
    # every bounce inside a downtrend (the dev window does exactly this).
    # Full gross must be earned by the median asset actually being up over
    # the last day; in a recovery the cap lifts as that return repairs.
    n_hist = max((len(history.get(s, [])) for s in symbols), default=0)
    h = min(24, n_hist - 1)
    if h >= 8:
        rh = [r for s in symbols if (r := _logret(history.get(s, []), h)) is not None]
        if rh:
            med_rh = sorted(rh)[len(rh) // 2]
            cap = params["trend_cap_base"] + med_rh / params["trend_cap_slope"] * (h / 24.0)
            gross = min(gross, max(0.08, min(1.0, cap)))
    # Broad strong advance: do not sit in cash chasing buy-and-hold from
    # behind; the trend cap above has already vetted the 24h direction.
    if breadth >= 0.85 and med_score > 0.6:
        gross = max(gross, params.get("bull_floor", 0.0))
    if drawdown > params["dd_hard"]:
        gross *= 0.25
    elif drawdown > params["dd_soft"]:
        gross *= 0.5

    # --- selection: strongest names above the floor -----------------------
    ranked = sorted((x for x in scored if x[0] not in force_exit),
                    key=lambda x: (-x[1], x[0]))
    chosen = [x for x in ranked if x[1] > params["score_floor"]][: params["top_k"]]
    if not chosen:
        return {}
    # If the cap would strand a lot of intended gross (few names qualify),
    # admit the next names rather than sit in unintended cash in an up tape.
    idx = len(chosen)
    while len(chosen) * 0.25 < gross - 0.05 and idx < len(ranked) and ranked[idx][1] > -0.6:
        chosen.append(ranked[idx])
        idx += 1

    # --- weights: softmax(score) with inverse-vol tilt, 25% cap -----------
    raw = {}
    for s, sc, vol in chosen:
        raw[s] = math.exp(sc / params["softmax_temp"]) / (vol ** params["vol_tilt"])
    weights = _cap_and_scale(raw, gross, cap=0.25)
    # Blend toward equal weight across every eligible name: pure top-4
    # concentration loads the highest-beta memecoins, which is exactly what
    # falls hardest when the regime call is wrong. The blend keeps a real
    # momentum tilt while staying recognisably diversified.
    eligible = [s for s, sc, _ in ranked if sc > params["score_floor"]]
    if eligible and params.get("ew_blend", 0) > 0:
        b = params["ew_blend"]
        blended = {}
        for s in set(weights) | set(eligible):
            blended[s] = (1 - b) * weights.get(s, 0.0) + b * gross / len(eligible) * (s in eligible)
        weights = _cap_and_scale(blended, gross, cap=0.25)

    # --- volatility targeting ---------------------------------------------
    if weights:
        # Assume 0.7 average correlation: portfolio vol from the weighted
        # average asset vol, shrunk a little for diversification.
        vols = {s: v for s, _, v in scored}
        avg_vol = sum(w * vols[s] for s, w in weights.items()) / max(1e-9, sum(weights.values()))
        port_vol = avg_vol * math.sqrt(sum(weights.values())) * 0.92
        if port_vol > params["vol_target"]:
            scale = max(0.55, params["vol_target"] / port_vol)
            weights = {s: w * scale for s, w in weights.items()}
    return {s: w for s, w in weights.items() if w > 0.005}


def _cap_and_scale(raw, gross, cap):
    """Scale raw scores to sum to gross with no weight above cap."""
    weights = {s: 0.0 for s in raw}
    remaining = gross
    pool = dict(raw)
    while pool and remaining > 1e-9:
        total = sum(pool.values())
        if total <= 0:
            break
        capped = [s for s in pool if remaining * pool[s] / total > cap]
        if not capped:
            for s in pool:
                weights[s] = remaining * pool[s] / total
            break
        for s in capped:
            weights[s] = cap
            remaining -= cap
            del pool[s]
    return weights


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.max_weight = int(hello["caps"]["max_weight_bps"]) / 10000.0
        self.max_orders = int(hello["caps"]["max_orders_per_bar"])
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.history = {s: [] for s in self.symbols}
        self.last_trade_seq = {}
        self.peak_equity = None
        self.orders_sent = 0
        self._cid = 0
        self.smoothed = None  # EMA of raw targets; damps one-bar ranking flips
        self.peak_close = {}  # highest close seen while a name is held

    def _value(self, symbol, qty, close):
        m = self.meta[symbol]
        return qty * close * 10 ** self.quote_scale // 10 ** (m["qty_scale"] + m["price_scale"])

    def on_batch(self, batch):
        seq = int(batch["seq"])
        for bar in batch.get("bars", []):
            sym = bar.get("symbol")
            if sym not in self.history:
                continue
            try:
                close = int(bar["c"])
            except (KeyError, TypeError, ValueError):
                continue
            if close > 0:
                self.history[sym].append(close)
                if len(self.history[sym]) > 200:
                    self.history[sym] = self.history[sym][-200:]
        if seq < self.warmup:
            return []

        account = batch["account"]
        cash = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        if equity <= 0:
            return []
        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity
        drawdown = 1.0 - equity / self.peak_equity if self.peak_equity else 0.0

        positions = {}
        for p in account.get("positions", []):
            positions[p["symbol"]] = int(p["qty"])
        current = {}
        for sym, qty in positions.items():
            closes = self.history.get(sym, [])
            if qty > 0 and closes:
                current[sym] = self._value(sym, qty, closes[-1]) / equity

        # Trailing stop: a held name that falls far below the highest close
        # seen while held, with a no-longer-strong score, is exited outright
        # rather than ridden down on a smoothed target.
        force_exit = set()
        for sym, w in current.items():
            closes = self.history.get(sym, [])
            if not closes:
                continue
            self.peak_close[sym] = max(self.peak_close.get(sym, 0), closes[-1])
            sc, vol = asset_score(closes)
            stop = max(PARAMS["trail_stop_min"], PARAMS["trail_stop_vols"] * vol)
            if (self.peak_close[sym] > 0
                    and closes[-1] < self.peak_close[sym] * (1.0 - stop)
                    and (sc is None or sc < 0.3)):
                force_exit.add(sym)
        for sym in list(self.peak_close):
            if current.get(sym, 0.0) <= 0.001:
                del self.peak_close[sym]
        raw_targets = target_weights(
            self.history, self.symbols, drawdown,
            incumbents={s for s, w in current.items() if w > 0.01},
            force_exit=force_exit,
        )
        if force_exit and self.smoothed is not None:
            for sym in force_exit:
                self.smoothed[sym] = 0.0
        # Smooth targets across bars (alpha 0.45): a name must stay strong
        # for a couple of bars to earn a full position, and a one-bar dip
        # does not dump a holding. The very first target (the diversified
        # starter basket) is taken as-is so the bot is invested from bar 0.
        if self.smoothed is None:
            self.smoothed = dict(raw_targets)
        else:
            alpha = 0.45
            merged = {}
            for s in self.symbols:
                w = alpha * raw_targets.get(s, 0.0) + (1 - alpha) * self.smoothed.get(s, 0.0)
                if w > 0.004:
                    merged[s] = w
            self.smoothed = merged
        targets = {s: min(w, self.max_weight) for s, w in self.smoothed.items()}

        # Rotations are decided every few bars, not every bar: hourly scores
        # flip on noise and each flip costs ~25 bps a side. Buys may still
        # complete a rotation on any bar (cash from a sell lands a bar
        # later), and a target collapsing toward cash sells immediately.
        decision_bar = (
            seq % PARAMS["decision_every"] == 0
            or sum(targets.values()) < 0.30
            or drawdown > PARAMS["dd_soft"]
        )
        band_scale = 0.4 if (seq >= 44 and self.orders_sent < 10) else 1.0
        sells, buys = [], []
        for sym in self.symbols:
            cur = current.get(sym, 0.0)
            tgt = targets.get(sym, 0.0)
            diff = tgt - cur
            since = seq - self.last_trade_seq.get(sym, -10 ** 9)
            if diff < 0:
                if not decision_bar and tgt > 0.02:
                    continue
                band = (PARAMS["exit_band"] if tgt == 0 else PARAMS["rebalance_band"]) * band_scale
                if -diff < band or cur <= 0:
                    continue
                # Cooldown blocks trims, never a full exit on a broken signal.
                if tgt > 0 and since < PARAMS["cooldown_bars"]:
                    continue
                qty = positions.get(sym, 0)
                if qty <= 0:
                    continue
                sell_qty = qty if tgt == 0 else int(qty * (-diff) / cur)
                if sell_qty <= 0:
                    continue
                closes = self.history.get(sym, [])
                if closes and self._value(sym, sell_qty, closes[-1]) < max(
                    self.min_notional, int(PARAMS["min_trade_frac"] * equity)
                ) and tgt != 0:
                    continue
                sells.append((sym, sell_qty))
            elif diff > 0:
                if diff < PARAMS["rebalance_band"] * band_scale and cur > 0:
                    continue
                if cur == 0 and diff < PARAMS["exit_band"]:
                    continue
                if since < PARAMS["cooldown_bars"] and cur > 0:
                    continue
                notional = int(diff * equity)
                # Buys are funded only by cash on hand; sells this bar settle
                # next bar and the persistent target buys then.
                notional = min(notional, cash)
                if notional < max(self.min_notional, int(PARAMS["min_trade_frac"] * equity)):
                    continue
                buys.append((sym, notional))
                cash -= notional

        orders = []
        for sym, qty in sells[: self.max_orders]:
            orders.append(self._order("sell", sym, qty, PARAMS["sell_slippage_bps"]))
            self.last_trade_seq[sym] = seq
        for sym, notional in buys[: max(0, self.max_orders - len(orders))]:
            orders.append(self._order("buy", sym, notional, PARAMS["buy_slippage_bps"]))
            self.last_trade_seq[sym] = seq
        self.orders_sent += len(orders)
        return orders

    def _order(self, side, symbol, amount, slippage_bps):
        self._cid += 1
        key = "notional_quote_units" if side == "buy" else "qty"
        return {
            "side": side,
            "client_id": "o%d" % self._cid,
            "symbol": symbol,
            key: str(int(amount)),
            "max_slippage_bps": int(slippage_bps),
        }


def main(stdin=None, stdout=None):
    src = stdin if stdin is not None else sys.stdin
    out = stdout if stdout is not None else sys.stdout
    bot = None
    for line in src:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type") if isinstance(msg, dict) else None
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            try:
                orders = bot.on_batch(msg)
            except Exception:
                orders = []  # a reply is owed every batch, whatever happens
            out.write(json.dumps(
                {"type": "reply", "seq": int(msg["seq"]), "orders": orders},
                separators=(",", ":"),
            ) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
