#!/usr/bin/env python3
"""Paper-trading agent for hourly Solana bars (bars-replay/v1 protocol).

How I think about this problem
------------------------------
The scored window is roughly three days of hourly candles, seven assets,
long-only, with a per-name weight ceiling and a real cost on every fill
(fee, slippage and pool impact add up to roughly a quarter percent a side).
That combination punishes two failure modes: sitting in cash while the
basket rips, and flipping positions on hourly noise until costs eat the
edge. So the design below is built around three commitments:

1. Start invested and diversified, exactly like the equal-weight basket we
   are measured against, and only let the signal move money once a few
   bars of evidence exist.
2. Judge each asset relative to the others, not in isolation. Momentum is
   scaled by the asset's own volatility, recentred against the median
   name, and discounted when a name is rolling over from its daily high
   or stretched far above its trend line.
3. Treat turnover as a budget. Targets are smoothed across bars, small
   gaps to target are ignored, trims wait for scheduled decision bars,
   and a name that breaks down hard is still exited immediately.

Exposure (how much of the account is invested at all) follows market
breadth and the median asset's trend, is capped until the median name is
actually up over the last day, and is cut back when account equity draws
down from its peak. Sale proceeds cannot fund purchases in the same
reply, so rotations naturally settle over two bars while the target
persists. Everything is deterministic, uses only bars already received,
and needs nothing beyond the standard library.
"""

import json
import math
import sys


# --------------------------------------------------------------------------
# Tunables. Every number here came out of parameter sweeps on synthetic
# regimes plus the development window; shipped values sit in the middle of
# the good region rather than on a single-seed spike.
# --------------------------------------------------------------------------
SETTINGS = {
    "top_k": 4,               # core holdings when fully invested
    "score_floor": 0.05,      # a name must clear this score to be bought
    "softmax_temp": 0.8,      # how sharply weight follows score
    "vol_tilt": 0.5,          # exponent favouring calmer names
    "rebalance_band": 0.055,  # ignore target gaps smaller than this
    "exit_band": 0.012,       # tighter band when leaving a name entirely
    "cooldown_bars": 5,       # spacing between trades in the same name
    "gross_min": 0.0,         # exposure may fall all the way to cash
    "gross_max": 1.0,         # ...but never above fully invested
    "vol_target": 0.016,      # hourly portfolio volatility budget
    "dd_soft": 0.06,          # equity drawdown that halves exposure
    "dd_hard": 0.11,          # deeper drawdown that quarters it
    "buy_slippage_bps": 250,  # tolerance sent with buy orders
    "sell_slippage_bps": 500,  # wider tolerance for exits
    "min_trade_frac": 0.004,  # dust filter, as a share of equity
    "decision_every": 5,      # rotation decisions happen on this cadence
    "ew_blend": 0.30,         # pull toward equal weight among qualifiers
    "trend_cap_base": 0.65,   # exposure cap when the daily trend is flat
    "trend_cap_slope": 0.04,  # daily return that lifts the cap by 1.0
    "rel_strength": 0.5,      # strength of cross-sectional recentring
    "dd_high_penalty": 3.0,   # score cost of falling from the 24h high
    "extension_damp": 0.15,   # score cost of stretching above the EMA
    "trail_stop_vols": 5.0,   # trailing stop width, in hourly volatilities
    "trail_stop_min": 0.055,  # trailing stop is never tighter than this
    "bull_floor": 0.90,       # minimum exposure in a broad strong advance
}

# Older name kept as an alias so external tooling that imports it still works.
PARAMS = SETTINGS


# --------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------
def clamp(value, low, high):
    """Pin a number inside [low, high]."""
    return max(low, min(high, value))


def upper_median(values):
    """Middle element of the sorted list (upper of the two middles)."""
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def log_return_over(series, span):
    """Log return across the last `span` bars; None without clean data."""
    if len(series) <= span:
        return None
    start, end = series[-1 - span], series[-1]
    if start <= 0 or end <= 0:
        return None
    if not (math.isfinite(start) and math.isfinite(end)):
        return None
    return math.log(end / start)


def hourly_volatility(series, lookback=24):
    """Stdev of recent one-bar log returns, kept in a sane range."""
    moves = []
    first = max(1, len(series) - lookback)
    for idx in range(first, len(series)):
        prev, now = series[idx - 1], series[idx]
        if prev > 0 and now > 0 and math.isfinite(prev) and math.isfinite(now):
            moves.append(math.log(now / prev))
    if len(moves) < 3:
        return 0.01
    centre = sum(moves) / len(moves)
    variance = sum((m - centre) ** 2 for m in moves) / max(1, len(moves) - 1)
    return clamp(math.sqrt(variance), 0.002, 0.08)


def exponential_average(series, span):
    """Plain EMA seeded with the first value; None for an empty series."""
    if not series:
        return None
    weight = 2.0 / (span + 1.0)
    level = series[0]
    for point in series[1:]:
        level += weight * (point - level)
    return level


# --------------------------------------------------------------------------
# Per-asset scoring
# --------------------------------------------------------------------------
# Horizon/weight pairs for the momentum blend. Short horizons dominate
# because the whole scored window is only about 72 bars long; the 32h leg
# is there mainly to stop the bot chasing a one-hour spike against the
# broader move.
_HORIZONS = ((2, 0.18), (4, 0.27), (8, 0.30), (16, 0.17), (32, 0.08))


def momentum_score(series):
    """Score one asset; returns (score, hourly_volatility).

    The score behaves like a t-statistic: each horizon's log return is
    divided by the volatility expected over that horizon, so a quiet
    asset drifting up can outrank a wild one jumping around. Adjustments
    layered on top: distance from the EMA trend line, a small bonus for
    a capitulation drop that has just turned up, a penalty for a fresh
    crash bar, a penalty for rolling over from the 24h high, and a damp
    for names stretched far above trend where hourly returns tend to
    mean-revert. Score is None when there is not enough history to judge.
    """
    if len(series) < 3 or series[-1] <= 0:
        return None, 0.01
    vol = hourly_volatility(series)

    weighted_sum = 0.0
    weight_seen = 0.0
    for span, weight in _HORIZONS:
        move = log_return_over(series, span)
        if move is None:
            continue
        weighted_sum += weight * (move / (vol * math.sqrt(span)))
        weight_seen += weight
    if weight_seen == 0:
        return None, vol
    score = weighted_sum / weight_seen

    trend = exponential_average(series[-25:], min(12, len(series)))
    if trend and trend > 0:
        score += 0.35 * math.log(series[-1] / trend) / (vol * 3.0)

    drop_4h = log_return_over(series, 4)
    last_hour = log_return_over(series, 1)
    # Capitulation bounce: a sharp four-hour fall whose latest hour has
    # already turned green often keeps bouncing in hourly crypto.
    if drop_4h is not None and last_hour is not None:
        if drop_4h < -3.0 * vol and last_hour > 0:
            score += 0.25
    # The opposite print, one violent down hour, is treated as signal
    # rather than noise at this horizon.
    if last_hour is not None and last_hour < -2.5 * vol:
        score -= 0.4

    # Rolling over: entries bought well below the day's high, after the
    # move has already failed once, are where momentum goes to die. The
    # first 2% below the high is free; beyond that the score pays.
    day_high = max(series[-24:])
    if day_high > 0:
        below_high = 1.0 - series[-1] / day_high
        if below_high > 0.02:
            score -= SETTINGS["dd_high_penalty"] * (below_high - 0.02)

    # Extension: far above trend, the next hours mean-revert more often
    # than they extend, so hand the size to less stretched names instead.
    if trend and trend > 0:
        stretch = math.log(series[-1] / trend) / (vol * 3.0)
        if stretch > 1.0:
            score -= SETTINGS["extension_damp"] * (stretch - 1.0)

    return score, vol


# Backwards-compatible alias for the scoring entry point.
asset_score = momentum_score


# --------------------------------------------------------------------------
# Portfolio construction: scoring -> regime -> selection -> weights
# --------------------------------------------------------------------------
def distribute_capped(raw_weights, total, ceiling):
    """Scale raw weights so they sum to `total`, none above `ceiling`.

    Iterative water-filling: names that would breach the ceiling are
    pinned at it and the remainder is redistributed among the rest.
    """
    assigned = {name: 0.0 for name in raw_weights}
    unassigned = total
    pool = dict(raw_weights)
    while pool and unassigned > 1e-9:
        pool_total = sum(pool.values())
        if pool_total <= 0:
            break
        over_ceiling = [
            name for name in pool if unassigned * pool[name] / pool_total > ceiling
        ]
        if not over_ceiling:
            for name in pool:
                assigned[name] = unassigned * pool[name] / pool_total
            break
        for name in over_ceiling:
            assigned[name] = ceiling
            unassigned -= ceiling
            del pool[name]
    return assigned


def score_universe(closes_by_name, names, incumbents):
    """Score every name that has usable history.

    Held names receive a small incumbency bonus. Without that hysteresis
    a name hovering near the selection boundary gets sold and rebought on
    ranking noise, and at roughly 25 bps a side that churn is the fastest
    way to bleed a short window dry.
    """
    rows = []
    for name in names:
        score, vol = momentum_score(closes_by_name.get(name, []))
        if score is None or not math.isfinite(score):
            continue
        if name in incumbents:
            score += 0.18
        rows.append((name, score, vol))
    return rows


def median_return(closes_by_name, names, span):
    """Median log return over `span` bars across names, or None."""
    moves = []
    for name in names:
        move = log_return_over(closes_by_name.get(name, []), span)
        if move is not None:
            moves.append(move)
    if not moves:
        return None
    return upper_median(moves)


def regime_exposure(rows, closes_by_name, names, drawdown, cfg):
    """Decide gross exposure from breadth, trend and account drawdown.

    Returns (gross, breadth, median_score). Breadth is the share of names
    with a positive score; the median score and the median 12h return
    shift exposure up or down from the breadth baseline. A separate cap
    tied to the median name's return over the last day stops the bot
    re-entering at full size on every bounce inside a downtrend: full
    exposure has to be earned by the tape actually being up. In a broad,
    strong advance a floor keeps the bot from chasing buy-and-hold from
    behind in cash. Finally, equity drawdown from peak overrides the
    market read and cuts exposure hard.
    """
    breadth = sum(1 for _, sc, _ in rows if sc > 0) / len(rows)
    median_score = upper_median([sc for _, sc, _ in rows])

    # Breadth 0 -> almost no exposure, half -> a bit over half invested,
    # unanimous -> fully invested; median strength nudges either way.
    gross = 0.02 + 1.05 * breadth ** 1.6
    gross += 0.18 * clamp(median_score, -1.0, 1.0)

    # A slow bleed can keep breadth near half on bounces while prices
    # fall; the median 12h return is what actually pulls exposure down
    # there, and pushes it to full in a broad advance.
    median_12h = median_return(closes_by_name, names, 12)
    if median_12h is not None:
        gross += 0.35 * clamp(median_12h / 0.035, -1.0, 1.0)
    gross = clamp(gross, cfg["gross_min"], cfg["gross_max"])

    # Daily-trend cap, using whatever history exists up to 24 bars.
    longest = max((len(closes_by_name.get(n, [])) for n in names), default=0)
    span = min(24, longest - 1)
    if span >= 8:
        median_span = median_return(closes_by_name, names, span)
        if median_span is not None:
            cap = cfg["trend_cap_base"] + median_span / cfg["trend_cap_slope"] * (span / 24.0)
            gross = min(gross, clamp(cap, 0.08, 1.0))

    # Broad and strong: the trend cap above has already vetted the day,
    # so do not sit under-invested while the basket runs.
    if breadth >= 0.85 and median_score > 0.6:
        gross = max(gross, cfg.get("bull_floor", 0.0))

    # Account-level guardrail beats any market opinion.
    if drawdown > cfg["dd_hard"]:
        gross *= 0.25
    elif drawdown > cfg["dd_soft"]:
        gross *= 0.5
    return gross, breadth, median_score


def select_names(ranked, gross, cfg):
    """Pick the core holdings from the ranked list.

    Normally the strongest few names above the score floor. If the
    per-name ceiling would strand much of the intended exposure because
    too few names qualify, admit the next-best names (down to a mildly
    negative score) rather than sit in unintended cash in an up tape.
    An empty core stays empty: when nothing clears the floor the right
    answer is cash, not reaching down the ranking for filler names.
    """
    chosen = [row for row in ranked if row[1] > cfg["score_floor"]][: cfg["top_k"]]
    cursor = len(chosen)
    while (
        chosen
        and len(chosen) * 0.25 < gross - 0.05
        and cursor < len(ranked)
        and ranked[cursor][1] > -0.6
    ):
        chosen.append(ranked[cursor])
        cursor += 1
    return chosen


def build_weights(chosen, ranked, gross, cfg):
    """Turn selected names into target weights.

    Base weights are softmax over score with an inverse-volatility tilt,
    capped per name. They are then blended toward equal weight across
    every qualifying name: pure top-name concentration loads the
    highest-beta memecoins, which fall hardest exactly when the regime
    call is wrong. The blend keeps a real momentum tilt while staying
    recognisably diversified.
    """
    raw = {}
    for name, score, vol in chosen:
        raw[name] = math.exp(score / cfg["softmax_temp"]) / (vol ** cfg["vol_tilt"])
    weights = distribute_capped(raw, gross, ceiling=0.25)

    qualifiers = [name for name, sc, _ in ranked if sc > cfg["score_floor"]]
    blend = cfg.get("ew_blend", 0)
    if qualifiers and blend > 0:
        mixed = {}
        for name in set(weights) | set(qualifiers):
            equal_share = blend * gross / len(qualifiers) * (name in qualifiers)
            mixed[name] = (1 - blend) * weights.get(name, 0.0) + equal_share
        weights = distribute_capped(mixed, gross, ceiling=0.25)
    return weights


def apply_volatility_budget(weights, rows, cfg):
    """Shrink weights when the portfolio would run hotter than budget.

    Portfolio volatility is approximated from the weight-averaged asset
    volatility (assets here are highly correlated, hence only a small
    diversification shrink), and the scale-down is floored so a vol spike
    trims exposure instead of emptying the book.
    """
    if not weights:
        return weights
    vol_by_name = {name: vol for name, _, vol in rows}
    invested = sum(weights.values())
    average_vol = (
        sum(w * vol_by_name[name] for name, w in weights.items())
        / max(1e-9, invested)
    )
    portfolio_vol = average_vol * math.sqrt(invested) * 0.92
    if portfolio_vol > cfg["vol_target"]:
        scale = max(0.55, cfg["vol_target"] / portfolio_vol)
        weights = {name: w * scale for name, w in weights.items()}
    return weights


def target_weights(history, symbols, drawdown, params=None, incumbents=(), force_exit=()):
    """Target weights {symbol: fraction of equity} for the current bar.

    `history` maps each symbol to closes oldest..newest using only bars
    up to now. `incumbents` are names currently held (hysteresis bonus);
    `force_exit` names are excluded from selection entirely, which is
    how the trailing stop overrides the ranking.
    """
    cfg = SETTINGS if params is None else params

    bars_seen = max((len(history.get(s, [])) for s in symbols), default=0)
    if bars_seen < 3:
        # No information yet: hold the same diversified basket that
        # buy-and-hold holds, so an opening rip is not missed. Signals
        # take over from bar 3 and can exit within hours if the tape
        # is falling.
        return {s: 1.0 / len(symbols) for s in symbols}

    rows = score_universe(history, symbols, incumbents)
    if not rows:
        return {}

    gross, _breadth, median_score = regime_exposure(
        rows, history, symbols, drawdown, cfg
    )

    # Cross-sectional recentring: in a broad tape every raw score is
    # positive and only the ranking matters, so subtract a share of the
    # median score to sharpen selection. The regime read above used the
    # raw scores on purpose; recentring must not rewrite it.
    if cfg.get("rel_strength"):
        shift = cfg["rel_strength"] * median_score
        rows = [(name, sc - shift, vol) for name, sc, vol in rows]

    ranked = sorted(
        (row for row in rows if row[0] not in force_exit),
        key=lambda row: (-row[1], row[0]),
    )
    chosen = select_names(ranked, gross, cfg)
    if not chosen:
        return {}

    weights = build_weights(chosen, ranked, gross, cfg)
    weights = apply_volatility_budget(weights, rows, cfg)
    return {name: w for name, w in weights.items() if w > 0.005}


# --------------------------------------------------------------------------
# The bot: protocol state, trailing stops, turnover control, order sizing
# --------------------------------------------------------------------------
class Bot:
    """Stateful driver for one replay session.

    Feed it the hello message once, then one batch per bar; each batch
    returns the list of orders to place. State kept between bars: close
    history per symbol, smoothed target weights, the highest close seen
    while each name is held (for the trailing stop), peak equity (for
    the drawdown guard), and when each name last traded (for cooldowns).
    """

    def __init__(self, hello):
        self.tickers = [entry["symbol"] for entry in hello["symbols"]]
        self.specs = {entry["symbol"]: entry for entry in hello["symbols"]}
        self.quote_digits = int(hello["capital"]["quote_scale"])
        self.weight_ceiling = int(hello["caps"]["max_weight_bps"]) / 10000.0
        self.order_ceiling = int(hello["caps"]["max_orders_per_bar"])
        self.smallest_notional = int(hello["fees"]["min_notional_quote_units"])
        self.warmup_bars = int(hello.get("warmup_bars", 0) or 0)

        self.closes = {ticker: [] for ticker in self.tickers}
        self.last_trade_at = {}
        self.equity_peak = None
        self.orders_sent = 0
        self._next_client_id = 0
        self.smoothed_targets = None  # EMA of raw targets, damps flip-flops
        self.held_peak_close = {}

    # -- accounting ------------------------------------------------------
    def quote_value_of(self, symbol, qty, close):
        """Value of `qty` units at `close`, in quote currency units."""
        spec = self.specs[symbol]
        scale = 10 ** (spec["qty_scale"] + spec["price_scale"])
        return qty * close * 10 ** self.quote_digits // scale

    def ingest_bars(self, batch):
        """Append this batch's closes to history, tolerating bad rows."""
        for bar in batch.get("bars", []):
            ticker = bar.get("symbol")
            if ticker not in self.closes:
                continue
            try:
                close = int(bar["c"])
            except (KeyError, TypeError, ValueError):
                continue
            if close > 0:
                series = self.closes[ticker]
                series.append(close)
                if len(series) > 200:
                    self.closes[ticker] = series[-200:]

    def current_weights(self, account, equity):
        """Held positions expressed as fractions of equity."""
        weights = {}
        for position in account.get("positions", []):
            ticker = position["symbol"]
            qty = int(position["qty"])
            series = self.closes.get(ticker, [])
            if qty > 0 and series:
                weights[ticker] = self.quote_value_of(ticker, qty, series[-1]) / equity
        return weights

    # -- risk overlays -----------------------------------------------------
    def trailing_stop_exits(self, held_weights):
        """Names to exit outright because they broke down while held.

        A held name that falls far below the highest close seen since it
        was held, and whose score is no longer strong, is sold rather
        than ridden down behind a smoothed target. The stop width scales
        with the name's own volatility but is never tighter than the
        configured minimum, so ordinary hourly noise cannot trigger it.
        """
        exits = set()
        for ticker in held_weights:
            series = self.closes.get(ticker, [])
            if not series:
                continue
            peak = max(self.held_peak_close.get(ticker, 0), series[-1])
            self.held_peak_close[ticker] = peak
            score, vol = momentum_score(series)
            stop_width = max(
                SETTINGS["trail_stop_min"], SETTINGS["trail_stop_vols"] * vol
            )
            broke_down = peak > 0 and series[-1] < peak * (1.0 - stop_width)
            if broke_down and (score is None or score < 0.3):
                exits.add(ticker)
        # Forget peaks for names no longer held, so a later re-entry
        # starts its trailing stop from its own entry area.
        for ticker in list(self.held_peak_close):
            if held_weights.get(ticker, 0.0) <= 0.001:
                del self.held_peak_close[ticker]
        return exits

    def smooth_targets(self, raw_targets, forced_exits):
        """Blend fresh targets into the running smoothed target.

        With alpha 0.45 a name must stay strong for a couple of bars to
        earn a full position, and a one-bar dip does not dump a holding.
        The very first target (the diversified starter basket) is taken
        as-is so the bot is invested from bar 0, and forced exits zero
        their smoothed weight immediately instead of decaying slowly.
        """
        if forced_exits and self.smoothed_targets is not None:
            for ticker in forced_exits:
                self.smoothed_targets[ticker] = 0.0
        if self.smoothed_targets is None:
            self.smoothed_targets = dict(raw_targets)
        else:
            alpha = 0.45
            blended = {}
            for ticker in self.tickers:
                weight = (
                    alpha * raw_targets.get(ticker, 0.0)
                    + (1 - alpha) * self.smoothed_targets.get(ticker, 0.0)
                )
                if weight > 0.004:
                    blended[ticker] = weight
            self.smoothed_targets = blended
        return {
            ticker: min(weight, self.weight_ceiling)
            for ticker, weight in self.smoothed_targets.items()
        }

    # -- order planning ----------------------------------------------------
    def plan_trades(self, seq, targets, held_weights, positions, cash, equity, drawdown):
        """Decide sells and buys that move holdings toward targets.

        Rotations are decided every few bars rather than every bar,
        because hourly scores flip on noise and each flip costs real
        money; buys may still complete a rotation on any bar (sale cash
        lands a bar later), and a target collapsing toward cash or a
        drawdown breach sells immediately. Bands and cooldowns keep
        small or repeated adjustments from being traded at all. Late in
        the window, if too few orders have been sent, bands relax so the
        minimum-trades guardrail is met.
        """
        decision_bar = (
            seq % SETTINGS["decision_every"] == 0
            or sum(targets.values()) < 0.30
            or drawdown > SETTINGS["dd_soft"]
        )
        band_scale = 0.4 if (seq >= 44 and self.orders_sent < 10) else 1.0
        dust_floor = max(
            self.smallest_notional, int(SETTINGS["min_trade_frac"] * equity)
        )

        sells = []
        buys = []
        for ticker in self.tickers:
            held = held_weights.get(ticker, 0.0)
            goal = targets.get(ticker, 0.0)
            gap = goal - held
            bars_since_trade = seq - self.last_trade_at.get(ticker, -10 ** 9)

            if gap < 0:
                # Trimming waits for a decision bar; leaving entirely
                # (goal zero) never does.
                if not decision_bar and goal > 0.02:
                    continue
                band = (
                    SETTINGS["exit_band"] if goal == 0 else SETTINGS["rebalance_band"]
                ) * band_scale
                if -gap < band or held <= 0:
                    continue
                # Cooldown blocks trims, never a full exit on a broken
                # signal.
                if goal > 0 and bars_since_trade < SETTINGS["cooldown_bars"]:
                    continue
                qty_held = positions.get(ticker, 0)
                if qty_held <= 0:
                    continue
                sell_qty = qty_held if goal == 0 else int(qty_held * (-gap) / held)
                if sell_qty <= 0:
                    continue
                series = self.closes.get(ticker, [])
                if (
                    series
                    and self.quote_value_of(ticker, sell_qty, series[-1]) < dust_floor
                    and goal != 0
                ):
                    continue
                sells.append((ticker, sell_qty))

            elif gap > 0:
                if gap < SETTINGS["rebalance_band"] * band_scale and held > 0:
                    continue
                if held == 0 and gap < SETTINGS["exit_band"]:
                    continue
                if bars_since_trade < SETTINGS["cooldown_bars"] and held > 0:
                    continue
                # Buys are funded only by cash already on hand; this
                # bar's sells settle next bar and the persistent target
                # buys then.
                notional = min(int(gap * equity), cash)
                if notional < dust_floor:
                    continue
                buys.append((ticker, notional))
                cash -= notional
        return sells, buys

    def make_order(self, side, symbol, amount, slippage_bps):
        """Build one protocol order dict with a fresh client id."""
        self._next_client_id += 1
        amount_field = "notional_quote_units" if side == "buy" else "qty"
        return {
            "side": side,
            "client_id": "o%d" % self._next_client_id,
            "symbol": symbol,
            amount_field: str(int(amount)),
            "max_slippage_bps": int(slippage_bps),
        }

    # -- main entry --------------------------------------------------------
    def on_batch(self, batch):
        """Process one batch of bars and return the orders to place."""
        seq = int(batch["seq"])
        self.ingest_bars(batch)
        if seq < self.warmup_bars:
            return []

        account = batch["account"]
        cash = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        if equity <= 0:
            return []
        if self.equity_peak is None or equity > self.equity_peak:
            self.equity_peak = equity
        drawdown = 1.0 - equity / self.equity_peak if self.equity_peak else 0.0

        positions = {
            p["symbol"]: int(p["qty"]) for p in account.get("positions", [])
        }
        held_weights = self.current_weights(account, equity)

        forced_exits = self.trailing_stop_exits(held_weights)
        raw_targets = target_weights(
            self.closes,
            self.tickers,
            drawdown,
            incumbents={t for t, w in held_weights.items() if w > 0.01},
            force_exit=forced_exits,
        )
        targets = self.smooth_targets(raw_targets, forced_exits)

        sells, buys = self.plan_trades(
            seq, targets, held_weights, positions, cash, equity, drawdown
        )

        # Sells go first so they win the per-bar order budget; buys take
        # whatever slots remain.
        orders = []
        for ticker, qty in sells[: self.order_ceiling]:
            orders.append(
                self.make_order("sell", ticker, qty, SETTINGS["sell_slippage_bps"])
            )
            self.last_trade_at[ticker] = seq
        for ticker, notional in buys[: max(0, self.order_ceiling - len(orders))]:
            orders.append(
                self.make_order("buy", ticker, notional, SETTINGS["buy_slippage_bps"])
            )
            self.last_trade_at[ticker] = seq
        self.orders_sent += len(orders)
        return orders


# --------------------------------------------------------------------------
# Wire protocol: newline-delimited JSON, one reply owed per batch
# --------------------------------------------------------------------------
def main(stdin=None, stdout=None):
    source = stdin if stdin is not None else sys.stdin
    sink = stdout if stdout is not None else sys.stdout
    bot = None
    for raw_line in source:
        line = raw_line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        kind = message.get("type") if isinstance(message, dict) else None
        if kind == "hello":
            bot = Bot(message)
        elif kind == "batch" and bot is not None:
            try:
                orders = bot.on_batch(message)
            except Exception:
                # A reply is owed every batch, whatever went wrong.
                orders = []
            reply = {"type": "reply", "seq": int(message["seq"]), "orders": orders}
            sink.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sink.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
