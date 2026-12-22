# Strategy notes

## The problem shape

Final window: 3 whole UTC days of hourly bars (~72 bars) across seven Solana
assets (FARTCOIN, JITOSOL, POPCAT, RAY, SOL, WETH, WIF), $10,000 paper, 25%
max weight per name, no shorts/leverage, orders decided on bar k fill at bar
k+1's open, fee 10 bps + slippage 5 bps + pool impact (~25 bps all-in a side).
Guardrails: at least 8 trades, max drawdown 25%. A prize needs net PnL above
equal-weight buy-and-hold. Sell proceeds do not fund same-reply buys, so a
rotation completes over two bars.

Consequences: no time for a slow signal and no history before bar 0 (warm-up
used when present), so the bot starts in the diversified basket buy-and-hold
holds and lets signals move it from bar 3. Turnover is the silent killer, so
most engineering below is turnover control.

## Signal and portfolio

- Per asset, volatility-normalised momentum (roughly a t-statistic): log
  returns over 2/4/8/16/32h divided by hourly vol x sqrt(horizon), weighted
  toward recent horizons, plus an EMA-12 trend term, a capitulation-bounce
  bonus (sharp 4h drop just turned up), a fresh-crash penalty, a mild penalty
  for rolling over from the 24h high, and a mean-reversion damp when price is
  stretched far above its EMA. Scores are recentred cross-sectionally
  (score - 0.5 x median score) so selection sharpens in broad tapes.
  Incumbents get +0.18 hysteresis.
- Gross exposure from breadth + median score + median 12h return, capped by
  the 24h trend (full gross must be earned by the median asset being up over
  the last day; stops bounce-chasing inside downtrends), floored at 0.90 in a
  broad strong advance, halved/quartered by a drawdown guard (6%/11% from
  peak), and volatility-targeted in extreme vol.
- Top-4 names above a score floor, softmax(score) with inverse-vol tilt, 25%
  cap, blended 30% toward equal weight across eligible names.
- Volatility-scaled trailing stop: a held name falling max(5.5%, 5 hourly
  vols) below its highest close while held, with score < 0.3, is exited.
- Turnover control: targets EMA-smoothed (alpha 0.45), sells/rotations
  decided every 5 bars (buys may complete rotations any bar; cash collapse or
  drawdown sells immediately), rebalance band 5.5% of equity (1.2% full
  exits), 5-bar per-name cooldown for trims/top-ups, minimum trade 0.4%.
  Bands relax late if too few orders were sent (minimum-trades guardrail).
- Robustness: missing bars / bad prices handled, exactly one reply per batch
  even on unexpected input, no clock/env/RNG read, stdlib only, so the two
  grader executions match byte for byte.

## Local validation

`backtest.py` drives the real `Bot` through a fills simulator (next-bar open,
fee + slippage + impact from pool depth, end flatten with costs) vs
equal-weight buy-and-hold. Synthetic seeds are crc32-stable.

Synthetic correlated one-factor paths, 72 bars, 40 seeds/regime, mean return:

| regime | bot | buy-and-hold | beat |
|---|---|---|---|
| bull | +23.4% | +24.7% | 11/40 |
| bear | -3.1% | -20.0% | 39/40 |
| chop | +1.1% | -1.0% | 24/40 |
| crash then recovery | +3.8% | +2.3% | 25/40 |
| melt-up | +52.8% | +53.7% | 17/40 |
| slow bleed | -2.0% | -9.3% | 38/40 |
| V-shape | +18.5% | +13.2% | 32/40 |
| whipsaw | +0.5% | +0.6% | 19/40 |
| **overall** | **+11.9%** | **+8.0%** | **64%** |

Average max drawdown 2.0%-6.3% by regime (guardrail 25%); 35-63 trades per
72 bars (guardrail minimum 8). The bot trades some straight-bull upside for
large protection in bear/bleed tapes, where buy-and-hold is beatable.

Kit dev window (136 bars, falling tape): bot -6.77% (max DD 6.85%, 95 trades)
vs buy-and-hold -8.69%. Rolling 72-bar slices (65 windows): bot mean -2.50%
vs buy-and-hold -2.57%, beating it in 36/65.

Parameter/feature sweeps (30 seeds/regime synthetic + dev rolling slices,
scored by excess over buy-and-hold and beat rate) covered decision cadence
4-8, cooldown 3-10, rebalance band 3.5%-6%, equal-weight blend, top-k, score
floor, trend-cap base, softmax temperature, and ablations of the
cross-sectional recentring, 24h-high penalty, extension damp, trailing stop
and bull floor. Shipped values sit mid-region of the good plateau, not at a
single-seed optimum; cross-sectional recentring and the bull floor helped
most on synthetic, turnover control helped everywhere.

Interface test: hello with warm-up, 40 batches including a missing bar,
exactly one reply per batch echoing seq, empty replies during warm-up,
byte-identical output across two runs.
