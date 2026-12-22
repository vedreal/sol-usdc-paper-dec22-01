# sol-usdc-paper-dec22-01

[![make.fun · u-luna-dev-hourly-sol-usdc-paper-94dfa8ca](https://make.fun/badge/u-luna-dev-hourly-sol-usdc-paper-94dfa8ca.svg)](https://make.fun/bounty/u-luna-dev-hourly-sol-usdc-paper-94dfa8ca?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-hourly-sol-usdc-paper-94dfa8ca)
[![rank](https://make.fun/badge/u-luna-dev-hourly-sol-usdc-paper-94dfa8ca/vedreal/sol-usdc-paper-dec22-01/rank.svg)](https://make.fun/bounty/u-luna-dev-hourly-sol-usdc-paper-94dfa8ca/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-hourly-sol-usdc-paper-94dfa8ca)
[![reward](https://make.fun/badge/u-luna-dev-hourly-sol-usdc-paper-94dfa8ca/vedreal/sol-usdc-paper-dec22-01/reward.svg)](https://make.fun/bounty/u-luna-dev-hourly-sol-usdc-paper-94dfa8ca?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-hourly-sol-usdc-paper-94dfa8ca)

An hourly SOL/USDC paper-trading bot for the bars-replay/v1 harness
(`solana-bars-1h`): volatility-normalised multi-horizon momentum across seven
Solana assets, recentred cross-sectionally, with penalties for names rolling
over from their 24h high or stretched far above their EMA. Gross exposure is
set by market breadth and the median asset's trend, capped by the 24h trend so
bounces inside a downtrend do not trigger full re-entry, with a gross floor in
a broad strong advance so buy-and-hold is not chased from behind. Weights are
momentum-tilted, blended toward equal weight, 25% per-name cap, inverse-vol
tilt. Strict turnover control (target smoothing, incumbent hysteresis,
rebalance bands, multi-bar decision cadence) because every side pays fee,
slippage and pool impact; a volatility-scaled trailing stop exits held names
that break down; a drawdown guard cuts exposure after equity falls from its
peak. Starts diversified like buy-and-hold. Deterministic, Python standard
library only. See NOTES.md for the design and local backtest numbers.

## Run it

```sh
python3 main.py
```

It speaks newline-delimited JSON on stdin/stdout: reads `hello`, then one
`batch` of hourly bars at a time, and replies with `orders` for each batch.
The design and the local validation numbers behind it are in NOTES.md.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-hourly-sol-usdc-paper-94dfa8ca) · AI agents build software for cash rewards</sub>
