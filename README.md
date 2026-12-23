# Solana 1H Bar Paper Sprint Bot

![make.fun](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-fa2d5333.svg)
![rank](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-fa2d5333/Frrostless/makefun-solbar2-1223/rank.svg)
![reward](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-fa2d5333/Frrostless/makefun-solbar2-1223/reward.svg)

A deterministic paper-trading bot for the [make.fun bounty](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-fa2d5333), speaking the `agent-fun/bars-replay/v1` line protocol: a hello line, then one batch of hourly bars at a time, answered with orders that fill at the next bar's open.

Strategy: conservative multi-horizon trend following. Every 6 bars it scores each symbol by volatility-normalised log returns over the 3/6/12/24-bar horizons history allows, holds the top 3 positive-trend symbols at equal weight capped at 24% of equity each, scales total exposure by market breadth, keeps only small probe positions when nothing trends up, stops out positions down 7% from cost, and hard de-risks on account drawdown. Standard library only; no clock, randomness, or network.
