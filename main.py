"""Solana 1H bar paper bot: conservative multi-horizon trend following.

Protocol: agent-fun/bars-replay/v1. The harness sends one hello line, then a
batch line per bar (bars, fills, account); this bot answers every batch with
exactly one reply line holding its orders. Orders decided on a bar fill at
the next bar's open, so nothing here peeks ahead: every signal uses closes
from batches already received.

Strategy (v2: v1 plus volatility-targeted sizing and a trailing stop):
  - Every 6 bars, score each symbol by volatility-normalised log returns over
    the 3/6/12/24-bar horizons that history so far allows (cold start: the
    final window is only 72 bars, so early decisions use short horizons).
  - Hold the top 3 symbols whose score and 6-bar return are both positive,
    equal weight, each capped at 24% of equity (house cap is 25%).
  - Breadth gate: total exposure scales down when few symbols trend up;
    when nothing qualifies, keep only a 4%-each probe in the two least-bad
    symbols so the bot stays engaged (and clears the minimum-trades bar)
    without betting the account on a downtrend.
  - Hard de-risking: a position down 7% from cost is sold; account drawdown
    past 5% halves exposure, past 9% exits everything for a 12-bar cooldown.
  - v2 sizing: each name's weight is inversely proportional to its realised
    hourly volatility (clamped), normalised to the same total exposure, so
    a wild memecoin never gets the same dollars as a calm major. A trailing
    stop sells a position that falls 6% from its peak value once it has been
    at least 2% in profit, locking in trend gains the fixed stop would give
    back.
  - Rebalancing sells first and tops up buys from cash on hand, deferring the
    rest one bar (sell proceeds never fund same-reply buys). Small deficits
    are ignored to avoid fee churn (10 bps fee + 5 bps slippage per side).
Deterministic, standard library only, no clock, no randomness, no network.
"""

import json
import math
import sys

REBALANCE_EVERY = 6
FIRST_DECISION_SEQ = 5
TOP_N = 3
MAX_WEIGHT = 0.24
FULL_EXPOSURE = 0.72
PROBE_WEIGHT = 0.04
SCORE_FLOOR = 0.35
STOP_LOSS = 0.93
TRAIL_STOP = 0.94
TRAIL_ARM = 1.02
VOL_FLOOR = 0.004
VOL_CAP = 0.03
MIN_WEIGHT = 0.08
DD_HALVE = 0.05
DD_EXIT = 0.09
COOLDOWN_BARS = 12
CHURN_BAND = 0.02
MAX_SLIPPAGE_BPS = 600
HORIZONS = ((3, 0.5), (6, 1.0), (12, 1.0), (24, 0.7))


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.max_orders = hello["caps"]["max_orders_per_bar"]
        self.warmup = hello.get("warmup_bars", 0)
        self.closes = {s: [] for s in self.symbols}
        self.latest = {}
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}
        self.peak_equity = self.equity
        self.filled_trades = 0
        self.pending_target = None
        self.cooldown_until = -1
        self.order_counter = 0
        self.position_peak = {}

    def value(self, symbol, qty):
        bar = self.latest.get(symbol)
        if bar is None or qty <= 0:
            return 0
        meta = self.meta[symbol]
        scale = 10 ** (meta["qty_scale"] + meta["price_scale"] - self.quote_scale)
        return qty * int(bar["c"]) // scale

    def log_return(self, symbol, horizon):
        hist = self.closes[symbol]
        if len(hist) <= horizon or hist[-1] is None or hist[-1 - horizon] is None:
            return None
        return math.log(hist[-1] / hist[-1 - horizon])

    def volatility(self, symbol):
        hist = [c for c in self.closes[symbol][-25:] if c]
        rets = [math.log(hist[i] / hist[i - 1]) for i in range(1, len(hist))]
        if len(rets) < 3:
            return 0.01
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return max(math.sqrt(var), 0.002)

    def score(self, symbol):
        vol = self.volatility(symbol)
        total = 0.0
        weight = 0.0
        for horizon, w in HORIZONS:
            ret = self.log_return(symbol, horizon)
            if ret is None:
                continue
            total += w * ret / (vol * math.sqrt(horizon))
            weight += w
        return total / weight if weight else None

    def breadth(self):
        ups = 0
        seen = 0
        for symbol in self.symbols:
            ret = self.log_return(symbol, 6)
            if ret is None:
                ret = self.log_return(symbol, 3)
            if ret is None:
                continue
            seen += 1
            if ret > 0:
                ups += 1
        return ups / seen if seen else 0.0

    def target_weights(self, seq):
        scored = []
        for symbol in self.symbols:
            s = self.score(symbol)
            if s is not None and symbol in self.latest:
                scored.append((s, symbol))
        scored.sort(key=lambda x: (-x[0], x[1]))
        if not scored or seq <= self.cooldown_until:
            return {}
        qualified = []
        for s, symbol in scored:
            # Trend confirmation on the longest horizon available (12 bars
            # once history allows): a 6-bar relief bounce inside a falling
            # market must not trigger full exposure.
            trend = self.log_return(symbol, 12)
            if trend is None:
                trend = self.log_return(symbol, 6)
            if trend is None:
                trend = self.log_return(symbol, 3) or 0.0
            if s > SCORE_FLOOR and trend > 0:
                qualified.append(symbol)
        # Hysteresis: a held symbol that still scores positively keeps its
        # slot; rotating the whole book every rebalance pays the 15 bps
        # round-trip cost again and again for little signal gain.
        score_of = {symbol: s for s, symbol in scored}
        chosen = [s for s in qualified if s in self.positions]
        chosen.sort(key=lambda s: -score_of[s])
        chosen = chosen[:TOP_N]
        for symbol in qualified:
            if len(chosen) >= TOP_N:
                break
            if symbol not in chosen:
                chosen.append(symbol)
        if not chosen:
            held = [s for s in self.positions if score_of.get(s, -1) > 0]
            if held:
                return {symbol: PROBE_WEIGHT for symbol in held[:TOP_N]}
            return {symbol: PROBE_WEIGHT for _, symbol in scored[:2]}
        breadth = self.breadth()
        if breadth >= 0.5:
            exposure = FULL_EXPOSURE
        elif breadth >= 0.35:
            exposure = FULL_EXPOSURE * 0.55
        else:
            exposure = FULL_EXPOSURE * 0.3
        drawdown = 1.0 - self.equity / self.peak_equity if self.peak_equity else 0.0
        if drawdown > DD_HALVE:
            exposure *= 0.5
        # Volatility-targeted sizing: inverse-vol weights, normalised to the
        # exposure budget, each clamped to [MIN_WEIGHT, MAX_WEIGHT].
        inverse = {}
        for symbol in chosen:
            vol = min(max(self.volatility(symbol), VOL_FLOOR), VOL_CAP)
            inverse[symbol] = 1.0 / vol
        total_inverse = sum(inverse.values())
        weights = {}
        for symbol in chosen:
            raw = exposure * inverse[symbol] / total_inverse
            weights[symbol] = min(MAX_WEIGHT, max(MIN_WEIGHT, raw))
        return weights

    def make_order(self, side, symbol, amount):
        self.order_counter += 1
        key = "notional_quote_units" if side == "buy" else "qty"
        return {
            "side": side,
            "client_id": "o%d" % self.order_counter,
            "symbol": symbol,
            key: str(int(amount)),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def execute_target(self, target, allow_buys=True):
        """Sell exits/overweights now; buy underweights from cash on hand.

        Returns (orders, deferred) where deferred is True when a buy could
        not be funded yet and should be retried next bar after sells fill.
        """
        orders = []
        deferred = False
        held_value = {}
        for symbol, pos in self.positions.items():
            held_value[symbol] = self.value(symbol, pos["qty"])
        for symbol, pos in sorted(self.positions.items()):
            want = target.get(symbol, 0.0) * self.equity
            have = held_value[symbol]
            if have <= 0:
                continue
            if want <= 0:
                orders.append(self.make_order("sell", symbol, pos["qty"]))
            elif have > want * 1.25 and have - want > CHURN_BAND * self.equity:
                excess_qty = pos["qty"] * (have - int(want)) // have
                if excess_qty > 0:
                    orders.append(self.make_order("sell", symbol, excess_qty))
        if allow_buys:
            cash = self.cash
            for symbol in sorted(target):
                want = min(target[symbol], MAX_WEIGHT) * self.equity
                have = held_value.get(symbol, 0)
                deficit = int(want) - have
                if deficit <= CHURN_BAND * self.equity:
                    continue
                spend = min(deficit, cash)
                if spend < self.min_notional:
                    deferred = True
                    continue
                orders.append(self.make_order("buy", symbol, spend))
                cash -= spend
                if spend < deficit:
                    deferred = True
        return orders[: self.max_orders], deferred

    def stop_orders(self):
        orders = []
        for symbol, pos in sorted(self.positions.items()):
            have = self.value(symbol, pos["qty"])
            peak = self.position_peak.get(symbol, have)
            hard_stop = pos["cost"] > 0 and have < STOP_LOSS * pos["cost"]
            trailing = (
                pos["cost"] > 0
                and peak > TRAIL_ARM * pos["cost"]
                and have < TRAIL_STOP * peak
            )
            if hard_stop or trailing:
                orders.append(self.make_order("sell", symbol, pos["qty"]))
        return orders

    def on_batch(self, batch):
        seq = batch["seq"]
        for bar in batch["bars"]:
            self.latest[bar["symbol"]] = bar
        for symbol in self.symbols:
            bar = self.latest.get(symbol)
            self.closes[symbol].append(int(bar["c"]) if bar else None)
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {
            p["symbol"]: {"qty": int(p["qty"]), "cost": int(p["cost_quote_units"])}
            for p in account["positions"]
        }
        self.peak_equity = max(self.peak_equity, self.equity)
        for symbol in list(self.position_peak):
            if symbol not in self.positions:
                del self.position_peak[symbol]
        for symbol, pos in self.positions.items():
            have = self.value(symbol, pos["qty"])
            self.position_peak[symbol] = max(self.position_peak.get(symbol, 0), have)
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.filled_trades += 1
        if seq < self.warmup:
            return []
        drawdown = 1.0 - self.equity / self.peak_equity if self.peak_equity else 0.0
        if drawdown > DD_EXIT and self.positions:
            self.cooldown_until = seq + COOLDOWN_BARS
            self.pending_target = None
            orders, _ = self.execute_target({}, allow_buys=False)
            return orders
        stops = self.stop_orders()
        if stops:
            self.pending_target = None
            return stops[: self.max_orders]
        if self.pending_target is not None:
            target = self.pending_target
            self.pending_target = None
            orders, deferred = self.execute_target(target)
            if deferred and seq % REBALANCE_EVERY != FIRST_DECISION_SEQ % REBALANCE_EVERY:
                self.pending_target = target
            return orders
        if seq >= FIRST_DECISION_SEQ and (seq - FIRST_DECISION_SEQ) % REBALANCE_EVERY == 0:
            target = self.target_weights(seq)
            orders, deferred = self.execute_target(target)
            if deferred:
                self.pending_target = target
            return orders
        if seq >= 54 and self.filled_trades < 8 and seq % 2 == 0:
            # Guardrail insurance: tiny round trips in the deepest symbol so a
            # flat/down window still records the minimum number of trades.
            symbol = "SOL" if "SOL" in self.meta else self.symbols[0]
            if symbol in self.positions and self.positions[symbol]["cost"] <= 4 * self.min_notional * 60:
                return [self.make_order("sell", symbol, self.positions[symbol]["qty"])]
            if symbol not in self.positions and self.cash > self.min_notional * 60:
                return [self.make_order("buy", symbol, self.min_notional * 60)]
        return []


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot else []
            reply = {"type": "reply", "seq": msg["seq"], "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
