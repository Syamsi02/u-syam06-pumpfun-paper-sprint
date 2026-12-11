"""Pump.fun paper sprint bot (agent-fun/replay/v2, Python 3.13 stdlib only).

Strategy: early-flow sniper with pyramiding and mechanical exits.

A new coin is watched from its CreateEvent. On the first real buy flow
(at least three buys, at least 0.30 SOL of buy volume, price still within
10% of its creation price) the bot starts with a small probe of 0.012 SOL.
The full size of up to 0.06 SOL unlocks only once the price has risen 15%
above the average entry cost, so losers stay small and winners get the
size; the price must stay within 60% of creation while adding.

Exits are fully deterministic: take profit at 1.30x the average entry
cost, stop loss at 0.85x, a trailing stop 20% below the peak price since
entry, or a time exit after 300 slots (about one minute). At most 5 open
positions; a coin that is sold is never bought again.

Every decision comes only from the batch the harness just sent (the hello,
batch, orders and slot it carries). Nothing reads the clock, the
environment or unseeded randomness, so two runs of the same window produce
byte-identical action logs.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bot

# --- strategy parameters (all in lamports / multiples / slots) ---
ENTRY_WINDOW_SLOTS = 120       # only coins this young may be entered
ENTRY_MIN_BUYS = 3             # buys seen since creation
ENTRY_MIN_BUY_LAMPORTS = 300_000_000   # 0.30 SOL of buy flow
ENTRY_MIN_BUY_SHARE = 0.0      # min buy share of early buy+sell SOL (0 = off)
ENTRY_MAX_MULT = 1.10          # price vs creation price when starting in
ENTRY_MIN_MULT = 1.00          # price vs creation price must be at least this (momentum confirmation)
SCALE_MAX_MULT = 1.35          # price vs creation price when adding
PROBE_TARGET_LAMPORTS = 12_000_000   # 0.012 SOL: first scale-in tranche
PYRAMID_MULT = 1.15            # price vs avg cost that unlocks the full target
PYRAMID_MAX_MULT = 1.60        # price vs creation price when pyramiding
POSITION_TARGET_LAMPORTS = 60_000_000  # 0.06 SOL per coin
MIN_BUY_LAMPORTS = 10_000_000   # 0.005 SOL: smaller buys waste tx fees
TAKE_PROFIT_MULT = 1.30        # vs average entry cost
STOP_LOSS_MULT = 0.85          # vs average entry cost
TRAIL_DROP = 0.20              # sell 20% below the peak price since entry
MAX_HOLD_SLOTS = 300          # time exit
BUY_SLIPPAGE_BPS = 1000
SELL_SLIPPAGE_BPS = 5000
TX_FEE_RESERVE = 300_000       # keep a little cash aside for tx fees


class Coin:
    """Per-mint flow seen so far, in first-seen order."""

    __slots__ = ("created_slot", "p0", "buys", "buy_lamports", "sells", "sell_lamports")

    def __init__(self, created_slot, p0):
        self.created_slot = created_slot
        self.p0 = p0
        self.buys = 0
        self.buy_lamports = 0
        self.sells = 0
        self.sell_lamports = 0


def price_of(curve):
    """Lamports per base token unit from a curve's virtual reserves."""
    if curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


class Bot:
    def __init__(self):
        self.coins = {}        # mint -> Coin
        self.mypos = {}        # mint -> {"entry_slot": int, "peak": float}
        self.exited = {}       # mint -> slot sold (never re-buy)

    def on_hello(self, state):
        sys.stderr.write(
            "hello: capital=%s max_positions=%s max_orders=%s latency=%s\n"
            % (
                state.hello["capital"]["lamports"],
                state.hello["caps"]["max_open_positions"],
                state.hello["caps"]["max_orders_per_batch"],
                state.hello["latency_slots"],
            )
        )

    def ingest(self, state, batch):
        """Fold this batch's events into per-coin flow stats. Returns the
        mints touched by the batch, in first-touch order."""
        touched = []
        seen = set()
        for e in batch["events"]:
            mint = e["mint"]
            kind = e["event"]
            if mint not in seen:
                seen.add(mint)
                touched.append(mint)
            if kind == "CreateEvent":
                p0 = int(e["virtual_sol_reserves"]) / int(e["virtual_token_reserves"])
                if mint not in self.coins:
                    self.coins[mint] = Coin(e["slot"], p0)
            elif kind == "TradeEvent":
                coin = self.coins.get(mint)
                if coin is None:
                    p0 = int(e["virtual_sol_reserves"]) / int(e["virtual_token_reserves"])
                    coin = Coin(e["slot"], p0)
                    self.coins[mint] = coin
                if e["is_buy"]:
                    coin.buys += 1
                    coin.buy_lamports += int(e["sol_amount"])
                else:
                    coin.sells += 1
                    coin.sell_lamports += int(e["sol_amount"])
        return touched

    def committed_lamports(self, state, mint):
        """Quote already committed to this mint: filled cost + pending buys."""
        total = 0
        holding = state.positions.get(mint)
        if holding is not None:
            total += holding.cost_lamports
        for p in state.pending.values():
            order = p.order
            if order["side"] == "buy" and order["mint"] == mint:
                total += int(order["quote_lamports"])
        return total

    def decide_sells(self, state):
        """Full exits for positions that hit a rule. Returns order dicts."""
        orders = []
        pending_sells = {
            p.order["mint"]
            for p in state.pending.values()
            if p.order["side"] == "sell"
        }
        for mint in list(state.positions):
            if mint in pending_sells:
                continue
            holding = state.positions[mint]
            curve = state.curves.get(mint)
            if curve is None or curve.complete:
                continue
            price = price_of(curve)
            if price <= 0.0:
                continue
            cost_per_token = holding.cost_lamports / holding.token_amount
            mult = price / cost_per_token
            info = self.mypos.get(mint)
            if info is None:
                info = {"entry_slot": state.slot, "peak": price}
                self.mypos[mint] = info
            if price > info["peak"]:
                info["peak"] = price
            sell = False
            if mult >= TAKE_PROFIT_MULT:
                sell = True
            elif mult <= STOP_LOSS_MULT:
                sell = True
            elif price <= info["peak"] * (1.0 - TRAIL_DROP):
                sell = True
            elif state.slot - info["entry_slot"] >= MAX_HOLD_SLOTS:
                sell = True
            if sell:
                orders.append(
                    {
                        "side": "sell",
                        "mint": mint,
                        "token_amount": holding.token_amount,
                        "max_slippage_bps": SELL_SLIPPAGE_BPS,
                    }
                )
                self.exited[mint] = state.slot
        return orders

    def decide_buys(self, state, touched):
        """Scale-in buys for coins whose early flow just confirmed."""
        orders = []
        max_positions = state.hello["caps"]["max_open_positions"]
        if state.committed_position_count() >= max_positions:
            return orders
        new_positions = 0
        free = state.free_cash_lamports() - TX_FEE_RESERVE
        if free <= MIN_BUY_LAMPORTS:
            return orders
        for mint in touched:
            if mint in self.exited:
                continue
            coin = self.coins.get(mint)
            if coin is None:
                continue
            curve = state.curves.get(mint)
            if curve is None or curve.complete:
                continue
            if state.slot - coin.created_slot > ENTRY_WINDOW_SLOTS:
                continue
            price = price_of(curve)
            if price <= 0.0:
                continue
            mult = price / coin.p0
            committed = self.committed_lamports(state, mint)
            holding = state.positions.get(mint)
            is_new = holding is None and committed == 0
            if is_new:
                # fresh entry: needs the flow trigger and a low price
                if coin.buys < ENTRY_MIN_BUYS:
                    continue
                if coin.buy_lamports < ENTRY_MIN_BUY_LAMPORTS:
                    continue
                if ENTRY_MIN_BUY_SHARE > 0.0:
                    flow = coin.buy_lamports + coin.sell_lamports
                    if flow > 0 and coin.buy_lamports < ENTRY_MIN_BUY_SHARE * flow:
                        continue
                if mult > ENTRY_MAX_MULT:
                    continue
                if mult < ENTRY_MIN_MULT:
                    continue
                if state.committed_position_count() + new_positions >= max_positions:
                    continue
                target = PROBE_TARGET_LAMPORTS
            else:
                # scale-in: the probe fills first; the full target unlocks
                # only once the price has risen above the average cost,
                # so losers stay small and winners get the size
                if holding is None or committed < PROBE_TARGET_LAMPORTS:
                    target = PROBE_TARGET_LAMPORTS
                    if mult > SCALE_MAX_MULT:
                        continue
                else:
                    cost_per_token = holding.cost_lamports / holding.token_amount
                    if price < cost_per_token * PYRAMID_MULT:
                        continue
                    if mult > PYRAMID_MAX_MULT:
                        continue
                    target = POSITION_TARGET_LAMPORTS
            if committed >= target:
                continue
            cap = state.max_buy_lamports(mint)
            amount = cap
            room = target - committed
            if amount > room:
                amount = room
            if amount > free:
                amount = free
            if amount < MIN_BUY_LAMPORTS:
                continue
            orders.append(
                {
                    "side": "buy",
                    "mint": mint,
                    "quote_lamports": amount,
                    "max_slippage_bps": BUY_SLIPPAGE_BPS,
                }
            )
            if is_new:
                new_positions += 1
            free -= amount + state.tx_fee_lamports()
            if free <= MIN_BUY_LAMPORTS:
                break
        return orders

    def on_batch(self, state, batch):
        touched = self.ingest(state, batch)
        # drop tracking for positions that are gone (sold / closed)
        for mint in list(self.mypos):
            if mint not in state.positions:
                del self.mypos[mint]
        orders = self.decide_sells(state)
        orders.extend(self.decide_buys(state, touched))
        return orders

    def on_done(self, state, done):
        cash = int(done["account"]["cash_lamports"])
        sys.stderr.write(
            "done: batches answered, final cash=%d lamports, positions=%d\n"
            % (cash, len(state.positions))
        )


def main():
    bot = Bot()
    makefun_bot.run(bot.on_batch, on_hello=bot.on_hello, on_done=bot.on_done)


if __name__ == "__main__":
    main()
