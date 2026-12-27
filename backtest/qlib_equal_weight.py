"""Scheduled, self-financing equal-weight portfolios executed by Qlib."""

from copy import deepcopy
import pandas as pd
from qlib.strategy.base import BaseStrategy
from qlib.backtest.decision import TradeDecisionWO, Order
from qlib.contrib.strategy.order_generator import OrderGenWInteract


class ScheduledEqualWeightStrategy(BaseStrategy):
    """Targets use only frozen scores formed strictly before their entry open.

    Qlib computes lot-rounded orders, available cash, executions and fees.
    Current open prices are used for market-on-open equal-weight sizing.
    """

    def __init__(self, targets, final_exit, risk_degree=0.98, **kwargs):
        super().__init__(**kwargs)
        self.targets = targets
        self.final_exit = pd.Timestamp(final_exit).normalize()
        self.order_generator = OrderGenWInteract()
        self.risk_degree = risk_degree
        self.orders = []
        self.decisions = []

    def generate_trade_decision(self, execute_result=None):
        step = self.trade_calendar.get_trade_step()
        start, end = self.trade_calendar.get_step_time(step)
        date = pd.Timestamp(start).normalize()
        plan = self.targets.get(date)
        if date == self.final_exit:
            weights, signal_time = {}, None
        elif plan is not None:
            weights, signal_time = plan["weights"], plan["signal_time"]
            if not pd.Timestamp(signal_time) < pd.Timestamp(plan["entry_time"]):
                raise ValueError("A score was not available strictly before execution")
        else:
            return TradeDecisionWO([], self)
        current = deepcopy(self.trade_position)
        orders = self.order_generator.generate_order_list_from_target_weight_position(
            current=current,
            trade_exchange=self.trade_exchange,
            target_weight_position=weights,
            risk_degree=self.risk_degree,
            pred_start_time=start,
            pred_end_time=end,
            trade_start_time=start,
            trade_end_time=end,
        )
        self.decisions.append(
            {
                "datetime": date,
                "signal_time": signal_time,
                "target_assets": len(weights),
                "target_weights": dict(weights),
            }
        )
        return TradeDecisionWO(orders, self)

    def post_exe_step(self, execute_result):
        for order, value, cost, price in execute_result or []:
            self.orders.append(
                {
                    "datetime": order.start_time,
                    "instrument": order.stock_id,
                    "side": "BUY" if order.direction == Order.BUY else "SELL",
                    "requested_amount": float(order.amount),
                    "deal_amount": float(order.deal_amount),
                    "factor": float(order.factor),
                    "price": float(price),
                    "trade_value": float(value),
                    "cost_amount": float(cost),
                }
            )
