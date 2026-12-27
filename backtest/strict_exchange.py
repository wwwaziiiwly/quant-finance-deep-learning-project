"""Reject fills without observed volume; apply strict A-share lot rounding."""

import math
import numpy as np
from qlib.backtest.exchange import Exchange
from qlib.backtest.decision import Order


class ObservedVolumeExchange(Exchange):
    """Clip zero-volume executions without using realized volume to plan orders.

    The capped scenario already clips by current realized bar volume through
    Qlib's volume_threshold. This adds the same zero-volume execution rule to
    the uncapped reference, leaving its target weights and order generation
    unchanged. Zero volume is checked only when executing the order.
    """

    def _clip_amount_by_volume(self, order, dealt_order_amount):
        if self.volume_threshold is None:
            volume = self.get_volume(order.stock_id, order.start_time, order.end_time)
            if volume is None or not np.isfinite(volume) or volume <= 0:
                order.deal_amount = 0.0
                return 0.0
        return super()._clip_amount_by_volume(order, dealt_order_amount)


class StrictLotExchange(ObservedVolumeExchange):
    def round_amount_by_trade_unit(
        self, deal_amount, factor=None, stock_id=None, start_time=None, end_time=None
    ):
        if self.trade_unit is None:
            return deal_amount
        if factor is None:
            factor = self.get_factor(stock_id, start_time, end_time)
        return max(
            0.0,
            math.floor(deal_amount * factor / self.trade_unit + 1e-12) * self.trade_unit / factor,
        )

    def _calc_trade_info_by_order(self, order, position, dealt_order_amount):
        price, value, cost = super()._calc_trade_info_by_order(order, position, dealt_order_amount)
        if (
            position is not None
            and order.direction == Order.BUY
            and value + cost > position.get_cash() + 1e-8
        ):
            # Reject the last whole raw lot rather than allowing a rounding overdraft.
            unit = self.trade_unit / order.factor if self.trade_unit else order.deal_amount
            order.deal_amount = max(0.0, order.deal_amount - unit)
            value = order.deal_amount * price
            cost = max(value * self.open_cost, self.min_cost) if value > 1e-5 else 0.0
        return price, value, cost


def exchange_kwargs(kwargs, dataset, start, end):
    exchange_cls = StrictLotExchange if dataset == "cn_daily" else ObservedVolumeExchange
    return {"exchange": exchange_cls(start_time=start, end_time=end, **kwargs)}
