"""Project-specific Qlib strategies used by the grouped backtest.

The strategy below deliberately subclasses Qlib's TopkDropoutStrategy rather
than reproducing execution outside Qlib.  It only adds an explicit forced
liquidation at the final labelled exit date, so that the final close cost is
included in Qlib's portfolio report.
"""

from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
from qlib.backtest.decision import Order, TradeDecisionWO


class TopkDropoutLiquidateStrategy(TopkDropoutStrategy):
    """Qlib Top-K strategy with an explicit final full liquidation."""

    def generate_trade_decision(self, execute_result=None):
        step = self.trade_calendar.get_trade_step()
        if step == self.trade_calendar.get_trade_len() - 1:
            start_time, end_time = self.trade_calendar.get_step_time(step)
            orders = []
            for stock_id in self.trade_position.get_stock_list():
                amount = self.trade_position.get_stock_amount(stock_id)
                if amount > 0 and self.trade_exchange.is_stock_tradable(
                    stock_id=stock_id, start_time=start_time, end_time=end_time
                ):
                    orders.append(
                        Order(
                            stock_id=stock_id,
                            amount=amount,
                            start_time=start_time,
                            end_time=end_time,
                            direction=Order.SELL,
                        )
                    )
            return TradeDecisionWO(orders, self)
        return super().generate_trade_decision(execute_result)
