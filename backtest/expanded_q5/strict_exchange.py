"""Strict raw-share floors for factor-adjusted A-share orders."""
import math
from qlib.backtest.exchange import Exchange
from qlib.backtest.decision import Order


class StrictLotExchange(Exchange):
    def round_amount_by_trade_unit(self,deal_amount,factor=None,stock_id=None,start_time=None,end_time=None):
        if self.trade_unit is None:return deal_amount
        if factor is None:factor=self.get_factor(stock_id,start_time,end_time)
        return max(0.,math.floor(deal_amount*factor/self.trade_unit+1e-12)*self.trade_unit/factor)

    def _calc_trade_info_by_order(self,order,position,dealt_order_amount):
        price,value,cost=super()._calc_trade_info_by_order(order,position,dealt_order_amount)
        if position is not None and order.direction==Order.BUY and value+cost>position.get_cash()+1e-8:
            # Reject the last whole raw lot rather than allowing a rounding overdraft.
            unit=self.trade_unit/order.factor if self.trade_unit else order.deal_amount
            order.deal_amount=max(0.,order.deal_amount-unit)
            value=order.deal_amount*price
            cost=max(value*self.open_cost,self.min_cost) if value>1e-5 else 0.
        return price,value,cost


def exchange_kwargs(kwargs,dataset,start,end):
    if dataset!='cn_daily':return kwargs
    return {'exchange':StrictLotExchange(start_time=start,end_time=end,**kwargs)}
