"""Execute Q1--Q10 and matched-cost benchmarks, then audit the cash accounts.

No model is re-trained and no score, sample split or test label is changed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import warnings
import numpy as np
import pandas as pd
import qlib
from qlib.backtest import backtest
from qlib.constant import REG_CN
from run_group_backtest import DATASETS, MODEL_SPECS, KEYS, load_common_panel, _assign_groups
from run_qlib_group_backtest import _prepare_dataset_quotes, _import_project_data, EXECUTION_BY_DATASET, INITIAL_ACCOUNT, _utc_day
from qlib_equal_weight import ScheduledEqualWeightStrategy


def metrics_from_returns(returns, elapsed_days):
    r = np.asarray(returns, dtype=float)
    assert len(r) > 1 and np.isfinite(r).all() and (r > -1).all()
    nav = np.cumprod(1+r)
    peak = np.maximum.accumulate(np.r_[1.,nav])[1:]
    annual_factor = len(r)*365.25/elapsed_days
    std = r.std(ddof=1)
    cagr = nav[-1]**(365.25/elapsed_days)-1
    mdd = (nav/peak-1).min()
    downside = np.sqrt(np.mean(np.minimum(r,0)**2))
    return {'observations':len(r),'periods_per_year':annual_factor,'elapsed_days':elapsed_days,
            'cumulative_return':nav[-1]-1,'annualized_return':cagr,
            'annualized_volatility':std*np.sqrt(annual_factor),
            'sharpe_rf0':r.mean()/std*np.sqrt(annual_factor) if std>0 else np.nan,
            'sortino_rf0':r.mean()/downside*np.sqrt(annual_factor) if downside>0 else np.nan,
            'max_drawdown':mdd,'calmar':cagr/abs(mdd) if mdd<0 else np.nan,
            'win_rate':np.mean(r>0),'best_period':r.max(),'worst_period':r.min()}


def plans_from_frame(frame, code_map):
    plans = {}
    for entry, rows in frame.groupby('entry_time',sort=True):
        dates = rows[['signal_time','entry_time','exit_time']].drop_duplicates()
        assert len(dates)==1 and (rows.signal_time < rows.entry_time).all()
        assert rows.instrument.is_unique
        weights = {code_map[x]:1/len(rows) for x in sorted(rows.instrument)}
        day = pd.Timestamp(entry).tz_convert('UTC').tz_localize(None).normalize()
        assert day not in plans
        plans[day] = {'weights':weights,'signal_time':rows.signal_time.iloc[0], 'entry_time':entry}
    return plans


def execution_metadata(root, dataset, quotes, calendar, code_map, provider):
    market=_import_project_data(root).load_market(dataset)
    market['date']=_utc_day(market.start)
    daily=market.sort_values('start').groupby(['date','instrument'],as_index=False).first()
    raw=daily[['date','instrument','open','volume']].rename(columns={'open':'raw_open','volume':'raw_volume'})
    metadata=quotes.merge(raw,on=['date','instrument'],how='left').sort_values(['instrument','date'])
    metadata[['raw_open','raw_volume']]=metadata.groupby('instrument')[['raw_open','raw_volume']].ffill().bfill()
    metadata['factor']=metadata.price/metadata.raw_open if dataset=='cn_daily' else 1.
    metadata['adjusted_volume']=metadata.raw_volume/metadata.factor
    metadata['lagged_adjusted_volume']=metadata.groupby('instrument').adjusted_volume.shift(1)
    for instrument,code in code_map.items():
        rows=metadata[metadata.instrument.eq(instrument)].set_index('date').reindex(calendar)
        assert np.isfinite(rows.factor).all() and rows.factor.gt(0).all()
        folder=provider/'features'/code.lower()
        np.r_[0.,rows.factor].astype('<f4').tofile(folder/'factor.day.bin')
        np.r_[0.,rows.raw_volume/rows.factor].astype('<f4').tofile(folder/'volume.day.bin')
    return metadata.set_index(['date','instrument'])


def run_portfolio(data, schedule, calendar, code_map, setting, model, group, multiplier, destination, targets, metadata, benchmark=None, volume_cap=None):
    first_entry = schedule.entry_date.min()
    final_exit = schedule.exit_date.max()
    strategy = ScheduledEqualWeightStrategy(targets, final_exit)
    portfolio, indicators = backtest(
        start_time=first_entry, end_time=final_exit, strategy=strategy,
        executor={'class':'SimulatorExecutor','module_path':'qlib.backtest.executor',
                  'kwargs':{'time_per_step':'day','generate_portfolio_metrics':True}},
        benchmark=benchmark if benchmark is not None else pd.Series(0.,index=calendar), account=INITIAL_ACCOUNT,
        exchange_kwargs={'freq':'day','codes':sorted(code_map.values()),'deal_price':'open',
                         'open_cost':setting['open_cost']*multiplier,
                         'close_cost':setting['close_cost']*multiplier,
                         'min_cost':setting['min_cost']*multiplier,
                         'trade_unit':setting['trade_unit'],'limit_threshold':setting['limit_threshold'],
                         'volume_threshold':None if volume_cap is None else {
                             'all':('cum',f'Ref($volume,1) * {volume_cap}'),
                             'buy':('cum',f'$volume * {volume_cap}'),
                             'sell':('cum',f'$volume * {volume_cap}')
                         }},
    )
    report, positions = portfolio['1day']
    report = report.sort_index().copy()
    report.index.name = 'datetime'
    report['net_return'] = report['return']-report['cost']
    report['nav'] = report['account']/INITIAL_ACCOUNT
    np.testing.assert_allclose((1+report.net_return).cumprod(),report.nav,atol=1e-10)
    assert (report.cash >= -0.01).all(), f'A portfolio borrowed cash: {report.cash.min()}'
    last_position = positions[max(positions)]
    if volume_cap is None:
        assert not last_position.get_stock_list(), 'Terminal liquidation failed'
    key=f'{model}_{data.dataset.iloc[0]}_{group}_cost{multiplier:g}'
    report.to_csv(destination/'reports'/f'{key}.csv')
    reverse={v:k for k,v in code_map.items()}
    trades=pd.DataFrame(strategy.orders)
    trades['instrument']=trades.instrument.map(reverse)
    trades['raw_equivalent_amount']=trades.deal_amount*trades.factor
    trades['raw_equivalent_price']=trades.price/trades.factor
    refs=[metadata.loc[(pd.Timestamp(row.datetime).normalize(),row.instrument)] for row in trades.itertuples()]
    trades['reference_bar_volume']=[r.raw_volume for r in refs]
    trades['reference_bar_turnover']=[r.raw_volume*r.raw_open for r in refs]
    trades['notional_participation']=trades.trade_value/trades.reference_bar_turnover
    trades['lagged_adjusted_volume']=[r.lagged_adjusted_volume for r in refs]
    trades['lagged_volume_participation']=trades.deal_amount/trades.lagged_adjusted_volume
    if volume_cap is not None:
        assert trades.lagged_volume_participation.max() <= volume_cap+1e-6
        assert trades.notional_participation.max() <= volume_cap+1e-6
    for row in trades[trades.side.eq('BUY') & trades.deal_amount.gt(0)].itertuples():
        plan=targets[pd.Timestamp(row.datetime).normalize()]
        assert code_map[row.instrument] in plan['weights'], 'A buy was outside the current target group'
    trades.to_csv(destination/'trades'/f'{key}.csv',index=False)
    actual=[]
    max_weight_deviation=0.
    max_outside_exposure=0.
    for time, pos in positions.items():
        account=pos.calculate_value()
        date=pd.Timestamp(time).normalize()
        if date in targets and date != pd.Timestamp(final_exit):
            expected=targets[date]['weights']
            if volume_cap is None:
                assert set(pos.get_stock_list()).issubset(expected), 'A holding was outside the selected group'
            outside=sum(pos.get_stock_amount(code)*pos.get_stock_price(code)/account
                        for code in pos.get_stock_list() if code not in expected)
            max_outside_exposure=max(max_outside_exposure,outside)
        for code in pos.get_stock_list():
            amount=pos.get_stock_amount(code)
            price=pos.get_stock_price(code)
            assert amount>0, 'Short position in a long-only portfolio'
            if date in targets and date != pd.Timestamp(final_exit):
                max_weight_deviation=max(max_weight_deviation,abs(amount*price/account-expected.get(code,0)))
            actual.append({'datetime':time,'instrument':reverse[code], 'amount':amount,'price':price,
                           'market_value':amount*price,'weight':amount*price/account,
                           'cash':pos.get_cash(),'account_value':account})
        if not pos.get_stock_list():
            actual.append({'datetime':time,'instrument':'CASH','amount':0,'price':np.nan,
                           'market_value':0,'weight':0,'cash':pos.get_cash(),'account_value':account})
    actual=pd.DataFrame(actual)
    actual.to_csv(destination/'positions'/f'{key}.csv',index=False)
    assert len(strategy.decisions)==len(schedule)+1
    np.testing.assert_allclose(trades.cost_amount.sum(), report.total_cost.iloc[-1],atol=1e-5)
    exits=pd.DatetimeIndex(schedule.exit_date)
    nav=report.loc[exits,'nav']
    economic=nav.pct_change()
    economic.iloc[0]=nav.iloc[0]-1
    elapsed=(schedule.exit_time.max()-schedule.entry_time.min()).total_seconds()/86400
    stats=metrics_from_returns(economic.to_numpy(),elapsed)
    good=trades[trades.deal_amount>0]
    stats.update({'model':model,'dataset':data.dataset.iloc[0],'group':group,'cost_multiplier':multiplier,
                  'test_start':str(schedule.entry_time.min()),'test_end':str(schedule.exit_time.max()),
                  'market':setting['market'],'currency':setting['currency'],
                  'initial_account':INITIAL_ACCOUNT,'final_account':float(report.account.iloc[-1]),
                  'total_cost_amount':float(trades.cost_amount.sum()),
                  'cost_as_initial_capital':float(trades.cost_amount.sum()/INITIAL_ACCOUNT),
                  'average_turnover':float(report.turnover.sum()/len(schedule)),
                  'annualized_turnover':float(report.turnover.sum()*365.25/elapsed),
                  'executed_orders':len(good),'unfilled_orders':int((trades.deal_amount<=0).sum()),
                  'average_holdings':float(actual[actual.instrument!='CASH'].groupby('datetime').size().mean()),
                  'minimum_cash':float(report.cash.min()), 'terminal_stock_count':len(last_position.get_stock_list()),
                  'terminal_stock_value':last_position.calculate_stock_value(),
                  'max_outside_target_exposure':max_outside_exposure,
                  'partially_filled_orders':int(((trades.deal_amount>0)&(trades.deal_amount<trades.requested_amount-1e-5)).sum()),
                  'open_cost_bps':setting['open_cost']*multiplier*10000,
                  'close_cost_bps':setting['close_cost']*multiplier*10000,
                  'account_nav_reconciled':True, 'cost_reconciled':True,
                  'max_target_weight_deviation':max_weight_deviation,
                  'orders_above_10pct_bar_volume':int((good.notional_participation>.100001).sum()),
                  'max_reference_bar_participation':float(good.notional_participation.max()),
                  'max_lagged_volume_participation':float(good.lagged_volume_participation.max()),
                  'period_return_product_reconciled':bool(np.isclose(np.prod(1+economic),nav.iloc[-1]))})
    frame=pd.DataFrame({'datetime':exits,'net_return':economic.to_numpy(),'nav':nav.to_numpy()})
    frame['model']=model; frame['dataset']=stats['dataset']; frame['group']=group; frame['cost_multiplier']=multiplier
    frame.to_csv(destination/'returns'/f'{key}.csv',index=False)
    return stats, frame, report


def run(project_root, output, datasets=None, volume_cap=None, q10_only=False):
    root=Path(project_root).resolve(); output=Path(output).resolve()
    for folder in ('reports','positions','trades','returns','qlib_provider','audit'):
        (output/folder).mkdir(parents=True,exist_ok=True)
    selected=datasets or DATASETS
    fingerprints=[]
    for model,(folder,filename) in MODEL_SPECS.items():
        for dataset in selected:
            p=root/folder/dataset/filename
            raw=p.read_bytes()
            original=pd.read_parquet(p)
            assert set(original['split'])=={'test'}
            fingerprints.append({'model':model,'dataset':dataset,'path':str(p.relative_to(root)),
                                 'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()})
    panel,audit=load_common_panel(root,datasets=selected)
    assert (panel.signal_time < panel.entry_time).all()
    assert (panel.entry_time < panel.exit_time).all()
    assert not panel.duplicated(KEYS).any()
    assert audit.overlapping_holds.eq(0).all() and audit.gaps_between_holds.eq(0).all()
    panel.to_parquet(output/'common_test_panel.parquet',index=False)
    audit.to_csv(output/'input_audit.csv',index=False)
    pd.DataFrame(fingerprints).to_csv(output/'audit/input_fingerprints.csv',index=False)
    all_stats=[]; all_returns=[]; assignments=[]
    for dataset in selected:
        data=panel[panel.dataset.eq(dataset)].copy()
        provider=output/'qlib_provider'/dataset
        schedule,calendar,quotes,code_map=_prepare_dataset_quotes(root,dataset,data,provider)
        setting=EXECUTION_BY_DATASET[dataset]
        metadata=execution_metadata(root,dataset,quotes,calendar,code_map,provider)
        qlib.init(provider_uri=str(provider),region=REG_CN,kernels=1,clear_mem_cache=True,
                  logging_level='ERROR')
        all_targets=plans_from_frame(data,code_map)
        group_targets={}
        for model in MODEL_SPECS:
            frame=data[KEYS+[f'score_{model}']].rename(columns={f'score_{model}':'score'})
            assigned=_assign_groups(frame,10)
            assigned['model']=model
            assignments.append(assigned)
            for group in range(1,11):
                group_targets[model,group]=plans_from_frame(assigned[assigned.group.eq(group)],code_map)
        # All ten groups use real Qlib accounts at base cost. Stress tests focus on Q10.
        for multiplier in (1.,0.,2.):
            benchmark_report=None
            jobs=[('EW',0,all_targets)]
            jobs += [(model,group,group_targets[model,group]) for model in MODEL_SPECS
                     for group in (range(1,11) if multiplier==1 and not q10_only else (10,))]
            for model,group,targets in jobs:
                stats,returns,report=run_portfolio(data,schedule,calendar,code_map,setting,model,group,
                                                  multiplier,output,targets,metadata,
                                                  None if benchmark_report is None else benchmark_report.net_return,
                                                  volume_cap=volume_cap)
                if model=='EW':
                    benchmark_report=report
                all_stats.append(stats);all_returns.append(returns)
                print(f"COMPLETE {dataset} {model} Q{group} cost={multiplier:g} "
                      f"return={stats['cumulative_return']:.4f} sharpe={stats['sharpe_rf0']:.3f}",flush=True)
                pd.DataFrame(all_stats).to_csv(output/'portfolio_metrics_all.csv',index=False)
    metrics=pd.DataFrame(all_stats)
    metrics.query('model!="EW" and group==10 and cost_multiplier==1').to_csv(output/'qlib_portfolio_metrics.csv',index=False)
    returns=pd.concat(all_returns,ignore_index=True)
    pd.concat(assignments,ignore_index=True).to_csv(output/'audit/group_assignments.csv',index=False)
    returns.to_csv(output/'period_returns_all.csv',index=False)
    environment={'python':platform.python_version(),'qlib':qlib.__version__,'numpy':np.__version__,
                 'pandas':pd.__version__,'groups':10,'initial_account':INITIAL_ACCOUNT,
                 'execution':'market-on-open equal-weight targets, daily open-to-open accounting',
                 'risk_degree':0.995,'cash_buffer':0.005,
                 'cost_multipliers':[0,1,2],'risk_free_rate':0,
                 'volume_constraints':volume_cap,'market_impact':False,'limit_threshold':None,
                 'volume_cap_basis':'minimum of 10% prior-record known bar volume and 10% realized execution-bar volume; the latter only caps fills',
                 'provider_volume':'source bar volume, converted to adjusted units; no participation cap',
                 'cn_daily_lot_factor':'adj_open / raw_open; Qlib rounds in raw-share units',
                 'intraday_lot_factor':'one; no raw/adjusted factor was supplied for intraday inputs',
                 'intraday_test':'2024-11 to 2024-12; trade labels aggregate daily holding periods',
                 'daily_test':'2025-01 to 2025-12'}
    (output/'audit/run_environment.json').write_text(json.dumps(environment,ensure_ascii=False,indent=2))
    assert len(metrics)==len(selected) * (12 if q10_only else 39)
    print('ALL PORTFOLIOS COMPLETED: '+str(len(metrics)),flush=True)
    return metrics,returns


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--datasets',nargs='+',choices=DATASETS)
    parser.add_argument('--volume-cap',type=float)
    parser.add_argument('--q10-only',action='store_true')
    args=parser.parse_args()
    if args.volume_cap is not None and not 0 < args.volume_cap <= 1:
        parser.error('--volume-cap must be in (0,1]')
    warnings.filterwarnings('ignore',category=FutureWarning)
    run(args.project_root,args.output,args.datasets,volume_cap=args.volume_cap,q10_only=args.q10_only)
