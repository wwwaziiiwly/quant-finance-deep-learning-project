"""Analyze all expanded Qlib accounts without selecting models by their Test returns."""
from pathlib import Path
import argparse
import base64
import hashlib
import html
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from refreshed_inputs import DATASETS,MODEL_SPECS

LABELS={'cn_daily':'A股日频','us_daily':'美股日频','crypto_daily':'加密货币日频',
        'cn_hourly':'A股小时输入','us_hourly':'美股小时输入','crypto_4h':'加密货币4小时输入'}
COMMIT='cf59472ef964c37cd6e6c6d3f944b3a3d9f2fd98'


def bootstrap(a,b,elapsed,block,seed):
    x=np.log1p(a)-np.log1p(b);n=len(x);rng=np.random.default_rng(seed)
    starts=rng.integers(0,n,size=(5000,int(np.ceil(n/block))))
    idx=((starts[:,:,None]+np.arange(block))%n).reshape(5000,-1)[:,:n]
    means=x[idx].mean(axis=1)
    annual=n*365.25/elapsed
    lo,hi=np.expm1(np.quantile(means,[.025,.975])*annual)
    p=(1+np.sum(means-x.mean()>=x.mean()))/5001
    return float(lo),float(hi),float(p)


def table(frame,columns=None):
    display=frame[columns].copy() if columns else frame.copy()
    percent={'cumulative_return','annualized_return','annualized_volatility','max_drawdown','benchmark_return',
        'relative_annual_return','zero_cost_return','double_cost_return','terminal_fraction','cash_only_terminal_stress_return'}
    for c in display:
        if c in percent:display[c]=display[c].map(lambda x:f'{x:.2%}' if pd.notna(x) else 'n.a.')
        elif pd.api.types.is_float_dtype(display[c]):display[c]=display[c].map(lambda x:f'{x:,.3f}' if pd.notna(x) else 'n.a.')
    return display.to_html(index=False,escape=True,border=0)


def analyze(results,output,code_source=None):
    results=Path(results);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    metrics=[];returns=[];coverage=[];fingerprints=[]
    for dataset in DATASETS:
        root=results/dataset
        if not (root/'audit/run_environment.json').exists():raise RuntimeError(dataset+' has not completed')
        m=pd.read_csv(root/'portfolio_metrics_all.csv');assert len(m)==38
        metrics.append(m);returns.append(pd.read_csv(root/'period_returns_all.csv'))
        coverage.append(pd.read_csv(root/'input_audit.csv'))
        fingerprints.append(pd.read_csv(root/'audit/input_fingerprints.csv'))
    m=pd.concat(metrics,ignore_index=True);r=pd.concat(returns,ignore_index=True)
    r.datetime=pd.to_datetime(r.datetime)
    cov=pd.concat(coverage,ignore_index=True);fp=pd.concat(fingerprints,ignore_index=True)
    assert len(m)==228 and len(fp)==30
    assert m.minimum_cash.min()>=-.01
    assert m.account_nav_reconciled.all() and m.cost_reconciled.all()
    assert m.period_return_product_reconciled.all()
    assert m.max_reference_bar_participation.max()<=.100001
    assert m.max_lagged_volume_participation.max()<=.100001
    assert cov.min_cross_section.ge(100).all()
    main=m.loc[m.cost_multiplier.eq(1)&(m.group.eq(5)|m.model.eq('EW'))].copy()
    detailed=[]
    for i,row in main.iterrows():
        item=row.to_dict();dataset=row.dataset
        baseline=main.loc[main.dataset.eq(dataset)&main.model.eq('EW')].iloc[0]
        item['benchmark_return']=baseline.cumulative_return
        item['relative_annual_return']=(row.final_account/baseline.final_account)**(365.25/row.elapsed_days)-1
        item['terminal_fraction']=row.terminal_stock_value/row.final_account
        item['cash_only_terminal_stress_return']=(row.final_account-row.terminal_stock_value)/row.initial_account-1
        for multiplier,label in [(0,'zero_cost_return'),(2,'double_cost_return')]:
            other=m.loc[m.dataset.eq(dataset)&m.model.eq(row.model)&m.group.eq(row.group)&m.cost_multiplier.eq(multiplier)]
            assert len(other)==1;item[label]=float(other.cumulative_return.iloc[0])
        relevant=r.loc[r.dataset.eq(dataset)&r.cost_multiplier.eq(1)]
        a=relevant.loc[relevant.model.eq(row.model)&relevant.group.eq(row.group)].sort_values('datetime')
        b=relevant.loc[relevant.model.eq('EW')].sort_values('datetime')
        assert np.array_equal(a.datetime,b.datetime)
        diff=a.net_return.to_numpy()-b.net_return.to_numpy()
        item['information_ratio']=float(diff.mean()/diff.std(ddof=1)*np.sqrt(row.periods_per_year)) if diff.std(ddof=1)>0 else np.nan
        if row.model!='EW':
            for block in [5,10]:
                lo,hi,p=bootstrap(a.net_return.to_numpy(),b.net_return.to_numpy(),row.elapsed_days,block,20261223+i+block)
                item[f'block{block}_relative_cagr_ci_low']=lo
                item[f'block{block}_relative_cagr_ci_high']=hi
                item[f'block{block}_p']=p
        detailed.append(item)
    main=pd.DataFrame(detailed)
    ix=main.index[main.model.ne('EW')];p=main.loc[ix,'block5_p'].to_numpy()
    order=np.argsort(p);adj=np.empty(len(p));adj[order]=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    main.loc[ix,'fdr_q']=np.minimum(adj,1.)
    main['market_frequency']=main.dataset.map(LABELS)
    main['conclusion']='等权基线'
    for i,row in main.loc[main.model.ne('EW')].iterrows():
        if row.terminal_stock_count>0:note='有期末残留持仓，损益未全部兑现'
        elif row.relative_annual_return<=0:note='未跑赢同成本等权基线'
        elif row.fdr_q>.05:note='领先基线，但统计证据不足'
        else:note='本测试期领先且通过BH-FDR，仍需外样本检验'
        main.loc[i,'conclusion']=note
    main.to_csv(output/'五分组金融指标完整对比.csv',index=False,encoding='utf-8-sig')
    m.to_csv(output/'全部228账户指标.csv',index=False,encoding='utf-8-sig')
    cov.to_csv(output/'共同样本覆盖.csv',index=False,encoding='utf-8-sig')
    fp.to_csv(output/'预测输入指纹.csv',index=False,encoding='utf-8-sig')
    (output/'figures').mkdir(exist_ok=True)
    images=[]
    colors={'EW':'#202020','Chronos_ZS':'#0e7490','Chronos_FT':'#0284c7','TimesNet':'#b45309','iTransformer':'#7c3aed','LSTM':'#be123c'}
    for dataset in DATASETS:
        fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True,gridspec_kw={'height_ratios':[3,1]})
        for model in ['EW']+list(MODEL_SPECS):
            a=r.loc[r.dataset.eq(dataset)&r.model.eq(model)&r.cost_multiplier.eq(1)&r.group.eq(0 if model=='EW' else 5)].sort_values('datetime')
            dates=pd.DatetimeIndex(a.datetime);nav=np.r_[1.,a.nav]
            dates=dates.insert(0,pd.Timestamp(main.loc[main.dataset.eq(dataset),'test_start'].iloc[0]).tz_convert(None).normalize())
            draw=nav/np.maximum.accumulate(nav)-1
            axes[0].plot(dates,nav,label=model,color=colors[model],lw=1.5)
            axes[1].plot(dates,draw,color=colors[model],lw=1)
        axes[0].set_title(dataset+' / Qlib net NAV / 10% capacity');axes[0].legend(ncol=3,fontsize=9)
        axes[0].set_ylabel('Net NAV');axes[1].set_ylabel('Drawdown')
        for ax in axes:ax.grid(alpha=.2)
        fig.tight_layout();path=output/'figures'/(dataset+'.png');fig.savefig(path,dpi=150);plt.close(fig)
        images.append('<img alt="'+dataset+' net NAV and drawdown" src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">')
    only=main.loc[main.model.ne('EW')]
    summary={'github_commit':COMMIT,'qlib_accounts':228,'model_q5_cases':30,'baseline_cases':6,
        'positive_net_return':int(only.cumulative_return.gt(0).sum()),
        'beat_matched_baseline':int(only.relative_annual_return.gt(0).sum()),
        'fdr_positive':int((only.relative_annual_return.gt(0)&only.fdr_q.le(.05)).sum()),
        'terminal_residual_cases':int(only.terminal_stock_count.gt(0).sum()),
        'minimum_cash':float(m.minimum_cash.min()),'all_nav_cost_checks_passed':True,
        'cross_sections_at_least100':True,'nan_future_labels_kept':62,
        'frozen_scores_used':True,'model_retraining_performed':False,'github_upload_performed':False}
    (output/'audit').mkdir(exist_ok=True)
    (output/'audit/validation_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    (output/'workbook_data.json').write_text(main.to_json(orient='records',force_ascii=False),encoding='utf-8')
    cols=['market_frequency','model','cumulative_return','annualized_return','sharpe_rf0','max_drawdown','annualized_volatility','relative_annual_return','fdr_q','terminal_fraction','conclusion']
    columns={'market_frequency':'数据集','model':'模型','cumulative_return':'净累计收益','annualized_return':'净年化收益',
      'sharpe_rf0':'夏普(RF=0)','max_drawdown':'最大回撤','annualized_volatility':'年化波动','relative_annual_return':'相对基线年化',
      'fdr_q':'BH-FDR q','terminal_fraction':'期末股票市值占比','conclusion':'判断'}
    show=table(main,cols)
    for a,b in columns.items():show=show.replace('<th>'+a+'</th>','<th>'+b+'</th>')
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>扩容数据五分组回测</title>
<style>body{{font:15px/1.65 -apple-system,BlinkMacSystemFont,sans-serif;max-width:1500px;margin:36px auto;padding:0 24px;color:#172033}}h1{{font-size:28px}}h2{{margin-top:32px}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:8px;border-bottom:1px solid #dbe1ea;text-align:right}}th{{background:#eef2f6}}td:first-child,td:nth-child(2){{text-align:left}}img{{width:100%;max-width:1100px}}.scroll{{overflow-x:auto}}.note{{background:#f2f5fa;padding:16px;border-left:4px solid #345b85}}</style>
<h1>扩容数据五分组 Qlib 回测</h1><p>源版本：<a href="https://github.com/wwwaziiiwly/quant-finance-deep-learning-project/commit/{COMMIT}">{COMMIT[:7]}</a>。五种冻结预测分别建仓，对照同成本、同容量的全体等权基线。</p>
<div class="note">实际执行228个Qlib账户。主表为30个Q5组合及6个基线。30个模型组合中，{summary['positive_net_return']}个净收益为正，{summary['beat_matched_baseline']}个跑赢匹配基线，{summary['fdr_positive']}个通过5% BH-FDR正向检验。{summary['terminal_residual_cases']}个组合有期末残留持仓，不能把全部账面收益称作已实现收益。</div>
<h2>金融指标对比</h2><div class="scroll">{show}</div>
<h2>数据覆盖与分组数量</h2><div class="scroll">{table(cov)}</div>
<p>所有交易时点的共同横截面都至少100个标的。日频实际按193—200、200、164—182个标的分五组，Q5约39—40、40、33—37个；三套高频输入均为100个，Q5为20个。没有在200个预测中事后挑选100个以提高业绩。高频输入的trade标签是日级非重叠持有期，不是逐小时调仓。</p>
<h2>账户净值与回撤</h2>{''.join(images)}
<h2>成本与剩余持仓压力测试</h2><div class="scroll">{table(main,['market_frequency','model','zero_cost_return','cumulative_return','double_cost_return','terminal_stock_count','terminal_fraction','cash_only_terminal_stress_return'])}</div>
<p>现金终值压力收益将期末股票市值全部归零，是极端敏感性情景，不是假定已经平仓的实际收益。</p>
<h2>执行与统计口径</h2><p>每账户初始1000万本币，目标等权风险仓位99.5%，保留0.5%现金缓冲。A股买5bps、卖10bps，最低5元；美股买卖各5bps；币市买卖各10bps。另实际运行零成本和双倍成本账户。A股100股、美股整股、币市可分数持仓。A股日频以复权因子转换原始手数，并修正Qlib近似取整可能引发的微小现金透支。</p>
<p>开盘成交量同时受本次源K线量和上一源交易日首根K线量的10%约束。后者在下单前已知，前者仅用于限制成交，不参与信号选股。缺失或停牌时成交量为零，只用最后已知价格估值，不用未来价格回填。62条未来标签缺失的记录保留在可用预测中，不按未来行情是否存在筛股。</p>
<p>收益与费用直接来自Qlib账户并对账。夏普无风险利率为0，最大回撤含初始净值1，年化按实际经过天数。相对年化为净值比的几何年化。配对循环区块Bootstrap用5000次抽样、区块5，另保留区块10结果；固定随机种子，在30个模型测试间作BH-FDR校正。主表完整展示所有模型，不按测试期表现改分数方向。</p>
<h2>交易价值的适用范围</h2><p>这是K线近似的历史模拟，未接入券商实盘。固定样本、免费源的退市可得性、复权口径、完整盘口冲击和涨跌停限制仍影响可实现收益。A股小时输入缺少原始复权因子，美股沿用供应商发布口径。A股成本采用统一情景，未逐日重建历史税费变动。期末停牌或退市资产的最后已知估值可能高于可回收金额。统计显著性也不能证明未来盈利，应结合区块10检验、残值压力、独立样本和更真实的执行模型判断。</p>
<p>本次直接使用仓库的最新Test预测，没有重新训练模型。原始预测指纹、共同样本、逐笔委托成交、逐期持仓与账户报告随完整包交付。</p></html>'''
    (output/'五分组扩容回测报告.html').write_text(body,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return main,summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();analyze(a.results,a.output)
