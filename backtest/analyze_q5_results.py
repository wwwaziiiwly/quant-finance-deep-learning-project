from pathlib import Path
import base64
import argparse
import hashlib
import html
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent.parent
parser=argparse.ArgumentParser(description='Analyze completed Qlib Q5 results')
parser.add_argument('--project-root',type=Path,default=ROOT/'work/repository' if (ROOT/'work/repository').is_dir() else ROOT)
parser.add_argument('--results',type=Path,default=ROOT/'outputs/Q5完整回测')
args=parser.parse_args()
REPO=args.project_root.resolve()
OUT=args.results.resolve()
DATASETS=['cn_daily','us_daily','crypto_daily','cn_hourly','us_hourly','crypto_4h']
MODELS=['Chronos','TimesNet','iTransformer']
NAMES={'cn_daily':'A股日频','us_daily':'美股日频','crypto_daily':'加密货币日频',
       'cn_hourly':'A股小时输入','us_hourly':'美股小时输入','crypto_4h':'加密4小时输入'}
COLORS={'Chronos':'#336B87','TimesNet':'#CB8052','iTransformer':'#65866A','EW':'#64676B'}


def bootstrap(x, annual_factor, seed, block=5, draws=5000):
    x=np.asarray(x,float); rng=np.random.default_rng(seed); n=len(x)
    starts=rng.integers(0,n,size=(draws,int(np.ceil(n/block))))
    indices=(starts[:,:,None]+np.arange(block)[None,None,:])%n
    samples=x[indices.reshape(draws,-1)[:,:n]].mean(axis=1)
    lo,hi=np.quantile(np.expm1(samples*annual_factor),[.025,.975])
    null=samples-x.mean()
    p=(1+np.count_nonzero(null>=x.mean()))/(draws+1)
    return lo,hi,p


metrics=pd.read_csv(OUT/'portfolio_metrics_all.csv')
returns=pd.read_csv(OUT/'period_returns_all.csv',parse_dates=['datetime'])
assert len(metrics)==144 and len(metrics[['model','dataset','group','cost_multiplier']].drop_duplicates())==144
assert metrics.account_nav_reconciled.all() and metrics.cost_reconciled.all()
assert metrics.period_return_product_reconciled.all() and metrics.minimum_cash.ge(-.01).all()
assert metrics.terminal_stock_count.eq(0).all()
assert len(list((OUT/'reports').glob('*.csv')))==144
assert len(list((OUT/'trades').glob('*.csv')))==144
assert len(list((OUT/'positions').glob('*.csv')))==144
for row in pd.read_csv(OUT/'audit/input_fingerprints.csv').itertuples():
    assert hashlib.sha256((REPO/row.path).read_bytes()).hexdigest()==row.sha256

def compare_results(metrics, returns):
    rows=[]; pairs=[]
    for dataset in DATASETS:
        bench=metrics.query('dataset==@dataset and model=="EW" and cost_multiplier==1').iloc[0]
        bret=returns.query('dataset==@dataset and model=="EW" and cost_multiplier==1').sort_values('datetime')
        for model in MODELS:
            m=metrics.query('dataset==@dataset and model==@model and group==5 and cost_multiplier==1').iloc[0].to_dict()
            r=returns.query('dataset==@dataset and model==@model and group==5 and cost_multiplier==1').sort_values('datetime')
            np.testing.assert_array_equal(r.datetime.to_numpy(),bret.datetime.to_numpy())
            log_excess=np.log1p(r.net_return.to_numpy())-np.log1p(bret.net_return.to_numpy())
            excess=r.net_return.to_numpy()-bret.net_return.to_numpy()
            factor=m['periods_per_year']
            lo,hi,p=bootstrap(log_excess,factor,seed=42+len(rows))
            lo10,hi10,p10=bootstrap(log_excess,factor,seed=142+len(rows),block=10)
            m.update({'dataset_cn':NAMES[dataset], 'benchmark_cumulative_return':bench.cumulative_return,
                      'benchmark_annualized_return':bench.annualized_return,'benchmark_sharpe':bench.sharpe_rf0,
                      'benchmark_max_drawdown':bench.max_drawdown,
                      'excess_cumulative_return':m['cumulative_return']-bench.cumulative_return,
                      'relative_annual_return':np.expm1(log_excess.mean()*factor),
                      'information_ratio':excess.mean()/excess.std(ddof=1)*np.sqrt(factor),
                      'relative_annual_ci_low':lo,'relative_annual_ci_high':hi,'bootstrap_p':p,
                      'block10_ci_low':lo10,'block10_ci_high':hi10,'block10_p':p10,
                      'benchmark_final_account':bench.final_account})
            for cost,label in ((0,'zero'),(2,'double')):
                s=metrics.query('dataset==@dataset and model==@model and group==5 and cost_multiplier==@cost').iloc[0]
                b=metrics.query('dataset==@dataset and model=="EW" and cost_multiplier==@cost').iloc[0]
                m[label+'_cost_cumulative_return']=s.cumulative_return
                m[label+'_cost_sharpe']=s.sharpe_rf0
                m[label+'_cost_relative_annual_return']=((1+s.cumulative_return)/(1+b.cumulative_return))**(365.25/m['elapsed_days'])-1
            rows.append(m)
            pairs.append({'dataset':dataset,'model':model,'start':m['test_start'],'end':m['test_end'],
                          'dates':r.datetime.dt.strftime('%Y-%m-%d').tolist(),
                          'net_returns':r.net_return.tolist(),'benchmark_returns':bret.net_return.tolist()})

    summary=pd.DataFrame(rows)
    order=np.argsort(summary.bootstrap_p.to_numpy())
    sorted_p=summary.bootstrap_p.to_numpy()[order]
    q=np.minimum.accumulate((sorted_p*len(sorted_p)/np.arange(1,len(sorted_p)+1))[::-1])[::-1]
    summary['fdr_q']=np.nan
    summary.loc[order,'fdr_q']=np.minimum(q,1)
    def conclusion(row):
        if row.get('terminal_stock_count',0)>0:return '期末受限持仓，损益未全部实现'
        if row.relative_annual_return<=0:return '未跑赢同成本基准'
        if row.cumulative_return<=0:return '仅相对少亏，未获正收益'
        if row.fdr_q>=.05 or row.relative_annual_ci_low<=0:return '测试期领先，统计证据不足'
        if row.double_cost_relative_annual_return<=0 or row.double_cost_cumulative_return<=0:return '优势对成本敏感'
        if row.elapsed_days<180:return '短样本领先，待跨期验证'
        return '样本外优势，待前向验证'
    summary['conclusion']=summary.apply(conclusion,axis=1)
    return summary, pairs

reference_metrics=metrics.assign(execution_case='reference_full_fill')
reference_summary,reference_pairs=compare_results(reference_metrics,returns)
capacity_dir=OUT/'容量约束测试'
capacity_metrics=pd.read_csv(capacity_dir/'portfolio_metrics_all.csv').assign(execution_case='capacity_10pct')
capacity_returns=pd.read_csv(capacity_dir/'period_returns_all.csv',parse_dates=['datetime'])
assert len(capacity_metrics)==72
assert capacity_metrics.minimum_cash.ge(-.01).all()
assert capacity_metrics.max_lagged_volume_participation.le(.100001).all()
assert capacity_metrics.max_reference_bar_participation.le(.100001).all()
assert capacity_metrics.account_nav_reconciled.all() and capacity_metrics.cost_reconciled.all()
summary,pairs=compare_results(capacity_metrics,capacity_returns)
reference_summary.to_csv(OUT/'Q5参考无容量约束.csv',index=False,encoding='utf-8-sig')
metrics=pd.concat([reference_metrics,capacity_metrics],ignore_index=True)
returns=capacity_returns
summary.to_csv(OUT/'Q5金融指标完整对比.csv',index=False,encoding='utf-8-sig')
metrics.query('model!="EW" and group==5 and cost_multiplier==1 and execution_case=="capacity_10pct"').to_csv(OUT/'qlib_portfolio_metrics.csv',index=False)
groups=reference_metrics.query('cost_multiplier==1 and model!="EW"').copy()
groups.to_csv(OUT/'Q1-Q5分组指标.csv',index=False,encoding='utf-8-sig')
stress=capacity_metrics.copy()
stress.to_csv(OUT/'成本压力测试.csv',index=False,encoding='utf-8-sig')

figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.grid':True,'grid.alpha':.2,'figure.facecolor':'white'})
fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
for ax,dataset in zip(axes.ravel(),DATASETS):
    for model in ['EW']+MODELS:
        r=returns.query('dataset==@dataset and model==@model and cost_multiplier==1 and (group==5 or model=="EW")').sort_values('datetime')
        ax.plot(r.datetime,r.nav,label=model,color=COLORS[model],linewidth=1.7,linestyle='--' if model=='EW' else '-')
    ax.set_title(dataset);ax.set_ylabel('Net asset value');ax.tick_params(axis='x',rotation=25)
axes[0,0].legend(ncol=2,fontsize=9)
fig.savefig(figdir/'Q5净值与同成本基准.png',dpi=170);plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
for ax,dataset in zip(axes.ravel(),DATASETS):
    part=summary[summary.dataset.eq(dataset)]
    x=np.arange(4); vals=list(part.cumulative_return)+[part.benchmark_cumulative_return.iloc[0]]
    ax.bar(x,np.array(vals)*100,color=[COLORS[m] for m in MODELS+['EW']])
    ax.axhline(0,color='#444',linewidth=.7);ax.set_xticks(x,MODELS+['EW'],rotation=15)
    ax.set_title(dataset);ax.set_ylabel('Cumulative net return (%)')
fig.savefig(figdir/'Q5累计净收益对比.png',dpi=170);plt.close(fig)
fig,axes=plt.subplots(3,6,figsize=(19,9),layout='constrained')
for i,model in enumerate(MODELS):
    for j,dataset in enumerate(DATASETS):
        p=groups.query('model==@model and dataset==@dataset').sort_values('group')
        axes[i,j].bar(p.group,p.cumulative_return*100,color=COLORS[model])
        axes[i,j].axhline(0,color='#444',linewidth=.6)
        axes[i,j].set_title(f'{model}\n{dataset}',fontsize=9);axes[i,j].set_xticks(range(1,6),['Q1','Q2','Q3','Q4','Q5'])
        if j==0:axes[i,j].set_ylabel('Net return (%)')
fig.savefig(figdir/'Q1-Q5收益分层.png',dpi=170);plt.close(fig)

audit=pd.read_csv(OUT/'input_audit.csv')
environment=json.loads((OUT/'容量约束测试/audit/run_environment.json').read_text())
status={'portfolios':216,'main_q5_portfolios':18,'all_base_groups':90,'benchmark_scenarios':36,
        'net_positive':int(summary.cumulative_return.gt(0).sum()),
        'beat_matched_benchmark':int(summary.relative_annual_return.gt(0).sum()),
        'fdr_significant_positive':int(((summary.fdr_q<.05)&summary.relative_annual_ci_low.gt(0)).sum()),
        'double_cost_positive':int(summary.double_cost_cumulative_return.gt(0).sum()),
        'minimum_cash_all':float(metrics.minimum_cash.min()),
        'capacity_terminal_open_q5':int(summary.terminal_stock_count.gt(0).sum()),
        'capacity_max_lagged_volume_participation':float(summary.max_lagged_volume_participation.max()),
        'reference_net_positive':int(reference_summary.cumulative_return.gt(0).sum()),
        'reference_beat_benchmark':int(reference_summary.relative_annual_return.gt(0).sum()),
        'orders_above_10pct_bar_volume_main':int(summary.orders_above_10pct_bar_volume.sum()),
        'max_reference_bar_participation_main':float(summary.max_reference_bar_participation.max()),
        'all_input_hashes_unchanged':True,'all_account_nav_and_cost_checks_passed':True,
        'conclusions':summary.conclusion.value_counts().to_dict()}
(OUT/'audit/validation_summary.json').write_text(json.dumps(status,ensure_ascii=False,indent=2))
payload={'summary':summary.replace({np.nan:None}).to_dict('records'),
         'metrics':metrics.replace({np.nan:None}).to_dict('records'),
         'groups':groups.replace({np.nan:None}).to_dict('records'),
         'pairs':pairs,'reference_summary':reference_summary.replace({np.nan:None}).to_dict('records'),'audit':audit.to_dict('records'),'environment':environment,'status':status}
(OUT/'audit/workbook_data.json').write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False))

def table(frame,columns,labels):
    view=frame[columns].copy();view.columns=labels
    for c in view.columns:
        if pd.api.types.is_float_dtype(view[c]):
            if any(k in c for k in ['收益','回撤','波动','胜率','手续费']):view[c]=view[c].map(lambda v:f'{v:.2%}')
            else:view[c]=view[c].map(lambda v:f'{v:.3f}')
    return view.to_html(index=False,escape=True,border=0,classes='metrics')
body=table(summary,['dataset_cn','model','cumulative_return','annualized_return','sharpe_rf0','max_drawdown','benchmark_cumulative_return','conclusion'],
           ['数据集','模型','累计净收益','年化净收益','夏普 RF=0','最大回撤','同成本基准累计收益','判断'])
def image_tag(name):
    encoded=base64.b64encode((figdir/name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{encoded}" alt="{html.escape(name)}">'
html_report=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>五分组 Qlib 回测与交易价值</title>
<style>body{{font-family:system-ui,"PingFang SC",sans-serif;color:#243440;max-width:1250px;margin:36px auto;padding:0 24px;line-height:1.65}}h1,h2{{color:#233B50}}.note{{background:#edf2f5;padding:16px;border-left:4px solid #336B87}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}}th{{background:#e8edf1}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:right}}td:first-child,th:first-child{{text-align:left}}img{{width:100%;height:auto;margin:12px 0}}.scroll{{overflow:auto}}a{{color:#336B87}}</style>
<h1>五分组 Qlib 回测与交易价值</h1><p>固定预测，独立现金账户。主表采用10%成交量上限的Q5目标组合与同约束基准；全额成交Q1–Q5作为分组参考。2026年12月6日运行。</p>
<div class="note">18 个 Q5 主组合中，{status['net_positive']} 个获得正净收益，{status['beat_matched_benchmark']} 个跑赢同成本等权基准。通过 18 项检验的 FDR 校正且相对收益区间下限大于零的组合为 {status['fdr_significant_positive']} 个。历史模拟结果尚不能等同于前向实盘盈利验证。</div>
<h2>金融指标主表</h2><p>日频测试为2025年1月3日至12月31日；A股、美股小时输入为2024年11月4日至12月31日，加密4小时输入为11月2日至12月31日。日内输入的 trade 标签是日级持有区间。短样本年化仅为数学外推，不代表已经取得全年业绩。</p><div class="scroll">{body}</div>
<h2>净值与基准</h2>{image_tag('Q5净值与同成本基准.png')}
<h2>累计净收益</h2>{image_tag('Q5累计净收益对比.png')}
<h2>全额成交参考下的五分组表现</h2><p>以下分层用于预测排序研究，未施加容量限制，不等同于主表可成交收益。Q1 为最低预测分组，Q5 为最高预测分组。每一组均使用 Qlib 独立现金账户执行，所有组统一按基础成本扣费。</p>{image_tag('Q1-Q5收益分层.png')}
<h2>执行与指标口径</h2><ul><li>每个账户初始资金1,000万，按所在市场本币计价。风险仓位99.5%，预留0.5%现金以支付换仓费用。不同货币的绝对盈亏不直接合并。</li><li>使用预测规定的 entry_time/exit_time 开盘价。目标组内等权，Qlib执行订单、交易单位取整、现金约束和期末清仓尝试。主表同时限制订单不超过上一已知记录及本期实际来源K线成交量的10%；后者仅限制成交，不参与选组。目标权重仅由执行前形成的 score 决定。</li><li>A股买入5 bps、卖出10 bps，最低每笔5元；美股买卖各5 bps；加密现货买卖各10 bps。另完整重跑零成本和双倍成本的Q5与基准账户，主表所有成本情景均施加相同容量上限。</li><li>A股日频使用 adj_open/raw_open 因子将复权持仓换算为原始股数后取整。分红送转通过复权价格代理处理，未单独重建逐项公司行动现金流。日内原始复权因子未提供，按1处理。</li><li>净收益逐期由实际账户净值计算，与 Qlib 的 return−cost 核对；起始买入费用归入第一持有区间，已成交的最终平仓费用计入最后区间；未能成交的期末持仓按最后开盘价计价，损益尚未全部实现。回撤含初始净值1。</li><li>年化收益=NAV终值^(365.25/实际跨度天数)−1；夏普采用零无风险利率、样本标准差和实际观察频次。相对年化收益按策略/基准净值比年化。完整表还含波动、Sortino、Calmar、换手、胜率、费用及订单数。</li><li>相对收益采用配对循环分块 bootstrap，区块长度5、5000次、固定种子；同时报告长度10结果，18项单侧检验以BH方法校正FDR。</li></ul>
<h2>交易价值的边界</h2><p>全额成交参考模型中曾有订单超过来源K线全部成交额，因此它只作为比较参考。主表已施加10%历史/实际来源K线量双重上限并允许部分成交，仍有 {status['capacity_terminal_open_q5']} 个Q5组合在最后时点留下受限持仓。相关收益含未实现损益，不能当作已经全部兑现的利润。</p><p>容量上限是K线层面的近似，不能重建开盘竞价深度。尚未引入完整停牌/涨跌停规则、逐笔冲击、动态股票池或未来独立测试；期末残留持仓后续退出所需成本也未包含。实际实盘可交易价值仍需要前向验证。</p>
<p>2024年末的短期上涨可能导致高频输入组合年化值很高。应优先比较同测试期的基准、累计收益、回撤和成本敏感性。确认可持续交易价值还需要独立未来数据、动态股票池、真实容量限制及纸面或小资金前向验证。</p>
<h2>可复核文件</h2><p>完整CSV表、216份逐期Qlib报告、216份成交记录、216份持仓记录、分组样本、输入指纹、现金审计和环境版本均保存在结果包。原始预测未改写。</p>
<h2>框架来源</h2><p><a href="https://qlib.readthedocs.io/en/latest/component/strategy.html">Qlib 策略及目标权重接口</a>；<a href="https://github.com/microsoft/qlib/tree/v0.9.7/qlib/backtest">Qlib 0.9.7 执行和账户实现</a>。实际运行版本为 pyqlib 0.9.7。</p></html>'''
(OUT/'五分组回测分析报告.html').write_text(html_report,encoding='utf8')
print(json.dumps(status,ensure_ascii=False,indent=2))
print(summary[['dataset','model','cumulative_return','sharpe_rf0','relative_annual_return','fdr_q','conclusion']].to_string(index=False))
