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

# 正式仓库结构：<project-root>/backtest/analyze_q5_results.py。
# 因而 ROOT 是项目根目录，Q5 已完成的结果目录位于 backtest/outputs/五分组_qlib。
BACKTEST_DIR=Path(__file__).resolve().parent
ROOT=BACKTEST_DIR.parent
parser=argparse.ArgumentParser(description='Analyze completed Qlib Q5 results')
parser.add_argument('--project-root',type=Path,default=ROOT,
                    help='项目根目录；仅在原预测文件仍可访问时用于额外哈希复核')
parser.add_argument('--results',type=Path,default=BACKTEST_DIR/'outputs/五分组_qlib',
                    help='Q5 已完成回测结果目录')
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
# 回测阶段已经保存输入指纹。分析阶段只读取既有结果；若原预测文件仍在当前 project-root，
# 则顺带复核哈希；若结果包被单独交接而预测文件未随包携带，不应阻断报告重生成。
input_fingerprint_status=[]
for row in pd.read_csv(OUT/'audit/input_fingerprints.csv').itertuples():
    source=REPO/row.path
    if source.is_file():
        assert hashlib.sha256(source.read_bytes()).hexdigest()==row.sha256
        input_fingerprint_status.append('verified')
    else:
        input_fingerprint_status.append('not_available_in_analysis_workspace')
hashes_reverified=all(x=='verified' for x in input_fingerprint_status)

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

# Q5 的核心不是极端单标的选股，而是检验较分散的最高分位组合能否保留排序信号、
# 在成交约束下实际持有足够标的，并对成本保持合理稳健性。
input_audit=pd.read_csv(OUT/'input_audit.csv').set_index('dataset')

# 1) 全额成交参考下的 Q1--Q5 分层诊断。它只用于检验预测排序，不能当作主表的可成交收益。
layer_rows=[]
for dataset in DATASETS:
    for model in MODELS:
        one=groups.query('dataset==@dataset and model==@model').sort_values('group')
        rets=one.cumulative_return.to_numpy(float)
        rho=pd.Series(np.arange(1,6)).corr(pd.Series(rets).rank(method='average'),method='pearson')
        adjacent=int((np.diff(rets)>=0).sum())
        layer_rows.append({
            'dataset':dataset,'dataset_cn':NAMES[dataset],'model':model,
            'Q1_cumulative_return':rets[0],'Q5_cumulative_return':rets[-1],
            'Q5_minus_Q1_pp':(rets[-1]-rets[0])*100,
            'spearman_group_return':rho,
            'nondecreasing_adjacent_steps':adjacent,
            'Q5_is_best_group':bool(rets[-1] >= rets.max()-1e-12),
            'interpretation':'Q5 排序端最优' if rets[-1] >= rets.max()-1e-12 else '未呈现 Q5 端最优'
        })
layering=pd.DataFrame(layer_rows)
layering.to_csv(OUT/'Q5分层单调性.csv',index=False,encoding='utf-8-sig')

# 2) 分散化是否在容量约束后真正实现。Q5 在 20 标的横截面目标为 4 只，在 10 标的横截面目标为 2 只。
diversification=summary.copy()
diversification['input_instruments']=diversification.dataset.map(input_audit.instruments)
diversification['target_Q5_holdings']=np.ceil(diversification.input_instruments/5).astype(int)
diversification['average_actual_holdings']=diversification.average_holdings
diversification['holding_realization_ratio']=diversification.average_actual_holdings/diversification.target_Q5_holdings
diversification['partially_filled_orders']=diversification.partially_filled_orders
diversification['terminal_stock_count']=diversification.terminal_stock_count
diversification['diversification_status']=np.where(
    diversification.terminal_stock_count.gt(0),'期末仍有受限持仓',
    np.where(diversification.holding_realization_ratio.ge(.95),'持仓数接近 Q5 目标','成交后持仓数低于 Q5 目标'))
div_cols=['dataset','dataset_cn','model','input_instruments','target_Q5_holdings','average_actual_holdings',
          'holding_realization_ratio','partially_filled_orders','terminal_stock_count','diversification_status']
diversification[div_cols].to_csv(OUT/'Q5分散化与实际持仓.csv',index=False,encoding='utf-8-sig')

# 3) 成本压力：Q5 与同成本 EW 均在相同 10% 容量限制下重新执行。
cost_rows=[]
for dataset in DATASETS:
    for model in MODELS:
        for cost,label in [(0,'零成本'),(1,'基础成本'),(2,'双倍成本')]:
            s=capacity_metrics.query('dataset==@dataset and model==@model and group==5 and cost_multiplier==@cost').iloc[0]
            b=capacity_metrics.query('dataset==@dataset and model=="EW" and cost_multiplier==@cost').iloc[0]
            cost_rows.append({'dataset':dataset,'dataset_cn':NAMES[dataset],'model':model,'cost_multiplier':cost,
                              'cost_scenario':label,'strategy_cumulative_return':s.cumulative_return,
                              'benchmark_cumulative_return':b.cumulative_return,
                              'excess_cumulative_return_pp':(s.cumulative_return-b.cumulative_return)*100,
                              'strategy_sharpe':s.sharpe_rf0,'terminal_stock_count':s.terminal_stock_count})
cost_summary=pd.DataFrame(cost_rows)
cost_summary.to_csv(OUT/'Q5成本敏感性.csv',index=False,encoding='utf-8-sig')

# 4) 容量影响：将无容量限制的分组研究与主表的 10% 成交量上限 Q5 逐项配对。
capacity_effect=reference_summary[['dataset','dataset_cn','model','cumulative_return','sharpe_rf0']].merge(
    summary[['dataset','model','cumulative_return','sharpe_rf0','partially_filled_orders','terminal_stock_count']],
    on=['dataset','model'],suffixes=('_reference_full_fill','_capacity_10pct'),validate='one_to_one')
capacity_effect['capacity_impact_pp']=(capacity_effect.cumulative_return_capacity_10pct-
                                       capacity_effect.cumulative_return_reference_full_fill)*100
capacity_effect['capacity_sharpe_change']=(capacity_effect.sharpe_rf0_capacity_10pct-
                                           capacity_effect.sharpe_rf0_reference_full_fill)
capacity_effect.to_csv(OUT/'Q5容量约束影响.csv',index=False,encoding='utf-8-sig')

figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.grid':True,'grid.alpha':.2,'figure.facecolor':'white',
                     'font.sans-serif':['PingFang SC','Arial Unicode MS','DejaVu Sans'],
                     'axes.unicode_minus':False})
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

# 分层单调性摘要：正值表示最高分组 Q5 优于最低分组 Q1。
fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
for ax,dataset in zip(axes.ravel(),DATASETS):
    p=layering.query('dataset==@dataset').set_index('model').reindex(MODELS)
    vals=p.Q5_minus_Q1_pp.to_numpy()
    ax.bar(MODELS,vals,color=[COLORS[m] for m in MODELS])
    ax.axhline(0,color='#444',linewidth=.7)
    for i,(v,rho) in enumerate(zip(vals,p.spearman_group_return)):
        ax.text(i,v+(1 if v>=0 else -1)*max(abs(vals).max()*.04,0.5),f'ρ={rho:.2f}',ha='center',
                va='bottom' if v>=0 else 'top',fontsize=9)
    ax.set_title(NAMES[dataset]);ax.set_ylabel('Q5 − Q1 cumulative return (pp)');ax.tick_params(axis='x',rotation=12)
fig.savefig(figdir/'Q5分层单调性.png',dpi=170);plt.close(fig)

# 成本敏感性：画策略相对同成本 EW 的累计超额收益，避免不同市场自身涨跌掩盖成本影响。
fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
for ax,dataset in zip(axes.ravel(),DATASETS):
    for model in MODELS:
        p=cost_summary.query('dataset==@dataset and model==@model').sort_values('cost_multiplier')
        ax.plot(['零成本','基础成本','双倍成本'],p.excess_cumulative_return_pp,marker='o',label=model,color=COLORS[model])
    ax.axhline(0,color='#444',linewidth=.7);ax.set_title(NAMES[dataset]);ax.set_ylabel('Relative cumulative return (pp)')
axes[0,0].legend(fontsize=9,ncol=3,loc='upper center',bbox_to_anchor=(1.55,1.28))
fig.savefig(figdir/'Q5成本敏感性.png',dpi=170,bbox_inches='tight');plt.close(fig)

# 容量影响：与同一模型、同一成本、无容量限制的 Q5 参考结果相比。
fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
for ax,dataset in zip(axes.ravel(),DATASETS):
    p=capacity_effect.query('dataset==@dataset').set_index('model').reindex(MODELS)
    x=np.arange(len(MODELS));width=.36
    ax.bar(x-width/2,p.cumulative_return_reference_full_fill*100,width,label='无容量限制参考',color='#9AAAB5')
    ax.bar(x+width/2,p.cumulative_return_capacity_10pct*100,width,label='10%容量上限',color=[COLORS[m] for m in MODELS])
    ax.axhline(0,color='#444',linewidth=.7);ax.set_xticks(x,MODELS,rotation=12);ax.set_title(NAMES[dataset]);ax.set_ylabel('Cumulative return (%)')
axes[0,0].legend(fontsize=9,ncol=2,loc='upper center',bbox_to_anchor=(1.55,1.28))
fig.savefig(figdir/'Q5容量约束影响.png',dpi=170,bbox_inches='tight');plt.close(fig)

# 分散化的实际实现程度：目标 Q5 标的数与成交后平均持仓数。
fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
for ax,dataset in zip(axes.ravel(),DATASETS):
    p=diversification.query('dataset==@dataset').set_index('model').reindex(MODELS)
    x=np.arange(len(MODELS));width=.36
    ax.bar(x-width/2,p.target_Q5_holdings,width,label='Q5目标持仓数',color='#9AAAB5')
    ax.bar(x+width/2,p.average_actual_holdings,width,label='实际平均持仓数',color=[COLORS[m] for m in MODELS])
    ax.set_xticks(x,MODELS,rotation=12);ax.set_ylim(bottom=0);ax.set_title(NAMES[dataset]);ax.set_ylabel('Number of holdings')
axes[0,0].legend(fontsize=9,ncol=2,loc='upper center',bbox_to_anchor=(1.55,1.28))
fig.savefig(figdir/'Q5分散化与实际持仓.png',dpi=170,bbox_inches='tight');plt.close(fig)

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
        'input_hashes_reverified_in_this_analysis':hashes_reverified,
        'input_hash_records':len(input_fingerprint_status),
        'input_hashes_not_available_in_analysis_workspace':int(sum(x!='verified' for x in input_fingerprint_status)),
        'all_account_nav_and_cost_checks_passed':True,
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

def display_table(frame, columns, labels, formatters=None):
    view=frame[columns].copy(); view.columns=labels
    for key,func in (formatters or {}).items():
        view[key]=view[key].map(func)
    return view.to_html(index=False,escape=True,border=0,classes='metrics')

layer_body=display_table(
    layering,['dataset_cn','model','Q5_minus_Q1_pp','spearman_group_return','nondecreasing_adjacent_steps','Q5_is_best_group','interpretation'],
    ['数据集','模型','Q5−Q1累计收益差','分组—收益秩相关','非递减相邻步数','Q5是否最高组','判断'],
    {'Q5−Q1累计收益差':lambda v:f'{v:+.2f}pp','分组—收益秩相关':lambda v:f'{v:.2f}',
     '非递减相邻步数':lambda v:f'{int(v)}/4','Q5是否最高组':lambda v:'是' if v else '否'})
div_body=display_table(
    diversification,['dataset_cn','model','input_instruments','target_Q5_holdings','average_actual_holdings','holding_realization_ratio','partially_filled_orders','terminal_stock_count','diversification_status'],
    ['数据集','模型','输入标的数','Q5目标持仓数','实际平均持仓数','持仓实现比例','部分成交订单','期末受限持仓数','执行状态'],
    {'Q5目标持仓数':lambda v:f'{int(v)}','实际平均持仓数':lambda v:f'{v:.2f}',
     '持仓实现比例':lambda v:f'{v:.1%}','部分成交订单':lambda v:f'{int(v)}','期末受限持仓数':lambda v:f'{int(v)}'})
cost_wide=cost_summary.pivot(index=['dataset_cn','model'],columns='cost_scenario',values='excess_cumulative_return_pp').reset_index()
cost_body=display_table(
    cost_wide,['dataset_cn','model','零成本','基础成本','双倍成本'],
    ['数据集','模型','零成本相对EW','基础成本相对EW','双倍成本相对EW'],
    {'零成本相对EW':lambda v:f'{v:+.2f}pp','基础成本相对EW':lambda v:f'{v:+.2f}pp','双倍成本相对EW':lambda v:f'{v:+.2f}pp'})
capacity_body=display_table(
    capacity_effect,['dataset_cn','model','cumulative_return_reference_full_fill','cumulative_return_capacity_10pct','capacity_impact_pp','partially_filled_orders','terminal_stock_count'],
    ['数据集','模型','无容量限制参考收益','10%容量上限收益','容量影响','部分成交订单','期末受限持仓数'],
    {'无容量限制参考收益':lambda v:f'{v:.2%}','10%容量上限收益':lambda v:f'{v:.2%}',
     '容量影响':lambda v:f'{v:+.2f}pp','部分成交订单':lambda v:f'{int(v)}','期末受限持仓数':lambda v:f'{int(v)}'})
html_report=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>五分组 Qlib 回测与交易价值</title>
<style>body{{font-family:system-ui,"PingFang SC",sans-serif;color:#243440;max-width:1250px;margin:36px auto;padding:0 24px;line-height:1.65}}h1,h2{{color:#233B50}}.note{{background:#edf2f5;padding:16px;border-left:4px solid #336B87}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}}th{{background:#e8edf1}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:right}}td:first-child,th:first-child{{text-align:left}}img{{width:100%;height:auto;margin:12px 0}}.scroll{{overflow:auto}}a{{color:#336B87}}</style>
<h1>五分组 Qlib 回测与交易价值</h1><p>固定预测，独立现金账户。主表采用10%成交量上限的Q5目标组合与同约束基准；全额成交Q1–Q5作为分组参考。2026年12月6日运行。</p>
<div class="note">18 个 Q5 主组合中，{status['net_positive']} 个获得正净收益，{status['beat_matched_benchmark']} 个跑赢同成本等权基准。通过 18 项检验的 FDR 校正且相对收益区间下限大于零的组合为 {status['fdr_significant_positive']} 个。历史模拟结果尚不能等同于前向实盘盈利验证。</div>
<h2>金融指标主表</h2><p>日频测试为2025年1月3日至12月31日；A股、美股小时输入为2024年11月4日至12月31日，加密4小时输入为11月2日至12月31日。日内输入的 trade 标签是日级持有区间。短样本年化仅为数学外推，不代表已经取得全年业绩。</p><div class="scroll">{body}</div>
<h2>净值与基准</h2>{image_tag('Q5净值与同成本基准.png')}
<h2>累计净收益</h2>{image_tag('Q5累计净收益对比.png')}
<h2>全额成交参考下的五分组表现</h2><p>以下分层用于预测排序研究，未施加容量限制，不等同于主表可成交收益。Q1 为最低预测分组，Q5 为最高预测分组。每一组均使用 Qlib 独立现金账户执行，所有组统一按基础成本扣费。</p>{image_tag('Q1-Q5收益分层.png')}
<h2>Q5 的排序端检验</h2><p>五分组的重点是检查最高预测分位 Q5 是否稳定优于最低预测分位 Q1，而非只展示某一最高组的绝对收益。下表与图均来自全额成交的分层参考：Q5−Q1 为正、分组—收益秩相关为正、且 Q5 是五组最高者，才共同支持“预测排序向高分端聚集”的描述；它不替代容量约束下的主表结论。</p>{image_tag('Q5分层单调性.png')}<div class="scroll">{layer_body}</div>
<h2>Q5 的分散化与实际持仓</h2><p>在20标的横截面中，Q5目标约持有4只；在10标的横截面中，目标约持有2只。图表比较目标标的数与容量约束后实际平均持仓数，用于判断“分散化”是否在交易执行后仍然成立。期末受限持仓表示最后时点的清仓订单未完全成交，相关损益尚未全部实现。</p>{image_tag('Q5分散化与实际持仓.png')}<div class="scroll">{div_body}</div>
<h2>成本敏感性</h2><p>零成本、基础成本和双倍成本下，策略与等权基准均使用相同10%容量约束并重新执行。纵轴及下表是相对同成本基准的累计超额收益，而非跨市场绝对收益；随着成本提高显著下降的组合，应被视为交易优势对成本敏感。</p>{image_tag('Q5成本敏感性.png')}<div class="scroll">{cost_body}</div>
<h2>容量约束影响</h2><p>此处逐项比较无容量限制的分层参考与主表10%成交量上限结果。它说明候选信号在可成交约束下损失了多少表现；无容量限制参考仅用于诊断，正式交易判断仍以10%容量上限主表为准。</p>{image_tag('Q5容量约束影响.png')}<div class="scroll">{capacity_body}</div>
<h2>执行与指标口径</h2><ul><li>每个账户初始资金1,000万，按所在市场本币计价。风险仓位99.5%，预留0.5%现金以支付换仓费用。不同货币的绝对盈亏不直接合并。</li><li>使用预测规定的 entry_time/exit_time 开盘价。目标组内等权，Qlib执行订单、交易单位取整、现金约束和期末清仓尝试。主表同时限制订单不超过上一已知记录及本期实际来源K线成交量的10%；后者仅限制成交，不参与选组。目标权重仅由执行前形成的 score 决定。</li><li>A股买入5 bps、卖出10 bps，最低每笔5元；美股买卖各5 bps；加密现货买卖各10 bps。另完整重跑零成本和双倍成本的Q5与基准账户，主表所有成本情景均施加相同容量上限。</li><li>A股日频使用 adj_open/raw_open 因子将复权持仓换算为原始股数后取整。分红送转通过复权价格代理处理，未单独重建逐项公司行动现金流。日内原始复权因子未提供，按1处理。</li><li>净收益逐期由实际账户净值计算，与 Qlib 的 return−cost 核对；起始买入费用归入第一持有区间，已成交的最终平仓费用计入最后区间；未能成交的期末持仓按最后开盘价计价，损益尚未全部实现。回撤含初始净值1。</li><li>年化收益=NAV终值^(365.25/实际跨度天数)−1；夏普采用零无风险利率、样本标准差和实际观察频次。相对年化收益按策略/基准净值比年化。完整表还含波动、Sortino、Calmar、换手、胜率、费用及订单数。</li><li>相对收益采用配对循环分块 bootstrap，区块长度5、5000次、固定种子；同时报告长度10结果，18项单侧检验以BH方法校正FDR。</li></ul>
<h2>交易价值的边界</h2><p>全额成交参考模型中曾有订单超过来源K线全部成交额，因此它只作为比较参考。主表已施加10%历史/实际来源K线量双重上限并允许部分成交，仍有 {status['capacity_terminal_open_q5']} 个Q5组合在最后时点留下受限持仓。相关收益含未实现损益，不能当作已经全部兑现的利润。</p><p>容量上限是K线层面的近似，不能重建开盘竞价深度。尚未引入完整停牌/涨跌停规则、逐笔冲击、动态股票池或未来独立测试；期末残留持仓后续退出所需成本也未包含。实际实盘可交易价值仍需要前向验证。</p>
<p>2024年末的短期上涨可能导致高频输入组合年化值很高。应优先比较同测试期的基准、累计收益、回撤和成本敏感性。确认可持续交易价值还需要独立未来数据、动态股票池、真实容量限制及纸面或小资金前向验证。</p>
<h2>可复核文件</h2><p>完整CSV表、216份逐期Qlib报告、216份成交记录、216份持仓记录、分组样本、输入指纹、现金审计和环境版本均保存在结果包。原始预测未改写。本次仅重生成分析报告；若原始预测文件位于指定 project-root，会自动复核其哈希，否则保留回测时已保存的输入指纹记录而不阻断分析。</p>
<h2>框架来源</h2><p><a href="https://qlib.readthedocs.io/en/latest/component/strategy.html">Qlib 策略及目标权重接口</a>；<a href="https://github.com/microsoft/qlib/tree/v0.9.7/qlib/backtest">Qlib 0.9.7 执行和账户实现</a>。实际运行版本为 pyqlib 0.9.7。</p></html>'''
(OUT/'五分组回测分析报告.html').write_text(html_report,encoding='utf8')
print(json.dumps(status,ensure_ascii=False,indent=2))
print(summary[['dataset','model','cumulative_return','sharpe_rf0','relative_annual_return','fdr_q','conclusion']].to_string(index=False))
