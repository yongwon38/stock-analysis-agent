import numpy as np,pandas as pd
from pathlib import Path
from src.tchin.ra import run as rr
from src.tchin.ra.features import Inputs
from src.tchin.ra.synthetic import make_tasks
cfg=rr.load_config(Path('configs/ra_tchin_v4.yaml'));ctx=rr.context(cfg);F=[0,4,8,12,16]
O=Path('experiments/ra_tchin_v4_synthetic');raw=rr.collect(O,'R1',F);starts={f.fold_id:rr.bounds(f,cfg)[2] for f in ctx.folds}
truth=make_tasks(Inputs(ctx.frame,ctx.feature_columns,120,'cpu'),cfg)[1]
c=rr.calibrate(raw,starts);c['S']=[truth[t][p] for t,p in zip(c.task,c.pos)]
c['corr']=c.linear+c.chin
def rec(g,col): return 1-((g.S-g[col])**2).sum()/((g.S-g.m)**2).sum()
keep=['null|0','linear5|0.03','nvda_x_fx|0.03','regime_sign|0.03','nonlinear_lag|0.03','nonlinear_lag|0.1','nvda_x_fx|0.1']
q=c[c.task.isin(keep)]
print('raw recovery');print(q[q.task!='null|0'].groupby(['task','fold'])[['S','m','mu_raw']].apply(lambda g:rec(g,'mu_raw')).unstack().round(2))
print('cal recovery');print(q[q.task!='null|0'].groupby(['task','fold'])[['S','m','mu']].apply(lambda g:rec(g,'mu')).unstack().round(2))
print('lam_c');print(q.groupby(['task','fold']).lam_c.first().unstack().round(2))
n=c[c.task=='null|0'];print('null: variance learned (1=target var) lin/chin',n.groupby('fold')[['linear','chin']].var().round(3).T)
print('chosen trial per fold for null',n.groupby('fold').trial.first().tolist())
print('share of squared error from the worst 1% of days')
for t in('nonlinear_lag|0.03','nonlinear_lag|0.1','nvda_x_fx|0.03','null|0'):
    e=((c.mu_raw-c.m-(c.S))[c.task==t]**2).sort_values();print(t,round(e.tail(max(1,len(e)//100)).sum()/e.sum(),2),'max |corr|',round(c[c.task==t]['corr'].abs().max(),2))
print('validation mse: zero correction vs each trial, null and nvda, per fold')
seg_=None
for f in F:
    j=rr.load_log(O,'R1',f);v=np.array(j['val_mse']);b=np.array(j['best_step'])
    a,s0,_,_=rr.bounds(ctx.folds[f],cfg)
    tasks=[t for t in make_tasks(Inputs(ctx.frame,ctx.feature_columns,120,'cpu'),cfg)[0]]
    seg=rr.segment(tasks,a,cfg);vr,vt=rr.validation(tasks,seg,s0)
    i=[t.key for t in tasks].index('null|0');z=np.mean(vt[i,vr[i]]**2)
    print(f,'null: gain% of each trial over no correction',(100*(1-v[i]/z)).round(1).tolist())
    k=[t.key for t in tasks].index('nvda_x_fx|0.03');z=np.mean(vt[k,vr[k]]**2);print('   nvda',(100*(1-v[k]/z)).round(1).tolist())
