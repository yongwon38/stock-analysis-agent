import numpy as np,pandas as pd,json
from pathlib import Path
from src.tchin.ra import run as rr
pd.set_option('display.width',220,'display.max_columns',40)
D={'R0':(Path('experiments/ra_tchin_g22'),'R0'),'old':(Path('experiments/ra_tchin_g22'),'R1-sparse'),'new':(Path('experiments/ra_tchin_codex_inner_preprocessing/real'),'R1-sparse')}
cfg=rr.load_config(Path('configs/ra_tchin_g22.yaml'));ctx=rr.context(cfg);F=list(range(17))
B={f.fold_id:rr.bounds(f,cfg) for f in ctx.folds};starts={k:v[2] for k,v in B.items()}
C={k:rr.collect(d,n,F) for k,(d,n) in D.items()}
P={k:rr.calibrate(v,starts) for k,v in C.items()}
print('bounds first/last',B[0],B[16],[str(ctx.dates[i].date()) for i in (B[0][2],B[16][3]-1)])
r2=lambda g,c:1-((g.y-g[c])**2).sum()/((g.y-g.m)**2).sum()
print('\n1. calibration segment R2 vs test R2 of the raw correction, per fold: correlation')
for k,raw in C.items():
    raw=raw[raw.y.notna()].assign(mu=lambda d:d.m+d.linear+d.chin)
    t=raw.groupby(['h','segment','fold'])[['y','m','mu']].apply(lambda g:r2(g,'mu')).unstack('segment')
    print(k,{h:(round(g.cal.corr(g.test,method='spearman'),2),int(((g.cal>0)==(g.test>0)).sum())) for h,g in t.groupby('h')})
print('\n2. lambda per fold');
for k in('R0','new'):
    c='lam_l' if k=='R0' else 'lam_c'
    print(k);print(P[k].groupby(['h','fold'])[c].first().unstack().round(2).to_string())
print('\n3. fold R2 calibrated, %')
for k in P:
    q=P[k][P[k].y.notna()];print(k);print((100*q.groupby(['h','fold'])[['y','m','mu']].apply(lambda g:r2(g,'mu')).unstack()).round(1).to_string())
print('\n4. in-sample signal size: std of raw correction / std of residual')
for k in P:
    q=P[k][P[k].y.notna()];print(k,{h:(round((g.mu_raw-g.m).std()/(g.y-g.m).std(),3),round(np.corrcoef(g.mu_raw-g.m,g.y-g.m)[0,1],3)) for h,g in q.groupby('h')})
print('\n5. independent outcomes in test and in training (days / h)')
for h in(1,5,20,60,120): print(h,len(P['new'].query('h==@h and y==y'))//h,'train first/last',B[0][2]//h,B[16][2]//h)
print('\n6. sparse terms');
for f in(0,4,8,12,16):
    j=rr.load_log(D['new'][0],'R1-sparse',f);print(f,j.get('terms') if f in(0,16) else '',j['choice'])
print('\n7. bias of the frozen mean: fold mean of y and m')
q=P['new'][P['new'].y.notna()]
for h in(20,60,120):
    g=q[q.h==h].groupby('fold');print(h,'y',(100*g.y.mean()).round(1).tolist(),'m',(100*g.m.first()).round(1).tolist(),'share of MSE that is level error',round(sum(len(x)*(x.y.mean()-x.m.iloc[0])**2 for _,x in g)/((q[q.h==h].y-q[q.h==h].m)**2).sum(),2))
