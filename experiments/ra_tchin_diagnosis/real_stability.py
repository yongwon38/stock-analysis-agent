import numpy as np,pandas as pd,sys
from pathlib import Path
from src.tchin.ra import run as rr
sys.argv=['x'];exec(open(__file__.replace('real_stability','real_folds'),encoding='utf-8').read().split("print('bounds")[0])
r2=lambda g,c:1-((g.y-g[c])**2).sum()/((g.y-g.m)**2).sum()
H=(1,5,20,60,120)
print('a. pooled R2 % by stage of use: calibration segment (first unseen year) then test, raw')
for k,raw in C.items():
    raw=raw[raw.y.notna()].assign(mu=lambda d:d.m+d.linear+d.chin)
    print(k,(100*raw.groupby(['segment','h'])[['y','m','mu']].apply(lambda g:r2(g,'mu')).unstack()).round(2).to_string())
print('b. validation gain of the chosen setting (R2 % on the selection year)')
for k in('R0','new'):
    d,n=D[k];v=[]
    for f in F:
        j=rr.load_log(d,n,f);s=np.array(j['val_mse']);v.append(s.min(1))
        if f==0: print(k,s.shape, np.round(s[:, :3],3).tolist())
    print(k,'median best val mse by h',np.median(v,0).round(3))
print('c. halves of the period, calibrated R2 %')
for k in('R0','new'):
    q=P[k][P[k].y.notna()].assign(half=lambda d:np.where(d.fold<8,'folds 0-7','folds 8-16'))
    print(k,(100*q.groupby(['half','h'])[['y','m','mu']].apply(lambda g:r2(g,'mu')).unstack()).round(2).to_string())
print('d. leave-one-fold-out range of pooled R2 %')
for k in('R0','new'):
    q=P[k][P[k].y.notna()]
    for h in H:
        g=q[q.h==h];x=[100*r2(g[g.fold!=f],'mu') for f in F];print(k,h,round(100*r2(g,'mu'),2),'min',round(min(x),2),'without fold',int(np.argmin(x)),'max',round(max(x),2),'without fold',int(np.argmax(x)))
print('e. smallest R2 detectable at 2 SE with non-overlapping outcomes (=4/n)')
for h in H:
    n=len(P['new'].query('h==@h and y==y'))/h; print(h,int(n),round(400/n,2))
print('f. which lags/vars: R0 1-day correlation of forecast with previous-day SOX/NVDA return')
q=P['R0'].query('h==1 and y==y'); X=ctx.frame
for c in('index_sox_close__ret','us_nvda_close__ret','index_sp500_close__ret','kr_005930_close__ret','index_vix_close__ret','fx_usd_krw_close__ret'):
    x=X[c].to_numpy(float)[q.pos]; ok=np.isfinite(x);print(c,'with forecast',round(np.corrcoef(x[ok],(q.mu-q.m).to_numpy()[ok])[0,1],2),'with y',round(np.corrcoef(x[ok],q.y.to_numpy()[ok])[0,1],3))
