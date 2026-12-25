import numpy as np, pandas as pd
from pathlib import Path
from src.tchin.ra import run as rr, evaluate as ev
cfg=rr.load_config(Path('configs/ra_tchin_g22.yaml')); ctx=rr.context(cfg)
F=list(range(17)); starts={f.fold_id:rr.bounds(f,cfg)[2] for f in ctx.folds}
r0=rr.collect(Path('experiments/ra_tchin_g22'),'R0',F); sp=rr.collect(Path('experiments/ra_tchin_codex_inner_preprocessing/real'),'R1-sparse',F)
k=['task','h','fold','segment','pos']
m=r0.merge(sp[k+['linear','chin','m','y']],on=k,suffixes=('','_s'),validate='one_to_one')
assert len(m)==len(r0)==len(sp) and np.allclose(m.m,m.m_s) and np.allclose(m.y,m.y_s,equal_nan=True)
both=m.assign(chin=m.linear_s+m.chin_s)
res={'R0':rr.calibrate(r0,starts),'sparse':rr.calibrate(sp,starts),'R0+sparse':rr.calibrate(both,starts)}
for n,c in res.items():
    c=c[c.y.notna()]; b=(c.y-c.m)**2
    out={}
    for col in('mu_raw','mu'):
        e=(c.y-c[col])**2
        rat=e.groupby(c.h).sum()/b.groupby(c.h).sum(); out[col]=rat
        fr=(e.groupby([c.h,c.fold]).sum()/b.groupby([c.h,c.fold]).sum()).unstack(0).mean(axis=1)
        print(n,col,'R2% by h',{h:round(100*(1-v),2) for h,v in rat.items()},'score',round(rat.mean(),5),'better folds',int((fr<1-1e-12).sum()))
    print('  mean lam', c.groupby('h')[['lam_l','lam_c']].mean().round(2).to_dict('index'))
    e=((c.y-c.mu)**2-b); 
    for h in(1,5):
        q=c.h==h; print('  h',h,'p',ev.hac_mean_test(e[q].to_numpy(),h=h)['p_value'],'fold R2%',(100*(1-((c.y-c.mu)**2)[q].groupby(c.fold[q]).sum()/b[q].groupby(c.fold[q]).sum())).round(1).tolist())
