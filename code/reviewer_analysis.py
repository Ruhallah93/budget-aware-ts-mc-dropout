#!/usr/bin/env python3
# Analysis script for "Budget-Aware Temperature Scaling for Calibrating Monte Carlo Dropout".

# ── cell 1 · run_4beamrjm8hmq1scmzn9jee7kza · succeeded ─────────────────────────────────────────────
import pandas as pd, numpy as np, glob, os
D=os.environ.get("SUMMARIES_ROOT", ".")  # folder that holds summaries_reviewer/
R=D+"/summaries_reviewer"
P=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R+"/*_placement.csv"))])
B=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R+"/*_budget.csv"))])
C=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R+"/corrupt/*_placement.csv"))])
print(P.groupby('regime').run.nunique(), sorted(P.n.unique()), sorted(C.n.unique()), C.run.nunique(), len(glob.glob(R+"/corrupt/*.csv")))
pd.set_option('display.width',250)
print(P[P.n==1].pivot_table(index='regime',columns='variant',values='T').round(3))
print(P[P.n==50].pivot_table(index='regime',columns='variant',values='T').round(3))
for reg in sorted(P.regime.unique()):
    print(reg); print(P[P.regime==reg].pivot_table(index='variant',columns='n',values='nll').round(4))
    print('acc', P[(P.regime==reg)&(P.variant=='T=1')].groupby('n').acc.mean().round(4).to_dict())

# ── cell 2 · run_5ejrjf5ctsanx9y7nr621gtp5k · succeeded ─────────────────────────────────────────────
def adv(df, a, b):
    w=df.pivot_table(index=['run','regime','n'],columns='variant',values='nll').reset_index()
    w['adv_pct']=100*(w[a]-w[b])/np.minimum(w[a],w[b]); return w
w=adv(P,'pre_n','post_n'); w2=adv(P,'pre_pool','post_pool')
w['adv_pool']=w2['adv_pct']
x=w[w.n>=2]
print(x.groupby(['regime','n'])[['adv_pct','adv_pool']].agg(['mean','min','max']).round(2))
print('overall budget-aware pairs n>=2:', len(x), 'max avg-better', x.adv_pct.max().round(2), 'max pass-better', x.adv_pct.min().round(2))
print('pooled: max', x.adv_pool.max().round(2), 'min', x.adv_pool.min().round(2))
# per-seed sign at regime-n
print(x.assign(s=np.sign(x.adv_pct)).groupby(['regime','n']).s.apply(lambda s: f"{(s>0).sum()}/{len(s)} avg better").to_string())
# pass-better count
for reg,g in x.groupby('regime'): print(reg,'avg better in',(g.adv_pct>0).sum(),'of',len(g),'(budget-aware);',(g.adv_pool>0).sum(),'(pooled)')

# ── cell 3 · run_96re0129dy3y7xm5t7jv0eccq6 · succeeded ─────────────────────────────────────────────
for m in ['nll','ece','auroc_H','auroc_ood_H']:
    t=P[P.n.isin([1,5,50])].pivot_table(index=['regime','variant'],columns='n',values=m)
    print(m); print(t.round(4))
# budget-aware gain at n=1, per seed
g=P[P.n==1].pivot_table(index=['regime','run'],columns='variant',values='nll')
g['gain_pre']=g.pre_pool-g.pre_n; g['gain_post']=g.post_pool-g.post_n
print(g[['gain_pre','gain_post']].round(4))
# auroc_H at n=1: budget vs pooled per seed
a=P[P.n.isin([1,5])].pivot_table(index=['regime','run','n'],columns='variant',values='auroc_H')
a['d']=a.pre_n-a.pre_pool; a['d_T1']=a.pre_n-a['T=1']; print(a[['T=1','pre_pool','pre_n','post_pool','d','d_T1']].round(4))

# ── cell 4 · run_9tk9kykvqneme2v1bvdtggckkd · succeeded ─────────────────────────────────────────────
import re
C['net']=C.run.str.replace(r'-C[a-z_]+\d_p','_p',regex=True)
C['base']=C.net.str.rsplit('_s',n=1).str[0]
m=C.run.str.extract(r'-C([a-z_]+?)(\d)_p'); C['corr']=m[0]; C['sev']=m[1].astype(int)
# check temperatures equal clean ones
ck=C[C.n==1].groupby(['net','variant']).T.agg(['min','max']).unstack()
print('T spread within net across corruptions (should be 0 for pool):', (ck['max']-ck['min']).max().round(6).to_dict())
acc=C[(C.variant=='T=1')&(C.n==50)].groupby(['base','corr','sev']).acc.mean().unstack(['sev']).round(3); print(acc)
w=C.pivot_table(index=['base','net','corr','sev','n'],columns='variant',values='nll').reset_index()
for v in ['pre_pool','pre_n','post_pool','post_n']: w['d_'+v]=w[v]-w['T=1']   # negative = calibration helps
w['adv']=100*(w.pre_n-w.post_n)/np.minimum(w.pre_n,w.post_n)
w['advpool']=100*(w.pre_pool-w.post_pool)/np.minimum(w.pre_pool,w.post_pool)
cols=['d_pre_pool','d_pre_n','d_post_pool','d_post_n']
print(w.groupby(['base','sev'])[cols].apply(lambda g:(g<0).mean()).round(2))  # share of cases calibration helps
print(w[w.n.isin([1,5,50])].groupby(['base','sev','n'])[cols+['adv','advpool']].mean().round(3))

# ── cell 5 · run_k776nc8syrkh9zx5eeknkc84jg · succeeded ─────────────────────────────────────────────
w['rel_pre_n']=100*w.d_pre_n/w['T=1']; w['rel_post_n']=100*w.d_post_n/w['T=1']; w['rel_pre_pool']=100*w.d_pre_pool/w['T=1']
t=w[w.n==5].groupby(['base','corr','sev'])[['T=1','pre_pool','pre_n','post_n','rel_pre_pool','rel_pre_n','rel_post_n','adv']].mean().round(3)
print(t.to_string())
# seed-level counts: severity 5 mixup, harm in how many of net x corr x n
for b in w.base.unique():
  for s in [3,5]:
    g=w[(w.base==b)&(w.sev==s)]
    print(b,s,'cases',len(g),'pre_n worse than T=1:',(g.d_pre_n>0).sum(),'post_n worse:',(g.d_post_n>0).sum(),
          'avg-better(budget) n>=2:',(g[g.n>=2].adv>0).sum(),'/',(g.n>=2).sum(),'adv range',g[g.n>=2].adv.min().round(2),g[g.n>=2].adv.max().round(2))
# helps at sev3 by corruption for mixup: which ones hurt
print(w[(w.sev==3)&(w.base.str.contains('mix'))].groupby(['corr'])[['d_pre_n']].apply(lambda g:(g>0).mean()).round(2))

# ── cell 6 · run_xp4bm431cyhf6aq2wfpw48bt4g · succeeded ─────────────────────────────────────────────
print('shift: budget-aware pre_n < pre_pool:', (w.pre_n<w.pre_pool).sum(), 'of', len(w), '| at n>=5:', (w[w.n>=5].pre_n<w[w.n>=5].pre_pool).mean().round(3))
print(w.groupby('base').apply(lambda g: (g.pre_n<g.pre_pool).mean()).round(3))
# write summary tables
os.makedirs('reviewer_analysis',exist_ok=True)
clean=P[P.n.isin([1,2,5,10,50])].groupby(['regime','variant','n'])[['T','nll','ece','auroc_H','auroc_ood_H','acc']].mean().round(4).reset_index()
clean.to_csv('reviewer_analysis/clean_phase1_2_summary.csv',index=False)
sh=w.groupby(['base','corr','sev','n'])[['T=1','pre_pool','pre_n','post_pool','post_n','adv']].mean().round(4).reset_index()
sh.to_csv('reviewer_analysis/cifar100c_summary.csv',index=False)
x[['run','regime','n','pre_n','post_n','adv_pct','adv_pool']].round(4).to_csv('reviewer_analysis/placement_advantage_clean.csv',index=False)
print('ok')

