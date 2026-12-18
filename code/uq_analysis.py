#!/usr/bin/env python3
# Analysis script for "Budget-Aware Temperature Scaling for Calibrating Monte Carlo Dropout".

# ── cell 1 · run_79135jw38zkv5p0xs27rg5zz3v · succeeded ─────────────────────────────────────────────
import numpy as np, glob, os, time, json
B=os.environ.get('LOGITS_ROOT', '.')  # folder holding mcdo_runs3/ and mcdo_runs3_corrupt/ (stored logits)
def lsm(L,T):
    Z=L/T; Z=Z-Z.max(-1,keepdims=True); return Z-np.log(np.exp(Z).sum(-1,keepdims=True))
def pred(L,T,place):
    # L: (N,n,K) logits -> averaged prob (N,K) and per-pass probs (or None)
    if place=='pass':
        P=np.exp(lsm(L,T)); return P.mean(1), P
    P=np.exp(lsm(L,1.0)); pb=P.mean(1)
    lp=np.log(np.clip(pb,1e-30,None))/T; lp-=lp.max(-1,keepdims=True); q=np.exp(lp); q/=q.sum(-1,keepdims=True)
    return q, P
def nll(q,y): return float(-np.log(np.clip(q[np.arange(len(y)),y],1e-12,None)).mean())
def fitT(Ls,y,place):
    # Ls: list of (N,n,K) arrays (subsets); golden section on log T
    f=lambda lt: np.mean([nll(pred(L,np.exp(lt),place)[0],y) for L in Ls])
    a,b=np.log(0.05),np.log(5.0); g=(np.sqrt(5)-1)/2
    c,d=b-g*(b-a),a+g*(b-a); fc,fd=f(c),f(d)
    for _ in range(28):
        if fc<fd: b,d,fd=d,c,fc; c=b-g*(b-a); fc=f(c)
        else: a,c,fc=c,d,fd; d=a+g*(b-a); fd=f(d)
    return float(np.exp((a+b)/2))
def H(p): return -(p*np.log(np.clip(p,1e-30,None))).sum(-1)
def auroc(pos_scores,neg_scores):
    s=np.concatenate([pos_scores,neg_scores]); r=np.empty(len(s)); o=np.argsort(s,kind='mergesort'); r[o]=np.arange(1,len(s)+1)
    # average ties
    u,inv,cnt=np.unique(s,return_inverse=True,return_counts=True)
    if len(u)<len(s):
        sums=np.bincount(inv,weights=r); r=(sums/cnt)[inv]
    n1=len(pos_scores); return float((r[:n1].sum()-n1*(n1+1)/2)/(n1*len(neg_scores)))
def ece(q,y,bins=15):
    c=q.max(1); a=(q.argmax(1)==y); idx=np.minimum((c*bins).astype(int),bins-1); e=0
    for b in range(bins):
        m=idx==b
        if m.any(): e+=m.mean()*abs(a[m].mean()-c[m].mean())
    return float(e)
def aurc(score,err):
    o=np.argsort(score,kind='mergesort'); e=err[o].astype(float); return float((np.cumsum(e)/np.arange(1,len(e)+1)).mean())
def metrics(q,P,y,place,Pood_q=None,Pood_P=None):
    err=(q.argmax(1)!=y); Ht=H(q)
    # MI: per-pass members as used by the placement (avg placement: unscaled passes)
    MI=H(P.mean(1))-H(P).mean(1)
    out=dict(nll=nll(q,y),ece=ece(q,y),brier=float(((q-np.eye(q.shape[1])[y])**2).sum(1).mean()),acc=float(1-err.mean()),
             aurocH=auroc(Ht[err],Ht[~err]) if err.any() else np.nan, aurc=aurc(Ht,err), aurocMI=auroc(MI[err],MI[~err]),
             meanH=float(Ht.mean()), meanMI=float(MI.mean()), meanH_err=float(Ht[err].mean()), meanH_ok=float(Ht[~err].mean()))
    if Pood_q is not None:
        Ho=H(Pood_q); MIo=H(Pood_P.mean(1))-H(Pood_P).mean(1)
        out['oodH']=auroc(Ho,Ht); out['oodMI']=auroc(MIo,MI)
    return out
print('ok')

# ── cell 2 · run_kqc8618p0a0f1gh56zr5pny45x · succeeded ─────────────────────────────────────────────
BUD=[1,5,50]; NSUB=5; NDRAW=5
def fit_all(Lv,yv,rng):
    T={}
    for pl in ['pass','avg']:
        T[(pl,'pool')]=fitT([Lv],yv,pl)
        for n in BUD:
            subs=[Lv[:,rng.choice(Lv.shape[1],n,replace=False)] for _ in range(NSUB)]
            T[(pl,n)]=fitT(subs,yv,pl)
    return T
VARS=[('T=1',None,None),('pass_pool','pass','pool'),('pass_budget','pass','n'),('avg_pool','avg','pool'),('avg_budget','avg','n')]
def evaluate(Lt,yt,T,rng,Lo=None,budgets=BUD):
    rows=[]
    for n in budgets:
        acc={}
        for d in range(NDRAW):
            idx=rng.choice(Lt.shape[1],n,replace=False); L=Lt[:,idx]; Lod=Lo[:,idx] if Lo is not None else None
            for name,pl,fit in VARS:
                t=1.0 if pl is None else T[(pl,'pool' if fit=='pool' else n)]; pl2=pl or 'pass'
                q,P=pred(L,t,pl2)
                if Lod is not None: qo,Po=pred(Lod,t,pl2)
                else: qo=Po=None
                m=metrics(q,P,yt,pl2,qo,Po); m['T']=t
                for k,v in m.items(): acc.setdefault((name,k),[]).append(v)
        for name,_,_ in VARS:
            r=dict(n=n,variant=name); r.update({k:float(np.mean(acc[(name,k)])) for (nm,k) in acc if nm==name}); rows.append(r)
    return rows
import pandas as pd
t0=time.time()
f=B+'/mcdo_runs3/cifar100-resnet18-mix1_p0.3_s0.npz'; z=np.load(f)
rng=np.random.default_rng(0)
Lv=z['val_logits']; yv=z['y_val']
T=fit_all(Lv,yv,rng); print({str(k):round(v,4) for k,v in T.items()}, round(time.time()-t0))
rows=evaluate(z['test_logits'],z['y_test'],T,rng,z['ood_logits'])
df=pd.DataFrame(rows); pd.set_option('display.width',250)
print(df.round(4).to_string()); print(round(time.time()-t0))

# ── cell 3 · run_qek0hghv4ccm54nax1qvxybkgj · failed — left out: it did not succeed, so a re-run skips it ──

# ── cell 4 · run_d3hzq9b5sz7891fq0sygsk72v2 · succeeded ─────────────────────────────────────────────
import numpy as np, glob, os, time, json, pandas as pd
B=os.environ.get('LOGITS_ROOT', '.')
def _lsm_inplace(Z):
    Z-=Z.max(-1,keepdims=True); s=np.log(np.exp(Z).sum(-1,keepdims=True)); Z-=s; return Z
def pred(L,T,place,chunk=1000,want_P=True):
    N=L.shape[0]; qs=[]; Ps=[] 
    for i in range(0,N,chunk):
        Lc=L[i:i+chunk]
        if place=='pass':
            P=np.exp(_lsm_inplace(Lc/np.float32(T))); q=P.mean(1)
        else:
            P=np.exp(_lsm_inplace(Lc.astype(np.float32,copy=True))); pb=P.mean(1)
            lp=np.log(np.clip(pb,1e-30,None))/T; lp-=lp.max(-1,keepdims=True); q=np.exp(lp); q/=q.sum(-1,keepdims=True)
        qs.append(q); 
        if want_P: Ps.append(P)
        else: del P
    return np.concatenate(qs), (np.concatenate(Ps) if want_P else None)
def nll(q,y): return float(-np.log(np.clip(q[np.arange(len(y)),y],1e-12,None)).mean())
def fitT(Ls,y,place):
    f=lambda lt: np.mean([nll(pred(L,np.exp(lt),place,want_P=False)[0],y) for L in Ls])
    a,b=np.log(0.05),np.log(5.0); g=(np.sqrt(5)-1)/2
    c,d=b-g*(b-a),a+g*(b-a); fc,fd=f(c),f(d)
    for _ in range(28):
        if fc<fd: b,d,fd=d,c,fc; c=b-g*(b-a); fc=f(c)
        else: a,c,fc=c,d,fd; d=a+g*(b-a); fd=f(d)
    return float(np.exp((a+b)/2))
def H(p): return -(p*np.log(np.clip(p,1e-30,None))).sum(-1)
def auroc(pos,neg):
    s=np.concatenate([pos,neg]); o=np.argsort(s,kind='mergesort'); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1)
    u,inv,cnt=np.unique(s,return_inverse=True,return_counts=True)
    if len(u)<len(s): r=(np.bincount(inv,weights=r)/cnt)[inv]
    n1=len(pos); return float((r[:n1].sum()-n1*(n1+1)/2)/(n1*len(neg)))
def ece(q,y,bins=15):
    c=q.max(1); a=(q.argmax(1)==y); idx=np.minimum((c*bins).astype(int),bins-1); e=0
    for b in range(bins):
        m=idx==b
        if m.any(): e+=m.mean()*abs(a[m].mean()-c[m].mean())
    return float(e)
def aurc(score,err):
    o=np.argsort(score,kind='mergesort'); e=err[o].astype(float); return float((np.cumsum(e)/np.arange(1,len(e)+1)).mean())
def metrics(q,P,y,qo=None,Po=None):
    err=(q.argmax(1)!=y); Ht=H(q); MI=H(P.mean(1))-H(P).mean(1)
    out=dict(nll=nll(q,y),ece=ece(q,y),brier=float(((q-np.eye(q.shape[1],dtype=np.float32)[y])**2).sum(1).mean()),acc=float(1-err.mean()),
             aurocH=auroc(Ht[err],Ht[~err]), aurc=aurc(Ht,err), aurocMI=auroc(MI[err],MI[~err]),
             meanH=float(Ht.mean()), meanMI=float(MI.mean()), meanH_err=float(Ht[err].mean()), meanH_ok=float(Ht[~err].mean()))
    if qo is not None:
        Ho=H(qo); MIo=H(Po.mean(1))-H(Po).mean(1); out['oodH']=auroc(Ho,Ht); out['oodMI']=auroc(MIo,MI)
    return out
BUD=[1,5,50]; NSUB=5; NDRAW=5
def fit_all(Lv,yv,rng):
    T={}
    for pl in ['pass','avg']:
        T[(pl,'pool')]=fitT([Lv],yv,pl)
        for n in BUD: T[(pl,n)]=fitT([Lv[:,rng.choice(Lv.shape[1],n,replace=False)] for _ in range(NSUB)],yv,pl)
    return T
VARS=[('T=1',None,None),('pass_pool','pass','pool'),('pass_budget','pass','n'),('avg_pool','avg','pool'),('avg_budget','avg','n')]
def evaluate(Lt,yt,T,rng,Lo=None,budgets=BUD):
    rows=[]
    for n in budgets:
        acc={}
        for d in range(NDRAW):
            idx=np.sort(rng.choice(Lt.shape[1],n,replace=False)); L=Lt[:,idx]; Lod=Lo[:,idx] if Lo is not None else None
            for name,pl,fit in VARS:
                t=1.0 if pl is None else T[(pl,'pool' if fit=='pool' else n)]; pl2=pl or 'pass'
                q,P=pred(L,t,pl2); qo,Po=(pred(Lod,t,pl2) if Lod is not None else (None,None))
                m=metrics(q,P,yt,qo,Po); m['T']=t
                for k,v in m.items(): acc.setdefault((name,k),[]).append(v)
                del P,Po
        for name,_,_ in VARS:
            r=dict(n=n,variant=name); r.update({k:float(np.mean(acc[(name,k)])) for (nm,k) in acc if nm==name}); rows.append(r)
    return rows
def regime(name): return name.rsplit('_s',1)[0]
tj=json.load(open('uq/temps_clean.json'))
def parseT(d): 
    out={}
    for k,v in d.items():
        pl,b=eval(k); out[(pl,b)]=v
    return out
TEMPS={k:parseT(v) for k,v in tj.items()}
done=pd.read_csv('uq/clean_metrics.csv').net.unique(); print(len(done), list(TEMPS))

# ── cell 5 · run_rzth56sc9psy80y5qjmpbp8x8t · succeeded ─────────────────────────────────────────────
import gc
allrows=pd.read_csv('uq/clean_metrics.csv').to_dict('records'); biasrows=pd.read_csv('uq/bias_check.csv').to_dict('records'); curverows=pd.read_csv('uq/mi_vs_T.csv').to_dict('records')
for f in sorted(glob.glob(B+'/mcdo_runs3/*.npz')):
    name=os.path.basename(f)[:-4]
    if name in done: continue
    z=np.load(f); rng=np.random.default_rng(1)
    Lv=z['val_logits']; yv=z['y_val']; T=fit_all(Lv,yv,rng); TEMPS[name]=T
    Lt=z['test_logits']; yt=z['y_test']; Lo=z['ood_logits']; del z; gc.collect()
    for r in evaluate(Lt,yt,T,rng,Lo): r.update(net=name,regime=regime(name),set='clean'); allrows.append(r)
    qref,_=pred(Lt,T[('pass','pool')],'pass',want_P=False); Href=H(qref)
    for n in [1,2,5,10,50]:
        tb=T[('pass',n)] if n in BUD else fitT([Lv[:,rng.choice(100,n,replace=False)] for _ in range(NSUB)],yv,'pass')
        for nv,t in [('T=1',1.0),('pass_pool',T[('pass','pool')]),('pass_budget',tb)]:
            hs=[];mae=[]
            for d in range(NDRAW):
                q,_=pred(Lt[:,np.sort(rng.choice(Lt.shape[1],n,replace=False))],t,'pass',want_P=False); h=H(q); hs.append(h.mean()); mae.append(np.abs(h-Href).mean())
            biasrows.append(dict(net=name,regime=regime(name),n=n,variant=nv,T=t,meanH=float(np.mean(hs)),Href=float(Href.mean()),mae=float(np.mean(mae))))
    pd.DataFrame(allrows).to_csv('uq/clean_metrics.csv',index=False); pd.DataFrame(biasrows).to_csv('uq/bias_check.csv',index=False)
    json.dump({k:{str(kk):vv for kk,vv in T_.items()} for k,T_ in TEMPS.items()},open('uq/temps_clean.json','w'))
    print(name,'done',flush=True); del Lv,Lt,Lo; gc.collect()
NDRAW=3; crow=[]
for f in sorted(glob.glob(B+'/mcdo_runs3_corrupt/*.npz')):
    nm=os.path.basename(f)[:-4]; z=np.load(f)
    base_reg,tail=nm.split('-C'); corr_sev,p,s=tail.rsplit('_',2); net=f"{base_reg}_{p}_{s}"
    Lt=z['test_logits']; yt=z['y_test']; corr=str(z['corruption']); sev=int(z['severity']); del z
    for r in evaluate(Lt,yt,TEMPS[net],np.random.default_rng(2)): r.update(net=net,regime=regime(net),corruption=corr,severity=sev); crow.append(r)
    pd.DataFrame(crow).to_csv('uq/corrupt_metrics.csv',index=False); print(nm,flush=True); del Lt; gc.collect()
print('ALL DONE')

# ── cell 6 · run_7yar0kfpnmqn33yxrefjmgxj8s · succeeded ─────────────────────────────────────────────
import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
d=pd.read_csv('uq/clean_metrics.csv')
print(d[d.regime=='cifar100-resnet18_p0.3'].groupby(['n','variant'])[['T','nll','ece','brier','aurocH','aurc','aurocMI','meanMI','oodH','oodMI']].mean().round(4).to_string())
b=pd.read_csv('uq/bias_check.csv'); print(b[b.regime=='cifar100-resnet18_p0.3'].groupby(['n','variant'])[['T','meanH','Href','mae']].mean().round(4).to_string())
# bias: is pass_budget mae < pass_pool mae, per net and n
w=b.pivot_table(index=['net','n'],columns='variant',values='mae'); print('budget closer per-input (count):',(w.pass_budget<w.pass_pool).sum(),'of',len(w))
w2=b.pivot_table(index=['net','n'],columns='variant',values='meanH'); href=b.groupby(['net','n']).Href.first()
print('mean-H abs gap budget<pool:',((w2.pass_budget-href).abs()<(w2.pass_pool-href).abs()).sum(),'of',len(w2))
# clean per-seed counts MI
x=d[d.n>=5].pivot_table(index=['net','n'],columns='variant',values=['aurocMI','oodMI','meanMI','oodH','aurocH','aurc','ece'])
print('MI err-AUROC pass_budget > T=1:',(x['aurocMI'].pass_budget>x['aurocMI']['T=1']).groupby(level=0).apply(lambda s:s.all()).to_dict())
c=pd.read_csv('uq/corrupt_metrics.csv')
c['mix']=c.regime.str.contains('mix')
m=['nll','ece','brier','aurocH','aurc','aurocMI','oodH'] 
g=c.groupby(['mix','severity','n','variant'])[['T','nll','ece','brier','acc','aurocH','aurc','aurocMI','meanMI']].mean().round(4)
print(g.to_string())
# counts relative to T=1 per (net,corr,sev,n)
p=c.pivot_table(index=['regime','net','corruption','severity','n'],columns='variant',values=['nll','ece','aurocH','aurc','aurocMI']).reset_index()
p['mixr']=p.regime.str.contains('mix')
for met,better in [('nll',-1),('ece',-1),('aurocH',1),('aurc',-1),('aurocMI',1)]:
    for v in ['pass_budget','pass_pool','avg_budget']:
        worse = (p[(met,v)]-p[(met,'T=1')])*better<0
        print(met,v, p.assign(w=worse).groupby(['regime','severity']).w.apply(lambda s:f"{s.sum()}/{len(s)}").to_dict())
# placement under shift for aurocH, aurc, ece: avg_budget vs pass_budget, n>=5
q=p[p.n>=5]
for met,better in [('aurocH',1),('aurc',-1),('ece',-1),('aurocMI',1)]:
    print('avg better than pass (budget) on',met, q.assign(w=((q[(met,'avg_budget')]-q[(met,'pass_budget')])*better>0)).groupby(['regime','severity']).w.apply(lambda s:f"{s.sum()}/{len(s)}").to_dict())
print(c[(c.n==5)&(c.severity==5)].groupby(['regime','corruption','variant'])[['ece','aurocH','aurc']].mean().round(3).unstack('variant').to_string())

# ── cell 7 · run_fkntf1kkbvmh7a3m9y4grnwqes · succeeded ─────────────────────────────────────────────
import pandas as pd, numpy as np
d=pd.read_csv('uq/clean_metrics.csv')
x=d.pivot_table(index=['regime','net','n'],columns='variant',values=['meanMI','aurocMI','oodMI','oodH','aurocH','ece'])
for met in ['meanMI','aurocMI','oodMI']:
    s=(np.sign(x[met].pass_budget-x[met]['T=1'])).reset_index(); s=s[s.n>=5]
    print(met, s.groupby('regime')[0].apply(lambda v:f"up {int((v>0).sum())}/{len(v)}").to_dict())
s=(x['oodH'].avg_budget-x['oodH'].pass_budget).reset_index(); s=s[s.n>=5]; print('oodH avg>pass', s.groupby('regime')[0].apply(lambda v:f"{int((v>0).sum())}/{len(v)}").to_dict())
tab=d[d.n==5].groupby(['regime','variant'])[['T','ece','aurocH','oodH','meanMI','aurocMI','oodMI']].mean().round(3)
tab.to_csv('uq/table_clean_n5.csv'); print(tab.to_string())
c=pd.read_csv('uq/corrupt_metrics.csv')
t2=c[c.n==5].groupby(['regime','severity','variant'])[['acc','nll','ece','aurocH','aurc','aurocMI']].mean().round(3)
t2.to_csv('uq/table_shift_n5.csv'); print(t2.to_string())
# relative ECE change and AUROC change sev5 n=5 by corruption for mixup p0.3 pass_budget
cc=c[(c.n==5)].pivot_table(index=['regime','corruption','severity'],columns='variant',values=['ece','aurocH'])
print((cc['aurocH'].pass_budget-cc['aurocH']['T=1']).round(3).unstack('severity').to_string())

