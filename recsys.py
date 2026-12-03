"""Amazon Recommendation Systems case study.
Compares a popularity/bias baseline, matrix factorisation (MF) and neural collaborative
filtering (NCF, deep learning) on the Kaggle Amazon Fine Food Reviews dataset.

Usage:  python recsys.py Reviews.csv
Output: results.json, sample_rows.csv and all figures in the fig/ folder.
"""
import numpy as np, pandas as pd, json, time, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
np.random.seed(42); rng=np.random.default_rng(42); OUT="fig/"
os.makedirs("fig",exist_ok=True)
sns.set_theme(style="whitegrid")

# ---------- 1. load the real Amazon Fine Food Reviews data (Kaggle: Reviews.csv) ----------
import sys
RAW=sys.argv[1] if len(sys.argv)>1 else "Reviews.csv"
raw=pd.read_csv(RAW); res={}
raw["review_length"]=raw.Text.fillna("").str.split().str.len()
raw["helpful_votes"]=raw.HelpfulnessDenominator
raw["helpful_ratio"]=raw.HelpfulnessNumerator/raw.HelpfulnessDenominator.replace(0,np.nan)
raw["year"]=pd.to_datetime(raw.Time,unit="s").dt.year
res["raw_shape"]=raw.shape; res["missing"]=raw.isna().sum().to_dict()
res["n_users"]=int(raw.UserId.nunique()); res["n_items"]=int(raw.ProductId.nunique())
res["rating_dist"]=raw.Score.value_counts().sort_index().to_dict()
res["sparsity"]=1-len(raw)/(res["n_users"]*res["n_items"])
res["raw_dups"]=int(raw.duplicated(["UserId","Time","Text"]).sum())
res["zero_votes"]=int((raw.HelpfulnessDenominator==0).sum()); res["bad_ratio"]=int((raw.HelpfulnessNumerator>raw.HelpfulnessDenominator).sum())
res["describe"]=raw[["Score","review_length","helpful_votes","helpful_ratio"]].describe().round(2).to_dict()
res["year_range"]=[int(raw.year.min()),int(raw.year.max())]
raw[["UserId","ProductId","Score","Time","HelpfulnessNumerator","HelpfulnessDenominator","review_length"]].head(5).to_csv("sample_rows.csv",index=False)

# ---------- 2. EDA plots (on the raw data) ----------
fig,ax=plt.subplots(figsize=(6,3.6)); sns.countplot(x="Score",data=raw,color="#ff9900",ax=ax)
ax.set_title("Rating (Score) distribution - target variable"); fig.tight_layout(); fig.savefig(OUT+"eda_rating.png",dpi=160); plt.close()
dd0=raw.drop_duplicates(["UserId","Time","Text"]); uc=dd0.groupby("UserId").size(); ic=dd0.groupby("ProductId").size()
fig,ax=plt.subplots(1,2,figsize=(9,3.5))
ax[0].hist(uc.clip(upper=30),bins=30,color="#232f3e"); ax[0].set_yscale("log"); ax[0].set_title("Reviews per user (capped at 30)"); ax[0].set_xlabel("# reviews")
ax[1].hist(ic.clip(upper=200),bins=40,color="#ff9900"); ax[1].set_yscale("log"); ax[1].set_title("Reviews per product (capped at 200)"); ax[1].set_xlabel("# reviews")
fig.tight_layout(); fig.savefig(OUT+"eda_activity.png",dpi=160); plt.close()
fig,ax=plt.subplots(1,2,figsize=(9,3.6))
sns.boxplot(x="Score",y="review_length",data=raw.sample(100000,random_state=1),ax=ax[0],color="#9ecae1",showfliers=True,flierprops=dict(markersize=2)); ax[0].set_yscale("log"); ax[0].set_title("Review length by rating (log scale)")
yc=raw.groupby("year").size(); ax[1].bar(yc.index.astype(str),yc.values,color="#232f3e"); ax[1].set_title("Reviews per year"); ax[1].tick_params(axis="x",rotation=45)
fig.tight_layout(); fig.savefig(OUT+"eda_length.png",dpi=160); plt.close()
cols=["Score","review_length","helpful_votes","helpful_ratio"]
fig,ax=plt.subplots(figsize=(5.4,3.8)); c=raw[cols].corr(); sns.heatmap(c,annot=True,fmt=".2f",cmap="Blues",ax=ax)
ax.set_title("Correlation matrix"); fig.tight_layout(); fig.savefig(OUT+"eda_corr.png",dpi=160); plt.close()
res["corr"]=c.round(3).to_dict(); res["rl_by_score"]=raw.groupby("Score").review_length.median().to_dict()
res["year_counts"]={int(k):int(v) for k,v in yc.items()}
res["user_cnt"]=[int(uc.min()),float(uc.median()),int(uc.max()),float((uc==1).mean())]; res["item_cnt"]=[int(ic.min()),float(ic.median()),int(ic.max()),float((ic<5).mean())]

# ---------- 3. preprocessing ----------
df=raw.drop_duplicates(["UserId","Time","Text"]); res["after_dedup"]=len(df)
df=df.sort_values("Time").drop_duplicates(["UserId","ProductId"],keep="last"); res["after_pair"]=len(df)
res["nan_ratio_imputed"]=int(df.helpful_ratio.isna().sum()); df=df.assign(helpful_ratio=df.helpful_ratio.fillna(0.0).clip(upper=1.0))
for col,key in [("review_length","rl_outliers"),("helpful_votes","hv_outliers")]:
    q1,q3=df[col].quantile([.25,.75]); hi=q3+3*(q3-q1); res[key]=int((df[col]>hi).sum()); res[key+"_fence"]=float(hi); df[col]=df[col].clip(upper=hi)
for col in ["review_length","helpful_votes"]:
    x=np.log1p(df[col]); df[col+"_z"]=(x-x.mean())/x.std()
df=df.rename(columns={"UserId":"user_id","ProductId":"product_id","Score":"rating","Time":"timestamp"})
res["scaled_cols"]=["review_length","helpful_votes"]
K=5
for _ in range(20):
    n_before=len(df)
    df=df[df.groupby("user_id").user_id.transform("size")>=K]; df=df[df.groupby("product_id").product_id.transform("size")>=K]
    if len(df)==n_before: break
res["after_filter"]=len(df); res["removed_by_core"]=res["after_pair"]-len(df)
uid={u:i for i,u in enumerate(sorted(df.user_id.unique()))}; iid={p:i for i,p in enumerate(sorted(df.product_id.unique()))}
df["u"]=df.user_id.map(uid); df["i"]=df.product_id.map(iid); nU,nI=len(uid),len(iid); res["final_users"]=nU; res["final_items"]=nI
res["final_sparsity"]=1-len(df)/(nU*nI); res["final_rating_dist"]=df.rating.value_counts().sort_index().to_dict()
# chronological per-user split: oldest 70% train, next 10% validation, newest 20% test
df=df.sort_values(["u","timestamp","i"]); df["pos"]=df.groupby("u").cumcount(); df["n"]=df.groupby("u").u.transform("size")
fr=df.pos/df.n; tr=df[fr<.7]; va=df[(fr>=.7)&(fr<.8)]; te=df[fr>=.8]
res["split"]={"train":len(tr),"val":len(va),"test":len(te),"total":len(df)}
mu=tr.rating.mean()
def arr(d): return d.u.values,d.i.values,d.rating.values.astype(float)
(trU,trI,trR),(vaU,vaI,vaR),(teU,teI,teR)=arr(tr),arr(va),arr(te)
def rmse(p,y): return float(np.sqrt(np.mean((p-y)**2)))
def mae(p,y): return float(np.mean(np.abs(p-y)))

# ranking eval: relevant = test items rated>=4 ; candidates exclude train+val items
seen=np.zeros((nU,nI),bool); seen[trU,trI]=True; seen[vaU,vaI]=True
rel=np.zeros((nU,nI),bool); rel[teU,teI]=True
def ranking(S,K=10):
    S=S.copy(); S[seen]=-1e9; top=np.argpartition(-S,K,axis=1)[:,:K]
    o=np.take_along_axis(S,top,1).argsort(1)[:,::-1]; top=np.take_along_axis(top,o,1)
    hit=np.take_along_axis(rel,top,1); nrel=rel.sum(1); ok=nrel>0
    prec=(hit.sum(1)/K)[ok].mean(); rec=(hit.sum(1)/np.maximum(nrel,1))[ok].mean(); hr=(hit.sum(1)>0)[ok].mean()
    disc=1/np.log2(np.arange(2,K+2)); dcg=(hit*disc).sum(1); idcg=np.array([disc[:min(n,K)].sum() for n in nrel]); ndcg=(dcg/np.maximum(idcg,1e-9))[ok].mean()
    return dict(P10=float(prec),R10=float(rec),HR10=float(hr),NDCG10=float(ndcg))
results={}; curves={}

# ---------- Model 1: bias baseline (global mean + user/item bias, regularised) ----------
t=time.time(); bu=np.zeros(nU); bi=np.zeros(nI); lam=10
for _ in range(10):
    bi=np.bincount(trI,trR-mu-bu[trU],nI)/(np.bincount(trI,minlength=nI)+lam)
    bu=np.bincount(trU,trR-mu-bi[trI],nU)/(np.bincount(trU,minlength=nU)+lam)
pb=lambda u,i: np.clip(mu+bu[u]+bi[i],1,5)
Sb=mu+bu[:,None]+bi[None,:]
results["Bias baseline"]=dict(RMSE=rmse(pb(teU,teI),teR),MAE=mae(pb(teU,teI),teR),time=time.time()-t)
# popularity (non-personalised) for ranking reference
pop_s=np.tile(np.bincount(trI[trR>=4],minlength=nI).astype(float),(nU,1)); pass

# ---------- Model 2: Matrix factorisation (biased SVD, SGD, numpy) ----------
def train_mf(d=24,lr=0.02,reg=0.06,ep=30):
    P=rng.normal(0,.1,(nU,d)); Q=rng.normal(0,.1,(nI,d)); b_u=np.zeros(nU); b_i=np.zeros(nI); hist=[]
    best=(9,None); N=len(trR); 
    for e in range(ep):
        idx=rng.permutation(N)
        for s in range(0,N,256):
            b=idx[s:s+256]; u,i,r=trU[b],trI[b],trR[b]
            pu,qi=P[u],Q[i]; err=r-(mu+b_u[u]+b_i[i]+(pu*qi).sum(1))
            np.add.at(b_u,u,lr*(err-reg*b_u[u])); np.add.at(b_i,i,lr*(err-reg*b_i[i]))
            np.add.at(P,u,lr*(err[:,None]*qi-reg*pu)); np.add.at(Q,i,lr*(err[:,None]*pu-reg*qi))
        pv=np.clip(mu+b_u[vaU]+b_i[vaI]+(P[vaU]*Q[vaI]).sum(1),1,5); ptr=np.clip(mu+b_u[trU]+b_i[trI]+(P[trU]*Q[trI]).sum(1),1,5)
        hist.append((rmse(ptr,trR),rmse(pv,vaR)))
        if hist[-1][1]<best[0]: best=(hist[-1][1],(P.copy(),Q.copy(),b_u.copy(),b_i.copy()))
    return best[1],hist
t=time.time(); (P,Q,b_u,b_i),hist=train_mf(); curves["Matrix factorisation"]=hist
pm=lambda u,i: np.clip(mu+b_u[u]+b_i[i]+(P[u]*Q[i]).sum(1),1,5)
Sm=mu+b_u[:,None]+b_i[None,:]+P@Q.T
results["Matrix factorisation"]=dict(RMSE=rmse(pm(teU,teI),teR),MAE=mae(pm(teU,teI),teR),time=time.time()-t)

# ---------- Model 3: Neural Collaborative Filtering (deep MLP, numpy, Adam) ----------
class NCF:
    def __init__(s,d=32,h=(64,32),seed=0):
        r=np.random.default_rng(seed); s.d=d
        s.P=r.normal(0,.1,(nU,d)); s.Q=r.normal(0,.1,(nI,d)); s.bu=np.zeros(nU); s.bi=np.zeros(nI)
        dims=[2*d]+list(h)+[1]; s.W=[r.normal(0,np.sqrt(2/dims[k]),(dims[k],dims[k+1])) for k in range(len(dims)-1)]; s.B=[np.zeros(dims[k+1]) for k in range(len(dims)-1)]
        s.params=[s.P,s.Q,s.bu,s.bi]+s.W+s.B; s.m=[np.zeros_like(p) for p in s.params]; s.v=[np.zeros_like(p) for p in s.params]; s.t=0
    def fwd(s,u,i,train=False,rate=0.0):
        x=np.concatenate([s.P[u],s.Q[i]],1); acts=[x]; masks=[]
        for k in range(len(s.W)):
            z=acts[-1]@s.W[k]+s.B[k]
            if k<len(s.W)-1:
                z=np.maximum(z,0)
                if train and rate>0: mk=(np.random.rand(*z.shape)>rate)/(1-rate); z=z*mk; masks.append(mk)
            acts.append(z)
        return mu+s.bu[u]+s.bi[i]+acts[-1][:,0],acts,masks
    def step(s,u,i,r,lr,wd,drop):
        p,acts,masks=s.fwd(u,i,True,drop); g=(2*(p-r)/len(r))[:,None]
        gW=[None]*len(s.W); gB=[None]*len(s.W); gb=g[:,0]
        d_=g
        for k in range(len(s.W)-1,-1,-1):
            gW[k]=acts[k].T@d_+wd*s.W[k]; gB[k]=d_.sum(0)
            if k>0:
                d_=d_@s.W[k].T
                if drop>0: d_=d_*masks[k-1]
                d_=d_*(acts[k]>0)
            else: dx=d_@s.W[k].T
        gP=np.zeros_like(s.P); gQ=np.zeros_like(s.Q); gbu=np.zeros(nU); gbi=np.zeros(nI)
        np.add.at(gP,u,dx[:,:s.d]); np.add.at(gQ,i,dx[:,s.d:]); np.add.at(gbu,u,gb); np.add.at(gbi,i,gb)
        gP+=wd*s.P; gQ+=wd*s.Q
        grads=[gP,gQ,gbu,gbi]+gW+gB; s.t+=1
        for k,(pp,gg) in enumerate(zip(s.params,grads)):
            s.m[k]=.9*s.m[k]+.1*gg; s.v[k]=.999*s.v[k]+.001*gg*gg
            pp-=lr*(s.m[k]/(1-.9**s.t))/(np.sqrt(s.v[k]/(1-.999**s.t))+1e-8)
    def predict(s,u,i): return np.clip(s.fwd(u,i)[0],1,5)
    def full_scores(s):
        S=np.zeros((nU,nI))
        for a in range(0,nU,300):
            u=np.repeat(np.arange(a,min(a+300,nU)),nI); i=np.tile(np.arange(nI),min(300,nU-a)); S[a:a+300]=s.fwd(u,i)[0].reshape(-1,nI)
        return S
t=time.time(); net=NCF(); best=(9,None); hist=[]; N=len(trR); pat=0
for e in range(40):
    idx=rng.permutation(N)
    for sI in range(0,N,512):
        b=idx[sI:sI+512]; net.step(trU[b],trI[b],trR[b],lr=0.003,wd=3e-4,drop=0.2)
    ptr=net.predict(trU[:20000],trI[:20000]); pv=net.predict(vaU,vaI); hist.append((rmse(ptr,trR[:20000]),rmse(pv,vaR)))
    if hist[-1][1]<best[0]-1e-4: best=(hist[-1][1],[p.copy() for p in net.params]); pat=0
    else: pat+=1
    if pat>=6: break
for p,bp in zip(net.params,best[1]): p[...]=bp
curves["Neural CF (deep)"]=hist; res["ncf_epochs"]=len(hist)
results["Neural CF (deep)"]=dict(RMSE=rmse(net.predict(teU,teI),teR),MAE=mae(net.predict(teU,teI),teR),time=time.time()-t)
res["results"]=results


# ---------- implicit-feedback top-N ranking (the real recommendation task) ----------
sig=lambda x:1/(1+np.exp(-np.clip(x,-30,30)))
class Rank:
    """deep=False -> matrix factorisation (dot product). deep=True -> NeuMF: GMF branch + MLP branch."""
    def __init__(s,deep,d=32,h=(64,32),seed=0):
        r=np.random.default_rng(seed); s.deep=deep; s.d=d
        s.Pg=r.normal(0,.1,(nU,d)); s.Qg=r.normal(0,.1,(nI,d)); s.bi=np.zeros(nI)
        s.params=[s.Pg,s.Qg,s.bi]
        if deep:
            s.Pm=r.normal(0,.1,(nU,d)); s.Qm=r.normal(0,.1,(nI,d)); dims=[2*d]+list(h)
            s.W=[r.normal(0,np.sqrt(2/dims[k]),(dims[k],dims[k+1])) for k in range(len(h))]; s.B=[np.zeros(dims[k+1]) for k in range(len(h))]
            s.wo=r.normal(0,.1,(d+h[-1],)); s.params+= [s.Pm,s.Qm]+s.W+s.B+[s.wo]
        else: s.wo=np.ones(d)*1.0; 
        s.m=[np.zeros_like(p) for p in s.params]; s.v=[np.zeros_like(p) for p in s.params]; s.t=0
    def fwd(s,u,i):
        g=s.Pg[u]*s.Qg[i]
        if not s.deep: return g.sum(1)+s.bi[i],(g,)
        a=[np.concatenate([s.Pm[u],s.Qm[i]],1)]
        for k in range(len(s.W)): a.append(np.maximum(a[-1]@s.W[k]+s.B[k],0))
        z=np.concatenate([g,a[-1]],1); return z@s.wo+s.bi[i],(g,a,z)
    def step(s,u,i,y,lr,wd):
        o,c=s.fwd(u,i); d_o=((sig(o)-y)/len(y))
        gP=np.zeros_like(s.Pg); gQ=np.zeros_like(s.Qg); gbi=np.bincount(i,d_o,nI)
        if not s.deep:
            np.add.at(gP,u,d_o[:,None]*s.Qg[i]); np.add.at(gQ,i,d_o[:,None]*s.Pg[u]); grads=[gP+wd*s.Pg,gQ+wd*s.Qg,gbi]
        else:
            g,a,z=c; gwo=z.T@d_o; dz=d_o[:,None]*s.wo[None,:]; dg=dz[:,:s.d]; dh=dz[:,s.d:]
            np.add.at(gP,u,dg*s.Qg[i]); np.add.at(gQ,i,dg*s.Pg[u])
            L=len(s.W); gW=[None]*L; gB=[None]*L
            for k in range(L-1,-1,-1):
                dh=dh*(a[k+1]>0); gW[k]=a[k].T@dh+wd*s.W[k]; gB[k]=dh.sum(0); dh=dh@s.W[k].T
            gPm=np.zeros_like(s.Pm); gQm=np.zeros_like(s.Qm); np.add.at(gPm,u,dh[:,:s.d]); np.add.at(gQm,i,dh[:,s.d:])
            grads=[gP+wd*s.Pg,gQ+wd*s.Qg,gbi,gPm+wd*s.Pm,gQm+wd*s.Qm]+gW+gB+[gwo]
        s.t+=1
        for k,(pp,gg) in enumerate(zip(s.params,grads)):
            s.m[k]=.9*s.m[k]+.1*gg; s.v[k]=.999*s.v[k]+.001*gg*gg
            pp-=lr*(s.m[k]/(1-.9**s.t))/(np.sqrt(s.v[k]/(1-.999**s.t))+1e-8)
    def scores(s):
        S=np.zeros((nU,nI)); B=250
        for a in range(0,nU,B):
            n=min(B,nU-a); u=np.repeat(np.arange(a,a+n),nI); i=np.tile(np.arange(nI),n); S[a:a+n]=s.fwd(u,i)[0].reshape(n,nI)
        return S
def val_ndcg(S):
    Sv=S.copy(); Sv[np.zeros_like(seen)]=Sv[np.zeros_like(seen)]; return None
trseen=np.zeros((nU,nI),bool); trseen[trU,trI]=True
vrel=np.zeros((nU,nI),bool); vrel[vaU,vaI]=True
def rank_val(S,K=10):
    S=S.copy(); S[trseen]=-1e9; top=np.argpartition(-S,K,axis=1)[:,:K]; hit=np.take_along_axis(vrel,top,1); ok=vrel.sum(1)>0
    return float((hit.sum(1)/K)[ok].mean())
impl={}; impl_res={}; ihist={}
pop_cnt=np.bincount(trI,minlength=nI).astype(float); impl["Popularity baseline"]=np.tile(pop_cnt,(nU,1))
impl_res["Popularity baseline"]=dict(**ranking(impl["Popularity baseline"]),time=0.0)
NEG=4
tune_log=[]
def train_rank(name,deep,ep,lr,wd,seed=0,store=True):
    global rng
    if seed: rng=np.random.default_rng(1000+seed)
    t=time.time(); m=Rank(deep,seed=seed); best=(-1,None); hist=[]; pat=0; N=len(trU)
    for e in range(ep):
        nu=np.repeat(trU,NEG); ni=rng.integers(0,nI,len(nu)); keep=~trseen[nu,ni]; nu,ni=nu[keep],ni[keep]
        U_=np.concatenate([trU,nu]); I_=np.concatenate([trI,ni]); Y=np.concatenate([np.ones(N),np.zeros(len(nu))]); idx=rng.permutation(len(Y))
        for sI in range(0,len(Y),1024):
            b=idx[sI:sI+1024]; m.step(U_[b],I_[b],Y[b],lr,wd)
        if True:
            S=m.scores(); pv=rank_val(S); hist.append((e,pv))
            if pv>best[0]: best=(pv,[p.copy() for p in m.params],e); pat=0
            else: pat+=1
            if pat>=4: break
    for p,bp in zip(m.params,best[1]): p[...]=bp
    S=m.scores()
    if not store: return ranking(S)
    tune_log.append(dict(model=name,lr=lr,wd=wd,val_P10=best[0],best_epoch=best[2]+1))
    if name not in impl_val or best[0]>impl_val[name]:
        impl_val[name]=best[0]; ihist[name]=hist; impl[name]=S; impl_res[name]=dict(**ranking(S),time=time.time()-t,best_epoch=best[2]+1,params=int(sum(p.size for p in m.params)),lr=lr,wd=wd)
impl_val={}
for lr_,wd_ in [(0.01,1e-5),(0.01,1e-4),(0.005,3e-4)]: train_rank("Matrix factorisation",False,30,lr_,wd_)
for lr_,wd_ in [(0.003,1e-5),(0.002,1e-4),(0.002,3e-4)]: train_rank("Neural CF (deep)",True,30,lr_,wd_)
res["tune_log"]=tune_log
# robustness: retrain the selected configuration with 4 further random seeds (seed 0 is the run above)
seed_runs={"Matrix factorisation":[{k:impl_res["Matrix factorisation"][k] for k in ("P10","R10","HR10","NDCG10")}],"Neural CF (deep)":[{k:impl_res["Neural CF (deep)"][k] for k in ("P10","R10","HR10","NDCG10")}]}
for sd in range(1,5):
    for nm,dp in [("Matrix factorisation",False),("Neural CF (deep)",True)]:
        seed_runs[nm].append(train_rank(nm,dp,30,impl_res[nm]["lr"],impl_res[nm]["wd"],seed=sd,store=False))
res["seed_stats"]={nm:{k:[float(np.mean([r[k] for r in rs_])),float(np.std([r[k] for r in rs_]))] for k in ("P10","R10","HR10","NDCG10")} for nm,rs_ in seed_runs.items()}
res["seed_runs"]=seed_runs
res["impl_results"]=impl_res; res["ihist"]=ihist
fig,ax=plt.subplots(figsize=(6,3.5))
for k,h in ihist.items(): h=np.array(h); ax.plot(h[:,0]+1,h[:,1],"o-",label=k)
ax.set_xlabel("epoch"); ax.set_ylabel("validation Precision@10"); ax.set_title("Top-N training progress"); ax.legend(); fig.tight_layout(); fig.savefig(OUT+"res_rank_curve.png",dpi=160); plt.close()

# ---------- plots ----------
fig,ax=plt.subplots(1,2,figsize=(9,3.6))
for k,h in curves.items():
    h=np.array(h); ax[0].plot(h[:,1],label=k); 
ax[0].set_title("Validation RMSE per epoch"); ax[0].set_xlabel("epoch"); ax[0].legend(); 
h=np.array(curves["Neural CF (deep)"]); ax[1].plot(h[:,0],label="train"); ax[1].plot(h[:,1],label="validation"); ax[1].set_title("Neural CF learning curve"); ax[1].set_xlabel("epoch"); ax[1].legend()
fig.tight_layout(); fig.savefig(OUT+"res_curves.png",dpi=160); plt.close()
names=list(results); fig,ax=plt.subplots(1,2,figsize=(9,3.5)); cols=["#9ecae1","#fdae6b","#232f3e"]
ax[0].bar(names,[results[n]["RMSE"] for n in names],color=cols); ax[0].set_ylim(0.9,1.1); ax[0].set_title("Rating prediction: test RMSE (lower better)"); ax[0].tick_params(axis="x",rotation=20)
for i_,n in enumerate(names): ax[0].text(i_,results[n]["RMSE"]+.003,f'{results[n]["RMSE"]:.3f}',ha="center",fontsize=8)
inames=["Popularity baseline","Matrix factorisation","Neural CF (deep)"]
mv=[impl_res["Popularity baseline"]["NDCG10"]]+[res["seed_stats"][n]["NDCG10"][0] for n in inames[1:]]; sv=[0]+[res["seed_stats"][n]["NDCG10"][1] for n in inames[1:]]
ax[1].bar(inames,mv,yerr=sv,capsize=4,color=cols); ax[1].set_title("Top-10 ranking: NDCG@10, mean of 5 seeds (higher better)",fontsize=10); ax[1].tick_params(axis="x",rotation=20)
for i_,n in enumerate(inames): ax[1].text(i_,mv[i_]+sv[i_]+.001,f'{mv[i_]:.3f}',ha="center",fontsize=8)
fig.tight_layout(); fig.savefig(OUT+"res_compare.png",dpi=160); plt.close()
bestm=min(names[1:],key=lambda n:results[n]["RMSE"])
pr={"Bias baseline":pb(teU,teI),"Matrix factorisation":pm(teU,teI),"Neural CF (deep)":net.predict(teU,teI)}[bestm]
fig,ax=plt.subplots(1,2,figsize=(9,3.5)); ax[0].hist(pr-teR,bins=40,color="#ff9900"); ax[0].set_title(f"Residuals ({bestm})")
mp=pd.DataFrame({"a":teR,"p":pr}).groupby("a").p.mean(); ax[1].plot(mp.index,mp.values,"o-",color="#232f3e",label="mean prediction"); ax[1].plot([1,5],[1,5],"--",color="gray",label="ideal"); ax[1].set_xlabel("actual rating"); ax[1].set_title("Mean predicted vs actual"); ax[1].legend()
fig.tight_layout(); fig.savefig(OUT+"res_resid.png",dpi=160); plt.close()
# per-activity RMSE (cold-ish users)
act=np.bincount(trU,minlength=nU)[teU]; bins=pd.cut(act,[0,4,6,10,10000],labels=["<=4","5-6","7-10",">10"]); 
pa={n:p for n,p in {"Bias baseline":pb(teU,teI),"Matrix factorisation":pm(teU,teI),"Neural CF (deep)":net.predict(teU,teI)}.items()}
seg=pd.DataFrame({n:[rmse(p[bins==b],teR[bins==b]) for b in bins.categories] for n,p in pa.items()},index=bins.categories); res["segment_rmse"]=seg.round(4).to_dict(); res["segment_n"]=[int((bins==b).sum()) for b in bins.categories]
fig,ax=plt.subplots(figsize=(6.5,3.5)); seg.plot(kind="bar",ax=ax,color=cols); ax.set_xlabel("train ratings of user"); ax.set_ylabel("RMSE"); ax.set_title("Test RMSE by user activity"); ax.tick_params(axis="x",rotation=0)
fig.tight_layout(); fig.savefig(OUT+"res_segment.png",dpi=160); plt.close()
# sample recommendations
inv_i={v:k for k,v in iid.items()}; inv_u={v:k for k,v in uid.items()}; pop_of=np.bincount(trI,minlength=nI)
samples=[]
for u in [0,500,1500]:
    s=impl['Neural CF (deep)'][u].copy(); s[seen[u]]=-1e9; top=np.argsort(-s)[:5]; samples.append((inv_u[u],[(inv_i[j],int(pop_of[j]),round(float(s[j]),2),bool(rel[u,j])) for j in top]))
res["rec_samples"]=samples
# rating predictions sample
rs=te.sample(5,random_state=7); res["pred_samples"]=[(r.user_id,r.product_id,int(r.review_length),int(r.helpful_votes),int(r.rating),round(float(pb(np.array([r.u]),np.array([r.i]))[0]),2),round(float(pm(np.array([r.u]),np.array([r.i]))[0]),2),round(float(net.predict(np.array([r.u]),np.array([r.i]))[0]),2)) for r in rs.itertuples()]
res["hyper"]=dict(mu=float(mu))
json.dump(res,open("results.json","w"),indent=1,default=str)
print(json.dumps(res["results"],indent=1)); print(json.dumps(res["impl_results"],indent=1)); print(res['split'],res['final_users'],res['final_items'],res['ncf_epochs'])
