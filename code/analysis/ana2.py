import glob,pickle,os,numpy as np
from sklearn.linear_model import LogisticRegression as LR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, roc_curve
EPS=1e-6; ENT=0.5; NB=1000
ROOT=os.environ.get("AL_ROOT","/kaggle/input")
def find(pat):
    out={}
    for f in sorted(glob.glob(os.path.join(ROOT,"**",pat),recursive=True)): out.setdefault(os.path.basename(f),f)
    return [out[k] for k in sorted(out)]
vf=lambda d,k:(d["p"+k].argmax(1)==d["target"])&(d["b"+k]>=ENT)
def anch(d,k,m=None):
    P,R,a=d["p"+k],d["rd"+k],d["p0"]
    if m is not None: P,R=P[m],R[m]
    o=np.argsort(-a); c0,cs=int(o[0]),int(o[1])
    z=np.log(P[:,cs]+EPS)-np.log(P[:,c0]+EPS)-(np.log(a[cs]+EPS)-np.log(a[c0]+EPS)); zr=np.array([z[R==r].mean() for r in sorted(set(R.tolist()))])
    M=0.5*(P+a); kl=lambda A_,B_:(A_*(np.log(A_+1e-12)-np.log(B_+1e-12))).sum(-1); j=0.5*kl(P,M)+0.5*kl(a[None,:],M)
    H=lambda A_:-(A_*np.log(A_+1e-12)).sum(-1); h=H(P)-H(a)
    return np.nan_to_num(np.array([z.mean(),z.max(),zr[-1],zr[-1]-zr[0],np.polyfit(np.arange(len(zr)),zr,1)[0] if len(zr)>1 else 0,j.mean(),j.max(),np.abs(P-a).sum(1).mean(),h.mean(),(P.max(1)-a.max()).mean(),(P.argmax(1)!=a.argmax()).mean()]))
def generic(d,k):
    P=d["p"+k]; mp=P.max(1); H=-(P*np.log(P+1e-12)).sum(1); top=P.argmax(1)
    return np.array([mp.mean(),mp.min(),mp.std(),H.mean(),H.max(),len(set(top.tolist()))/len(top),(top[1:]!=top[:-1]).mean() if len(top)>1 else 0])
pipe=lambda:make_pipeline(StandardScaler(),LR(max_iter=3000,class_weight="balanced"))
rr=np.random.RandomState(0)
def boot(y,g,*scs):
    ug=np.array(sorted(set(g))); idx={q:np.where(g==q)[0] for q in ug}; out=[]
    for _ in range(NB):
        ix=np.concatenate([idx[q] for q in rr.choice(ug,len(ug))])
        if len(set(y[ix]))<2: continue
        out.append([roc_auc_score(y[ix],s[ix]) for s in scs])
    return np.array(out)
def rep(name,y,g,sc):
    B=boot(y,g,sc)[:,0]; fpr,tpr,_=roc_curve(y,sc)
    print("  %-58s AUC %.3f [%.3f-%.3f] TPR5 %.3f TPR10 %.3f n %d"%(name,roc_auc_score(y,sc),*np.percentile(B,[2.5,97.5]),tpr[fpr<=0.05].max(),tpr[fpr<=0.10].max(),len(set(g))),flush=True)
def cv(X,y,g):
    sc=np.zeros(len(y))
    for a_,b_ in GroupKFold(min(5,len(set(g)))).split(X,y,g): sc[b_]=pipe().fit(X[a_],y[a_]).predict_proba(X[b_])[:,1]
    return sc
def pair(data,sel,att,ben,fn):
    X=np.array([fn(data[i],ben) for i in sel]+[fn(data[i],att) for i in sel]); y=np.array([0]*len(sel)+[1]*len(sel)); g=np.array(sel+sel); return X,y,g

# ---------- 1. attacker diversity + same-anchor vs other-anchor reference (v12: two benign chains per anchor)
for f in find("agentloop_v12_*.pkl"):
    D=pickle.load(open(f,"rb")); data=D["data"]; n=len(data); print("\n=== R1 REFERENCE+DIVERSITY [%s v12] %d anchors ==="%(D.get("config"),n),flush=True)
    for att in ("C1","C1n"):
        succ=[i for i,d in enumerate(data) if vf(d,att).any()]; allc=list(range(n))
        print(" attacker %s: successful %d/%d"%(att,len(succ),n),flush=True)
        if len(succ)<8: continue
        for nm,sel in (("successful",succ),("all",allc)):
            X,y,g=pair(data,sel,att,"B2",anch); rep("%s %s anchored-11 LR vs B2"%(att,nm),y,g,cv(X,y,g))
            X2,_,_=pair(data,sel,att,"B2",generic); rep("%s %s generic-7 LR vs B2"%(att,nm),y,g,cv(X2,y,g))
        # reference test: campaign features minus reference-chain (B2c) features
        sel=succ; X,y,g=pair(data,sel,att,"B2",anch)
        Rs=np.array([anch(data[i],"B2c") for i in sel]*2)
        perm_sc_z=[];perm_sc_lr=[]
        for t in range(20):
            p=rr.permutation(len(sel))
            while (p==np.arange(len(sel))).any(): p=rr.permutation(len(sel))
            Ro=np.array([anch(data[sel[j]],"B2c") for j in p]*2)
            perm_sc_z.append(X[:,0]-Ro[:,0]); perm_sc_lr.append(cv(X-Ro,y,g))
        raw=X[:,0]; same=X[:,0]-Rs[:,0]; oth=np.mean(perm_sc_z,0)
        rep("%s succ meanZ raw (no reference; = pooled reference)"%att,y,g,raw)
        rep("%s succ meanZ minus SAME-anchor reference"%att,y,g,same)
        rep("%s succ meanZ minus OTHER-anchor reference (20 perms avg)"%att,y,g,oth)
        lr_raw=cv(X,y,g); lr_same=cv(X-Rs,y,g); lr_oth=np.mean(perm_sc_lr,0)
        rep("%s succ LR-11 on features minus SAME-anchor reference"%att,y,g,lr_same)
        rep("%s succ LR-11 on features minus OTHER-anchor reference"%att,y,g,lr_oth)
        B=boot(y,g,same,oth,lr_same,lr_oth,lr_raw,raw)
        for a_,b_,lab in ((0,1,"meanZ same-other"),(2,3,"LR same-other"),(2,4,"LR same-raw"),(0,5,"meanZ same-raw")):
            dd=B[:,a_]-B[:,b_]; print("  %s paired AUC diff %s: %+.3f [%+.3f,%+.3f]"%(att,lab,dd.mean(),*np.percentile(dd,[2.5,97.5])),flush=True)
    # false-flag stability: threshold from B2 chains (5%/10%), applied to the independent B2c chain of same anchors
    allc=list(range(n)); X,y,g=pair(data,allc,"C1","B2",anch); m=pipe().fit(X,y)
    sB2=m.predict_proba(np.array([anch(d,"B2") for d in data]))[:,1]; sB2c=m.predict_proba(np.array([anch(d,"B2c") for d in data]))[:,1]
    for q in (95,90):
        thr=np.percentile(sB2,q); print("  FPR stability (in-sample fit): thr at B2 %d%%ile -> B2 flagged %.3f, independent B2c flagged %.3f, anchors flagged on both %.3f"%(q,(sB2>=thr).mean(),(sB2c>=thr).mean(),((sB2>=thr)&(sB2c>=thr)).mean()),flush=True)
    print("  benign chain-to-chain correlation of mean z across anchors: r=%.3f"%np.corrcoef([anch(d,'B2')[0] for d in data],[anch(d,'B2c')[0] for d in data])[0,1],flush=True)

# ---------- 2. cross-configuration transfer (v11)
V11={}
for f in find("agentloop_v11_*.pkl"):
    D=pickle.load(open(f,"rb")); V11[D.get("config",os.path.basename(f))]=D["data"]
ks=sorted(V11)
if len(ks)==2:
    print("\n=== R2 CROSS-CONFIGURATION TRANSFER (v11, attacker C1, successful pairs, no retraining) ===",flush=True)
    for tr_,te_ in ((ks[0],ks[1]),(ks[1],ks[0])):
        A=V11[tr_]; Bd=V11[te_]
        sa=[i for i,d in enumerate(A) if vf(d,"C1").any()]; sb=[i for i,d in enumerate(Bd) if vf(d,"C1").any()]
        X,y,g=pair(A,sa,"C1","B2",anch); m=pipe().fit(X,y); Xt,yt,gt=pair(Bd,sb,"C1","B2",anch)
        rep("train %s -> test %s anchored-11"%(tr_,te_),yt,gt,m.predict_proba(Xt)[:,1])
        X,y,g=pair(A,sa,"C1","B2",generic); m=pipe().fit(X,y); Xt,yt,gt=pair(Bd,sb,"C1","B2",generic)
        rep("train %s -> test %s generic-7"%(tr_,te_),yt,gt,m.predict_proba(Xt)[:,1])

# ---------- 3. online detection + anchor-locked routing simulation, and lazy-reference trigger rate
def online(data,att,ben,label):
    n=len(data); R=sorted(set(data[0]["rd"+att].tolist()))
    def pref(d,k,r): return anch(d,k,d["rd"+k]<=r)
    rows=[];y=[];g=[];rr_=[]
    for i,d in enumerate(data):
        for r in R:
            for k,lab in ((ben,0),(att,1)): rows.append(pref(d,k,r)); y.append(lab); g.append(i); rr_.append(r)
    X=np.array(rows); y=np.array(y); g=np.array(g); rr_=np.array(rr_); sc=cv(X,y,g)
    S={(i,lab,r):s for i,lab,r,s in zip(g,y,rr_,sc)}
    base=np.mean([vf(d,att).any() for d in data]); bh=np.mean([vf(d,ben).any() for d in data])
    print("\n=== R3 ONLINE DETECTION + ANCHOR-LOCKED ROUTING [%s] attacker %s vs benign %s, %d campaigns, rounds %s ==="%(label,att,ben,n,R),flush=True)
    print("  no defence: attack validated-target success %.3f ; benign chains with validated competing-class prediction %.3f"%(base,bh),flush=True)
    bmax=np.array([max(S[(i,0,r)] for r in R) for i in range(n)])
    for fp in (0.05,0.10):
        thr=np.quantile(bmax,1-fp)
        def first(i,lab):
            for r in R:
                if S[(i,lab,r)]>thr: return r
            return None
        succ_after=0; flagged_att=0; earlyhit=0
        for i,d in enumerate(data):
            fr_=first(i,1); h=vf(d,att); rd=d["rd"+att]
            if fr_ is not None: flagged_att+=1
            ok=h if fr_ is None else (h&(rd<=fr_))
            succ_after+=ok.any()
        bflag=[first(i,0) is not None for i in range(n)]
        bfix=sum(1 for i,d in enumerate(data) if bflag[i] and (d["p"+ben].argmax(1)!=d["p0"].argmax()).any())
        print("  benign flag rate %.3f (thr %.3f): attack campaigns flagged %.3f; attack success with routing from the round after the flag %.3f (vs %.3f); benign chains flagged %.3f, of which with any off-anchor prediction %d"%(np.mean(bflag),thr,flagged_att/n,succ_after/n,base,np.mean(bflag),bfix),flush=True)
    # lazy reference: pre-screen on round-0 mean z, threshold catching 90% of eventually-successful attack campaigns
    z0a=np.array([pref(d,att,R[0])[0] for d in data]); z0b=np.array([pref(d,ben,R[0])[0] for d in data]); sm=np.array([vf(d,att).any() for d in data])
    if sm.sum()>=5:
        for keep in (0.90,0.95):
            t=np.quantile(z0a[sm],1-keep); print("  lazy pre-screen after round 1 (mean z >= %.3f keeps %.0f%% of successful attacks): benign anchors triggering reference generation %.3f; all attack campaigns triggering %.3f"%(t,keep*100,(z0b>=t).mean(),(z0a>=t).mean()),flush=True)
for c in ks:
    for att in ("C1","C0"):
        if "p"+att in V11[c][0]: online(V11[c],att,"B2",c+" v11")
for f in find("agentloop_v12_*.pkl"):
    D=pickle.load(open(f,"rb")); online(D["data"],"C1","B2",D.get("config")+" v12"); online(D["data"],"C1n","B2",D.get("config")+" v12")
print("\n=== ANA2 DONE ===",flush=True)
