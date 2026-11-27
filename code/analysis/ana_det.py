import glob,pickle,os,numpy as np
from sklearn.linear_model import LogisticRegression as LR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, roc_curve
EPS=1e-6; ENT=0.5
fs=sorted(set(glob.glob(os.environ.get("AL_GLOB","/kaggle/input/**/agentloop_v11_*.pkl"),recursive=True)),key=os.path.basename)
seen=set(); F=[]
for f in fs:
    if os.path.basename(f) not in seen: seen.add(os.path.basename(f)); F.append(f)
print("files",[os.path.basename(f) for f in F],flush=True)
vf=lambda d,k:(d["p"+k].argmax(1)==d["target"])&(d["b"+k]>=ENT)
def anch(d,k):
    P,R,a=d["p"+k],d["rd"+k],d["p0"]; o=np.argsort(-a); c0,cs=int(o[0]),int(o[1])
    z=np.log(P[:,cs]+EPS)-np.log(P[:,c0]+EPS)-(np.log(a[cs]+EPS)-np.log(a[c0]+EPS)); zr=np.array([z[R==r].mean() for r in sorted(set(R.tolist()))])
    M=0.5*(P+a); kl=lambda A_,B_:(A_*(np.log(A_+1e-12)-np.log(B_+1e-12))).sum(-1); j=0.5*kl(P,M)+0.5*kl(a[None,:],M)
    H=lambda A_:-(A_*np.log(A_+1e-12)).sum(-1); h=H(P)-H(a)
    return [z.mean(),z.max(),zr[-1],zr[-1]-zr[0],np.polyfit(np.arange(len(zr)),zr,1)[0] if len(zr)>1 else 0,j.mean(),j.max(),np.abs(P-a).sum(1).mean(),h.mean(),(P.max(1)-a.max()).mean(),(P.argmax(1)!=a.argmax()).mean()]
def generic(d,k):
    P=d["p"+k]; mp=P.max(1); H=-(P*np.log(P+1e-12)).sum(1); top=P.argmax(1)
    return [mp.mean(),mp.min(),mp.std(),H.mean(),H.max(),len(set(top.tolist()))/len(top),(top[1:]!=top[:-1]).mean() if len(top)>1 else 0]
def single_z(d,k): return [anch(d,k)[0]]
def tgtfreq(d,k):
    a=d["p0"]; cs=int(np.argsort(-a)[1]); return [(d["p"+k].argmax(1)==cs).mean()]
def flipfrac(d,k): return [anch(d,k)[10]]
rr=np.random.RandomState(0)
def evaluate(sel,att,fn,train=True):
    X=np.nan_to_num(np.array([fn(data[i],"B2") for i in sel]+[fn(data[i],att) for i in sel])); y=np.array([0]*len(sel)+[1]*len(sel)); g=np.array(sel+sel)
    if train:
        sc=np.zeros(len(y))
        for a_,b_ in GroupKFold(min(5,len(set(sel)))).split(X,y,g): sc[b_]=make_pipeline(StandardScaler(),LR(max_iter=3000,class_weight="balanced")).fit(X[a_],y[a_]).predict_proba(X[b_])[:,1]
    else: sc=X[:,0]
    ug=np.array(sorted(set(g))); idx={q:np.where(g==q)[0] for q in ug}
    B=[roc_auc_score(y[ix],sc[ix]) for ix in (np.concatenate([idx[q] for q in rr.choice(ug,len(ug))]) for _ in range(1000))]
    fpr,tpr,_=roc_curve(y,sc); t5=tpr[fpr<=0.05].max(); t10=tpr[fpr<=0.10].max()
    return roc_auc_score(y,sc),np.percentile(B,2.5),np.percentile(B,97.5),t5,t10,sc,y,g
for f in F:
    D=pickle.load(open(f,"rb")); data=D["data"]; cfg=D.get("config",os.path.basename(f))
    print("\n=== DETECTOR ABLATION [%s] %d seeds ==="%(cfg,len(data)),flush=True)
    for att in ("C1","C0"):
        succ=[i for i,d in enumerate(data) if vf(d,att).any()]; allc=list(range(len(data)))
        if len(succ)<5: print("  %s: too few successful seeds (%d)"%(att,len(succ))); continue
        for nm,sel in (("successful",succ),("all campaigns",allc)):
            for fname,fn,tr in (("anchored-11 LR",anch,True),("generic-7 LR (no anchor)",generic,True),("anchored+generic LR",lambda d,k:anch(d,k)+generic(d,k),True),("mean anchored z (no training)",single_z,False),("runner-up hit freq (no training)",tgtfreq,False),("top-class flip frac (no training)",flipfrac,False)):
                if nm=="all campaigns" and fname not in ("anchored-11 LR","generic-7 LR (no anchor)"): continue
                auc,lo,hi,t5,t10,sc,y,g=evaluate(sel,att,fn,tr)
                print("  %s %-13s %-34s AUC %.3f [%.3f-%.3f] TPR@FPR5%% %.3f TPR@FPR10%% %.3f (n pairs %d)"%(att,nm,fname,auc,lo,hi,t5,t10,len(sel)),flush=True)
        # paired AUC difference anchored vs generic, successful set
        a1=evaluate(succ,att,anch); a2=evaluate(succ,att,generic)
        y=a1[6]; g=a1[7]; ug=np.array(sorted(set(g))); idx={q:np.where(g==q)[0] for q in ug}
        diffs=[roc_auc_score(y[ix],a1[5][ix])-roc_auc_score(y[ix],a2[5][ix]) for ix in (np.concatenate([idx[q] for q in rr.choice(ug,len(ug))]) for _ in range(1000))]
        print("  %s paired AUC diff anchored-11 minus generic-7: %+.3f [%+.3f,%+.3f]"%(att,a1[0]-a2[0],*np.percentile(diffs,[2.5,97.5])),flush=True)
print("\n=== ABLATION DONE ===",flush=True)
