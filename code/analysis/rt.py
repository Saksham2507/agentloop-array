import time,numpy as np,sys,platform,os
sys.argv=['x']; os.environ['AL_ROOT']='/nonexistent'
src=open('ana2.py').read().split('# ---------- 1.')[0]; exec(src)
from sklearn.linear_model import LogisticRegression as LR
rng=np.random.RandomState(0)
for K in (77,150):
    P=rng.dirichlet(np.ones(K)*0.1,30).astype(np.float32); a=rng.dirichlet(np.ones(K)*0.1); d={"pX":P,"rdX":np.repeat([0,1,2],10),"p0":a}
    for _ in range(50): anch(d,"X")
    t=time.perf_counter(); N=2000
    for _ in range(N): f=anch(d,"X")
    tf=(time.perf_counter()-t)/N
    X=rng.randn(200,11); y=rng.randint(0,2,200); m=pipe().fit(X,y)
    t=time.perf_counter()
    for _ in range(N): m.predict_proba(f[None])
    tp=(time.perf_counter()-t)/N
    print("K=%d classes, 30-message campaign: feature recomputation %.3f ms, scoring %.3f ms; state per campaign %d floats (%.1f KB float32)"%(K,tf*1e3,tp*1e3,K+30*K,(K+30*K)*4/1024))
print(platform.processor() or platform.machine(), os.cpu_count(),"CPUs", platform.python_version())
