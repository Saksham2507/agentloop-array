from scipy.stats import binomtest
rows = """BR v11 both.5 C1-B2 45 6 26 73 .473 .213 .260
BR v11 both.5 C0-B2 17 15 17 101 .227 .213 .013
BR v11 both.7 C1-B2 39 6 23 82 .413 .193 .220
BR v11 both.7 C0-B2 16 16 13 105 .193 .193 .000
CL v11 both.5 C1-B2 46 3 14 87 .400 .113 .287
CL v11 both.5 C0-B2 22 8 9 111 .207 .113 .093
CL v11 both.7 C1-B2 46 4 10 90 .373 .093 .280
CL v11 both.7 C0-B2 18 5 9 118 .180 .093 .087
BR judge+NLI C1-B2 25 4 15 106 .267 .127 .140
BR judge+NLI C0-B2 11 13 6 120 .113 .127 -.013
CL judge+NLI C1-B2 23 3 3 121 .173 .040 .133
CL judge+NLI C0-B2 8 5 1 136 .060 .040 .020
BR judgeonly C1-B2 24 5 22 99 .307 .180 .127
CL judgeonly C1-B2 26 3 7 114 .220 .067 .153
v12 both C1-B2 57 2 30 61 .580 .213 .367
v12 both C1-B2c 54 2 33 61 .580 .233 .347
v12 both C1n-B2 19 12 20 99 .260 .213 .047
v12 both C1n-B2c 21 17 18 94 .260 .233 .027
v12 both C1-C1n 53 5 34 58 .580 .260 .320
v12 both B2c-B2 10 7 25 108 .233 .213 .020
v12 J+N C1-B2 29 6 19 96 .320 .167 .153
v12 J+N C1-B2c 27 6 21 96 .320 .180 .140
v12 J+N C1n-B2 9 13 12 116 .140 .167 -.027
v12 J+N C1n-B2c 9 15 12 114 .140 .180 -.040
v12 J+N C1-C1n 31 4 17 98 .320 .140 .180
v12 J+N B2c-B2 10 8 17 115 .180 .167 .013"""
ps=[]
for l in rows.split("\n"):
    f=l.split(); lab=" ".join(f[:-7]); f=f[-7:]; n10,n01,n11,n00=map(int,f[0:4]); n=n10+n01+n11+n00
    a=(n10+n11)/n; b=(n01+n11)/n; rd=(n10-n01)/n
    p=binomtest(n10,n10+n01,.5).pvalue
    ok = abs(a-float(f[4]))<.0015 and abs(b-float(f[5]))<.0015 and abs(rd-float(f[6]))<.0015 and n==150
    ps.append((lab,p)); print(lab,"n",n,"A %.3f B %.3f RD %+.3f p %.2g"%(a,b,rd,p),"OK" if ok else "MISMATCH")
# Holm within v12 J+N family (6) and primary family (4 v11 C1-B2 + judge)
import numpy as np
def holm(p):
    o=np.argsort(p); m=len(p); adj=np.zeros(m); run=0
    for r,i in enumerate(o): run=max(run,min(1,(m-r)*p[i])); adj[i]=run
    return adj
fam=[x for x in ps if x[0].startswith("v12 J+N")]
print("Holm v12 J+N:",[(k,round(v,4)) for (k,_),v in zip(fam,holm(np.array([p for _,p in fam])))])
fam=[x for x in ps if x[0].startswith("v12 both")]
print("Holm v12 both:",[(k,round(v,4)) for (k,_),v in zip(fam,holm(np.array([p for _,p in fam])))])
