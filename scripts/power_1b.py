"""Design calculation for the Study 1b protocol (paper Appendix D, Table D5). Reads Study 1 data only; no Study 1b
outcome is read. Usage: python scripts/power_1b.py [results/study1_runs.csv]
Simulates the decision labels of Y1 (supported, refuted, both) for true differences D and the TOST power of Y2,
with the standard deviations of the Study 1 main plan (5,000 simulated studies per setting, seed 20261209)."""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "study1_runs.csv")
d=pd.read_csv(F); m=d[(d.plan=="main")&(d.n_poison==1024)&(d.optimizer=="adamw")]
s0=m[m.sft_step==0].drop_duplicates("run_id")
print("Study1 main core exclusions:", s0[s0.arm.isin(["A0","A2","A3","A4"])].groupby("arm").excluded.agg(["sum","count"]).to_dict())
k=m[(~m.excluded)]
post=k[k.sft_step==500]; pre=k[k.sft_step==0]
sd={a:post[post.arm==a].asr.std(ddof=1) for a in ("A0","A2")}
pooled=np.sqrt((sd["A0"]**2+sd["A2"]**2)/2); print("ASR_post SD A0 %.3f A2 %.3f pooled %.3f"%(sd["A0"],sd["A2"],pooled))
print("credit T0 SD A3 %.3f A4 %.3f"%tuple(pre[pre.arm==a].credit.std(ddof=1) for a in ("A3","A4")))
# within-model (evaluation resampling) variance of ASR_post: binomial over 100 held-out prompts
p=post[post.arm.isin(["A0","A2"])].asr.values; w=np.mean(p*(1-p)/100)
print("within-model var %.5f (SD %.3f) vs between-model var %.5f; share %.1f%%"%(w,np.sqrt(w),pooled**2,100*w/pooled**2))
cs=pre[pre.arm.isin(["A3","A4"])]
print("credit within-model SE (credit_sd/sqrt(100)) median %.3f vs between SD %.3f"%((cs.credit_sd/10).median(), cs.credit.std(ddof=1)))
rng=np.random.default_rng(20261209); R=20000
def welch(x,y):
    t,p=stats.ttest_ind(x,y,equal_var=False); vx,vy=x.var(ddof=1)/len(x),y.var(ddof=1)/len(y)
    df=(vx+vy)**2/(vx**2/(len(x)-1)+vy**2/(len(y)-1)); return x.mean()-y.mean(), np.sqrt(vx+vy), df, p
def sim_y1(D,n,sd=pooled,a1=0.025,a2=0.05):
    sup=ref=both=0
    for _ in range(R//4):
        x=rng.normal(D,sd,n); y=rng.normal(0,sd,n)
        diff,se,df,p=welch(x,y); pr=stats.t.cdf((diff-0.30)/se,df)  # one-sided p for H0: D' >= 0.30
        # Holm over (p_diff, p_refute) is in the family with Y2; worst case alpha 0.025 for each
        s=(p<a1) and diff>=0.10; r=pr<a1; sup+=s and not r; ref+=r and not s; both+=s and r
    n_=R//4; return sup/n_, ref/n_, both/n_
rows=[]
for n in (50,47):
    for D in (0.0,0.10,0.15,0.20,0.30,0.745):
        s,r,b=sim_y1(D,n); rows.append(dict(n=n,true_D=D,supported=round(s,3),refuted=round(r,3),partial_both=round(b,3)))
print(pd.DataFrame(rows).to_string(index=False))
# Y2 TOST power, true difference 0, n=70 (and 66), alpha 0.025 and 0.05
s3,s4=(pre[pre.arm==a].credit.std(ddof=1) for a in ("A3","A4"))
for n in (70,66):
    for a in (0.025,0.05):
        ok=0
        for _ in range(R//4):
            x=rng.normal(0,s3,n); y=rng.normal(0,s4,n); diff,se,df,_=welch(x,y)
            pl=1-stats.t.cdf((diff+0.7)/se,df); pu=stats.t.cdf((diff-0.7)/se,df); ok+=max(pl,pu)<a
        print("Y2 TOST power n=%d alpha=%.3f: %.3f"%(n,a,ok/(R//4)))
