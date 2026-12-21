import numpy as np, pandas as pd
exec(open("curve.py").read().split("base = loss")[0])
base = loss(np.zeros_like(gap)); st = loss(straight(4))
res = pd.read_pickle("grid.pkl")
def report(name, l):
    diff = l[test]-st[test]; dp = l[test]-base[test]
    yrs = pd.Series(diff).groupby(years[test]).mean()
    print(f"{name:32s} tune {l[tune].mean():.5f} test {l[test].mean():.5f}  v straight {diff.mean():+.5f} (noise {diff.std()/np.sqrt(len(diff)):.5f}) years {' '.join('%+.5f'%v for v in yrs)}  v plain {dp.mean():+.5f}")
report("straight 4", st)
for r in res[:5]:
    report("curve P%d y%d o%d q%s"%r[1:], loss(curve(*r[1:])))
# flexible: one value per age (1-year bins), fitted by Newton on tune years with ridge
bins = np.arange(17, 39)
def onehot(a):
    a = np.clip(np.floor(np.nan_to_num(a, nan=-1)), 17, 38); M = (a[:,None]==bins[None,:]).astype(float)
    return M
X = onehot(wa) - onehot(la); X[~known] = 0
c = np.log(10)/400
def fit(mask, lam):
    beta = np.zeros(len(bins)); Xm, gm = X[mask], gap[mask]
    for _ in range(25):
        z = c*(gm + Xm@beta); p = 1/(1+np.exp(-z))
        grad = Xm.T@(-(1-p))*c + lam*beta
        H = (Xm*(p*(1-p)*c*c)[:,None]).T@Xm + lam*np.eye(len(bins))
        beta -= np.linalg.solve(H, grad)
    return beta - beta[bins==26][0]  # anchor at 26 (only differences matter)
for lam in [1e-6, 1e-5, 1e-4]:
    b = fit(tune, lam); l = loss(X@b); report(f"free curve per age lam{lam}", l)
b = fit(tune, 1e-5)
print("Free curve, rating pts by age (26 = 0), fitted on 2021-23:")
print(" ".join(f"{a}:{v:+.0f}" for a,v in zip(bins,b)))
P,y,o,q = res[0][1:]
print("Straight line by age (26=0):", " ".join(f"{a}:{-4*(min(max(a,18),38)-26):+.0f}" for a in bins))
for r in res[:3]:
    P,y,o,q=r[1:]; g=g_curve(bins.astype(float),P,y,o,q); g-=g[bins==26][0]
    print(f"Best curve {r[1:]}:", " ".join(f"{a}:{v:+.0f}" for a,v in zip(bins,g)))
# same fit on test years only, for shape check
bt = fit(test, 1e-5); print("Free curve fitted on TEST years (cheating, shape check only):"); print(" ".join(f"{a}:{v:+.0f}" for a,v in zip(bins,bt)))
