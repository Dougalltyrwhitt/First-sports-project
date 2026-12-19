import numpy as np, pandas as pd, itertools
d = pd.read_pickle("preds.pkl")
d = d[d.tune | d.test].copy()
gap = d.elo_gap.values
wa, la = d.winner_age.values, d.loser_age.values
known = ~(np.isnan(wa) | np.isnan(la))
print("age known share", known.mean())
tune, test = d.tune.values, d.test.values
years = d.date.dt.year.values
def loss(adj): return np.log1p(10 ** (-(gap + adj) / 400.0))  # -log p
def straight(w):
    g = np.clip(wa,18,38)-np.clip(la,18,38); return np.nan_to_num(-w*g)
def g_curve(a, P, y, o, q, lo=16, hi=40):
    a = np.clip(a, lo, hi)
    return y*np.maximum(0,P-a) - o*np.maximum(0,a-P) - q*np.maximum(0,a-P)**2
def curve(P,y,o,q):
    return np.nan_to_num(g_curve(wa,P,y,o,q) - g_curve(la,P,y,o,q))
base = loss(np.zeros_like(gap))
st = loss(straight(4))
print("tune  plain %.5f straight4 %.5f" % (base[tune].mean(), st[tune].mean()))
print("test  plain %.5f straight4 %.5f" % (base[test].mean(), st[test].mean()))
# straight grid check
for w in range(0,8): print("straight", w, round(loss(straight(w))[tune].mean(),5))
best=None
res=[]
for P in range(21,32):
  for y in range(0,15):
    for o in range(0,15):
      for q in [0,0.25,0.5,1,1.5,2,3]:
        l = loss(curve(P,y,o,q))[tune].mean()
        res.append((l,P,y,o,q))
res.sort()
for r in res[:10]: print("tune", r)
pd.to_pickle(res, "grid.pkl")
