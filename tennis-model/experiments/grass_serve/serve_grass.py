"""Grass / fast-court big-server test on top of the full model (points won + age 4)."""
import numpy as np, pandas as pd
from collections import deque, defaultdict
preds = pd.read_pickle("/home/user/work/preds.pkl")
W, MINM = 30, 10
prof = defaultdict(lambda: deque(maxlen=W))
cols = {k: [] for k in ["w_ace_r","w_sv_r","w_rt_r","l_ace_r","l_sv_r","l_rt_r"]}
ok = (preds.w_svpt>20)&(preds.l_svpt>20)&preds.w_ace.notna()&preds.l_ace.notna()
def profile(d):
    if len(d) < MINM: return (np.nan,)*3
    a,s,sw,r,rw = (sum(x) for x in zip(*d))
    return a/s, sw/s, rw/r
for m, has in zip(preds[["winner_id","loser_id","w_ace","w_svpt","w_1stWon","w_2ndWon","l_ace","l_svpt","l_1stWon","l_2ndWon"]].itertuples(index=False), ok):
    for who,pid in (("w",m.winner_id),("l",m.loser_id)):
        a,s,r = profile(prof[pid])
        cols[f"{who}_ace_r"].append(a); cols[f"{who}_sv_r"].append(s); cols[f"{who}_rt_r"].append(r)
    if has:
        ww, lw = m.w_1stWon+m.w_2ndWon, m.l_1stWon+m.l_2ndWon
        prof[m.winner_id].append((m.w_ace,m.w_svpt,ww,m.l_svpt,m.l_svpt-lw))
        prof[m.loser_id].append((m.l_ace,m.l_svpt,lw,m.w_svpt,m.w_svpt-ww))
for k,v in cols.items(): preds[k]=v

# z-scores, spread measured on 2015-2020 only
early = preds.date < "2021-01-01"
for s in ["ace","sv","rt"]:
    allv = pd.concat([preds.loc[early,f"w_{s}_r"],preds.loc[early,f"l_{s}_r"]])
    mu, sd = allv.mean(), allv.std()
    for who in "wl": preds[f"{who}_{s}_z"] = (preds[f"{who}_{s}_r"]-mu)/sd
    print(f"{s}: mean {mu:.3f} sd {sd:.3f}")

# Fast hard courts: tournament ace rate in EARLIER years only (no lookahead).
preds["year"] = preds.date.dt.year
st = preds[ok].copy()
st["aces"] = st.w_ace+st.l_ace; st["svpt"] = st.w_svpt+st.l_svpt
ty = st.groupby(["tourney_name","year"])[["aces","svpt"]].sum().reset_index().sort_values("year")
ty[["ca","cs"]] = ty.groupby("tourney_name")[["aces","svpt"]].cumsum() - ty[["aces","svpt"]]
ty["prior_ace"] = (ty.ca/ty.cs).where(ty.cs>2000)
preds = preds.merge(ty[["tourney_name","year","prior_ace"]], on=["tourney_name","year"], how="left")
hard = preds.surface=="Hard"
cut = preds.loc[hard & early & preds.prior_ace.notna()].drop_duplicates(["tourney_name","year"]).prior_ace.quantile(2/3)
print(f"fast hard court = earlier-years ace rate >= {cut:.3f}")
grass = (preds.surface=="Grass").values
fast = (grass | (hard & (preds.prior_ace>=cut))).values

def sig(name):
    zw = lambda w: preds[f"w_{w}_z"].values; zl = lambda w: preds[f"l_{w}_z"].values
    if name=="ace":   d = zw("ace")-zl("ace")
    if name=="serve": d = zw("sv")-zl("sv")
    if name=="style": d = (zw("sv")-zw("rt")) - (zl("sv")-zl("rt"))  # serve-heavy v return-heavy
    if name=="clash":  # big server v poor returner, both ways
        big = lambda x: np.maximum(0,x)
        d = big(zw("ace"))*big(-zl("rt")) - big(zl("ace"))*big(-zw("rt"))
    return np.nan_to_num(d)

gap = preds.elo_gap.values + (-4*np.nan_to_num(np.clip(preds.winner_age,18,38)-np.clip(preds.loser_age,18,38)))
base_p = preds.p_winner.values
tune, test = preds.tune.values, preds.test.values
years = preds.year.values
ll = lambda p: -np.log(np.clip(p,1e-12,1))
base_ll = ll(base_p)
GRID = [-40,-30,-20,-15,-10,-5,0,5,10,15,20,30,40,60]
print(f"\nbase test log loss {base_ll[test].mean():.5f}; grass test matches {np.sum(test&grass)}, fast-court test matches {np.sum(test&fast)}")
print(f"{'rule':38s}{'best':>6s}{'tune chg':>10s}{'test chg':>10s}{'noise':>8s}{'on-surface chg':>15s}  years    verdict")
for where, mask in (("grass", grass), ("grass + fast hard", fast)):
    for name in ["ace","serve","style","clash"]:
        d = sig(name)*mask
        f = lambda w: 1/(1+10**(-(gap + w*d)/400))
        best = min(GRID, key=lambda w: ll(f(w))[tune].mean())
        diff = ll(f(best)) - base_ll
        tchg = diff[tune].mean()
        t = diff[test]; chg, noise = t.mean(), t.std()/np.sqrt(len(t))
        on = diff[test&mask].mean()
        yrs = " ".join("-" if x<0 else "+" if x>0 else "=" for x in pd.Series(t).groupby(years[test]).mean())
        keep = best!=0 and chg < -2*noise
        print(f"{name+' on '+where:38s}{best:>6}{tchg:>+10.5f}{chg:>+10.5f}{noise:>8.5f}{on:>+15.5f}  {yrs:8s} {'KEEP' if keep else 'off' if best==0 else 'drop'}")

# Raw check: on grass, how often does the bigger server beat what the model expects?
for where, mask in (("grass", grass), ("fast", fast), ("clay", (preds.surface=="Clay").values), ("all hard", hard.values)):
    d = sig("ace"); sel = mask & (np.abs(d)>1) & (tune|test)
    bigwon = d[sel]>0
    exp_big = np.where(bigwon, base_p[sel], 1-base_p[sel])
    print(f"{where:9s} ace gap >1 sd: n={sel.sum():5d}  bigger server won {bigwon.mean():.3f}, model expected {exp_big.mean():.3f}")

print("\n--- scored matches only (20+ matches each, no retirements) ---")
for per, pm in (("tune 21-23", tune), ("test 24+", test)):
    for where, mask in (("grass", grass), ("clay", (preds.surface=="Clay").values), ("hard", hard.values)):
        d = sig("ace"); sel = mask & (np.abs(d)>1) & pm
        bigwon = d[sel]>0
        exp_big = np.where(bigwon, base_p[sel], 1-base_p[sel])
        print(f"{per} {where:6s} n={sel.sum():5d} bigger server won {bigwon.mean():.3f}, model expected {exp_big.mean():.3f}, gap {bigwon.mean()-exp_big.mean():+.3f} (+/- {np.sqrt(exp_big.mean()*(1-exp_big.mean())/sel.sum()):.3f})")

print("\n--- one ace weight per surface (grass, hard, clay), tuned together on 2021-23 ---")
d = sig("ace"); clay = (preds.surface=="Clay").values; hd = hard.values
import itertools
G = [-20,-10,-5,0,5,10,20,30,40]
best = min(itertools.product(G,[-10,-5,0,5,10,15],[-20,-15,-10,-5,0,5]),
           key=lambda w: ll(1/(1+10**(-(gap + d*(w[0]*grass+w[1]*hd+w[2]*clay))/400)))[tune].mean())
p = 1/(1+10**(-(gap + d*(best[0]*grass+best[1]*hd+best[2]*clay))/400))
diff = ll(p)-base_ll; t = diff[test]
print("weights grass/hard/clay", best, f"test chg {t.mean():+.5f} noise {t.std()/np.sqrt(len(t)):.5f}",
      " ".join("-" if x<0 else "+" for x in pd.Series(t).groupby(years[test]).mean()))
for where, mask in (("grass",grass),("hard",hd),("clay",clay)):
    s = diff[test&mask]; print(f"  {where}: test chg on that surface {s.mean():+.5f} noise {s.std()/np.sqrt(len(s)):.5f} n={len(s)}")
s = diff[test&grass]
print("\nace on grass alone, grass test matches only:")
d2 = sig("ace")*grass; p2 = 1/(1+10**(-(gap+20*d2)/400)); s=(ll(p2)-base_ll)[test&grass]
print(f"  chg {s.mean():+.5f} noise {s.std()/np.sqrt(len(s)):.5f}; by year", pd.Series(s).groupby(years[test&grass]).agg(['mean','size']).round(5).to_dict())
print("share of grass test matches with ace stats for both:", np.mean(~np.isnan(preds.w_ace_z.values[test&grass]) & ~np.isnan(preds.l_ace_z.values[test&grass])))
print(preds.loc[test&grass,"level"].value_counts().to_dict())
