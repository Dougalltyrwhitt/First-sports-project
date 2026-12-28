import sys; sys.path.insert(0,'/tmp/w/tm')
import numpy as np,pandas as pd
x=pd.read_pickle('/tmp/w/feat.pkl')
from collections import defaultdict
G=x.elo_gap.values-4*np.nan_to_num(np.clip(x.winner_age,18,38)-np.clip(x.loser_age,18,38)).astype(float)
gr=(x.surface=='Grass').values; hd=(x.surface=='Hard').values; cl=(x.surface=='Clay').values
raw=np.nan_to_num((x.winner_ace_rate-x.loser_ace_rate)/.033).astype(float)
z=lambda s:np.log(s)
have=((x.n_w>1200*.6)&(x.n_l>1200*.6)).values
adj=np.where(have,(z(x.sk_w)-z(x.sk_l)),0.); adj/=np.std(adj[have])
sp=np.log(x.mv.values); ssp=np.log(x.ms.values); within=sp-ssp
print('sd within-surface speed',within.std(), 'mean sp',sp[hd].mean(),sp[cl].mean(),sp[gr].mean(), 'have',have[x.test].mean(), (raw!=0)[x.test].mean())
ll=lambda g:np.log1p(np.exp(-g*np.log(10)/400))
tu,te=x.tune.values,x.test.values; yr=x.date.dt.year.values
from scipy.optimize import minimize
# player-specific speed preference: ridge slope of surprise on speed, prior matches only
def pref(lam,center=0.):
    S=defaultdict(lambda:[0.,0.,0.,0.]); o=np.zeros(len(x)); p=1-1/(1+10**(-G/400)); 
    surp=p*0; 
    r=x.points_share.where(x.points_share.notna(),.5+(x.games_share-.5)*5/11).fillna(.5).values
    res=1/(1+10**(-(r-.5)*11000/400))-(1-p)
    ret=x.retired.values
    for i,(w,l) in enumerate(zip(x.winner_id.values,x.loser_id.values)):
        a,b=S[w],S[l]; f=0
        for q,sg in((a,1),(b,-1)):
            n=q[3]; mean=q[2]/n if n else 0
            f+=sg*(q[0]/(q[1]+lam))*(sp[i]-mean)
        o[i]=f
        if not ret[i]:
            for q,sg in((a,1),(b,-1)):
                m=(q[2]+sp[i])/(q[3]+1); dv=sp[i]-m
                q[0]+=sg*res[i]*dv; q[1]+=dv*dv; q[2]+=sp[i]; q[3]+=1
    return o*400
c0=sp[(tu)].mean()
def pref2(lam,sig):
    global sp
    keep=sp; sp=sig
    o=pref(lam); sp=keep; return o
rng=np.random.default_rng(0)
F={'A raw+raw*speed':[raw,raw*(sp-c0)],'A ctrl: surface only':[raw,raw*(ssp-c0)]}
for lam in(10,20,40): F[f'B pref{lam}']=[pref(lam)]
F['B ctrl surface only 10']=[pref2(10,ssp)]
F['B within-surface only 10']=[pref2(10,within)]
F['B surf+within']=F['B ctrl surface only 10']+F['B within-surface only 10']
F['B placebo: within shuffled across venues']=F['B ctrl surface only 10']+[pref2(10,x.groupby('venue').mv.transform('size').pipe(lambda _:x.venue.map(dict(zip(x.venue.unique(),rng.permutation(within[~x.venue.duplicated().values]))))).values)]
F['A+B20']=F['A raw+raw*speed']+F['B pref20']
F['A+B10']=F['A raw+raw*speed']+F['B pref10']
F['A+B40']=F['A raw+raw*speed']+F['B pref40']
F['A+B ctrl surface only']=F['A ctrl: surface only']+F['B ctrl surface only 10']
base=ll(G+20*raw*gr)
print('base',base[tu].mean(),base[te].mean())
for k,f in F.items():
    f=np.array(f).T; h=lambda w:ll(G[tu]+f[tu]@w).mean()
    w=minimize(h,np.zeros(f.shape[1]),method='Powell').x
    l=ll(G+f@w); D=(l-base); d=D[te]
    print(f"{k:26s} w={np.round(w,3)} tune {D[tu].mean():+.5f} test {d.mean():+.5f} noise {d.std()/len(d)**.5:.5f}", [round(D[te&(yr==y)].mean(),5) for y in(2024,2025,2026)],'hard/clay/grass',[round(D[te&s].mean(),5) for s in(hd,cl,gr)])

f=np.array(F['A+B20']).T
g0=G+20*raw*gr; g1=G+f@np.array([3.,35.,2.])
lv=x.level.values
D=ll(g1)-ll(g0)
for L in pd.unique(lv[te]):
    q=te&(lv==L)
    if q.sum()>300: print(L,q.sum(),round(D[q].mean(),5),round(D[q].std()/q.sum()**.5,5))
