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
F={'raw*grass (current)':[raw*gr],
 'raw per surface':[raw*gr,raw*hd,raw*cl],
 'raw + raw*speed':[raw,raw*(sp-c0)],
 'adj per surface':[adj*gr,adj*hd,adj*cl],
 'adj + adj*speed':[adj,adj*(sp-c0)],
 'adj + adj*surfspeed':[adj,adj*(ssp-c0)],
 'adj + surf + within':[adj,adj*(ssp-c0),adj*within],
 'gap*speed':[G*(sp-c0)],
 'adj+adj*speed+gap*speed':[adj,adj*(sp-c0),G*(sp-c0)]}
for lam in(3,10): F[f'pref{lam}']=[pref(lam)]
F['adj*speed+pref10']=F['adj + adj*speed']+F['pref10']
base=ll(G+20*raw*gr)
print('base',base[tu].mean(),base[te].mean())
for k,f in F.items():
    f=np.array(f).T; h=lambda w:ll(G[tu]+f[tu]@w).mean()
    w=minimize(h,np.zeros(f.shape[1]),method='Powell').x
    l=ll(G+f@w); D=(l-base); d=D[te]
    print(f"{k:26s} w={np.round(w,3)} tune {D[tu].mean():+.5f} test {d.mean():+.5f} noise {d.std()/len(d)**.5:.5f}", [round(D[te&(yr==y)].mean(),5) for y in(2024,2025,2026)],'hard/clay/grass',[round(D[te&s].mean(),5) for s in(hd,cl,gr)])
print('\nbigger server (adj gap>1sd) won - expected, by court speed WITHIN surface')
p=1/(1+10**(-G/400)); 
for per,m in(('21-23',tu),('24+',te)):
  for sn,s in(('hard',hd),('clay',cl)):
    q=np.quantile(sp[s&(tu|te)],[1/3,2/3]); 
    for lab,b in(('slow',sp<q[0]),('mid',(sp>=q[0])&(sp<q[1])),('fast',sp>=q[1])):
        t=m&s&b&(abs(adj)>1); big=adj[t]>0; e=np.where(big,p[t],1-p[t]); print(per,sn,lab,t.sum(),f"won {big.mean():.3f} exp {e.mean():.3f} gap {big.mean()-e.mean():+.3f} se {(.24/t.sum())**.5:.3f}")
