"""EXPLORATION, paths are /tmp/w: adjust to re-run. Online court speed + court-adjusted serve skill, from matches before each event. Writes features."""
import sys,re,unicodedata; import numpy as np, pandas as pd
from collections import defaultdict, deque
d=pd.read_pickle('/tmp/w/preds.pkl')
def norm(n):
    n=unicodedata.normalize('NFKD',str(n)); n=''.join(c for c in n if not unicodedata.combining(c)).lower()
    n=re.sub(r'\bch\b|\bm\d+\b|\+h\b|\bf\d+\b|\b\d+\b',' ',n); return ' '.join(re.sub(r"[^a-z ]",' ',n).split())
nm={n:norm(n) for n in d.tourney_name.unique()}
d['venue']=d.tourney_name.map(nm)+'|'+d.surface
BASE={'Hard':.075,'Clay':.045,'Grass':.095}
def features(PR,window=30):
    # venue multiplier vs surface, surface multiplier learned online too
    vs=defaultdict(lambda:[0.,0.]); pend=[]   # aces, expected at speed 1
    sf={s:[BASE[s]*4000/.065,4000.] for s in BASE}
    pl=defaultdict(lambda:deque(maxlen=window)); al=defaultdict(lambda:deque(maxlen=window))
    A=.065
    def skill(q,k=150.):   # ace rate / what an average player gets on those courts
        a=sum(x[0] for x in q); e=sum(x[1] for x in q); return (a+k*A)/(e+k*A), e/A
    out=[]; ok=((d.w_svpt>20)&(d.l_svpt>20)&d.w_ace.notna()&d.l_ace.notna()).values
    cur=None
    for i,m in enumerate(d[['date','tourney_id','venue','surface','winner_id','loser_id','w_ace','w_svpt','l_ace','l_svpt']].itertuples(index=False)):
        if m.date!=cur:   # only events that STARTED on an earlier date count
            for v,s,a,e in pend: vs[v][0]+=a; vs[v][1]+=e; sf[s][0]+=a; sf[s][1]+=e
            pend=[]; cur=m.date
        S=sf[m.surface]; ms=(S[0]/S[1])      # surface mult
        a,e=vs[m.venue]; mv=(a+PR*ms)/(e+PR) if True else ms
        w,wn=skill(pl[m.winner_id]); l,ln=skill(pl[m.loser_id]); wa,_=skill(al[m.winner_id]); la,_=skill(al[m.loser_id])
        out.append((ms,mv,e,w,l,wn,ln,wa,la))
        if ok[i]:
            ew=A*m.w_svpt; el=A*m.l_svpt
            pend.append((m.venue,m.surface,m.w_ace+m.l_ace, ew*w*la+el*l*wa))
            pl[m.winner_id].append((m.w_ace,ew*mv*la)); pl[m.loser_id].append((m.l_ace,el*mv*wa))
            al[m.loser_id].append((m.w_ace,ew*mv*w)); al[m.winner_id].append((m.l_ace,el*mv*l))
    f=pd.DataFrame(out,columns=['ms','mv','vexp','sk_w','sk_l','n_w','n_l','al_w','al_l'],index=d.index)
    return f,ok
if __name__=='__main__':
    A=.065
    for PR in (30,100,300):
        f,ok=features(PR)
        # how well does the venue estimate predict actual aces in tuning years (Poisson deviance)?
        q=ok&(d.date.between('2021-01-01','2023-12-31')).values
        act=(d.w_ace+d.l_ace)[q]; 
        for lab,c in(('surface only','ms'),('venue','mv')):
            mu=(A*f[c]*(d.w_svpt*f.sk_w*f.al_l+d.l_svpt*f.sk_l*f.al_w))[q]
            mu=mu*act.sum()/mu.sum()
            print(PR,lab,'dev',round((2*(np.where(act>0,act*np.log(np.maximum(act,1)/mu),0)-(act-mu))).mean(),4), 'share with 100+ exp aces',round((f.vexp[q]>100).mean(),2))
        if PR==100: pd.concat([d,f],axis=1).to_pickle('/tmp/w/feat.pkl'); 
    x=pd.read_pickle('/tmp/w/feat.pkl'); last=x[x.date>='2025-01-01'].groupby('venue').agg(mv=('mv','last'),e=('vexp','last'),n=('mv','size'))
    last=last[last.e>150].sort_values('mv')
    for s in('Hard','Clay','Grass'):
        t=last[last.index.str.endswith(s)]; print(s,len(t)); print(pd.concat([t.head(10),t.tail(12)]).round(2).to_string())
