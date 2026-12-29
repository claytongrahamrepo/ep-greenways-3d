"""Utility poles near the curb, from isolated vertical columns of laser points -> out/poles/<leg>.json"""
import sys; sys.path.insert(0,'pipe'); from common import *
from scipy.spatial import cKDTree
os.makedirs('out/poles',exist_ok=True); IX=np.load('data/lidar_ix.npy',allow_pickle=True).item(); P=np.load('data/lidar.npy',mmap_mode='r')
def find(r):
    m=json.load(open(f'site_all/p/{r.id}.json')); f=Frame(LineString(m['x'])); S=np.arange(len(m['el']))*2.; K={(int(x//T)+a,int(y//T)+b) for x,y in f.P[::20] for a in(-1,0,1) for b in(-1,0,1)}&set(IX); rows=[]
    for k in K:
        q=np.asarray(P[slice(*IX[k])]).astype(float); near=cKDTree(f.P).query(q[:,:2],distance_upper_bound=13)[0]<13; rows.append(q[near])
    p=np.vstack(rows); s,t=f.st(p[:,:2]); g=p[:,3]==2; k=cKDTree(np.c_[s[g],t[g]]).query(np.c_[s,t])[1]; h=p[:,2]-p[g,2][k]; e=np.where(t>0,np.interp(s,S,m['el']),np.interp(s,S,m['er'])); o=abs(t)-e
    u=(~g)&(h>1)&(o>-.6)&(o<4.2)&(s>1)&(s<f.L-1); s,t,h=s[u],t[u],h[u]; q=np.c_[s,t]; kt=cKDTree(q); z=(h>4)&(h<13); c=[]
    grid=np.unique(np.round(q[z]/.2).astype(int),axis=0)*.2
    if not len(grid): return []
    a=kt.query_ball_point(grid,.3); b=kt.query_ball_point(grid,1.5)
    for x,i,j in zip(grid,a,b):
        hi=h[i]; bins=len(np.unique(hi[(hi>1.5)&(hi<13)].astype(int)))
        if bins<5 or hi.max()<7 or hi.max()>14: continue
        ring=h[list(set(j)-set(i))]; n=((ring>2)&(ring<6.5)).sum(); body=((hi>2)&(hi<6.5)).sum()
        if n>1.2*body+3: continue
        c.append((bins*3+min(body,20)*.5-n*.6,x[0],x[1],float(np.percentile(hi,98)),len(i)))
    out=[]
    for v in sorted(c,reverse=True):
        if all(abs(v[1]-w[1])>9 or v[2]*w[2]<0 for w in out): out.append(v)
    X=[]
    for v in out: i=kt.query_ball_point(v[1:3],.35); xy=np.median(q[i],0); w=f.xy(float(xy[0]),float(xy[1])); X.append(dict(x=round(float(w[0]),2),y=round(float(w[1]),2),s=round(float(xy[0]),2),t=round(float(xy[1]),2),h=round(v[3],1),v=round(v[0],1)))
    return sorted(X,key=lambda a:a['s'])
if __name__=='__main__':
    a=sys.argv[1:]; L=legs(); L=L[L.id.isin(a)] if a and not a[0].isdigit() else L.iloc[int(a[0])::int(a[1])]
    for _,r in L.iterrows(): o=find(r); json.dump(o,open(f'out/poles/{r.id}.json','w')); print(r.id,round(r.geometry.length),len(o),[(x['s'],x['t'],x['h']) for x in o][:14],flush=True)
