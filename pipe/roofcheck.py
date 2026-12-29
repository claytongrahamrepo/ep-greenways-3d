"""Old and new roofs against the laser points. usage: roofcheck.py [sheet]  (needs build.py --dump output and out/t_before)"""
import sys,json,glob,pickle,base64,gzip,numpy as np; sys.path.insert(0,'pipe')
from matplotlib.tri import Triangulation,LinearTriInterpolator
T=160
def load(d,i,j):
    D=json.load(open(f'{d}/{i}_{j}.json')); g=lambda k,t:np.frombuffer(gzip.decompress(base64.b64decode(D[k])),t); V=g('bv','<i2').reshape(-1,3)/150; I=g('bi','<u2').reshape(-1,3); a=b=0; out=[]
    for m in D['b']: out.append((V[a:a+m[0]]+[i*T,j*T,D['z']],I[b:b+m[1]].astype(int),m[2])); a+=m[0]; b+=m[1]
    return out
def surf(V,I,xy):
    a=V[I]; ar=abs((a[:,1,0]-a[:,0,0])*(a[:,2,1]-a[:,0,1])-(a[:,1,1]-a[:,0,1])*(a[:,2,0]-a[:,0,0])); I=I[ar>1e-3]
    if not len(I): return np.full(len(xy),np.nan)
    h=np.full(len(xy),np.nan)
    for t in V[I]:
        d=np.linalg.inv(np.c_[t[:,:2],np.ones(3)].T); l=np.c_[xy,np.ones(len(xy))]@d.T; m=(l>-1e-3).all(1); h[m]=np.fmax(h[m],l[m]@t[:,2])
    return h
if __name__=='__main__':
    k,n=int(sys.argv[1]),int(sys.argv[2]); R=[]
    for f in sorted(glob.glob('out/roof_dump_*.pkl'))[k::n]:
        for d in pickle.load(open(f,'rb')):
            i,j=d['t']; N=load('site_all/t',i,j); O=load('out/t_before',i,j); c=d['F'].centroid; cd=[np.hypot(*(v[:nb,:2].mean(0)-[c.x,c.y])) for v,_,nb in O]
            s=np.random.default_rng(0).permutation(len(d['pt']))[:700]; xy,z=d['pt'][s],d['pz'][s]+.05; en=np.abs(surf(*N[d['n']][:2],xy)-z); eo=np.abs(surf(*O[int(np.argmin(cd))][:2],xy)-z) if cd and min(cd)<3 else en*np.nan
            v,I,_=N[d['n']]; bad=not np.isfinite(v).all(); R.append([i,j,d['n'],d['F'].area,d['info']['planes'],np.nanmean(eo<.3) if np.isfinite(eo).any() else np.nan,np.nanmean(en<.3),np.isnan(en).mean(),len(I),bad,c.x,c.y])
    np.save(f'out/roofcheck_{k}.npy',np.array(R,float)); 
