import json,math,numpy as np,geopandas as gpd,os
from functools import lru_cache
from PIL import Image
from shapely.geometry import LineString,Point
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
GR=json.load(open('out/grid.json')); OX,OY,T=GR['OX'],GR['OY'],GR['T']
from shapely.affinity import translate
def legs():
    L=gpd.read_file('out/legs.geojson').to_crs(32130); L['geometry']=[translate(x,-OX,-OY) for x in L.geometry]; return L
class Frame:
    "centreline frame: s along, t left"
    def __init__(f,line,step=1.0):
        n=max(2,int(line.length/step)+1); s=np.linspace(0,line.length,n); P=np.array([line.interpolate(d).coords[0][:2] for d in s])
        k=np.exp(-.5*(np.arange(-8,9)/3.5)**2); k/=k.sum(); Q=np.pad(P,((8,8),(0,0)),mode='reflect',reflect_type='odd'); P=np.c_[np.convolve(Q[:,0],k,'valid'),np.convolve(Q[:,1],k,'valid')]
        d=np.gradient(P,axis=0); d/=np.hypot(*d.T)[:,None]; ds=np.hypot(*np.diff(P,axis=0).T); f.s=np.r_[0,np.cumsum(ds)]; f.P,f.D=P,d; f.N=np.c_[-d[:,1],d[:,0]]; f.L=f.s[-1]; f.line=LineString(P)
    def xy(f,s,t):
        s=np.asarray(s,float); I=lambda a:np.interp(s,f.s,a); return np.stack([I(f.P[:,0])+I(f.N[:,0])*t,I(f.P[:,1])+I(f.N[:,1])*t],-1)
    def st(f,X,maxd=60):
        from scipy.spatial import cKDTree
        d,i=cKDTree(f.P).query(X); v=X-f.P[i]; return f.s[i]+(v*f.D[i]).sum(1),(v*f.N[i]).sum(1)
@lru_cache(60)
def tile(i,j):
    p=f'data/tiles/{i}_{j}.jpg'; return np.asarray(Image.open(p).convert('RGB')) if os.path.exists(p) else None
def photo(X):
    "sample aerial at local xy (nearest pixel)"
    X=np.asarray(X); sh=X.shape[:-1]; X=X.reshape(-1,2); out=np.zeros((len(X),3),'f4'); ti=(X//T).astype(int)
    for k in np.unique(ti,axis=0):
        m=(ti==k).all(1); a=tile(*k)
        if a is None: continue
        q=(X[m]-k*T)/T*2100; out[m]=a[(2100-q[:,1]).astype(int).clip(0,2099),q[:,0].astype(int).clip(0,2099)]
    return out.reshape(*sh,3)
