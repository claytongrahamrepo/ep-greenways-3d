"""Tile photos as WebP at full resolution, with the cars that become 3D models painted out of the pavement. usage: webp.py k n quality"""
import sys,glob,json,math,os,numpy as np
from PIL import Image
from scipy import ndimage as nd
k,n,q=map(int,sys.argv[1:4]); CARS=[c for f in glob.glob('out/cars/*.json') for c in json.load(open(f))]; XY=np.array([[c['x'],c['y']] for c in CARS])
def clean(a,i,j):
    H=a.shape[0]; m=H/180; w=np.where((abs(XY[:,0]-(i*160+80))<96)&(abs(XY[:,1]-(j*160+80))<96))[0]
    if not len(w): return a
    out=a.astype('f4').copy(); src=a.astype('f4')
    def px(x,y): return (y_:=(j*160+170-y)*m),(x-(i*160-10))*m
    for c in (CARS[t] for t in w):
        ca,sa=math.cos(c['a']),math.sin(c['a']); hu,hv=c['L']/2+.55,c['W']/2+.5; u,v=np.meshgrid(np.arange(-hu,hu,.06),np.arange(-hv,hv,.06)); X=lambda u,v:(c['x']+ca*u-sa*v,c['y']+sa*u+ca*v)
        best=None   # nearby pavement patch with the least texture and no other car
        for du,dv in((0,hv*2),(0,hv*2+.5),(hu*2,0),(-hu*2,0),(hu*2,hv),(-hu*2,hv)):
            cx,cy=X(du,dv); near=np.hypot(*(XY-[cx,cy]).T); 
            if (near[near>.01]<2.6).any() and np.hypot(cx-c['x'],cy-c['y'])>.1 and any(0<z<2.6 for z in near): continue
            r_,c_=px(*X(u+du,v+dv)); p=np.stack([nd.map_coordinates(src[...,b],[r_,c_],order=1,mode='nearest') for b in range(3)],-1); sc=p.std((0,1)).mean()+(4 if du else 0)
            if best is None or sc<best[0]: best=(sc,p)
        if best is None: continue
        al=np.clip(np.minimum((hu-abs(u))/.3,(hv-abs(v))/.3),0,1); r_,c_=px(*X(u,v)); ri,ci=np.round(r_).astype(int),np.round(c_).astype(int); ok=(ri>=0)&(ri<H)&(ci>=0)&(ci<H)
        out[ri[ok],ci[ok]]=(src[ri[ok],ci[ok]]*(1-al[ok,None])+best[1][ok]*al[ok,None])
    return out.clip(0,255).astype('u1')
if __name__=='__main__':
    for f in (sorted(glob.glob('site_all/t/*.jpg'))+[f for f in sorted(glob.glob('site_all/w/*.jpg')) if not os.path.exists(f[:-3]+'webp')])[k::n]:
        im=Image.open(f).convert('RGB')
        if '/t/' in f: im=Image.fromarray(clean(np.asarray(im),*map(int,os.path.basename(f)[:-4].split('_'))))
        im.save(f[:-3]+'webp',quality=q,method=4)
