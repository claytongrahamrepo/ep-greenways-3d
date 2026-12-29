"""Roof shapes: flat planes from the laser scan that meet at straight ridges, hips and valleys, with vertical faces where the height steps.
model(pt,pz,F,a) -> ring (outline with the roof height at each point), verts, tris, info, height function, upper walls"""
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage as nd
from shapely.geometry import LineString,Polygon,Point
from shapely.ops import unary_union,polygonize
from shapely import contains_xy,constrained_delaunay_triangles,affinity,set_precision
def planes(pt,pz,rng,nmax=18):
    X=np.c_[pt,np.ones(len(pt))]; left=np.ones(len(pt),bool); PL=[]; kt=cKDTree(pt); nb=kt.query(pt,k=min(14,len(pt)))[1]; need=max(9,.008*len(pt))
    for _ in range(nmax):
        w=np.where(left)[0]
        if len(w)<need: break
        best=None
        for q in rng.choice(w,min(70,len(w)),False):
            n=nb[q]; n=n[left[n]]
            if len(n)<6: continue
            A=X[n]; 
            try: co=np.linalg.solve(A.T@A+1e-9*np.eye(3),A.T@pz[n])
            except np.linalg.LinAlgError: continue
            if np.hypot(co[0],co[1])>1.7: continue
            ok=left&(np.abs(X@co-pz)<.13); s=ok.sum()
            if best is None or s>best[0]: best=(s,ok)
        if best is None or best[0]<need: break
        ok=best[1]; co=np.linalg.lstsq(X[ok],pz[ok],rcond=None)[0]; ok=left&(np.abs(X@co-pz)<.17); PL.append(co); left&=~ok
    return np.array(PL)
def model(pt,pz,F,a,seed=0):
    rng=np.random.default_rng(seed); R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]); c0=np.array(F.centroid.coords[0]); P=(pt-c0)@R; Q=set_precision(Polygon((np.array(F.exterior.coords)-c0)@R),.001)
    if Q.geom_type!='Polygon': return None
    if len(P)>7000: k=rng.choice(len(P),7000,False); Pr,zr=P[k],pz[k]
    else: Pr,zr=P,pz
    PL=planes(Pr,zr,rng)
    if not len(PL): PL=np.array([[0,0,np.median(pz)]])
    X=np.c_[P,np.ones(len(P))]; area=Q.area; g=.4 if area<700 else .8 if area<4000 else 1.2; x0,y0,x1,y1=Q.bounds
    gx=np.arange(x0+g/2,x1,g); gy=np.arange(y0+g/2,y1,g); GX,GY=np.meshgrid(gx,gy); C=np.c_[GX.ravel(),GY.ravel()]; IN=contains_xy(Q.buffer(.15),GX,GY); d,kn=cKDTree(P).query(C,k=8); near=d<max(1.1,1.6*g)
    def unary(PL):
        E=np.minimum(np.abs(X@PL.T-pz[:,None]),.6); u=(E[kn]*near[...,None]).sum(1)/np.maximum(near.sum(1),1)[:,None]; return u.reshape(*GX.shape,len(PL))
    ker=np.ones((3,3)); ker[1,1]=0; nI=nd.convolve(IN.astype(float),ker,mode='constant')
    def smooth(U,lam=.055,it=14):
        L=U.argmin(-1)
        for _ in range(it):
            S=np.stack([nd.convolve(((L==q)&IN).astype(float),ker,mode='constant') for q in range(U.shape[-1])],-1); N=(U+lam*(nI[...,None]-S)).argmin(-1)
            if (N==L).all(): break
            L=N
        return L
    U=unary(PL); L=smooth(U)
    # keep only the planes the scan really needs
    while U.shape[-1]>1:
        n=U.shape[-1]; own=np.take_along_axis(U,L[...,None],-1)[...,0]; gain=[]
        for q in range(n):
            m=(L==q)&IN; oth=np.delete(U[m],q,1).min(1) if m.any() else np.zeros(0); gain.append(((oth-own[m]).sum()*g*g, m.sum()*g*g))
        G=np.array([x[0] for x in gain]); A_=np.array([x[1] for x in gain]); w=np.where((G<max(.55,.0015*area))|(A_<max(1.6,.006*area)))[0]
        if not len(w): break
        q=w[G[w].argmin()]; PL=np.delete(PL,q,0); U=np.delete(U,q,-1); L=smooth(U)
    # refit each plane to the points it covers
    ci=((P[:,0]-x0)/g).astype(int).clip(0,len(gx)-1); ri=((P[:,1]-y0)/g).astype(int).clip(0,len(gy)-1); lp=L[ri,ci]
    for q in range(len(PL)):
        m=(lp==q)&(np.abs(X@PL[q]-pz)<.35)
        if m.sum()>8:
            co=np.linalg.lstsq(X[m],pz[m],rcond=None)[0]; m2=m&(np.abs(X@co-pz)<.2); co=np.linalg.lstsq(X[m2],pz[m2],rcond=None)[0] if m2.sum()>8 else co
            if np.hypot(*co[:2])<1.75: PL[q]=co
    U=unary(PL); L=smooth(U); LN=[]; big=np.hypot(x1-x0,y1-y0)*2
    def add(p,v):
        v=v/np.hypot(*v); LN.append((p,v))
    # candidate edges: where two planes meet, or straight steps along the house axes
    pr={}
    for ax in (0,1):
        A_,B_=(L[:,:-1],L[:,1:]) if ax==0 else (L[:-1],L[1:]); M=(IN[:,:-1]&IN[:,1:]) if ax==0 else (IN[:-1]&IN[1:]); r,c=np.where((A_!=B_)&M)
        mx=np.c_[gx[c]+(g/2 if ax==0 else 0),gy[r]+(g/2 if ax==1 else 0)]
        for p_,u,v in zip(mx,A_[r,c],B_[r,c]): pr.setdefault((min(u,v),max(u,v)),[]).append((*p_,ax))
    step=[]
    for (u,v),e in pr.items():
        e=np.array(e); n=PL[u]-PL[v]; s=np.hypot(n[0],n[1]); dz=e[:,:2]@n[:2]+n[2]; far=np.ones(len(e),bool)
        if s>.12:
            close=np.abs(dz)/s<max(.75,1.3*g)
            if close.sum()*g>1.1: add(-n[:2]*n[2]/s**2,np.array([-n[1],n[0]])); far=~close
            elif np.abs(dz).max()<.12: far[:]=False
        elif np.abs(dz).max()<.1: far[:]=True
        step.append(e[far])
    e=np.vstack(step) if step else np.zeros((0,3))
    v=e[:,:2]; tol=.62*g
    while len(v)*g>1.1 and len(LN)<40:   # longest straight run first, at any angle, squared up to the house when nearly square
        a_=rng.integers(0,len(v),90); b_=rng.integers(0,len(v),90); d_=v[b_]-v[a_]; l_=np.hypot(*d_.T); k=l_>1.; dirs=[(v[a_[q]],d_[q]/l_[q]) for q in np.where(k)[0]]+[(v[q],w) for q in a_[:40] for w in (np.array([1.,0.]),np.array([0.,1.]))]
        best=None
        for p,w in dirs:
            r_=v-p; off=np.abs(r_[:,0]*w[1]-r_[:,1]*w[0]); m=off<tol; al=np.sort(r_[m]@w); sp=len(np.unique(np.round(al/g))); ax_=max(abs(w)); sc=sp*(1.12 if ax_>.9999 else 1)-.3*off[m].mean()/tol
            if best is None or sc>best[0]: best=(sc,m,w,sp)
        _,m,w,sp=best
        if sp*g<1.1: break
        c=v[m].mean(0)
        if max(abs(w))<.9999:
            w=np.linalg.svd(v[m]-c,full_matrices=False)[2][0]
            if max(abs(w))>.9975: w=np.eye(2)[int(np.argmax(abs(w)))]
        add(c,w); r_=v-c; v=v[(np.abs(r_[:,0]*w[1]-r_[:,1]*w[0])>=tol*1.15)&~m]
    LN=LN[:40]; geo=[Q.exterior]+[LineString([p-(p@v)*v+q_*v for q_ in(-big*1.,big*1.)]).intersection(Q.buffer(.01)) for p,v in LN]
    cells=[z for z in polygonize(unary_union([x for x in geo if not x.is_empty])) if z.representative_point().within(Q.buffer(.005)) and z.area>1e-5]
    if not cells: cells=[Q]
    # give each cell the plane that fits it best, preferring few long edges
    fs=.2 if area<700 else .4 if area<4000 else .8; fx,fy=np.meshgrid(np.arange(x0+fs/2,x1,fs),np.arange(y0+fs/2,y1,fs)); fx,fy=fx.ravel(),fy.ravel(); fu=U[((fy-y0)/g).astype(int).clip(0,len(gy)-1),((fx-x0)/g).astype(int).clip(0,len(gx)-1)]
    K=len(cells); D=np.zeros((K,len(PL)))
    for i,z in enumerate(cells):
        b=z.bounds; w=np.where((fx>=b[0])&(fx<=b[2])&(fy>=b[1])&(fy<=b[3]))[0]; w=w[contains_xy(z,fx[w],fy[w])] if len(w) else w
        if len(w): D[i]=fu[w].mean(0)*z.area
    key=lambda p:(round(p[0],4),round(p[1],4)); ED={}
    for i,z in enumerate(cells):
        q=list(z.exterior.coords)
        for s,t in zip(q[:-1],q[1:]): s,t=key(s),key(t); ED.setdefault((min(s,t),max(s,t)),[]).append(i)
    W=np.zeros((K,K))
    for (s,t),i in ED.items():
        if len(i)==2: l=np.hypot(s[0]-t[0],s[1]-t[1]); W[i[0],i[1]]+=l; W[i[1],i[0]]+=l
    cl=D.argmin(1); lam=.10
    for _ in range(30):
        ch=False
        for i in range(K):
            c=D[i]+lam*(W[i].sum()-np.bincount(cl,weights=W[i],minlength=len(PL))); q=int(c.argmin())
            if c[q]<c[cl[i]]-1e-9: cl[i]=q; ch=True
        if not ch: break
    lo,hi=np.percentile(pz,.5)-.5,np.percentile(pz,99.5)+.6; H=lambda q,x,y:float(np.clip(PL[q][0]*x+PL[q][1]*y+PL[q][2],lo,hi))
    VV=[]; TT=[]; ix={}
    def vid(q,x,y):
        k=(q,round(x,3),round(y,3))
        if k not in ix: ix[k]=len(VV); VV.append((x,y,H(q,x,y)))
        return ix[k]
    for q in np.unique(cl):
        for z in [cells[i] for i in np.where(cl==q)[0]] if K<4 else (lambda G:getattr(G,'geoms',[G]))(unary_union([cells[i] for i in np.where(cl==q)[0]])):
            for t in constrained_delaunay_triangles(z).geoms:
                w=list(t.exterior.coords)[:3]; cr=(w[1][0]-w[0][0])*(w[2][1]-w[0][1])-(w[1][1]-w[0][1])*(w[2][0]-w[0][0])
                if abs(cr)<2e-4: continue
                TT.append([vid(q,*p[:2]) for p in (w if cr>0 else w[::-1])])
    # upper walls: vertical faces between roof levels, joined into flat facades that face the lower side
    SG=[]
    for (s,t),i in ED.items():
        if len(i)!=2 or cl[i[0]]==cl[i[1]]: continue
        s,t=np.array(s),np.array(t); u,v=cl[i[0]],cl[i[1]]; ds,dt=H(u,*s)-H(v,*s),H(u,*t)-H(v,*t); pcs=[(s,t)]
        if max(abs(ds),abs(dt))<.05: continue
        if ds*dt<0 and min(abs(ds),abs(dt))>.05: m=s+(t-s)*ds/(ds-dt); pcs=[(s,m),(m,t)]
        for a_,b_ in pcs:
            l=np.hypot(*(b_-a_)); 
            if l<.02: continue
            mid=(a_+b_)/2; hi_,lo_,z=(u,v,cells[i[1]]) if H(u,*mid)>H(v,*mid) else (v,u,cells[i[0]]); d=(b_-a_)/l; n=np.array([d[1],-d[0]]); e=min(.02,z.area/l/4)
            if not z.buffer(1e-6).contains(Point(mid+n*e)): d,n,a_,b_=-d,-n,b_,a_
            SG.append((round(np.arctan2(n[1],n[0]),2),float(a_@n),float(a_@d),float(b_@d),n,[*a_,*b_,H(lo_,*a_),H(lo_,*b_),H(hi_,*a_),H(hi_,*b_)]))
    WL=[]; SG.sort(key=lambda x:(x[0],round(x[1],1),x[2])); pv=None
    for x in SG:
        if pv and abs(x[0]-pv[0])<.03 and abs(x[1]-pv[1])<.06 and abs(x[2]-pv[3])<.03 and abs(x[5][6]-pv[5][7])<.5: WL[-1][1].append(x[5])
        else: WL.append([x[4],[x[5]]])
        pv=x
    # outline with roof heights; a step becomes two points 6 cm apart
    ex=Q.exterior; nodes={key(p) for p in ex.coords}|{p for k_,i in ED.items() if len(i)==1 for p in k_}; o=sorted((ex.project(Point(p)),p) for p in nodes if ex.distance(Point(p))<.004); o=[p for n,(d_,p) in enumerate(o) if n==0 or d_-o[n-1][0]>.01]; m=len(o); lb=[]
    for k in range(m):
        s,t=o[k],o[(k+1)%m]; i=ED.get((min(s,t),max(s,t)))
        if not i: q=Point((s[0]+t[0])/2,(s[1]+t[1])/2); i=[int(np.argmin([z.distance(q) for z in cells]))]
        lb.append(int(cl[i[0]]))
    RG=[]
    for k in range(m):
        p=np.array(o[k]); A,B=np.array(o[k-1]),np.array(o[(k+1)%m]); u,v=lb[k-1],lb[k]; da,db=(p-A)/max(np.hypot(*(p-A)),1e-9),(B-p)/max(np.hypot(*(B-p)),1e-9); zu,zv=H(u,*p),H(v,*p)
        if u==v:
            if abs(da[0]*db[1]-da[1]*db[0])>.02 or da@db<0: RG.append((*p,zu))
        elif abs(zu-zv)<.06: RG.append((*p,(zu+zv)/2))
        else: e_=min(.03,np.hypot(*(p-A))/3,np.hypot(*(B-p))/3); RG+= [(*(p-da*e_),zu),(*(p+db*e_),zv)]
    back=lambda V:np.c_[np.array(V)[:,:2]@R.T+c0,np.array(V)[:,2]]
    info=dict(planes=len(np.unique(cl)),cells=K)
    def at(xy):   # height of the finished roof at points, for checking
        q=(xy-c0)@R; h=np.full(len(q),np.nan)
        for i,z in enumerate(cells): m_=contains_xy(z,q[:,0],q[:,1]); h[m_]=np.clip(np.c_[q[m_],np.ones(m_.sum())]@PL[cl[i]],lo,hi)
        return h
    def bw(w): p=np.array(w[:4]).reshape(2,2)@R.T+c0; return [*p[0],*p[1],*w[4:]]
    return back(RG),back(VV),np.array(TT),info,at,[[R@n,[bw(w) for w in q]] for n,q in WL]
