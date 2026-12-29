"""Corridor tiles: ground, houses, trees, photo -> site_all/t/<i>_<j>.{json,jpg}. usage: build.py k n [term|leg ids|tile list] (shard k of n; skips finished tiles)"""
import sys; sys.path.insert(0,'pipe'); from common import *
import base64,gzip,time
from scipy import ndimage as nd
from scipy.spatial import cKDTree,Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import box,Polygon
from shapely.ops import unary_union
from shapely import affinity,contains_xy,prepare,points,distance
L=legs(); LINES=unary_union(list(L.geometry)); COR=LINES.buffer(41.2); prepare(COR); FR=[Frame(x) for x in L.geometry]; ME=[json.load(open(f'out/meas/{i}.json')) for i in L.id]
BR=[x for x,b in zip(L.geometry,L.bridge) if b>0]; BRB=unary_union(BR).buffer(9) if BR else None
P=np.load('data/lidar.npy',mmap_mode='r'); IX=np.load('data/lidar_ix.npy',allow_pickle=True).item(); r=.5; MG=20; TM=10; TPX=2362; RMAX=.085
SMOKE='--force' in sys.argv; b64=lambda a:base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(),6)).decode()
def curb(x,y):
    "nearest leg frame -> s,t,left,right"
    best=None
    for f,m in zip(FR,ME):
        if abs(f.P[:,0]-x).min()>30 or abs(f.P[:,1]-y).min()>30: continue
        s,t=f.st(np.array([[x,y]])); 
        if best is None or abs(t[0])<abs(best[1]): S=np.arange(len(m['el']))*2.; best=(s[0],t[0],np.interp(s[0],S,m['el']),np.interp(s[0],S,m['er']),f,m)
    return best
import roofs,pickle
def build(i,j):
    X0,Y0=i*T-MG,j*T-MG; N=int((T+2*MG)/r); A=[P[a:b] for a,b in (IX[k] for k in ((i+a,j+b) for a in(-1,0,1) for b in(-1,0,1)) if k in IX)]
    p=np.vstack(A).astype(float); p=p[(p[:,0]>X0)&(p[:,0]<X0+N*r)&(p[:,1]>Y0)&(p[:,1]<Y0+N*r)]; ix=((p[:,0]-X0)/r).astype(int).clip(0,N-1); iy=((p[:,1]-Y0)/r).astype(int).clip(0,N-1); cl=p[:,3]
    # ground: mean ground return per half metre, gaps filled from their surroundings
    gd=(cl==2); s=np.zeros((N,N)); n=np.zeros((N,N)); np.add.at(s,(iy[gd],ix[gd]),p[gd,2]); np.add.at(n,(iy[gd],ix[gd]),1)
    if BRB is not None and box(X0,Y0,X0+N*r,Y0+N*r).intersects(BRB):
        q=(cl==17)&contains_xy(BRB,p[:,0],p[:,1]); s2=np.zeros((N,N)); n2=np.zeros((N,N)); np.add.at(s2,(iy[q],ix[q]),p[q,2]); np.add.at(n2,(iy[q],ix[q]),1); d=n2>0; s[d]=s2[d]; n[d]=n2[d]
        dd=nd.binary_closing(d,iterations=4)&(n2==0); s[dd]=0; n[dd]=0
    def blur(a,sg): return nd.gaussian_filter(a,sg)
    G=np.zeros((N,N)); W=np.zeros((N,N))
    for sg,w in((.8,1),(2,.02),(5,4e-4),(14,1e-6)):
        G+=w*blur(s,sg); W+=w*blur(n,sg)
    G=np.where(W>1e-12,G/np.maximum(W,1e-12),np.nan)
    if np.isnan(G).any(): G=G[tuple(nd.distance_transform_edt(np.isnan(G),return_distances=False,return_indices=True))]
    base=float(np.floor(np.median(G)))
    def gz(x,y): return nd.map_coordinates(G,[(np.atleast_1d(y)-Y0)/r-.5,(np.atleast_1d(x)-X0)/r-.5],order=1,mode='nearest')
    hag=p[:,2]-gz(p[:,0],p[:,1]); u=(cl==1); top=np.zeros((N,N)); np.maximum.at(top,(iy[u],ix[u]),hag[u]); mu=np.zeros((N,N)); nn=np.zeros((N,N)); np.add.at(nn,(iy,ix),1); np.add.at(mu,(iy,ix),p[:,5]>1)
    fr=nd.uniform_filter(mu,3)/np.maximum(nd.uniform_filter(nn,3),1e-6)
    M=nd.binary_closing((top>2.1)&(top<14)&(fr<.42),iterations=1); M=nd.binary_opening(M,np.ones((4,4))); M=nd.binary_dilation(M,np.ones((3,3))); lab,nl=nd.label(M); sl=nd.find_objects(lab)
    qx=X0+np.arange(0,N*r,.2); im=photo(np.stack(np.meshgrid(qx,Y0+np.arange(0,N*r,.2)),-1)); g_=nd.gaussian_filter(im,(1,1,0)); E=np.minimum(np.hypot(nd.sobel(g_,0),nd.sobel(g_,1)).max(2),160); en=E.shape[0]
    off=np.array([(a,b) for a in np.arange(-2.4,2.41,.2) for b in np.arange(-2.4,2.41,.2)])
    def lean(F):
        b=np.array([F.exterior.interpolate(d).coords[0] for d in np.arange(0,F.exterior.length,.4)]); k=((b[:,1]-Y0)[None]+off[:,1:])/.2; l=((b[:,0]-X0)[None]+off[:,:1])/.2
        sc=E[k.astype(int).clip(0,en-1),l.astype(int).clip(0,en-1)].mean(1)-3*np.hypot(*off.T); o=off[sc.argmax()]; return o
    B=[]; bmask=np.zeros((N,N),bool); up=u&(hag>2)&(p[:,4]==1); cx0=(np.arange(N)+.5)*r+X0; cy0=(np.arange(N)+.5)*r+Y0
    for q in range(1,nl+1):
        sy,sx=sl[q-1]; m=lab[sy,sx]==q; 
        if m.sum()*r*r<14: continue
        yy,xx=np.where(m); yy=yy+sy.start; xx=xx+sx.start
        poly=unary_union([box(X0+a*r,Y0+b*r,X0+(a+1)*r,Y0+(b+1)*r) for b,a in zip(yy,xx)])
        if poly.geom_type!='Polygon': poly=max(poly.geoms,key=lambda t:t.area)
        poly=Polygon(poly.exterior).buffer(-.25,join_style=2)
        if poly.is_empty: continue
        if poly.geom_type!='Polygon': poly=max(poly.geoms,key=lambda t:t.area)
        mr=poly.minimum_rotated_rectangle; ctr=poly.centroid; cut=not COR.contains(poly)
        if cut and LINES.distance(ctr)>31: bmask[yy,xx]=True; continue
        if poly.area/mr.area>.84: F=mr.buffer(-.3,join_style=2)
        else:
            c=np.array(mr.exterior.coords); e=c[1]-c[0]; ang=math.degrees(math.atan2(e[1],e[0])); w=affinity.rotate(poly,-ang,origin=(0,0)); st=.75 if poly.area<500 else 1.5; x0,y0,x1,y1=w.bounds; prepare(w)
            aa,dd=np.meshgrid(np.arange(x0,x1,st),np.arange(y0,y1,st)); k=contains_xy(w,aa+st/2,dd+st/2); F=unary_union([box(a,d,a+st,d+st) for a,d in zip(aa[k],dd[k])]).buffer(.9,join_style=2).buffer(-2.1,join_style=2).buffer(1.2,join_style=2)
            if F.is_empty: continue
            if F.geom_type!='Polygon': F=max(F.geoms,key=lambda t:t.area)
            F=affinity.rotate(Polygon(F.exterior),ang,origin=(0,0)).simplify(.7)
        if F.is_empty or F.geom_type!='Polygon' or F.area<12: continue
        x0,y0,x1,y1=F.bounds; w=np.where(up&(p[:,0]>x0)&(p[:,0]<x1)&(p[:,1]>y0)&(p[:,1]<y1))[0]; w=w[contains_xy(F.buffer(-.35),p[w,0],p[w,1])]
        if len(w)<20: continue
        pt=p[w,:2]; pz=p[w,2]; md=np.median(pz); pa,za=pt,pz; k=abs(pz-md)<2.8; pt,pz=pt[k],pz[k]; own=(i*T<=ctr.x<i*T+T and j*T<=ctr.y<j*T+T)
        
        q_=np.c_[pt,pz]; k_=cKDTree(pt).query(pt[::max(1,len(pt)//250)],k=min(10,len(pt)))[1]; n_=q_[k_]; n_=n_-n_.mean(1,keepdims=True); rough=float(np.median(np.sqrt(np.maximum(np.linalg.eigvalsh(np.einsum('nij,nik->njk',n_,n_)/n_.shape[1])[:,0],0)))); hgt=md-float(gz(ctr.x,ctr.y)[0]); cv=curb(ctr.x,ctr.y); road=cv and abs(cv[1])<(cv[2] if cv[1]>0 else cv[3])+.6 and 0<=cv[0]<=cv[4].L
        if own and '--rough' in sys.argv: print('B',round(F.area),round(hgt,1),round(rough,3),len(pt),round(len(pt)/F.area,1),bool(road),round(ctr.x),round(ctr.y))
        if rough>RMAX or road or len(pt)<3.5*F.area or (F.area<34 and hgt>6): fr[yy,xx]=1; continue   # evergreen, pole or wire, not a house
        bx=slice(max(0,int((y0-Y0)/r)-2),int((y1-Y0)/r)+3),slice(max(0,int((x0-X0)/r)-2),int((x1-X0)/r)+3); xx_,yy_=np.meshgrid(cx0[bx[1]],cy0[bx[0]]); bmask[bx]|=contains_xy(F.buffer(.6),xx_,yy_)
        if not own: continue
        ext=np.array(F.exterior.coords)[:-1]; e=ext[1]-ext[0]; a=math.atan2(e[1],e[0]); R=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]]); st=.6 if F.area<350 else 1.6
        Ln=F.exterior.length; ds=np.unique(np.round(np.r_[[F.exterior.project(Point(v)) for v in ext],np.linspace(0,Ln,int(Ln/(st*1.4)),endpoint=False)],2)); ds=ds[np.r_[True,np.diff(ds)>.15]]; bd=np.array([F.exterior.interpolate(d).coords[0] for d in ds]); loc=ext@R; fit=None; pl=pt@R
        for ax in ((0,1) if len(ext)==4 else ()):
            m0,m1=loc[:,ax].min(),loc[:,ax].max()
            for c0 in np.linspace(m0+.35*(m1-m0),m0+.65*(m1-m0),9):
                X_=np.c_[np.ones(len(pl)),-np.abs(pl[:,ax]-c0)]; w_=np.ones(len(pl))
                for _ in range(5): co=np.linalg.lstsq(X_*w_[:,None],pz*w_,rcond=None)[0]; e_=np.abs(pz-X_@co); w_=1/np.sqrt(np.maximum(e_,.05))
                sc=np.minimum(e_,.8).mean()
                if fit is None or sc<fit[0]: fit=(sc,ax,c0,co)
        if fit and fit[0]<.13:
            _,ax,c0,co=fit; lo,hi=loc[:,1-ax].min()+.01,loc[:,1-ax].max()-.01; rg=np.array([[c0,v] if ax==0 else [v,c0] for v in np.linspace(lo,hi,6)])@R.T; V=np.vstack([bd,rg]); h=co[0]-max(co[1],0)*np.abs((V@R)[:,ax]-c0)
        else:
            g=np.array(np.meshgrid(np.arange(loc[:,0].min()+.5,loc[:,0].max(),st),np.arange(loc[:,1].min()+.5,loc[:,1].max(),st))).reshape(2,-1).T@R.T; g=g[contains_xy(F.buffer(-.3),g[:,0],g[:,1])]; V=np.vstack([bd,g]); h=None
        if h is None:
            kk=(za>float(gz(ctr.x,ctr.y)[0])+2)&(za<md+9); M_=roofs.model(pa[kk],za[kk],F,a)
            if M_ is None: continue
            rg,vv,tt,info,at,wl=M_; nr=len(rg); gr=float(gz(rg[:,0],rg[:,1]).min())-.2; o=lean(F); av=np.vstack([rg,vv]); av[:,2]=np.maximum(av[:,2],gr+1.9); B.append((np.c_[av[:,0]-i*T,av[:,1]-j*T,av[:,2]+.05-base],tt+nr,nr,gr-base,o,[[*(round(float(x),3) for x in n_),[[round(float(x)-y,2) for x,y in zip(w_,(i*T,j*T,i*T,j*T,base,base,base-.05,base-.05))] for w_ in q_]] for n_,q_ in wl]))
            if '--dump' in sys.argv: DUMP.append(dict(t=(i,j),n=len(B)-1,pt=pa[kk],pz=za[kk],F=F,info=info,at=at(pa[kk]),base=base))
            continue
        if len(V)<4: continue
        tr=Delaunay(V).simplices; c=V[tr].mean(1); tr=tr[contains_xy(F.buffer(.02),c[:,0],c[:,1])]; a_=V[tr]; cr=(a_[:,1,0]-a_[:,0,0])*(a_[:,2,1]-a_[:,0,1])-(a_[:,1,1]-a_[:,0,1])*(a_[:,2,0]-a_[:,0,0]); tr[cr<0]=tr[cr<0][:,::-1]; tr=tr[abs(cr)>.01]
        gr=float(gz(bd[:,0],bd[:,1]).min())-.2; o=lean(F); B.append((np.c_[V[:,0]-i*T,V[:,1]-j*T,h+.05-base],tr,len(bd),gr-base,o,[]))
    # trees
    tm=u&(hag>1.2)&(~bmask[iy,ix]|(hag>11)); can=nd.gaussian_filter(np.where(bmask&(top<11),0,top),1.6); dense=nd.uniform_filter((fr>.45).astype(float),5); pk=(can==nd.maximum_filter(can,size=13))&(can>3)&(dense>.5); py,px=np.where(pk); C=np.c_[cx0[px],cy0[py]]; TR=[]; FO=[]; rng=np.random.default_rng(1); gp=p[gd][:,:2]; GK=cKDTree(gp) if len(gp) else None
    if len(C):
        Q=p[tm]; Th=hag[tm]; d,own=cKDTree(C).query(Q[:,:2])
        for v in range(len(C)):
            if not(i*T<=C[v,0]<i*T+T and j*T<=C[v,1]<j*T+T): continue
            k=(own==v)&(d<9); q=Q[k,:3]; t_=Th[k]
            if k.sum()<120 or t_.max()<4: continue
            under=len(GK.query_ball_point(C[v],1.6)) if GK else 0; over=(np.hypot(*(q[:,:2]-C[v]).T)<1.6).sum(); c3=photo(q[:,:2]); gr3=np.median(c3[:,1]-(c3[:,0]+c3[:,2])/2); ever=under<.05*max(over,1) and gr3>1.5 or (under<.10*max(over,1) and gr3>7)
            low=q[t_<3.2]; bx=np.median(low[:,:2],0) if len(low)>=6 and np.hypot(*(np.median(low[:,:2],0)-C[v]))<3.5 else np.median(q[:,:2],0)
            c=curb(*bx)
            if c:
                s_,t,el,er,f,m=c; e=el if t>0 else er
                if abs(t)<e+.7 and not any(abs(J['s']-s_)<(J['w'] or 9)/2+3 and (J['L'] if t>0 else J['R']) for J in m['J']) and 0<=s_<=f.L: bx=f.xy(s_,math.copysign(e+.95,t if abs(t)>.4 else c[0]%2-1))
            g0=float(gz(bx[0],bx[1])[0]); ht=q[:,2].max()-g0
            if ever:
                w=q[rng.permutation(len(q))]; w=w[w[:,2]>g0+.5]; key=np.unique(np.floor(w/np.array([.85,.85,.75])).astype(int),axis=0,return_index=True)[1]; w=w[np.sort(key)[:260]]; FO+= [(a[0]-i*T,a[1]-j*T,a[2]-base,1,*np.clip(k_,0,255)) for a,k_ in zip(w,photo(w[:,:2]))]
            tr=np.array([[bx[0],bx[1],g0+a] for a in np.arange(-.1,ht*.32,.4)]); q=q[q[:,2]>g0+ht*.18]
            if len(q)>1300: q=q[rng.choice(len(q),1300,False)]
            Nn=np.vstack([tr,q]); K=min(14,len(Nn)); dd,kk=cKDTree(Nn).query(Nn,k=K); I=np.repeat(np.arange(len(Nn)),K-1); Jn=kk[:,1:].ravel(); w=dd[:,1:].ravel(); e_=w<2.1; A=coo_matrix((np.maximum(w[e_],.02)**1.8,(I[e_],Jn[e_])),shape=(len(Nn),)*2).tolil()
            for a in range(len(tr)-1): A[a,a+1]=.001; A[a+1,a]=.001
            D,pr=dijkstra(A.tocsr(),directed=False,indices=0,return_predecessors=True); ok=np.isfinite(D); o=np.argsort(np.where(ok,D,np.inf),kind='stable')[:ok.sum()]
            if ok.sum()<len(tr)+60: continue
            cnt=np.ones(len(Nn))
            for a in o[::-1]:
                if pr[a]>=0: cnt[pr[a]]+=cnt[a]
            keep=[a for a in o if pr[a]<0 or cnt[a]>1 or a%5]; pos={a:b for b,a in enumerate(keep)}; R=np.clip(.0095*(ht/12)*cnt**.41,.01,.2)
            for b,a in enumerate(keep): TR.append((Nn[a,0]-i*T,Nn[a,1]-j*T,Nn[a,2]-base,b-pos[pr[a]] if pr[a]>=0 else 0,R[a]))
    # hedges and shrubs: low, dense, leafy returns outside buildings and the roadway
    sh=u&(hag>.35)&(hag<2.8)&~nd.binary_dilation(bmask,iterations=1)[iy,ix]; a_=np.zeros((N,N)); t2=np.zeros((N,N)); m2=np.zeros((N,N)); np.add.at(a_,(iy[sh],ix[sh]),1); np.maximum.at(t2,(iy[sh],ix[sh]),hag[sh]); np.add.at(m2,(iy[sh],ix[sh]),p[sh,5]>1)
    X2,Y2=np.meshgrid(cx0,cy0); c4=nd.gaussian_filter(im,(1.2,1.2,0))[np.clip(((np.arange(N)+.5)*r/.2).astype(int),0,en-1)][:,np.clip(((np.arange(N)+.5)*r/.2).astype(int),0,en-1)]; ex=c4[...,1]-(c4[...,0]+c4[...,2])/2
    k=(a_>=3)&(top<4.5)&((ex>5)|((m2>.3*a_)&(ex>1.5))); lb,nk=nd.label(k,np.ones((3,3))); sz=nd.sum(k,lb,range(nk+1)); k&=(sz[lb]>=4); yy,xx=np.where(k)
    for b,a in zip(yy,xx):
        X_,Y_=cx0[a],cy0[b]
        if not(i*T<=X_<i*T+T and j*T<=Y_<j*T+T): continue
        c=curb(X_,Y_)
        if c and abs(c[1])<(c[2] if c[1]>0 else c[3])+.5 and 0<=c[0]<=c[4].L: continue
        z0=float(G[b,a])-base; hh=float(t2[b,a])
        for z_ in np.arange(max(.25,hh-.25),.1,-.55): FO.append((X_-i*T+rng.uniform(-.15,.15),Y_-j*T+rng.uniform(-.15,.15),z0+z_,0,*c4[b,a]))
    FO=np.array(FO) if FO else np.zeros((0,7)); FO=FO[rng.permutation(len(FO))[:9000]]
    # ground mesh heights each metre (161 x 161, row 0 = south edge)
    gv=np.arange(0,T+1.); GX,GY=np.meshgrid(gv+i*T,gv+j*T); Gm=gz(GX.ravel(),GY.ravel()).reshape(GX.shape); D=distance(LINES,points(GX.ravel(),GY.ravel())).reshape(GX.shape); keep=(D<42)
    bv=np.vstack([b[0] for b in B]) if B else np.zeros((0,3)); meta=[]; idx=[]; 
    for v,t,nb,g,o,wl in B: meta.append([len(v),len(t),nb,round(g,2),round(float(o[0]),1),round(float(o[1]),1),wl]); idx.append(t.ravel())
    TR=np.array(TR) if TR else np.zeros((0,5))
    json.dump(dict(i=i,j=j,z=base,g=b64(((Gm-base)*200).clip(-32000,32000).round().astype('<i2')),k=b64(keep.astype('u1')),b=meta,bv=b64((bv*150).round().clip(-32000,32000).astype('<i2')),bi=b64((np.concatenate(idx) if idx else np.zeros(0)).astype('<u2')),t=b64((TR[:,:3]*150).round().clip(-32000,32000).astype('<i2')),tp=b64(TR[:,3].astype('<u2')),tr=b64((TR[:,4]*1000).round().astype('u1')),f=b64((FO[:,:3]*150).round().clip(-32000,32000).astype('<i2')),fc=b64(np.c_[FO[:,3],FO[:,4:7]].astype('u1'))),open(f'site_all/t/{i}_{j}.json','w'),separators=(',',':'))
    if '--nojpg' in sys.argv: return len(B),len(TR),len(FO)
    # photo with 10 m margin; blank outside the corridor so the file stays small
    s_=(T+2*TM)/TPX; can_=Image.new('RGB',(TPX,TPX)); 
    for a in(-1,0,1):
        for b in(-1,0,1):
            t=tile(i+a,j+b)
            if t is not None: can_.paste(Image.fromarray(t),(round((a*T+TM)/s_),round((T+TM-(b+1)*T)/s_)))
    k=np.array(Image.fromarray((nd.distance_transform_edt(~nd.zoom(keep.astype(np.uint8),1,order=0).astype(bool))<3).astype('u1')*255)); full=np.zeros((T+2*TM+1,)*2,'u1'); GX,GY=np.meshgrid(np.arange(-TM,T+TM+1.)+i*T,np.arange(-TM,T+TM+1.)+j*T); full=(distance(LINES,points(GX.ravel(),GY.ravel())).reshape(GX.shape)<53).astype('u1')*255
    mk=Image.fromarray(full[::-1]).resize((TPX,TPX),Image.NEAREST); Image.composite(can_,Image.new('RGB',can_.size,(110,108,98)),mk).save(f'site_all/t/{i}_{j}.jpg',quality=78,optimize=True)
    return len(B),len(TR),len(FO)
if __name__=='__main__':
    DUMP=[]
    os.makedirs('site_all/t',exist_ok=True); k,n=int(sys.argv[1]),int(sys.argv[2]); a=[x for x in sys.argv[3:] if x[:2]!='--']; TL=[tuple(t) for t in json.load(open('out/tiles.json'))['tiles']]
    if a and '_' in a[0]: TL=[tuple(map(int,x.split('_'))) for x in a]
    elif a: g=unary_union(list(L[L.term.isin(a)|L.id.isin(a)].buffer(42))); TL=[t for t in TL if g.intersection(box(t[0]*T,t[1]*T,t[0]*T+T,t[1]*T+T)).area>40]
    for t in TL[k::n]:
        if os.path.exists(f'site_all/t/{t[0]}_{t[1]}.jpg') and not SMOKE: continue
        t0=time.time()
        try: b=build(*t); print(t,*b,round(time.time()-t0,1),flush=True)
        except Exception as e: import traceback; print('FAIL',t); traceback.print_exc()
    if '--dump' in sys.argv: pickle.dump(DUMP,open(f'out/roof_dump_{k}.pkl','wb'))
