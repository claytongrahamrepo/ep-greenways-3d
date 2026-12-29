"""Curb lines, junctions and driveway gaps for each leg -> out/meas/<id>.json. usage: measure.py [k n] (shard k of n)"""
import sys; sys.path.insert(0,'pipe'); from common import *
from scipy.spatial import cKDTree
from scipy import ndimage as nd
from shapely.geometry import box
L=legs(); k,n=(int(sys.argv[1]),int(sys.argv[2])) if len(sys.argv)>2 else (0,1)
P=np.load('data/lidar.npy',mmap_mode='r'); order=np.load('data/lidar_ix.npy',allow_pickle=True).item()   # tile -> row range (sorted)
def pts(b):
    o=[order[(i,j)] for i in range(int(b[0]//T),int(b[2]//T)+1) for j in range(int(b[1]//T),int(b[3]//T)+1) if (i,j) in order]; return np.vstack([P[a:c] for a,c in o]) if o else np.zeros((0,6))
O=json.load(open('../data/osm_all.json'))['elements']
W=gpd.GeoDataFrame([dict(id=e['id'],name=e['tags'].get('name',''),hw=e['tags']['highway'],ow=e['tags'].get('oneway','no'),geometry=LineString([(p['lon'],p['lat']) for p in e['geometry']])) for e in O if e['type']=='way' and e.get('tags',{}).get('highway') in('primary','secondary','tertiary','residential','unclassified','trunk','living_street','primary_link','secondary_link')],crs=4326).to_crs(32130); W['geometry']=[translate(x,-OX,-OY) for x in W.geometry]
SG=[(e['lon'],e['lat']) for e in O if e['type']=='node' and e.get('tags',{}).get('highway')=='traffic_signals']; SG=np.array([(p.x-OX,p.y-OY) for p in gpd.GeoSeries(gpd.points_from_xy(*zip(*SG)),crs=4326).to_crs(32130)])
BIN=.2; TT=np.arange(-11,11.01,BIN)
def edges(f,G,a,b):
    "left/right curb offset between stations a,b"
    s,t=G; m=(s[0]>a)&(s[0]<b)&(abs(s[1])<11.3); ss,tt,z=s[0][m],s[1][m],t[m]
    if m.sum()<150: return None
    c=abs(tt)<2; 
    if c.sum()<12: c=abs(tt)<3.5
    if c.sum()<8: return None
    q=np.polyfit(ss[c]-a,z[c],2 if b-a>25 else 1); r=z-np.polyval(q,ss-a); ib=np.round((tt+11)/BIN).astype(int).clip(0,len(TT)-1)
    cnt=np.bincount(ib,minlength=len(TT)); med=np.array([np.median(r[ib==i]) if cnt[i]>3 else np.nan for i in range(len(TT))]); ok=~np.isnan(med); 
    if ok.sum()<20: return None
    med=np.interp(TT,TT[ok],med[ok]); pr=nd.gaussian_filter1d(med,.7)
    st=np.arange(a,b,1.); col=photo(f.xy(st[:,None],TT[None,:])); col=np.median(col,0); col=nd.gaussian_filter1d(col,.7,axis=0)
    out=[]
    for sg in(1,-1):
        cand=[]
        for d in np.arange(2.8,9.2,BIN):
            g=lambda A,x:np.array([np.interp(sg*x,TT,A[...,i]) for i in range(A.shape[-1])]) if A.ndim>1 else np.interp(sg*x,TT,A)
            step=np.mean([g(pr,d+e)-g(pr,d-e) for e in(.3,.5)]); ci=np.mean([g(col,d-e) for e in(.5,.8,1.1)],0); co=np.mean([g(col,d+e) for e in(.4,.7,1.)],0); dc=np.abs(ci-co).sum()+abs((co[1]-co[2])-(ci[1]-ci[2]))*2.5
            sc=min(max(step,0)/.09,1.4)+min(dc/55,1.3)-.05*abs(d-4.4)
            cand.append((sc,d,step,dc))
        A=np.array(cand); top=A[:,0].max(); pick=int(A[:,0].argmax())
        for i in range(1,len(A)-1):   # first real curb outward from the centre, not the back of the walk
            if A[i,1]>=A[pick,1]-.3: break
            pk=A[i,0]>=A[i-1,0] and A[i,0]>=A[i+1,0]
            if pk and A[i,0]>.42*top and (A[i,2]>.04 or (A[i,3]>38 and A[i,2]>.022)): pick=i; break
        out.append(tuple(A[pick]))
    return out
os.makedirs('out/meas',exist_ok=True)
for li,r in L.iterrows():
    if li%n!=k: continue
    f=Frame(r.geometry); b=r.geometry.buffer(14).bounds; q=pts(b); q=q[(q[:,3]==2)|(q[:,3]==17)]; s,t=f.st(q[:,:2].astype(float)); m=abs(t)<11.5; G=((s[m],t[m]),q[m,2].astype(float))
    # junctions
    J=[]; hit=W[W.distance(f.line)<5]
    for _,w in hit.iterrows():
        if w['name']==r['name'] and w['name']: continue
        ip=w.geometry.intersection(f.line.buffer(4)); 
        if ip.is_empty: continue
        for ge in (ip.geoms if hasattr(ip,'geoms') else [ip]):
            sj=f.line.project(ge.centroid); 
            wp=np.array([w.geometry.interpolate(d).coords[0][:2] for d in np.arange(0,w.geometry.length+.1,2)]); s2,t2=f.st(wp); near=abs(s2-sj)<30; lft=bool((near&(t2>13)&(t2<35)).any()); rgt=bool((near&(t2<-13)&(t2>-35)).any())
            if not(lft or rgt): continue
            J.append(dict(s=sj,name=w['name'],hw=w.hw,ow=w.ow,L=lft,R=rgt,geom=w.geometry))
    J.sort(key=lambda j:j['s']); M=[]
    for j in J:
        if M and j['s']-M[-1]['s']<13: 
            a=M[-1]; a['L']|=j['L']; a['R']|=j['R']; a['names'].add(j['name']); a['ways'].append(j); a['s']=(a['s']+j['s'])/2
        else: M.append(dict(s=j['s'],L=j['L'],R=j['R'],names={j['name']},ways=[j]))
    rank=dict(trunk=4,primary=4,secondary=3,tertiary=2); 
    for j in M:
        p=f.xy(j['s'],0.); j['sig']=bool(len(SG) and np.hypot(*(SG-p).T).min()<28); j['cls']=max(rank.get(w['hw'],1) for w in j['ways']); j['w']=[]
        for w in j['ways']:
            c=Frame(w['geom'],1.) if w['geom'].length>12 else None
            if c is None: continue
            s0=c.line.project(Point(p)); 
            for a,b_ in((s0+10,s0+36),(s0-36,s0-10)):
                a,b_=max(a,0),min(b_,c.L)
                if b_-a<14: continue
                bb=LineString(c.xy(np.linspace(a,b_,5),0)).buffer(12).bounds; qq=pts(bb); qq=qq[qq[:,3]==2]
                if len(qq)<150: continue
                s_,t_=c.st(qq[:,:2].astype(float)); e=edges(c,((s_,t_),qq[:,2].astype(float)),a,b_)
                if e and min(e[0][0],e[1][0])>.7: j['w'].append((e[0][1]+e[1][1])/1)
        j['w']=round(float(np.median(j['w'])),1) if j['w'] else None
    # edges per piece
    cut=[0]+[j['s'] for j in M]+[f.L]; R=[]
    for a,b_ in zip(cut,cut[1:]):
        a2,b2=a+(9 if a>0 else 0),b_-(9 if b_<f.L else 0)
        if b2-a2<12: continue
        m_=max(1,round((b2-a2)/38)); h=(b2-a2)/m_
        for i in range(m_):
            e=edges(f,G,a2+i*h,a2+(i+1)*h)
            if e: R.append((a2+(i+.5)*h,e[0][1],e[1][1],e[0][0],e[1][0],e[0][2],e[1][2]))
    R=np.array(R) if R else np.array([[f.L/2,4.2,4.2,0,0,0,0]]); raw=R.copy()
    for c in(1,2):
        w=R[:,c+2]; good=w>.8; md=np.median(R[good,c]) if good.any() else 4.2
        for i in range(len(R)):
            lo,hi=max(0,i-2),i+3; loc=[R[x,c] for x in range(lo,min(hi,len(R))) if raw[x,c+2]>.8]; lm=np.median(loc) if len(loc)>=3 else md
            if w[i]<.8 or abs(R[i,c]-lm)>1.1: R[i,c]=lm
    S=np.arange(0,f.L+1e-6,2.); el=nd.gaussian_filter1d(np.interp(S,R[:,0],R[:,1]),3); er=nd.gaussian_filter1d(np.interp(S,R[:,0],R[:,2]),3)
    # verge greenness (driveway gaps) each metre
    s1=np.arange(0,f.L,1.); gr=[]
    for sg,ed in((1,el),(-1,er)):
        c=photo(f.xy(s1[:,None],sg*(np.interp(s1,S,ed)[:,None]+np.arange(.6,1.5,.15)[None]))).mean(1); gr.append(np.round(c[:,1]-c[:,2]+.0).astype(int).tolist())
    cu=[round(float(np.median(raw[:,5])),3),round(float(np.median(raw[:,6])),3)]
    json.dump(dict(id=r['id'],name=r['name'],proj=int(r.proj),term=r.term,L=round(f.L,1),el=np.round(el,2).tolist(),er=np.round(er,2).tolist(),conf=[round(float((raw[:,3]>.8).mean()),2),round(float((raw[:,4]>.8).mean()),2)],step=cu,green=gr,
      J=[dict(s=round(j['s'],1),L=j['L'],R=j['R'],names=sorted(x for x in j['names'] if x),cls=j['cls'],sig=j['sig'],w=j['w'],hw=[w['hw'] for w in j['ways']]) for j in M]),open(f"out/meas/{r['id']}.json",'w'))
    print(f"{r['id']:24s} L{f.L:6.0f} width {np.median(el+er):5.1f} m ({np.median(el+er)*3.281:3.0f} ft) range {np.min(el+er):.1f}-{np.max(el+er):.1f} conf {(raw[:,3:5]>.8).mean():.2f} step {cu} junctions {len(M)}",flush=True)
