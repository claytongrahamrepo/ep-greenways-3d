"""Find cars on the roadway in the aerial (straightened street strips, oriented box matching) -> out/cars/<leg>.json; --sheet draws a check image."""
import sys; sys.path.insert(0,'pipe'); from common import *
from scipy import ndimage as nd
os.makedirs('out/cars',exist_ok=True); R=.1; HW=8.
def curbs(id_,f):
    "corrected curb offsets, from the finished plan when there is one"
    m=json.load(open(f'site_all/p/{id_}.json')); S=np.arange(len(m['el']))*2.; return S,np.array(m['el'],float),np.array(m['er'],float)
def pframe(id_): return Frame(LineString(json.load(open(f'site_all/p/{id_}.json'))['x']))
def colour(q):
    ch=q.max(1)-q.min(1); k=ch>=np.percentile(ch,60) if np.percentile(ch,70)>38 else q.mean(1)>=np.percentile(q.mean(1),58); return [int(x) for x in np.mean(q[k],0)]
def roofs(f):
    "house outlines near the street, from the finished tiles"
    import base64,gzip; from shapely.geometry import Polygon; from shapely.ops import unary_union; out=[]
    for i,j in {(int(x//T)+a,int(y//T)+b) for x,y in f.P[::20] for a in(-1,0,1) for b in(-1,0,1)}:
        try: d=json.load(open(f'site_all/t/{i}_{j}.json'))
        except FileNotFoundError: continue
        v=np.frombuffer(gzip.decompress(base64.b64decode(d['bv'])),'<i2').reshape(-1,3)/150; a=0
        for b in d['b']: g=Polygon(v[a:a+b[2],:2]+[i*T,j*T]).buffer(.5); a+=b[0]; out.append(g)
    return unary_union(out)
def yard(id_,f,street):
    "cars in driveways and lots beside the street: square to it or along it"
    from shapely import contains_xy; S,EL,ER=curbs(id_,f); H=19.; s=np.arange(0,f.L,R); t=np.arange(H,-H,-R); S_,T_=np.meshgrid(s,t); X=f.xy(S_,T_); im=photo(X); el=np.interp(s,S,EL); er=np.interp(s,S,ER); off=(t[:,None]>el+1.6)|(t[:,None]<-er-1.6)
    B=roofs(f); bl=nd.zoom(contains_xy(B,X[::4,::4,0],X[::4,::4,1]).astype('u1'),4,order=0) if not B.is_empty else np.zeros(S_.shape,'u1'); bm=np.zeros(S_.shape,bool); bm[:bl.shape[0],:bl.shape[1]]=bl[:S_.shape[0],:S_.shape[1]]>0
    g=im.mean(2); sm=nd.gaussian_filter(g,1.); gy=np.minimum(np.abs(nd.sobel(sm,0))/8,14); gx=np.minimum(np.abs(nd.sobel(sm,1))/8,14); far=np.stack([nd.uniform_filter(im[...,c],70) for c in range(3)],-1); d=im-far; D=np.minimum(np.abs(d.mean(2)),70)+1.0*np.minimum(np.abs(d-d.mean(2,keepdims=True)).max(2),40); grn=im[...,1]-(im[...,0]+im[...,2])/2
    best=np.zeros(g.shape); arg=np.zeros(g.shape+(3,),'f4'); U=lambda a,h,w:nd.uniform_filter(a,(h,w))
    for o in(0,1):
        for Lc in(4.4,5.1):
            for Wc in(1.75,2.0):
                h,w=(int(Wc/R),int(Lc/R)) if o==0 else (int(Lc/R),int(Wc/R)); a=U(gy,3,int(w*.8)); b=U(gx,int(h*.8),3); up,dn,lf,rt=[nd.shift(q,z,order=0) for q,z in((a,(h/2,0)),(a,(-h/2,0)),(b,(0,w/2)),(b,(0,-w/2)))]
                (l1,l2),(e1,e2)=((up,dn),(lf,rt)) if o==0 else ((lf,rt),(up,dn)); ins=U(D,h,w); out=(U(D,h+10,w+10)*(h+10)*(w+10)-ins*h*w)/((h+10)*(w+10)-h*w)
                sc=np.minimum(l1,l2)*1.6+.5*(l1+l2)+np.minimum(e1,e2)+.35*(e1+e2)+.10*ins+.10*np.maximum(ins-out,-20)-1.2*np.maximum(U(grn,h,w)-2,0); k=sc>best; best[k]=sc[k]; arg[k]=(Lc,Wc,o)
    core=nd.uniform_filter(bm.astype('f4'),14); best=np.where(off&(core<.04),best,0); res=[]
    while True:
        i,j=np.unravel_index(best.argmax(),best.shape); v=best[i,j]
        if v<YT: break
        Lc,Wc,o=arg[i,j]; h,w=(int(Wc/R),int(Lc/R)) if o==0 else (int(Lc/R),int(Wc/R)); best[max(0,i-int(h*.95)):i+int(h*.95),max(0,j-int(w*.95)):j+int(w*.95)]=0; x=X[i,j]
        if any(math.hypot(x[0]-c['x'],x[1]-c['y'])<2.4 for c in street): continue
        q=im[max(0,i-h//2):i+h//2,max(0,j-w//2):j+w//2].reshape(-1,3); m=q.mean(1)
        if np.percentile(m,90)<95 and v<60 or m.std()<13: continue   # flat dark gaps and plain walks are not cars
        a,b=max(0,s[j]-.5),min(f.L,s[j]+.5); hd=f.xy(b,0)-f.xy(a,0); an=math.atan2(hd[1],hd[0])+(0 if o==0 else math.pi/2*(1 if t[i]>0 else -1)); res.append(dict(x=round(float(x[0]),2),y=round(float(x[1]),2),a=round(an,3),s=round(float(s[j]),2),t=round(float(t[i]),2),L=float(Lc),W=float(Wc),v=round(float(v),1),c=colour(q),o=int(o),y1=1))
    return im,res
YT=float(os.environ.get('YT','46'))
def strip(f):
    s=np.arange(0,f.L,R); t=np.arange(HW,-HW,-R); S_,T_=np.meshgrid(s,t); return s,t,photo(f.xy(S_,T_))
def find(id_,f):
    s,t,im=strip(f); S,EL,ER=curbs(id_,f); el=np.interp(s,S,EL); er=np.interp(s,S,ER); road=(t[:,None]<el+.1)&(t[:,None]>-er-.1); g=im.mean(2); n=len(s)
    # local pavement colour: median of the roadway over 24 m
    pv=np.zeros((n,3)); st=np.arange(0,n,40)
    P=np.array([np.median(im[:,max(0,a-120):a+120][road[:,max(0,a-120):a+120]],0) if road[:,max(0,a-120):a+120].any() else [120,120,120] for a in st]); pv=np.stack([np.interp(np.arange(n),st,P[:,c]) for c in range(3)],1)
    d=im-pv[None]; lum=d.mean(2); chroma=np.abs(d-lum[...,None]).max(2); D=np.minimum(np.abs(lum),70)+1.5*np.minimum(chroma,40); sm=nd.gaussian_filter(g,(1.0,1.0)); gy=np.abs(nd.sobel(sm,0))/8; gx=np.abs(nd.sobel(sm,1))/8; gy=np.minimum(gy,14); gx=np.minimum(gx,14)
    box=lambda a,h,w:nd.uniform_filter(a,(h,w)); best=np.zeros(g.shape); arg=np.zeros(g.shape+(2,),'f4')
    for Lc in(4.3,4.9,5.5):
        for Wc in(1.7,1.9,2.1):
            h,w=int(Wc/R),int(Lc/R); a=box(gy,3,int(w*.8)); b=box(gx,int(h*.8),3); up=nd.shift(a,(h/2,0),order=0); dn=nd.shift(a,(-h/2,0),order=0); lf=nd.shift(b,(0,w/2),order=0); rt=nd.shift(b,(0,-w/2),order=0)
            inside=box(D,h,w); outer=(box(D,h+10,w+10)*(h+10)*(w+10)-inside*h*w)/((h+10)*(w+10)-h*w)
            sc=np.minimum(up,dn)*1.6+.5*(up+dn)+np.minimum(lf,rt)*1.0+.35*(lf+rt)+.10*inside+.10*np.maximum(inside-outer,-20); k=sc>best; best[k]=sc[k]; arg[k]=(Lc,Wc)
    ok=(t[:,None]<el-.6)&(t[:,None]>-er+.6); best=np.where(ok,best,0); out=[]; b=best.copy()
    while True:
        i,j=np.unravel_index(b.argmax(),b.shape); v=b[i,j]
        if v<24: break
        Lc,Wc=arg[i,j]; h,w=int(Wc/R),int(Lc/R); q=im[max(0,i-h//2):i+h//2,max(0,j-w//2):j+w//2].reshape(-1,3); ch=q.max(1)-q.min(1)
        if v<TH and not (np.median(ch)>34 and q[:,1].mean()<max(q[:,0].mean(),q[:,2].mean())-12): b[max(0,i-4):i+5,max(0,j-8):j+9]=0; continue
        xy=f.xy(float(s[j]),float(t[i])); hd=f.xy(float(s[j])+.5,0)-f.xy(float(s[j])-.5,0); out.append(dict(x=round(float(xy[0]),2),y=round(float(xy[1]),2),a=round(math.atan2(hd[1],hd[0])+(0 if t[i]<0 else math.pi),3),s=round(float(s[j]),2),t=round(float(t[i]),2),L=float(Lc),W=float(Wc),v=round(float(v),1),c=colour(q)))
        b[max(0,i-int(1.9/R)):i+int(1.9/R),max(0,j-int(5.2/R)):j+int(5.2/R)]=0
    return s,t,im,out,el,er
TH=39.5
if __name__=='__main__':
    from PIL import ImageDraw
    a=[a for a in sys.argv[1:] if a[:2]!='--']; L=legs(); rows=[]; L=L.iloc[int(a[0])::int(a[1])] if a[0].isdigit() else L[L.id.isin(a)]
    for _,r in L.iterrows():
        f=pframe(r.id); s,t,im,o,el,er=find(r.id,f); im2,y=yard(r.id,f,o); json.dump(o+y,open(f'out/cars/{r.id}.json','w')); a0=a_=r.id if not sys.argv[1].isdigit() else sys.argv[1]; print(r.id,len(o),len(y),flush=True)
        if '--yard' in sys.argv:
            I=Image.fromarray(im2.astype('u1')); d=ImageDraw.Draw(I)
            for x in y: a,b=x['s']/R,(19-x['t'])/R; w,h=(x['L'],x['W']) if not x['o'] else (x['W'],x['L']); d.rectangle([a-w/2/R,b-h/2/R,a+w/2/R,b+h/2/R],outline=(255,40,0),width=2); d.text((a-8,b-6),str(round(x['v'])),fill=(255,255,0))
            for a in range(0,min(I.width,6000),2000): rows.append(I.crop((a,0,a+2000,I.height)))
        if '--sheet' in sys.argv:
            I=Image.fromarray(im.astype('u1')); d=ImageDraw.Draw(I)
            for x in o: a,b=x['s']/R,(HW-x['t'])/R; d.rectangle([a-x['L']/2/R,b-x['W']/2/R,a+x['L']/2/R,b+x['W']/2/R],outline=(255,40,0),width=2); d.text((a-12,b-6),str(round(x['v'])),fill=(255,255,0))
            for a in range(0,min(I.width,8000),2000): rows.append(I.crop((a,0,a+2000,I.height)))
    if rows: hh=rows[0].height+5; o=Image.new('RGB',(2000,hh*len(rows))); [o.paste(x,(0,hh*k)) for k,x in enumerate(rows)]; o.save(f'out/cars_{a0}.png')
