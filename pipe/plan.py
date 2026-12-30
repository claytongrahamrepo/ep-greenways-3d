"""Place each city's treatments on every leg from measured widths, junctions and driveway gaps -> site_all/p/<id>.json, site_all/legs.json; also backdrop tiles."""
import sys; sys.path.insert(0,'pipe'); from common import *
import base64,re,math
from scipy import ndimage as nd
from shapely.ops import unary_union
from shapely import distance,points
os.makedirs('site_all/p',exist_ok=True); os.makedirs('site_all/w',exist_ok=True); L=legs(); LINES=unary_union(list(L.geometry))
O=json.load(open('../data/osm_all.json'))['elements']; NAME={'5th Street':'Fifth Street'}
W=gpd.GeoDataFrame([dict(name=e['tags'].get('name',''),ow=e['tags']['oneway'],geometry=LineString([(p['lon'],p['lat']) for p in e['geometry']])) for e in O if e['type']=='way' and e.get('tags',{}).get('oneway') in('yes','-1') and e['tags'].get('highway') in('residential','tertiary','secondary','primary','unclassified')],crs=4326).to_crs(32130); W['geometry']=[translate(x,-OX,-OY) for x in W.geometry]
FIX={   # curbs the detector missed, read off the aerial: id -> side -> [(station, offset)...]; applies between first and last station
 'cooper-street':[('L',[(0,2.9),(60,2.9),(100,3.4),(151,3.4)]),('R',[(0,1.5),(70,1.6),(100,2.6),(151,2.6)])],
 'lyon-avenue':[('L',[(284,1.9),(340,2.2),(390,3.2),(416,4.2)]),('R',[(420,4.9),(470,3.9),(520,4.6)])],
 'shore-road':[('R',[(200,2.),(230,1.7),(260,1.7),(292,1.9)])], '5th-street':[('R',[(960,2.1),(1070,2.)])],
 'walnut-street':[('L',[(34,2.8),(100,2.3),(125,1.3),(142,1.7)])], 'hospital-road':[('R',[(836,1.),(885,.9),(900,1.3),(948,1.2)])],
 'dodge-street':[('L',[(78,2.9),(100,2.7),(124,2.9)])], 'bourne-avenue':[('R',[(462,2.6),(490,2.),(530,2.6)]),('R',[(568,2.3),(590,1.9),(615,2.3),(660,2.3)])],
 'pleasant-street':[('L',[(200,2.5),(235,1.6),(266,1.)]),('L',[(882,2.4),(900,2.),(920,1.7)])], 'new-road':[('L',[(58,2.6),(150,1.6)])],
 'roger-williams-avenue':[('R',[(150,2.9),(200,2.9),(215,2.),(240,1.6),(268,1.1),(374,1.),(410,1.6),(430,2.6),(456,2.7)])]}
# unit costs, dollars (low, high): City of East Providence Safety Action Plan, Appendix E toolkit (June 2025), card numbers in brackets
U=dict(hump=(1e3,1e4),raised=(5e3,3e4),bulb=(5e3,15e4),post=(500,5e3),cross=(500,15e3),refuge=(5e4,5e5),sign=(500,1500),paint=(15,15),contra=(5e4,5e5),  # [72] [60] [49] [66] [43] [48] [68] [39, per sq ft] [63, per mile]
       circle=(1e4,5e4))   # not in the toolkit: uses the chicane card [69] as a stand-in
CR=gpd.read_file('../data/crashes_ep_2021_2025.geojson').to_crs(32130); CX=np.c_[CR.geometry.x-OX,CR.geometry.y-OY]
CITY=['Minneapolis','Montreal','Portland','Somerville']; idx=[]; MPM=4.47*60
def spaces(p,ow,m):
    "most curb spaces the treatment could take: 20 ft of full-height curb each, away from driveways and corners"
    cb=curb(m); n=0
    for q,sd in((0,1),(1,-1)):
        v=np.array(list(cb[q]))=='2'; k=np.zeros(len(v),bool)
        for a,b,*r in list(p.get('bulb',[]))+list(p.get('day',[]))+list(ow):
            if r[0]==sd: k[max(0,int(a)):int(b)+1]=1
        for x in p.get('raised',[]): k[max(0,int(x-3.3)):int(x+4.3)]=1
        run=0; tot=0.
        for a in list(v&k)+[False]:
            if a: run+=1
            else: tot+=(run/6.1 if run<6.1 else run//6.1); run=0
        n+=tot
    return int(round(n))
def curb(m):
    "per metre and side: 0 no curb, 1 lowered at a driveway, 2 full height; plus height in cm"
    out=[]
    for q,g in enumerate(m['green']):
        g=nd.uniform_filter1d(np.array(g,float),3); v=np.full(len(g),2); low=g<max(4,.62*np.median(g)); a=0
        while a<len(g):
            if not low[a]: a+=1; continue
            b=a
            while b<len(g) and low[b]: b+=1
            if 3<=b-a<=9: v[a:b]=1
            a=b
        for j in m['J']:
            if j['L' if q==0 else 'R']: h=(j.get('h') or (j.get('w') or 9)/2)+2.; v[max(0,int(j['s']-h)):int(j['s']+h)+1]=0
        out.append(''.join(map(str,v)))
    return out+[[round(min(15,max(0,100*x))) for x in m['step']]]
for _,r in L.iterrows():
    f=Frame(r.geometry); m=json.load(open(f'out/meas/{r.id}.json')); S=np.arange(len(m['el']))*2.
    EL,ER=np.array(m['el'],float),np.array(m['er'],float)
    for sd,pt in FIX.get(r.id,[]): q,v=zip(*pt); k=(S>=q[0])&(S<=q[-1]); (EL if sd=='L' else ER)[k]=np.interp(S[k],q,v)
    EL,ER=nd.gaussian_filter1d(EL,3),nd.gaussian_filter1d(ER,3); half=np.round((EL+ER)/2,2); off=nd.gaussian_filter1d((EL-ER)/2,3); m['el']=m['er']=half.tolist()   # work from the middle of the pavement, not the mapped centreline
    el=lambda s:float(np.interp(s,S,m['el'])); er=lambda s:float(np.interp(s,S,m['er'])); wid=lambda s:el(s)+er(s)
    gl,gr=[nd.uniform_filter1d(np.array(g,float),5) for g in m['green']]; med=float(np.median([wid(s) for s in S])); JJ=m['J']
    ow=[]   # one-way stretches and their direction along the leg
    for _,w in W[W.name==r['name']].iterrows():
        pp=np.array(w.geometry.coords)[:,:2]; s,t=f.st(pp); k=(abs(t)<8); 
        if k.sum()<2: continue
        s=s[k]; d=np.sign(s[-1]-s[0])*(-1 if w.ow=='-1' else 1); a,b=max(0,s.min()),min(f.L,s.max())
        if b-a>25: ow.append([round(a,1),round(b,1),int(d)])
    ow.sort(); mg=[]
    for o in ow:
        if mg and mg[-1][2]==o[2] and o[0]-mg[-1][1]<15: mg[-1][1]=max(o[1],mg[-1][1])
        else: mg.append(o)
    ow=mg; isow=lambda s:next((o for o in ow if o[0]<=s<=o[1]),None)
    J=[]
    for j in JJ:
        hw=(j['w'] or (12 if j['cls']>=3 else 9))/2; J.append(dict(j,h=min(max(hw,3.3),9),four=j['L'] and j['R'],end=j['s']<18 or j['s']>f.L-18,busy=j['cls']>=3 or j['sig'],mid=j['cls']==2))
    cut=[0.]+[j['s'] for j in J]+[f.L]; blocks=[(a,b) for a,b in zip(cut,cut[1:]) if b-a>1]
    def score(s): a=int(max(0,s-3)); b=int(s+4); return float(np.minimum(gl[a:b],26).mean()+np.minimum(gr[a:b],26).mean()) if b>a and len(gl[a:b]) else 0
    def humps(space,mx,mn=62):
        out=[]
        for a,b in blocks:
            B=b-a; 
            if B<mn: continue
            pad=30 if B>=90 else B*.38; n=max(1,min(mx,round(B/space))); lo,hi=a+pad,b-pad; 
            for i in range(n):
                c=(lo+hi)/2 if n==1 else lo+(hi-lo)*(i+.5)/n; win=min(12,(hi-lo)/2/n); cand=np.arange(c-win,c+win+.1,1.); out.append(round(float(max(cand,key=lambda s:score(s)-.25*abs(s-c))),1))
        return out
    def bikes(gap,both=True,off=.5,con=False):   # con: bikes go both ways on one-way streets
        o=[]
        for a,b in blocks:
            if b-a<24: continue
            n=max(1,round((b-a)/gap)); 
            for i in range(n):
                s=a+(b-a)*(i+.5)/n
                for d in(1,-1):
                    q=s-d*6; w=None if con else isow(q)
                    if w and w[2]!=d: continue
                    e=er(q) if d>0 else el(q); t=-d*e*off if not w else 0; o.append([round(q,1),round(t,2),d])
        return o
    busy=[j for j in J if j['busy']]; minor4=[j for j in J if j['four'] and not j['busy'] and not j['mid'] and not j['end']]; tee=[j for j in J if not j['four'] and not j['busy'] and not j['end']]
    signs=lambda gap:[[round(s,1),-1 if d>0 else 1,d] for d in(1,-1) for s in ([18.] if d>0 else [f.L-18.])+[ (s if d>0 else f.L-s) for s in np.arange(18+gap,f.L-60,gap)]]
    def clear(items,ss,gap): return [i for i in items if all(abs(i-s)>gap for s in ss)]
    fast=r.id in('warren-avenue','newport-avenue')   # signalised multi-lane arterial
    P={}
    # --- Minneapolis: circles where two small streets meet, up to 2 humps a block, raised crossings, median refuges on busy streets
    circ=[]
    for j in minor4:
        w=min(wid(j['s']),2*j['h']+.6); rad=min(2.6,wid(j['s'])/2-2.35)
        if rad>=1.4 and j['h']>=3.6 and not isow(j['s']) and (not circ or j['s']-circ[-1][0]>70): circ.append([round(j['s'],1),round((el(j['s'])-er(j['s']))/2,2),round(rad,2)])
    ra=[]
    for j in [j for j in J if j['mid'] and not j['end']]+tee:
        s=j['s']+j['h']+5.5
        if s<f.L-10 and all(abs(s-x)>220 for x in ra) and all(abs(j['s']-c[0])>60 for c in circ): ra.append(round(s,1))
    P['Minneapolis']=dict(hump=clear(humps(115,2),ra,28),raised=ra,circle=circ,bikes=bikes(85),refuge=[1]*1)
    # --- Montreal: marked corridor, planted corners, one bollard filter on longer streets, humps
    half=lambda s:max(1.55,min(2.6,wid(s)/2-2.05)); bulbs=[]
    for j in minor4+tee:
        for sd in(1,-1):
            if not(j['L'] if sd>0 else j['R']): continue
            e=el(j['s']) if sd>0 else er(j['s']); dep=round(e-half(j['s'])-.25,2)
            if dep<.8: continue
            for q in(1,-1):
                a=j['s']+q*(j['h']+1.6); b=a+q*7.5; dq=round(min(dep,(min(wid(a),wid(b),wid((a+b)/2))-3.8)/2),2)   # leave 12.5 ft between facing extensions
                if dq<.8: continue
                if 4<min(a,b) and max(a,b)<f.L-4 and all(abs((a+b)/2-k['s'])>k['h']+5 for k in J if k is not j) and not(isow(a) and sd==isow(a)[2]): bulbs.append([round(min(a,b),1),round(max(a,b),1),sd,dq])
    dv=[]
    if minor4 and f.L>450 and not ow: j=min(minor4,key=lambda j:abs(j['s']-f.L/2)); dv=[[round(j['s'],1),round(j['h'],1)]]
    ent=[round(s,1) for j in J for s in (j['s']-j['h']-6,j['s']+j['h']+6) if 8<s<f.L-8 and (j['busy'] or j['mid'])]+[10.,round(f.L-10,1)]; ent=[s for i,s in enumerate(ent) if all(abs(s-x)>20 for x in ent[:i])]
    for a,b in blocks:
        if all(abs(a+12-x)>130 for x in ent) and b-a>50: ent.append(round(a+14,1))
    P['Montreal']=dict(hump=humps(140,2),bulb=bulbs,divert=dv,emblem=ent,line=[[round(a+(next((j['h'] for j in J if j['s']==a),0)+1),1),round(b-(next((j['h'] for j in J if j['s']==b),0)+1),1)] for a,b in blocks if b-a>16])
    ln=[]   # corridor line on each side, left off where a contraflow lane takes that side
    for a,b in P['Montreal']['line']:
        for sd in(1,-1):
            seg=[(a,b)]
            for o in ow:
                if o[2]==sd: seg=[z for x,y in seg for z in((x,min(y,o[0])),(max(x,o[1]),y)) if z[1]-z[0]>4]
            ln+=[[x,y,sd] for x,y in seg]
    P['Montreal']['line']=ln
    # --- Portland: closer speed bumps, sharrows, wayfinding, crosswalks and refuges at busy streets
    P['Portland']=dict(hump=humps(75,4),bikes=bikes(60),cross=[round(j['s']+j['h']+3,1) for j in (minor4[::2] if len(minor4)>1 else minor4) if j['s']+j['h']+5<f.L],refuge=[1])
    # --- Somerville "neighborway": humps every 200 ft, corners kept clear 20 ft (30 ft and posts at busier streets), a few small circles, one street mural, purple signs and bike markings.
    # From somervillema.gov/trafficcalming, voice.somervillema.gov/glen-street-neighborway and MAPC's neighborways case study. Raised crosswalks are left out: the city builds them mostly in full reconstructions.
    cs=[]
    for j in minor4:
        rad=min(2.4,wid(j['s'])/2-2.35)
        if rad>=1.4 and j['h']>=3.6 and not isow(j['s']) and (not cs or j['s']-cs[-1][0]>250): cs.append([round(j['s'],1),round((el(j['s'])-er(j['s']))/2,2),round(rad,2)])
    if len(minor4)==1: cs=[]
    fr=[j for j in minor4 if all(abs(j['s']-c[0])>30 for c in cs)]; mu=[]
    if fr and f.L>150: j=min(fr,key=lambda j:abs(j['s']-f.L/2)); mu=[[round(j['s'],1),round((el(j['s'])-er(j['s']))/2,2),round(min(4.2,wid(j['s'])/2-.3,j['h']+.6),2)]]
    day=[]
    for j in J:
        gate=j['busy'] or j['mid']; ln_=9.1 if gate else 6.1
        for sd in(1,-1):
            if not(j['L'] if sd>0 else j['R']): continue
            for q in(1,-1):
                a=j['s']+q*(j['h']+1.8); b=a+q*ln_
                if not(3<min(a,b) and max(a,b)<f.L-3): continue
                e=el(a) if sd>0 else er(a)
                if e>3.6 and all(abs((a+b)/2-k['s'])>k['h']+ln_/2 for k in J if k is not j) and all(d[2]!=sd or min(a,b)>d[1] or max(a,b)<d[0] for d in day): day.append([round(min(a,b),1),round(max(a,b),1),sd,int(gate)])
    P['Somerville']=dict(hump=humps(61,5),circle=cs,mural=mu,day=day,bikes=bikes(85,con=True))
    # wayfinding: next real cross streets and the far end
    far=lambda s,d:[(abs(j['s']-s),n) for j in (J if d>0 else J[::-1]) for n in j['names'][:1] if (j['s']-s)*d>40 and (j['cls']>=2 or j['end'])]
    sg=[]
    for s,sd,d in signs(330):
        x=far(s,d); x=sorted(set((round(q),n) for q,n in x)); u=[]; 
        for q,n in x:
            if n not in [k[1] for k in u] and n!=r['name']: u.append((q,n))
        pick=u[:1]+u[-1:] if len(u)>1 else u; sg.append([s,sd,d,[f"{re.sub(' Avenue',' Ave',re.sub(' Street',' St',n))}  {max(1,round(q/MPM))} min" for q,n in pick]])
    for c in CITY:   # humps clear of every junction, crossing and each other
        ok=[]
        for s in P[c].get('hump',[]):
            if all(abs(s-j['s'])>j['h']+9 for j in J) and all(abs(s-x)>40 for x in ok+P[c].get('raised',[])): ok.append(s)
        P[c]['hump']=ok
        for k_ in('raised','cross'):
            if k_ in P[c]: P[c][k_]=[s for s in P[c][k_] if all(abs(s-j['s'])>j['h']+(3.4 if k_=='raised' else 1.6) for j in J)]
    for c in CITY:   # keep symbols off humps and crossings
        if 'bikes' in P[c]: x=P[c].get('hump',[])+P[c].get('raised',[])+P[c].get('cross',[]); P[c]['bikes']=[b for b in P[c]['bikes'] if all(abs(b[0]-q)>6.5 for q in x)]
    x=P['Montreal']['hump']; P['Montreal']['emblem']=[s if all(abs(s-q)>5 for q in x) else round(s+6.5,1) for s in P['Montreal']['emblem']]
    if fast:
        for c in CITY: P[c]=dict(hump=[],bikes=[],refuge=[])
    wt=[j for j in J if j['busy'] and not j['end'] and j['four']]
    xs=[[round(j['s'],1),round(j['h'],1),int(j['L']),int(j['R'])] for j in J if (j['busy'] or j['mid']) and not j['end'] and j['cls']>=2]
    fz=lambda c:{k:[round(v) for v in cost[c][k]] for k in cost[c]}; cost={}; park={}; gap={}
    isl=sum(int(l)+int(rr) for _,h,l,rr in xs if h>=6); xc=sum(int(l)+int(rr) for _,h,l,rr in xs); ML=sum(o[1]-o[0] for o in ow)
    for c in CITY:
        if fast: continue
        p=P[c]; q={}; add=lambda k,n,u:q.__setitem__(k,(q.get(k,(0,0))[0]+n*U[u][0],q.get(k,(0,0))[1]+n*U[u][1])) if n else None
        add('humps',len(p.get('hump',[])),'hump'); add('raised',len(p.get('raised',[])),'raised'); add('curb',len(p.get('bulb',[])),'bulb'); add('circles',len(p.get('circle',[])),'circle'); add('corners',len(p.get('day',[])),'post'); add('posts',len(p.get('divert',[])),'post')
        add('crossings',len(p.get('cross',[]))+xc,'cross'); add('islands',isl if p.get('refuge') else 0,'refuge'); add('signs',len(sg)+2*len(p.get('circle',[])),'sign')
        sf=len(p.get('bikes',[]))*(70 if c=='Somerville' else 15)+sum(math.pi*x[2]**2*10.764 for x in p.get('mural',[]))+len(p.get('emblem',[]))*92+sum(b-a for a,b,_ in p.get('line',[]))*.56*10.764; add('paint',sf,'paint')
        if ML>60 and c!='Somerville': add('contraflow',ML/1609 if c=='Montreal' else ML/1609*.05,'contra')
        cost[c]=q; park[c]=spaces(p,ow if ML>60 and c!='Somerville' else [],m)
        z=sorted([0.,f.L]+p.get('hump',[])+p.get('raised',[])+[x[0] for x in p.get('circle',[])]+[x[0] for x in p.get('divert',[])]); gap[c]=round(max(b-a for a,b in zip(z,z[1:]))*3.281)
    ks,kt_=f.st(CX); near=(np.abs(kt_)<14)&(ks>0)&(ks<f.L)&(np.hypot(*(CX-f.xy(np.clip(ks,0,f.L),0)).T)<14); bz=np.zeros(len(CX),bool)
    for j in J:
        if j['busy']: bz|=np.abs(ks-j['s'])<j['h']+12
    cr=CR[near&~bz]; crash=[len(cr),int(((cr.Sum_of_K_Injuries.fillna(0)>0)|(cr.Sum_of_A_Injuries.fillna(0)>0)).sum()),int(((cr.Bicycle_Involved_Crash=='Yes')|(cr.Pedestrian_Involved_Crash=='Yes')).sum()),int((near&bz).sum())]
    zz=f.P; json.dump(dict(id=r.id,name=r['name'],L=round(f.L,1),x=np.round(np.array([f.xy(q,np.interp(q,S,off)) for q in np.arange(0,f.L,2.)]),2).tolist(),cb=curb(m),el=m['el'],er=m['er'],ow=ow,J=[dict(s=j['s'],h=round(j['h'],1),L=int(j['L']),R=int(j['R']),n=j['names'],b=int(j['busy']),e=int(j['end'])) for j in J],signs=sg,xart=[] if fast else xs,plan=P),open(f'site_all/p/{r.id}.json','w'),separators=(',',':'))
    ends=lambda Q,g:[n for j in Q if g(j)<130 for n in j['names'] if n!=r['name']][:1]; e1=ends(J,lambda j:j['s']); e2=ends(J[::-1],lambda j:f.L-j['s'])
    idx.append(dict(id=r.id,name=r['name'],proj=int(r.proj),term=r.term,L=round(f.L),w=round(med*3.281),fr=(e1 or [''])[0],to=(e2 or [''])[0],ow=round(sum(o[1]-o[0] for o in ow)),busy=int(fast),n={c:{k:len(v) for k,v in P[c].items()} for c in CITY},nx=len(xs),cost={c:fz(c) for c in cost},park=park,gap=gap,crash=crash))
    print(f"{r.id:24s} ow{idx[-1]['ow']:5d} x{len(xs)} | "+' | '.join(c[:3]+' '+' '.join(f'{k[:4]}{len(v)}' for k,v in P[c].items() if k not in('bikes','refuge','emblem','line')) for c in CITY)+f" | {e1} {e2}")
TL=json.load(open('out/tiles.json')); ln=[dict(id=r.id,p=[[round(v[0]),round(v[1])] for v in r.geometry.simplify(3).coords]) for _,r in L.iterrows()]
json.dump(dict(T=T,legs=idx,lines=ln,tiles=TL['tiles'],wide=TL['wide']),open('site_all/legs.json','w'),separators=(',',':'))
if '--wide' in sys.argv:
    for i,j in TL['wide']:
        Image.open(f'data/wide/{i}_{j}.jpg').convert('RGB').save(f'site_all/w/{i}_{j}.jpg',quality=66,optimize=True)
        a=np.array(Image.open(f'data/dem/{i}_{j}.tif')).astype(float); a=np.where((a<-50)|(a>500),0,a)*.3048; a=nd.minimum_filter(a,3); v=np.arange(0,641,5.); X,Y=np.meshgrid(v+i*640,v+j*640); h=nd.map_coordinates(a,[(645-(Y-j*640))/5-.5,((X-i*640)+5)/5-.5],order=1,mode='nearest')
        h=np.where(distance(LINES,points(X.ravel(),Y.ravel())).reshape(X.shape)<46,h-1.0,h); json.dump(dict(h=base64.b64encode((h*50).round().astype('<i2').tobytes()).decode()),open(f'site_all/w/{i}_{j}.json','w'))
