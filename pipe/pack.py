"""Bundle site_all into site_pub: tiles grouped 2 x 2 with their photos (WebP, from webp.py), all plans in one file."""
import json,base64,glob,os,shutil,collections
import numpy as np,gzip,math
T=160; J={}
def ground(x,y):
    k=f'{int(x//T)}_{int(y//T)}'
    if k not in J:
        try: d=json.load(open(f'site_all/t/{k}.json')); J[k]=(d['z'],np.frombuffer(gzip.decompress(base64.b64decode(d['g'])),'<i2').reshape(161,161)/200)
        except FileNotFoundError: J[k]=None
    if J[k] is None: return None
    z,g=J[k]; a,b=x%T,y%T; i,j=min(int(a),159),min(int(b),159); u,v=a-i,b-j; return z+(g[j,i]*(1-u)+g[j,i+1]*u)*(1-v)+(g[j+1,i]*(1-u)+g[j+1,i+1]*u)*v
CAR=collections.defaultdict(list); POL=collections.defaultdict(list); WIR=collections.defaultdict(list); seen=[]; ps=[]
key=lambda x,y:f'{int(x//T)}_{int(y//T)}'
for f in sorted(glob.glob('out/cars/*.json')):
    for c in json.load(open(f)):
        if any(math.hypot(c['x']-x,c['y']-y)<2.2 for x,y in seen): continue
        seen.append((c['x'],c['y'])); CAR[key(c['x'],c['y'])].append([round(c['x']%T,2),round(c['y']%T,2),c['a'],round(c['L'],1),round(c['W'],1),*c['c']])
for f in sorted(glob.glob('out/poles/*.json')):
    L=json.load(open(f)); 
    P=json.load(open('site_all/p/'+os.path.basename(f)))['x']; A=np.array(P); s_=np.r_[0,np.cumsum(np.hypot(*np.diff(A,axis=0).T))]
    for q in L: i=min(max(int(np.searchsorted(s_,q['s'])),1),len(A)-1); q['a']=round(math.atan2(*(A[i]-A[i-1])[::-1]),3); q['z']=ground(q['x'],q['y'])
    L=[q for q in L if q['z'] is not None]
    for q in L:
        if any(math.hypot(q['x']-x,q['y']-y)<4 for x,y in ps): continue
        ps.append((q['x'],q['y'])); POL[key(q['x'],q['y'])].append([round(q['x']%T,2),round(q['y']%T,2),round(q['z'],2),q['h'],q['a']])
    for sd in(1,-1):
        S=[q for q in L if q['t']*sd>0]
        for a,b in zip(S,S[1:]):
            if 15<b['s']-a['s']<75: k=key(a['x'],a['y']); ox,oy=[int(v)*T for v in k.split('_')]; WIR[k].append([round(a['x']-ox,2),round(a['y']-oy,2),round(a['z']+a['h'],2),round(b['x']-ox,2),round(b['y']-oy,2),round(b['z']+b['h'],2),a['a']])
print('cars',len(seen),'poles',len(ps),'wire spans',sum(map(len,WIR.values())))
shutil.rmtree('site_pub',ignore_errors=True)
for d in('t','w'):
    os.makedirs(f'site_pub/{d}'); G=collections.defaultdict(dict)
    for f in sorted(glob.glob(f'site_all/{d}/*.json')):
        k=os.path.basename(f)[:-5]; i,j=map(int,k.split('_')); G[f'{i//2}_{j//2}'][k]=dict(json.load(open(f)),**({} if d=='w' else dict(c=CAR.get(k,[]),u=POL.get(k,[]),l=WIR.get(k,[]))),img=base64.b64encode(open(f[:-4]+'webp','rb').read()).decode())
    for p,v in G.items(): json.dump(v,open(f'site_pub/{d}/{p}.json','w'),separators=(',',':'))
json.dump({os.path.basename(f)[:-5]:json.load(open(f)) for f in glob.glob('site_all/p/*.json')},open('site_pub/plans.json','w'),separators=(',',':'),ensure_ascii=False)
shutil.copytree('site_all/lib','site_pub/lib'); [shutil.copy(f'site_all/{f}','site_pub/') for f in('index.html','legs.json')]
fs=sorted((os.path.getsize(f),f[9:]) for f in glob.glob('site_pub/**/*',recursive=True) if os.path.isfile(f)); print(len(fs),'files',round(sum(s for s,_ in fs)/1e6),'MB, largest',fs[-1])
b=[[]]; sz=0
for s,f in sorted(fs,key=lambda t:(t[1][0] in 't',t[1])):
    if sz+s>61e6: b.append([]); sz=0
    b[-1].append(f); sz+=s
for x in b: print(len(x),' '.join(x))
