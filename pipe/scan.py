"""Flag stretches where grass or soil shows inside the drawn curb lines (curb missed)."""
import sys; sys.path.insert(0,'pipe'); from common import *
L=legs()
for _,r in L.iterrows():
    f=Frame(r.geometry); m=json.load(open(f'out/meas/{r.id}.json')); S=np.arange(len(m['el']))*2.; J=m['J']; s=np.arange(4,f.L-4,2.); s=s[[all(abs(x-j['s'])>12 for j in J) for x in s]]
    if not len(s): continue
    c=photo(f.xy(s[:,None],np.arange(-.8,.81,.2)[None])); c=np.median(c,1); out=[]
    for nm,e,sg in(('L',m['el'],1),('R',m['er'],-1)):
        E=np.interp(s,S,e); fr=np.linspace(.42,.88,9)[None]*E[:,None]; q=photo(f.xy(s[:,None],sg*fr)); d=(q[...,1]-q[...,2])-(c[:,1]-c[:,2])[:,None]; bad=((d>9).mean(1)>.3)
        w=np.convolve(bad,np.ones(7)/7,'same')>.55
        if w.any(): x=s[w]; g=np.split(x,np.where(np.diff(x)>16)[0]+1); out+= [f'{nm} {a[0]:.0f}-{a[-1]:.0f}' for a in g if len(a)>4]
    if out: print(r.id,out)
