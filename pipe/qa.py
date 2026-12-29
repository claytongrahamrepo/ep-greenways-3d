import sys; sys.path.insert(0,'pipe'); from common import *
from PIL import ImageDraw
L=legs(); ids=[r['id'] for _,r in L.iterrows()]; g,n=int(sys.argv[1]),int(sys.argv[2]); sel=[i for i in ids if i in sys.argv[3].split(",")][g::n] if len(sys.argv)>3 else ids[g::n]; W_,H_=620,150; pp=10
out=Image.new('RGB',(W_*3,(H_+14)*len(sel))); d=ImageDraw.Draw(out)
for k,i in enumerate(sel):
    m=json.load(open(f'out/meas/{i}.json')); f=Frame(L[L.id==i].geometry.iloc[0]); S=np.arange(len(m['el']))*2.
    for c in range(3):
        a=max(0,min(f.L-62,f.L*(.12+.36*c)-31)); s=a+np.arange(W_)/pp; t=7.5-np.arange(H_)/pp; im=photo(f.xy(s[None,:],t[:,None])).astype('uint8'); im=Image.fromarray(im); q=ImageDraw.Draw(im)
        for e,sg in((m['el'],1),(m['er'],-1)): q.line([(x,(7.5-sg*np.interp(s[x],S,e))*pp) for x in range(0,W_,6)],fill=(255,0,0),width=1)
        for j in m['J']:
            x=(j['s']-a)*pp
            if 0<x<W_: q.line([(x,0 if j['L'] else 75),(x,150 if j['R'] else 75)],fill=(0,255,255),width=2)
        out.paste(im,(c*W_,k*(H_+14)+14))
    d.text((4,k*(H_+14)),i,fill=(255,255,0))
out.save(f'out/qa_{g}.jpg',quality=85)
