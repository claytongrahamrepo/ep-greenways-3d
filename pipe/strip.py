import sys; sys.path.insert(0,'pipe'); from common import *
from PIL import ImageDraw
L=legs(); it=[a.split(':') for a in sys.argv[2:]]; H=130; out=Image.new('RGB',(1500,(H+12)*len(it))); d=ImageDraw.Draw(out)
for k,(i,s0) in enumerate(it):
    f=Frame(L[L.id==i].geometry.iloc[0]); m=json.load(open(f'out/meas/{i}.json')); S=np.arange(len(m['el']))*2.; s=float(s0)+np.arange(1500)/15.; t=8-np.arange(H)/8.125; im=Image.fromarray(photo(f.xy(s[None],t[:,None])).astype('uint8')); q=ImageDraw.Draw(im)
    for e,sg in((m['el'],1),(m['er'],-1)): q.line([(x,(8-sg*np.interp(s[x],S,e))*8.125) for x in range(0,1500,8)],fill=(255,0,0))
    for v in(4,2,0,-2,-4): q.text((2,(8-v)*8.125-6),str(v),fill=(0,255,255)); q.line([(16,(8-v)*8.125),(24,(8-v)*8.125)],fill=(0,255,255))
    out.paste(im,(0,k*(H+12)+12)); d.text((3,k*(H+12)),f'{i} from {s0} m, ticks 150px=10 m',fill=(255,255,0))
out.save(sys.argv[1])
