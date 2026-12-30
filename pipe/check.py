"""Rule checks on every street x city placement."""
import json,glob,numpy as np
bad=0; tot=0
for p in sorted(glob.glob('site_all/p/*.json')):
    d=json.load(open(p)); S=np.arange(len(d['el']))*2.; e=lambda s:np.interp(s,S,d['el']); r=lambda s:np.interp(s,S,d['er']); say=lambda *a:print(d['id'],*a)
    for c,P in d['plan'].items():
        H=P.get('hump',[]); X=sorted([(s,3.7) for s in H]+[(s,6.6) for s in P.get('raised',[])]); tot+=sum(len(v) for v in P.values())
        for (a,la),(b,lb) in zip(X,X[1:]):
            if b-a<20: say(c,'humps close',a,b); bad+=1
        for s,l in X:
            if not l/2<s<d['L']-l/2: say(c,'hump off end',s); bad+=1
            for j in d['J']:
                if abs(j['s']-s)<j['h']+l/2: say(c,'hump in junction',s,j['n']); bad+=1
        for s,t,q in P.get('circle',[]):
            w=min(e(s)-t,r(s)+t)-q
            if w<2.2: say(c,'circle lane',round(w,2)); bad+=1
        for s,t,q in P.get('mural',[]):
            if q>min(e(s)-t,r(s)+t): say(c,'mural over curb',s); bad+=1
            if any(abs(s-x[0])<20 for x in P.get('circle',[])): say(c,'mural at circle',s); bad+=1
        for a,b,sd,*_ in P.get('day',[]):
            if not 0<a<b<d['L']: say(c,'corner off end',a,b); bad+=1
            if any(a<j['s']<b for j in d['J'] if j['L' if sd>0 else 'R']): say(c,'corner across junction',a,b); bad+=1
        for a,b,sd,dep in P.get('bulb',[]):
            w=e((a+b)/2)+r((a+b)/2)-dep*(2 if any(x[2]==-sd and abs(x[0]-a)<6 for x in P['bulb']) else 1)
            if w<3.3: say(c,'bulb leaves',round(w,2)); bad+=1
            for s,l in X:
                if a-l/2<s<b+l/2: say(c,'hump at bulb',s); bad+=1
print('items',tot,'problems',bad)
