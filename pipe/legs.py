"""Clean the clipped legs into the final list (out/legs.geojson)."""
import geopandas as gpd,pandas as pd,numpy as np
from shapely.geometry import LineString,Point
from shapely.ops import substring,unary_union
from shapely.ops import linemerge as _lm
linemerge=lambda q:q if q.geom_type=="LineString" else _lm(q)
import sys; sys.path.insert(0,'pipe'); from routes import g,runs
L=gpd.read_file('out/legs_raw.geojson').to_crs(32130)
drop=lambda r:(r['name'] in('Waterman Avenue','Elm Avenue') or (r['name']=='Warren Avenue' and r.m!=490) or (r['name']=='Roger Williams Avenue' and r.m<100) or (r['name'] in('North Hull Street','Brown Street','Bullocks Point Avenue') and r.m<100) or r['name'] in('Orchard Street','Smith Street','Grosvenor Avenue'))
L=L[~L.apply(drop,axis=1)]
def full(n):
    m=linemerge(unary_union(list(g[g.name==n].geometry))); return max(m.geoms,key=lambda p:p.length) if m.geom_type=='MultiLineString' else m
def between(n,a,b,pad=0):
    ln=[p for p in g[g.name==n].geometry]; m=linemerge(unary_union(ln)); ps=list(m.geoms) if m.geom_type=='MultiLineString' else [m]
    if len(ps)>1:   # join jogs
        ps.sort(key=lambda p:-p.length); c=list(ps[0].coords)
        for p in ps[1:]:
            q=list(p.coords); ds=[(Point(c[-1]).distance(Point(q[0])),c+q),(Point(c[-1]).distance(Point(q[-1])),c+q[::-1]),(Point(c[0]).distance(Point(q[-1])),q+c),(Point(c[0]).distance(Point(q[0])),q[::-1]+c)]; d,k=min(ds,key=lambda t:t[0])
            if d<60: c=k
        m=LineString(c)
    else: m=ps[0]
    A=unary_union(list(g[g.name==a].geometry)); B=unary_union(list(g[g.name==b].geometry)); from shapely.ops import nearest_points
    s=sorted(m.project(nearest_points(m,q)[0]) for q in(A,B)); return substring(m,max(0,s[0]-pad),min(m.length,s[1]+pad))
add=[('Orchard Street',5,'S',between('Orchard Street','Lyon Avenue','North Carpenter Street')),('Smith Street',6,'S',between('Smith Street','Fenner Avenue','Allen Avenue'))]
q=g[g.name=='Grosvenor Avenue'].geometry; add.append(('Grosvenor Avenue',11,'S',between('Grosvenor Avenue','Pawtucket Avenue','Purchase Street')))
for n in('Boyd Avenue','Turner Avenue','Dartmouth Avenue'):
    b=None
    for ge in g[g.name==n].geometry:
        for a,c,f in runs(ge,tol=12): 
            s=substring(ge,a,c)
            if b is None or s.length>b.length: b=s
    add.append((n,0,'N',b))
# second pass: streets the first version missed or cut short (checked against the plan's map and project table)
L=L[L['name']!='Grove Avenue']
add.append(('Grove Avenue',29,'M',full('Grove Avenue')))                                   # map stops at North Carpenter Street; carried on to Broadway at the user's request
add.append(('Newport Avenue',0,'N',between('Newport Avenue','New Road','Roger Williams Avenue')))
add.append(('Greenwood Avenue',50,'L',full('Greenwood Avenue')))                           # in the project table, not drawn on the map
add.append(('Hospital Road Private Way',31,'M',LineString([(112371,77323),(112370,77244),(112371,77234),(112374,77224),(112379,77214),(112385,77203),(112391,77195),(112400,77188),(112517,77133),(112518,77130),(112519,77126),(112399,77061),(112396,77120)])))  # unnamed loop off Forbes Street, drawn purple; name is a best match to project 31
L=pd.concat([L,gpd.GeoDataFrame([dict(name=n,proj=p,term=t,geometry=s) for n,p,t,s in add],crs=32130)],ignore_index=True)
L['m']=L.length.round(); L=L[L.m>70].copy()
bw=unary_union(list(g[g.bridge].geometry.buffer(3))); L['bridge']=[round(x.intersection(bw).length) for x in L.geometry]
o={'S':0,'M':1,'L':2,'N':3}; L['k']=L.term.map(o); L=L.sort_values(['k','proj','name','m'],ascending=[1,1,1,0]).reset_index(drop=True)
import re; ids=[]
for n in L.name: 
    b=re.sub('[^a-z0-9]+','-',n.lower()); i=b; j=2
    while i in ids: i=f'{b}-{j}'; j+=1
    ids.append(i)
L['id']=ids; L[['id','name','proj','term','m','bridge','geometry']].to_file('out/legs.geojson',driver='GeoJSON'); print(L[['id','proj','term','m','bridge']].to_string()); print(len(L),L.m.sum()/1609,L.groupby('term').m.sum()/1609)
