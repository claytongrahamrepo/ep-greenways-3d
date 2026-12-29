"""Greenway legs: OSM centrelines clipped to the purple 'Neighborhood Greenway' lines on the plan's vision map."""
import json,numpy as np,geopandas as gpd
from PIL import Image,ImageDraw
from scipy import ndimage as nd
from shapely.geometry import LineString,Point
from shapely.ops import linemerge,substring,unary_union
Image.MAX_IMAGE_PIXELS=None
SHORT={'Juniper Street':4,'Lyon Avenue':5,'North Carpenter Street':5,'Orchard Street':5,'Fenner Avenue':6,'Smith Street':6,'Allen Avenue':6,'Grosvenor Avenue':11,'Dover Avenue':12}
LATER={'Bullocks Point Avenue':(17,'M'),'Shore Road':(17,'M'),'Martin Street':(21,'M'),'Carlton Avenue':(23,'M'),'Irving Avenue':(23,'M'),'North Hull Street':(23,'M'),'Central Avenue':(24,'M'),'Cooper Street':(24,'M'),'James Street':(24,'M'),'Warren Avenue':(25,'M'),'Waterman Avenue':(25,'M'),'5th Street':(27,'M'),'Potter Street':(28,'M'),'Walnut Street':(28,'M'),'Grove Avenue':(29,'M'),'Purchase Street':(30,'M'),'Hospital Road':(31,'M'),'Commercial Way':(32,'M'),'Bliss Street':(33,'M'),'Sutton Avenue':(34,'M'),'Providence Avenue':(36,'M'),'Burnside Avenue':(37,'M'),'Griffith Drive':(37,'M'),'Dodge Street':(38,'M'),'Silver Spring Avenue':(38,'M'),'North County Street':(39,'M'),'Boyden Boulevard':(40,'M'),'Bourne Avenue':(50,'L'),'Elm Avenue':(50,'L'),'Frederick Street':(50,'L'),'Greenwood Avenue':(50,'L'),'Ruth Avenue':(50,'L'),'Legion Way':(51,'L'),'Apollo Road':(53,'L'),'Brookhaven Drive':(53,'L'),'Lee Road':(53,'L'),'Brown Street':(54,'L'),'Goldsmith Avenue':(56,'L'),'Ferris Avenue':(59,'L'),'Beverly Road':(61,'L'),'Becker Avenue':(62,'L'),'Agnes Street':(64,'L'),'New Road':(65,'L'),'Roger Williams Avenue':(66,'L'),'Pleasant Street':(67,'L')}
o=json.load(open('../data/osm_all.json'))['elements']; ways=[e for e in o if e['type']=='way' and e.get('tags',{}).get('highway') in('primary','secondary','tertiary','residential','unclassified','trunk','living_street') and 'geometry' in e]
g=gpd.GeoDataFrame([dict(name=e['tags'].get('name','?'),hw=e['tags']['highway'],ow=e['tags'].get('oneway','no'),bridge='bridge' in e['tags'],geometry=LineString([(p['lon'],p['lat']) for p in e['geometry']])) for e in ways],crs=4326).to_crs(32130)
G=json.load(open('../data/georef_bpp.json')); im=np.array(Image.open('../data/source_maps/bpp_vision_network.png').convert('RGB')).astype(int)
R,Gr,B=im[...,0],im[...,1],im[...,2]; mask=(abs(R-112)<45)&(abs(Gr-55)<45)&(abs(B-165)<45)&(B-Gr>55)&(R-Gr>15)
mask=nd.binary_opening(mask,np.ones((2,2))); dist=nd.distance_transform_edt(~mask)*G['m_per_px']
def px(x,y): return (x-G['tx'])/G['m_per_px'],(G['ty']-y)/G['m_per_px']
def dsample(P): c,r=px(P[:,0],P[:,1]); return nd.map_coordinates(dist,[r,c],order=1,mode='nearest')
def runs(line,tol=20,gap=90,mn=70):
    s=np.arange(0,line.length,5); P=np.array([line.interpolate(d).coords[0] for d in s]); 
    if len(s)<4: return []
    ok=dsample(P)<tol; out=[]; i=0
    while i<len(ok):
        if ok[i]:
            j=i
            while j+1<len(ok) and (ok[j+1] or ok[j+1:j+1+gap//5].any()): j+=1
            while not ok[j]: j-=1
            if s[j]-s[i]>=mn: out.append((s[i],min(s[j]+5,line.length),ok[i:j+1].mean()))
            i=j+1
        else: i+=1
    return out
if __name__=='__main__':
    # sanity: greenway colour vs any street
    legs=[]
    for nm in list(SHORT)+list(LATER):
        q=g[g.name==nm]
        if not len(q): print('MISSING',nm); continue
        m=linemerge(unary_union(list(q.geometry))) if len(q)>1 else q.geometry.iloc[0]; parts=list(m.geoms) if m.geom_type=='MultiLineString' else [m]
        parts=[p for p in parts if p.length>40]; got=0
        # chain offset pieces (streets that jog at a crossing)
        while True:
            best=None
            for i in range(len(parts)):
                for j in range(len(parts)):
                    if i!=j:
                        for a in (0,-1):
                            for b in (0,-1):
                                d=Point(parts[i].coords[a]).distance(Point(parts[j].coords[b]))
                                if d<45 and (best is None or d<best[0]): best=(d,i,j,a,b)
            if not best: break
            d,i,j,a,b=best; A=list(parts[i].coords); C=list(parts[j].coords); A=A[::-1] if a==0 else A; C=C[::-1] if b==-1 else C
            parts=[p for k,p in enumerate(parts) if k not in(i,j)]+[LineString(A+C)]
        for p in parts:
            for a,b,f in runs(p):
                if f<.5: continue
                legs.append(dict(name=nm,proj=SHORT.get(nm) or LATER[nm][0],term='S' if nm in SHORT else LATER[nm][1],geometry=substring(p,a,b),frac=round(f,2),full=round(p.length))); got+=1
        if not got: print('NOT PURPLE',nm,[round(p.length) for p in parts])
    L=gpd.GeoDataFrame(legs,crs=32130); L['m']=L.length.round()
    print(L[['name','proj','term','m','full','frac']].to_string()); print(L.groupby('term').m.sum()/1609)
    cov=unary_union(list(L.buffer(28))); 
    rest=[]
    for nm,q in g.groupby('name'):
        for ge in q.geometry:
            for a,b,f in runs(ge,tol=9,gap=25,mn=90):
                s=substring(ge,a,b); 
                if s.difference(cov).length>80 and f>.8: rest.append((nm,round(s.difference(cov).length)))
    print('purple but not in table:',rest)
    L.to_file('out/legs_raw.geojson',driver='GeoJSON')
    v=Image.fromarray((im//2+110).clip(0,255).astype('uint8')); d=ImageDraw.Draw(v)
    for _,r in L.iterrows(): d.line([px(*c[:2]) for c in r.geometry.coords],fill={'S':(230,0,0),'M':(0,90,255),'L':(0,150,0)}[r.term],width=6)
    v.crop((500,50,2050,3250)).resize((968,2000)).save('out/legs.png')
