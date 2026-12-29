"""Aerial tiles (RIGIS spring 2026, 3 in), backdrop tiles, DEM and lidar for every greenway corridor."""
import geopandas as gpd,numpy as np,requests,io,json,os,laspy,pyproj,math,time
from shapely.geometry import box
from shapely import contains_xy,prepare
from shapely.ops import unary_union
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
L=gpd.read_file('out/legs.geojson').to_crs(32130); C=unary_union(list(L.buffer(42))); prepare(C); T=160
x0,y0,x1,y1=C.bounds; OX=math.floor(x0/640)*640-640; OY=math.floor(y0/640)*640-640
g0=json.load(open('out/grid_v1.json')); assert (OX,OY)==(g0['OX'],g0['OY']),(OX,OY,g0)   # tiles on disk use this origin
json.dump(dict(OX=OX,OY=OY,T=T),open('out/grid.json','w'))
tiles=[(i,j) for i in range(int((x0-OX)//T),int((x1-OX)//T)+1) for j in range(int((y0-OY)//T),int((y1-OY)//T)+1) if C.intersection(box(OX+i*T,OY+j*T,OX+i*T+T,OY+j*T+T)).area>40]
far=unary_union(list(L.buffer(260))); W=640
wide=[(i,j) for i in range(0,int((x1-OX)//W)+2) for j in range(0,int((y1-OY)//W)+2) if far.intersects(box(OX+i*W,OY+j*W,OX+i*W+W,OY+j*W+W))]
json.dump(dict(tiles=tiles,wide=wide),open('out/tiles.json','w')); print('tiles',len(tiles),'wide',len(wide),'corridor km2',C.area/1e6)
I="https://maps.edc.uri.edu/rigis/rest/services/IMG/RI_202603_RGB_3in_web/ImageServer/exportImage"
E_="https://maps.edc.uri.edu/rigis/rest/services/TOPO/Elevation_2022_Lidar_web/ImageServer/exportImage"
os.makedirs('data/tiles',exist_ok=True); os.makedirs('data/wide',exist_ok=True); os.makedirs('data/dem',exist_ok=True)
def get(url,f,bb,n,fmt,**k):
    if os.path.exists(f) and os.path.getsize(f)>2000: return
    for a in range(5):
        try:
            r=requests.get(url,params=dict(bbox=','.join(map(str,bb)),bboxSR=32130,imageSR=32130,size=f'{n},{n}',format=fmt,f='image',**k),timeout=180); r.raise_for_status(); Image.open(io.BytesIO(r.content)).load(); open(f,'wb').write(r.content); return
        except Exception as e: err=e; time.sleep(3*a+1)
    print('FAIL',f,str(err)[:100],flush=True)
jobs=[(I,f'data/tiles/{i}_{j}.jpg',(OX+i*T,OY+j*T,OX+i*T+T,OY+j*T+T),2100,'jpg',dict(compressionQuality=95)) for i,j in tiles]+[(I,f'data/wide/{i}_{j}.jpg',(OX+i*W,OY+j*W,OX+i*W+W,OY+j*W+W),1280,'jpg',{}) for i,j in wide]+[(E_,f'data/dem/{i}_{j}.tif',(OX+i*W-5,OY+j*W-5,OX+i*W+W+5,OY+j*W+W+5),130,'tiff',dict(pixelType='F32')) for i,j in wide]
import sys; mode=sys.argv[1]; t=time.time()
if mode=='img':
  with ThreadPoolExecutor(6) as ex: list(ex.map(lambda q:get(*q[:5],**q[5]),jobs))
  print('images done',round(time.time()-t)); sys.exit()
# lidar: only corridors not fetched before; new points are appended
C_old=unary_union(list(gpd.read_file('out/legs_v1.geojson').to_crs(32130).buffer(42))); C=C.difference(C_old.buffer(-.01)); prepare(C)
tr=pyproj.Transformer.from_crs(3857,32130,always_xy=True); E="https://s3-us-west-2.amazonaws.com/usgs-lidar-public/RI_Statewide_1_D22/"
S=requests.Session(); bb=S.get(E+'ept.json').json()['bounds']; size=bb[3]-bb[0]; hier={}
def ov(K):
    s=size/2**K[0]; X=[bb[0]+(K[1]+a)*s for a in(0,1)]; Y=[bb[1]+(K[2]+a)*s for a in(0,1)]
    px,py=tr.transform([X[0],X[1],X[0],X[1]],[Y[0],Y[0],Y[1],Y[1]]); b=box(min(px),min(py),max(px),max(py)); return C.intersects(b)
def load(K):
    j=S.get(E+'ept-hierarchy/%d-%d-%d-%d.json'%K,timeout=60).json()
    for q,v in j.items():
        t=tuple(map(int,q.split('-')))
        if t in hier or not ov(t): continue
        if v==-1: load(t)
        else: hier[t]=v
load((0,0,0,0)); K=[k for k,v in hier.items() if v>0]; print('lidar nodes',len(K),'pts',sum(hier.values())/1e6,'M',flush=True)
def one(k):
    for a in range(5):
        try:
            l=laspy.read(io.BytesIO(requests.get(E+'ept-data/%d-%d-%d-%d.laz'%k,timeout=180).content)); x,y=tr.transform(np.asarray(l.x),np.asarray(l.y)); f=contains_xy(C,x,y)
            return np.c_[(x[f]-OX),(y[f]-OY),np.asarray(l.z)[f],np.asarray(l.classification)[f],np.asarray(l.return_number)[f],np.asarray(l.number_of_returns)[f]].astype('f4')
        except Exception as e: err=e; time.sleep(2*a+1)
    print('FAIL',k,err); return np.zeros((0,6),'f4')
done=[0]
def two(k):
    r=one(k); done[0]+=1
    if done[0]%200==0: print(done[0],len(K),round(time.time()-t),flush=True)
    return r
with ThreadPoolExecutor(24) as ex: P=np.vstack(list(ex.map(two,K)))
print('new points',len(P)); P=np.vstack([np.load('data/lidar_v1.npy'),P]); np.save('data/lidar.npy',P); print('lidar',P.shape,round(time.time()-t)); 
for c in np.unique(P[:,3]): print(int(c),(P[:,3]==c).sum())
