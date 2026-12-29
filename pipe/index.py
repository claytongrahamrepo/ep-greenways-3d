import sys; sys.path.insert(0,'pipe'); from common import *
P=np.load('data/lidar.npy'); i=(P[:,0]//T).astype(int); j=(P[:,1]//T).astype(int); k=i*1000+j; o=np.argsort(k,kind='stable'); P=P[o]; k=k[o]; u,s=np.unique(k,return_index=True); e=np.r_[s[1:],len(k)]
np.save('data/lidar.npy',P); np.save('data/lidar_ix.npy',{(int(a//1000),int(a%1000)):(int(b),int(c)) for a,b,c in zip(u,s,e)}); print(len(u),len(P)/1e6)
