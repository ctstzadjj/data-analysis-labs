import numpy as np,time,sys
from exp4_features import P,X,Y,tr,va,feat
v=4;rng=np.random.default_rng(855);co=np.load(P/'v4.npz')['coef'].astype(np.float32)
sample=feat(X[tr[:100]],v).reshape(-1,len(co));importance=np.abs(co)*sample.std(0);sel=np.unique(np.r_[np.argsort(importance)[-290:],np.arange(42)])
def collect(ids,steps):
 A=[];T=[];B=[]
 for k in range(0,len(ids),96):
  ii=ids[k:k+96];f=feat(X[ii],v);p=f@co;f=np.concatenate([f[...,sel],p[...,None]],2)
  if steps<96:
   j=np.argsort(rng.random((len(ii),96)),axis=1)[:,:steps];i=np.arange(len(ii))[:,None];f=f[i,j];p=p[i,j];y=Y[ii][i,j]
  else:y=Y[ii]
  A.append(f.reshape(-1,f.shape[-1]));T.append((y-p).ravel());B.append(p.ravel())
 return np.concatenate(A),np.concatenate(T),np.concatenate(B)
x,y,_=collect(tr,40);z,t,p=collect(va,96);mu=x.mean(0);sd=np.maximum(x.std(0),.01);x=(x-mu)/sd;z=(z-mu)/sd;print('prepared',x.shape,flush=True)
sizes=[x.shape[1],128,64,1];par=[]
for a,b in zip(sizes[:-1],sizes[1:]):par.extend([(rng.normal(size=(a,b))*np.sqrt(2/a if b>1 else .0001)).astype(np.float32),np.zeros(b,np.float32)])
m=[np.zeros_like(a) for a in par];s=[np.zeros_like(a) for a in par];step=0;best=1e9
def forward(x):
 a=x@par[0]+par[1];h=np.maximum(a,0);b=h@par[2]+par[3];g=np.maximum(b,0);out=g@par[4]+par[5];return a,h,b,g,out
for ep in range(24):
 for idx in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/1536))):
  a,h,b,g,out=forward(x[idx]);e=out[:,0]-y[idx];d=(e/np.maximum(np.abs(e),.25)/len(idx))[:,None];db=(d@par[4].T)*(b>0);da=(db@par[2].T)*(a>0);grad=[x[idx].T@da,da.sum(0),h.T@db,db.sum(0),g.T@d,d.sum(0)];step+=1;lr=.0008 if ep<10 else .00025
  for k in range(6):m[k]=.9*m[k]+.1*grad[k];s[k]=.999*s[k]+.001*grad[k]**2;par[k]-=lr*(m[k]/(1-.9**step))/(np.sqrt(s[k]/(1-.999**step))+1e-8)
 pred=np.concatenate([forward(z[i:i+4096])[-1].ravel() for i in range(0,len(z),4096)]);mae=np.abs(pred-t).mean();print('deep',ep,mae,flush=True)
 if mae<best:best=float(mae);np.savez(P/'deep.npz',sel=sel,mu=mu,sd=sd,mae=best,validation=(p+pred).reshape(-1,96),**{f'p{k}':v for k,v in enumerate(par)})
