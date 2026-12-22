import numpy as np,time,csv,json,sys
from pathlib import Path
P=Path(__file__).parent;D=P/'data'/'exp4';X=np.load(D/'train_x.npy');Y=np.load(D/'train_y.npy');rng=np.random.default_rng(2026);idx=rng.permutation(len(X));tr=idx[2000:];va=idx[:2000]
def base(x):
 a=x[:,:,[0,1,2,3,5]];m=x[:,:,4].copy()
 for j in range(1,168):m[:,j]=np.where(m[:,j]==0,m[:,j-1],m[:,j])
 b=np.concatenate([np.ones_like(m[:,:,None]),a,a*a,np.stack([a[:,:,i]*a[:,:,j] for i in range(5) for j in range(i+1,5)],axis=2)],axis=2)
 return b,m
def feat(x,variant):
 b,m=base(x);n=len(x);g=np.concatenate([b,b*m[:,:,None]],axis=2)
 parts=[g[:,72:]]
 for tau in [2,5,10,20,40,80,160]:
  s=np.zeros_like(g[:,0]);o=[]
  for t in range(168):
   s=s+(g[:,t]-s)*(1-np.exp(-1/tau))
   if t>=72:o.append(s.copy())
  v=np.stack(o,axis=1);parts.append(v)
 if variant>=1:
  for tau in [4,12,30,70]:
   s=np.zeros_like(b[:,0]);o=[]
   for t in range(168):
    alpha=1-np.exp(-1/(tau*np.where(m[:,t]>0,1.5,.7)))
    s=s+(b[:,t]-s)*alpha[:,None]
    if t>=72:o.append(s.copy())
   v=np.stack(o,1);parts.extend([v,v*m[:,72:,None]])
 if variant>=2:
  # explicit cross-products of smoothed load/cooling, ambient and mode histories
  for tau in [4,12,32,80]:
   s=np.zeros_like(g[:,0,:6]);o=[]
   for t in range(168):
    s=s+(g[:,t,:6]-s)*(1-np.exp(-1/tau))
    if t>=72:o.append(s.copy())
   v=np.stack(o,1);parts.append(np.stack([v[:,:,i]*v[:,:,j] for i in range(1,6) for j in range(i,6)],2));parts.append(v[:,:,1:]*m[:,72:,None])
 if variant>=3:
  # Cooling changes the effective memory of neighboring time points.
  for tau in [5,12,25,55]:
   for beta in [.35,.75]:
    s=np.zeros_like(g[:,0]);o=[]
    for t in range(168):
     alpha=1-np.exp(-np.exp(np.clip(beta*x[:,t,1],-2,2))/tau)
     s=s+(g[:,t]-s)*alpha[:,None]
     if t>=72:o.append(s.copy())
    parts.append(np.stack(o,axis=1))
 if variant>=4:
  for tau in [10,30,80]:
   s=np.zeros_like(b[:,0]);o=[]
   for t in range(168):
    alpha=1-np.exp(-np.exp(np.clip(.5*x[:,t,1],-2,2))/(tau*np.where(m[:,t]>0,1.5,.7)))
    s=s+(b[:,t]-s)*alpha[:,None]
    if t>=72:o.append(s.copy())
   v=np.stack(o,1);parts.extend([v,v*m[:,72:,None]])
 if variant>=5:
  for tau in [10,20,40,80]:
   for beta in [.3,.6]:
    s=np.zeros_like(g[:,0]);o=[]
    for t in range(168):
     alpha=np.clip((1+beta*x[:,t,1])/tau,.003,.8)
     s=s*(1-alpha[:,None])+g[:,t]/tau
     if t>=72:o.append(s.copy())
    parts.append(np.stack(o,1))
 return np.concatenate(parts,axis=2).astype(np.float32)
def fit(ids,variant,ridge=0.1):
 gram=None;rhs=None
 for k in range(0,len(ids),128):
  ii=ids[k:k+128];a=feat(X[ii],variant).reshape(len(ii)*96,-1);y=Y[ii].ravel();gg=(a.T@a).astype(np.float64);rr=(a.T@y).astype(np.float64)
  if gram is None:gram=gg;rhs=rr
  else:gram+=gg;rhs+=rr
 coef=np.linalg.solve(gram+np.eye(len(rhs))*ridge,rhs);return coef
def predict(x,c,variant):
 return np.concatenate([(feat(x[k:k+128],variant)@c.astype(np.float32)) for k in range(0,len(x),128)])
if __name__=='__main__':
 for v in list(map(int,sys.argv[1:])) or [0,1,2]:
  tic=time.time();c=fit(tr,v,3);pred=predict(X[va],c,v);e=pred-Y[va];print('variant',v,'MAE',np.abs(e).mean(),'RMSE',np.sqrt(np.mean(e*e)),'step',np.abs(e).mean(0)[::12],'seconds',time.time()-tic,flush=True);np.savez(P/f'v{v}.npz',coef=c,pred=pred,va=va)
