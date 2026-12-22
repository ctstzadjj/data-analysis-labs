import numpy as np,time,sys
from exp4_features import P,D,X,Y,tr,va,feat,predict
v=int(sys.argv[1]) if len(sys.argv)>1 else 4
rng=np.random.default_rng(732);old=np.load(P/f'v{v}.npz');coef=old['coef'];
def collect(ids,steps,sel):
 As=[];ys=[];ps=[]
 for k in range(0,len(ids),96):
  ix=ids[k:k+96];a=feat(X[ix],v);p=a@coef.astype(np.float32);b=a[... ,sel];b=np.concatenate([b,p[:,:,None]],2)
  if steps<96:
   j=np.argsort(rng.random((len(ix),96)),axis=1)[:,:steps];i=np.arange(len(ix))[:,None];b=b[i,j];p=p[i,j];y=Y[ix][i,j]
  else:y=Y[ix]
  As.append(b.reshape(-1,b.shape[-1]));ys.append((y-p).ravel());ps.append(p.ravel())
 return np.concatenate(As),np.concatenate(ys),np.concatenate(ps)
small=feat(X[tr[:64]],v).reshape(-1,len(coef));importance=np.abs(coef)*small.std(0);sel=np.argsort(importance)[-200:];sel=np.unique(np.r_[sel,np.arange(42)])
a,y,_=collect(tr,24,sel);b,t,p=collect(va,96,sel);mu=a.mean(0);sd=np.maximum(a.std(0),.01);a=(a-mu)/sd;b=(b-mu)/sd
print('data',a.shape,b.shape,flush=True)
H=96;params=[(rng.standard_normal((a.shape[1],H))*np.sqrt(2/a.shape[1])).astype(np.float32),np.zeros(H,np.float32),(rng.standard_normal((H,1))*.01).astype(np.float32),np.zeros(1,np.float32)];ms=[np.zeros_like(z) for z in params];vs=[np.zeros_like(z) for z in params]
best=100;step=0
for epoch in range(25):
 for i in np.array_split(rng.permutation(len(a)),int(np.ceil(len(a)/1024))):
  x=a[i];w,bias,w2,b2=params;z=x@w+bias;h=np.maximum(z,0);o=(h@w2+b2).ravel();err=o-y[i];g=(err/np.maximum(np.abs(err),.3)/len(i))[:,None];dh=(g@w2.T)*(z>0);gr=[x.T@dh,dh.sum(0),h.T@g,g.sum(0)];step+=1;lr=.001 if epoch<12 else .0003
  for k in range(4):
   ms[k]=.9*ms[k]+.1*gr[k];vs[k]=.999*vs[k]+.001*gr[k]**2;params[k]-=lr*(ms[k]/(1-.9**step))/(np.sqrt(vs[k]/(1-.999**step))+1e-8)
 w,bias,w2,b2=params;pred=np.concatenate([(np.maximum(b[i:i+4096]@w+bias,0)@w2+b2).ravel() for i in range(0,len(b),4096)]);mae=np.mean(np.abs(pred-t));print('epoch',epoch,'mae',mae,flush=True)
 if mae<best:best=float(mae);np.savez(P/f'residual{v}.npz',sel=sel,mu=mu,sd=sd,w=w,b=bias,w2=w2,b2=b2,mae=best,validation=(p+pred).reshape(-1,96))
