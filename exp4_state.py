from exp4_features import *
np.set_printoptions(precision=4,suppress=True,linewidth=160)
def featR(x):
 a,b,c,d,m,f=x.transpose(2,1,0).copy()
 for t in range(1,168):m[t]=np.where(m[t],m[t],m[t-1])
 def lag(a,n):return np.concatenate([np.repeat(a[:1],n,0),a[:-n]])
 l4=lag(a,4);l16=lag(a,16)
 dl=np.where(m>0,l16,l4)
 U=np.stack([a,c,d,f,(a*a-1)*.7071,np.tanh(a),dl,m,np.ones_like(m),a*c,a*d,a*f,np.tanh(c),np.tanh(d),np.tanh(f),np.tanh(dl),np.tanh(b),a*dl, (dl*dl-1)*.7071,(c*c-1)*.7071, (d*d-1)*.7071,(f*f-1)*.7071, np.abs(a)-.8, np.tanh(a)*a-.6],2)
 V=np.stack([np.ones_like(m),m,b,np.tanh(b),m*b,m*np.tanh(b),a,c,d,f,dl,b*b-1],2)
 return np.concatenate([U,U*m[:,:,None],V],2).astype('f')
def init(seed,K=8):
 r=np.random.default_rng(seed)
 w=r.normal(0,.04,(48,K)).astype('f');w[:,0]=0
 g=np.zeros((12,K),'f')
 w[:8,0]=[3,1.2,1.8,.8,2.5,0,1.7,4.5]
 g[0]=np.array([-1.55,-4.6,-2.5,-1.4,-3.5,-1.6,-5,-1.3,-1.,-2.,-3.,-3.5,-4.,-4.5,-5.,-5.5])[:K]
 g[1,0]=-.13;g[3,0]=.45
 w[0,1]=5;w[3,1]=4
 g[1:,:]+=r.normal(0,.045,(11,K)).astype('f')
 return [w,g]
def fw(u,pa,y=None):
 T,N,F=u.shape
 w,g=pa;K=w.shape[1];x=u.reshape(-1,F)
 c=(x[:,:48]@w).reshape(T,N,K)
 p=(x[:,48:]@g).reshape(T,N,K)
 p=1/(1+np.exp(-p))
 h=np.zeros((T+1,N,K),'f')
 for i in range(T):h[i+1]=h[i]+p[i]*(c[i]-h[i])
 z=h[73:].sum(2)+37
 if y is None:return z.T
 dz=(z-y.T)/(96*N)
 dc=np.empty_like(c);dg=np.empty_like(c)
 dh=np.zeros((N,K),'f')
 for i in range(T-1,-1,-1):
  if i>=72:dh+=dz[i-72,:,None]
  dc[i]=dh*p[i];dh-=dc[i]
  dg[i]=dc[i]*(1-p[i])*(c[i]-h[i])
 return [x[:,:48].T@dc.reshape(-1,K),x[:,48:].T@dg.reshape(-1,K)]
def train(seed,epochs,K,fn):
 t=time.time();r=np.random.default_rng(seed);pa=init(seed,K)
 m=[np.zeros_like(p) for p in pa];s=[np.zeros_like(p) for p in pa];step=0;best=99
 xv=featR(X[va]).transpose(1,0,2).copy()
 print('started',time.time()-t,flush=True)
 for ep in range(epochs):
  for ii in np.array_split(r.permutation(tr),len(tr)//128):
   u=featR(X[ii]);grad=fw(u,pa,Y[ii]);step+=1
   lr=.022*(.03+.97*np.cos(np.pi*ep/(2*epochs))**2)
   for k in range(len(pa)):
    m[k]=.9*m[k]+.1*grad[k];s[k]=.99*s[k]+.01*grad[k]**2;pa[k]-=lr*(m[k]/(1-.9**step))/(np.sqrt(s[k]/(1-.99**step))+1e-7)
  val=np.concatenate([fw(np.ascontiguousarray(xv[i:i+100].transpose(1,0,2)),pa) for i in range(0,len(xv),100)])
  res=val-Y[va];mae=np.abs(res).mean()
  print(ep,mae,res.std(),np.diff(res,axis=1).std(),round(time.time()-t,2),flush=True)
  if mae<best:best=mae;np.savez(P/(fn+'.npz'),validation=val,w=pa[0],g=pa[1])
if __name__=='__main__':train(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
