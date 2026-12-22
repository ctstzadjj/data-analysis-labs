from exp4_features import *
from scipy.signal import lfilter
np.set_printoptions(precision=6,suppress=True,linewidth=175)
def prepare(x):
 a,b,c,d,m,f=x.transpose(2,0,1).astype('d')
 for t in range(1,168):m[:,t]=np.where(m[:,t],m[:,t],m[:,t-1])
 lag=np.where(m>0,np.pad(a,((0,0),(16,0)),mode='edge')[:,:168],np.pad(a,((0,0),(4,0)),mode='edge')[:,:168])
 return (a,b,c,d,m,f,lag)
def filt(v,k):
 return lfilter([k],[1.,k-1],v,axis=1)
def forward(data,p,yi=None,der=True):
 a,b,c,d,m,f,lag=data
 lo,amp,kb,km,ib,ot,mo,cs,cd,cf,cl,kl,w1,h1,h2,w2,h3,h4,w3,h5,h6,ca,cc,wsa,wsf,ksa,ksf,kta,ktf,sat,ss=p
 L=1/(1+np.exp(-kb*b-km*m-ib));g=lo+amp*L;dl=amp*L*(1-L)
 lag1=np.tanh(kl*lag);v1=np.tanh(a*h1+c*h2);v2=np.tanh(a*h3+c*h4);v3=np.tanh(a*h5+c*h6)
 u=np.tanh(ksa*a);v=np.tanh(ksf*f)
 ka=kta*.01;kf=ktf*.01;sa=filt(u,ka);sf=filt(v,kf)
 s0=wsa*sa+wsf*sf;slow=s0+sat*s0**3*.01+ss*s0**5*.0001
 fo=ot+mo*m+cs*(a*a-1)+cd*d+cf*f+cl*lag1+w1*v1+w2*v2+w3*v3+ca*a+cc*c+slow
 if yi is None:
  out=np.zeros_like(a);out[:,0]=fo[:,0]*g[:,0]
  for j in range(1,168):out[:,j]=out[:,j-1]+g[:,j]*(fo[:,j]-out[:,j-1])
  return out[:,72:]+37
 y=yi.astype('d')-37
 u1=fo[:,73:]-y[:,:-1]
 err=g[:,73:]*u1-np.diff(y,axis=1)
 if not der:return err
 def deriv(v,k,h):
  dv=np.empty_like(v);dv[:,0]=v[:,0];dv[:,1:]=v[:,1:]-h[:,:-1]
  return filt(dv,k)*.01/k
 ds=1+3*sat*s0**2*.01+5*ss*s0**4*.0001
 d1=w1*(1-v1*v1);d2=w2*(1-v2*v2);d3=w3*(1-v3*v3)
 pars=[np.ones_like(g),L,b*dl,m*dl,dl,np.ones_like(g),m,a*a-1,d,f,lag1,cl*lag*(1-lag1**2),v1,d1*a,d1*c,v2,d2*a,d2*c,v3,d3*a,d3*c,a,c,sa*ds,sf*ds,ds*wsa*filt(a*(1-u*u),ka),ds*wsf*filt(f*(1-v*v),kf),ds*wsa*deriv(u,ka,sa),ds*wsf*deriv(v,kf,sf),s0**3*.01,s0**5*.0001]
 J=np.array([v[:,73:]*(u1 if j<5 else g[:,73:]) for j,v in enumerate(pars)]).reshape(len(p),-1)
 return err,J
p0=np.array([.06,.2,2,-.5,0, 0,4.5,2,2,1.2,3,1, 3.5,1,0,3,1,.7, .1,.05,1,0,0, 13,11,1,1,1,1,-.05,0])
def solve(tr,p,niter=12,fn='s2',fit=None,ridge=.1):
 tic=time.time();p=p.copy()
 if fit is None:fit=np.arange(len(p))
 for i in range(niter):
  use=tr[:min([900,1800,3200,5200,8000,len(tr)][min(i,5)],len(tr))]
  G=0;B=0;err=0
  for ix in np.array_split(use,(len(use)+699)//700):
   e,J=forward(prepare(X[ix]),p,Y[ix]);J=J[fit]
   G+=J@J.T;B+=J@e.ravel();err+=np.sum(e**2)
  upd=np.linalg.solve(G+np.eye(len(G))*max(ridge,80*(.4**i)) + np.diag(G.diagonal())*.002*(.4**i),B)
  a=1
  while a>1e-3:
   test=p.copy();test[fit]-=upd*a
   check=use[:1000]
   if np.sum(forward(prepare(X[check]),test,Y[check],False)**2)<1.000003*np.sum(forward(prepare(X[check]),p,Y[check],False)**2):break
   a*=.5
  p[fit]-=upd*a
  val=forward(prepare(X[va]),p);res=val-Y[va]
  print(i,'mae',np.abs(res).mean(),'rmse',res.std(),'noise',np.sqrt(err/(len(use)*95)),'a',a,'sec',round(time.time()-tic,1),flush=True)
  if i<4 or i%3==2:print(p,flush=True)
  np.savez(fn+'.npz',p=p,validation=val)
 return p
if __name__=='__main__':solve(tr,p0)

