from exp4_fit import *
pb=np.array([.06,.21,2,-.5,0, 0,4.5,2,2,1.2,3,1, 6,1,.4,0,1,.7,0,.05,1,0,0,12,9.6,1,1,1.2,1.2,0,0])
def report(p,q=tr):
 v=prepare(X[q]);val=forward(v,p);e=forward(v,p,Y[q],False);r=val-Y[q];print('mae',np.mean(abs(r)),'rmse',r.std(),'bias',r.mean(),'std',e.std(),'bias',e.mean(),'rho',np.mean(e[:,1:]*e[:,:-1])/np.mean(e**2))
if __name__=='__main__':
 report(pb);report(pb,va)
 p=solve(tr,pb,8,'s3',fit=np.r_[0:15,23:29])
 print(p)
 report(p);report(p,va)
 np.savez('exact.npz',p=pb,validation=forward(prepare(X[va]),pb))
