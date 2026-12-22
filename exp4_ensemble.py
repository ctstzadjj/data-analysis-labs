import numpy as np,csv,json
from exp4_features import P,D,Y,va,feat
models=[(4,np.load(P/'residual4.npz')),(5,np.load(P/'residual5.npz')),(4,np.load(P/'deep.npz'))]
vv=np.stack([d['validation'] for v,d in models]);y=Y[va];print('individual',np.abs(vv-y).mean((1,2)))
weights=np.array([1/3]*3);pv=np.tensordot(weights,vv,axes=1);mae=np.abs(pv-y).mean();print('ensemble',mae,'quarters',np.abs(pv-y).reshape(len(y),4,24).mean((0,2)),flush=True)
X=np.load(D/'test_x.npy');out=[]
for start in range(0,len(X),64):
 x=X[start:start+64];f4=feat(x,4);f5=feat(x,5);ps=[]
 for k,(v,d) in enumerate(models):
  f=f4 if v==4 else f5;c=np.load(P/f'v{v}.npz')['coef'].astype(np.float32);base=f@c;z=np.concatenate([f[...,d['sel']],base[...,None]],axis=-1);z=(z-d['mu'])/d['sd']
  if k==2:
   r=(np.maximum(np.maximum(z@d['p0']+d['p1'],0)@d['p2']+d['p3'],0)@d['p4']+d['p5'])[...,0]
  else:r=(np.maximum(z@d['w']+d['b'],0)@d['w2']+d['b2'])[...,0]
  ps.append(base+r)
 out.append(np.tensordot(weights,np.stack(ps),axes=1));
pred=np.concatenate(out);assert pred.shape==(3389,96) and np.isfinite(pred).all()
with (D/'sample_submission.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.reader(f))
assert rows[0]==['sample_id']+[f'y_step_{i}' for i in range(1,97)] and len(rows)==3390 and [r[0] for r in rows[1:]]==list(map(str,range(3389)))
with (P/'submission_oil_temperature.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.writer(f);w.writerow(rows[0]);w.writerows([r[0],*[f'{v:.6f}' for v in p]] for r,p in zip(rows[1:],pred))
with (P/'submission_oil_temperature.csv').open(encoding='utf-8',newline='') as f:check=list(csv.reader(f))
assert len(check)==3390 and all(len(r)==97 for r in check) and check[0]==rows[0] and all(a[0]==b[0] for a,b in zip(check[1:],rows[1:]))
assert np.isfinite(np.array([r[1:] for r in check[1:]],dtype=float)).all()
print('VERIFIED',len(check)-1,96,'MAE',mae,flush=True)
