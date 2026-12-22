import csv,json,warnings,itertools,time,sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import f1_score,accuracy_score,classification_report,confusion_matrix
from threadpoolctl import threadpool_limits
warnings.filterwarnings('ignore',category=FutureWarning)
threadpool_limits(2)
R=Path(__file__).parent;P=R/'v3';variant=sys.argv[1] if len(sys.argv)>1 else 'q8'
z=np.load(P/'dino_features.npz');w=np.load(P/('clipfp16_features.npz' if variant=='fp16both' else 'clip_features.npz'));y=z['labels'][:378];ids=z['ids'];counts=np.bincount(y,minlength=10)
assert np.array_equal(ids,w['ids'])
def unit(a):return normalize(a)
d=unit(z['features'].mean(1));dp=unit(z['patches'].mean(1));c=unit(w['features'].mean(1))
features={'dino':d,'dinop':unit(np.concatenate([d,dp],1)),'clip':c,'fusion':unit(np.concatenate([d,c],1)),'fusionp':unit(np.concatenate([unit(np.concatenate([d,dp],1)),c],1))}
models=[(f,a) for f in features for a in ['lr10','lr100','lr100b','svm10']]
zerop=np.load(P/('zero_shot_'+variant+'.npz' if variant!='q8' else 'zero_shot.npz'))['prob']
features['zero']=c
models+=[('zero','fixed')]+[(f,'lr100_z'+str(w)) for f in ['dino','clip','fusion'] for w in [25,50,75]]
models+=[('fusion','lr100b_z'+str(w)) for w in [25,50,75]]
models+=[(f,'graph'+str(k)) for f in ['dino','fusion'] for k in [10,20]]
modes=['raw','log','sqrt','inverse']
def model(a):
 a=a.split('_z')[0]
 if a.startswith('lr'):return LogisticRegression(C=float(a[2:].rstrip('b')),class_weight='balanced' if a.endswith('b') else None,max_iter=2000)
 return SVC(C=float(a[3:]),kernel='rbf',probability=True,random_state=2026)
def predict(one,tr,va):
 fn,a=one
 if a=='fixed':return zerop[va]
 if a.startswith('graph'):
  k=int(a[5:]);xx=features[fn][np.r_[tr,va]];sim=xx@xx.T;np.fill_diagonal(sim,-10)
  inds=np.argsort(-sim,axis=1)[:,:k];adj=np.zeros_like(sim,dtype=np.float64)
  adj[np.arange(len(xx))[:,None],inds]=np.exp((np.take_along_axis(sim,inds,axis=1)-1)/.1)
  adj=(adj+adj.T)/2;adj/=np.maximum(adj.sum(1,keepdims=True),1e-12)
  n=len(tr);target=np.eye(10)[y[tr]]
  p=np.linalg.solve(np.eye(len(va))-.99*adj[n:,n:],.99*adj[n:,:n]@target)
  p=np.maximum(p,1e-12);return p/p.sum(1,keepdims=True)
 clf=model(a);X=features[fn];clf.fit(X[tr],y[tr]);p=clf.predict_proba(X[va])
 if '_z' in a:
  w=float(a.split('_z')[1])/100;p=(1-w)*p+w*zerop[va]
 return p
def quota(yy,n):
 exact=np.bincount(yy,minlength=10)*n/len(yy);q=np.floor(exact).astype(int);q[np.argsort(-(exact-q),kind='stable')[:n-q.sum()]]+=1;return q
def assign(p,q,m):
 if m=='raw':return p.argmax(1)
 slots=np.repeat(np.arange(10),q)
 score=np.log(np.maximum(p,1e-12)) if m=='log' else p/np.maximum(q,1)**(.5 if m=='sqrt' else 1.)
 r,c=linear_sum_assignment(-score[:,slots]);yp=np.empty(len(p),int);yp[r]=slots[c];return yp
def score(yy,yp):return {'macro_f1':float(f1_score(yy,yp,labels=np.arange(10),average='macro',zero_division=0)),'accuracy':float(accuracy_score(yy,yp))}
def cv(one,seed,indices=None,nfolds=5,save=False):
 fn,a=one;index=np.arange(len(y)) if indices is None else np.array(indices);yy=y[index];X=features[fn][index]
 preds={m:np.zeros(len(yy),int) for m in modes};prob=np.zeros((len(yy),10));fold_scores={m:[] for m in modes}
 for tr,va in StratifiedKFold(nfolds,shuffle=True,random_state=seed).split(X,yy):
  p=predict(one,index[tr],index[va]);prob[va]=p;q=quota(yy[tr],len(va))
  for mode in modes:preds[mode][va]=assign(p,q,mode);fold_scores[mode].append(score(yy[va],preds[mode][va]))
 if save:np.savez_compressed(P/f'oof_{variant}_{fn}_{a}_{seed}.npz',prob=prob,labels=yy,**preds)
 return [{'feature':fn,'model':a,'rule':m,'seed':seed,**score(yy,preds[m]),'folds':fold_scores[m]} for m in modes]
results=[]
for one in models:
 rr=cv(one,2026,save=True);results+=rr;print('SCREEN',one,sorted([(r['rule'],round(r['macro_f1'],4),round(r['accuracy'],4)) for r in rr],key=lambda a:-a[1]),flush=True)
(P/'screen.json').write_text(json.dumps(results,indent=2))
topmodels=[]
for r in sorted(results,key=lambda r:-r['macro_f1']):
 key=(r['feature'],r['model'])
 if key not in topmodels:topmodels.append(key)
 if len(topmodels)==3:break
for seed in [2027,2028]:
 for one in topmodels:
  rr=cv(one,seed,save=True);results+=rr;print('REPEAT',one,seed,max(r['macro_f1'] for r in rr),flush=True)
combos=[]
for fn,a in topmodels:
 for m in modes:
  rr=[r for r in results if (r['feature'],r['model'],r['rule'])==(fn,a,m)]
  combos.append({'feature':fn,'model':a,'rule':m,'mean_macro_f1':float(np.mean([r['macro_f1'] for r in rr])),'mean_accuracy':float(np.mean([r['accuracy'] for r in rr]))})
best=max(combos,key=lambda r:r['mean_macro_f1']);print('BEST_REPEATED',best,flush=True)
# Nested validation selects from the entire prespecified grid within each outer training set.
nested_pred=np.zeros(len(y),int);nested=[]
for fold,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=9090).split(d[:378],y)):
 inner=[]
 for one in models:inner+=cv(one,3030+fold,indices=tr,nfolds=3)
 sel=max(inner,key=lambda r:r['macro_f1']);X=features[sel['feature']]
 p=predict((sel['feature'],sel['model']),tr,va);yp=assign(p,quota(y[tr],len(va)),sel['rule']);nested_pred[va]=yp
 result={'fold':fold,'selected':{k:sel[k] for k in ['feature','model','rule']},'inner_macro_f1':sel['macro_f1'],**score(y[va],yp)};nested.append(result);print('NESTED',result,flush=True)
testprob=predict((best['feature'],best['model']),np.arange(378),np.arange(378,756));testpred=assign(testprob,counts,best['rule'])
with (P/'submission_v3.csv').open('w',newline='',encoding='utf-8') as f:
 wr=csv.writer(f);wr.writerow(['image_id','label']);wr.writerows(zip(ids[378:],map(int,testpred)))
oof=np.load(P/f"oof_{variant}_{best['feature']}_{best['model']}_2026.npz")[best['rule']]
summary={'best':best,'all_results':results,'repeated':combos,'nested':{'overall':score(y,nested_pred),'folds':nested,'class_report':classification_report(y,nested_pred,output_dict=True,zero_division=0)},'selected_class_report':classification_report(y,oof,output_dict=True,zero_division=0),'train_counts':counts.tolist(),'pred_counts':np.bincount(testpred,minlength=10).tolist(),'official_v1':{'f1':.2544,'correct':162},'official_v2':{'f1':.5018,'correct':245,'class_f1':[.643,.820,.524,.100,.500,.308,.556,.250,.787,.531]},'test_labels_available':False}
summary['precision']=variant
(P/'results_v3.json').write_text(json.dumps(summary,indent=2))
np.savez_compressed(P/'final_predictions.npz',testprob=testprob,testpred=testpred,nested_pred=nested_pred)
print('FINAL',best,'NESTED',summary['nested']['overall'],flush=True)
