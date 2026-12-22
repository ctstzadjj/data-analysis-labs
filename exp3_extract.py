from pathlib import Path
import csv,json,sys,time
import numpy as np
from PIL import Image,ImageOps
import onnxruntime as ort
R=Path(__file__).parent;P=R/'v3';name=sys.argv[1]
cfg=json.loads((P/(name+'_preprocessor.json')).read_text())
opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1
s=ort.InferenceSession(str(P/(name+'.onnx')),sess_options=opt,providers=['CPUExecutionProvider'])
print(name,'INPUT',[(a.name,a.shape) for a in s.get_inputs()],'OUTPUT',[(a.name,a.shape) for a in s.get_outputs()],flush=True)
mu=np.array(cfg['image_mean'],np.float32);std=np.array(cfg['image_std'],np.float32)
rr=[(folder,r) for folder,file in [('train','train.csv'),('test','sample_submission.csv')] for r in csv.DictReader((R/'data'/'exp3'/file).open())]
features=[];patches=[];start=time.time()
for i,(folder,r) in enumerate(rr):
 im=Image.open(R/'data'/'exp3'/folder/(r['image_id']+'.png')).convert('RGB');vs=[]
 for crop in ([False,True] if name=='dino' else [False]):
  v=im.resize((256,256) if crop else (224,224),Image.Resampling.BICUBIC)
  if crop:v=v.crop((16,16,240,240))
  for flip in [False,True]:
   a=np.array(ImageOps.mirror(v) if flip else v,np.float32)/255
   vs.append(((a-mu)/std).transpose(2,0,1))
 batch=np.stack(vs).astype(np.float16 if s.get_inputs()[0].type=='tensor(float16)' else np.float32)
 out=s.run(None,{s.get_inputs()[0].name:batch})
 outputs=dict(zip([a.name for a in s.get_outputs()],out))
 if name=='dino':
  h=outputs['last_hidden_state'];features.append(h[:,0]);patches.append(h[:,1:].mean(1))
 else:features.append(outputs['image_embeds'].astype(np.float32))
 if (i+1)%50==0:print(name,i+1,'/',len(rr),'seconds',round(time.time()-start),flush=True)
np.savez_compressed(P/(name+'_features.npz'),features=np.array(features),patches=np.array(patches),ids=np.array([r['image_id'] for _,r in rr]),labels=np.array([int(r['label']) if f=='train' else -1 for f,r in rr]))
print('DONE',name,np.array(features).shape,round(time.time()-start),flush=True)
