from pathlib import Path
import json,re,sys
import numpy as np
import onnxruntime as ort
P=Path(__file__).parent/'v3'
j=json.loads((P/'tokenizer.json').read_text(encoding='utf-8'));vocab=j['model']['vocab'];merges=j['model']['merges']
ranks={tuple(m.split()) if isinstance(m,str) else tuple(m):i for i,m in enumerate(merges)}
def bpe(token):
 word=tuple(token[:-1])+(token[-1]+'</w>',)
 while len(word)>1:
  pairs=set(zip(word,word[1:]));best=min(pairs,key=lambda p:ranks.get(p,float('inf')))
  if best not in ranks:break
  out=[];i=0
  while i<len(word):
   if i+1<len(word) and (word[i],word[i+1])==best:out.append(word[i]+word[i+1]);i+=2
   else:out.append(word[i]);i+=1
  word=tuple(out)
 return [vocab[w] for w in word]
def encode(s):
 # The fixed prompts contain ASCII letters and punctuation only.
 ids=[vocab['<|startoftext|>']]
 for t in re.findall(r'[a-z]+|[0-9]|[^\s\w]',s.lower()):ids+=bpe(t)
 return ids+[vocab['<|endoftext|>']]
classes=['airplane','car','bird','cat','deer','dog','frog','horse','ship','truck']
templates=['a photo of the {}.','a blurry photo of the {}.','a low resolution photo of the {}.','a small photo of the {}.','a photo of one {}.','a photo of a {}.','a close-up photo of the {}.','a bright photo of the {}.']
texts=[t.format(c).replace('a airplane','an airplane') for c in classes for t in templates]
seq=[encode(t) for t in texts];n=max(map(len,seq));ids=np.zeros((len(seq),n),np.int64);mask=np.zeros_like(ids)
for i,ss in enumerate(seq):ids[i,:len(ss)]=ss;mask[i,:len(ss)]=1
opt=ort.SessionOptions();opt.intra_op_num_threads=4
variant=sys.argv[1] if len(sys.argv)>1 else 'q8'
s=ort.InferenceSession(str(P/('cliptextfp16.onnx' if variant.startswith('fp16') else 'cliptext.onnx')),sess_options=opt,providers=['CPUExecutionProvider'])
print('text inputs',[(a.name,a.shape) for a in s.get_inputs()],'outputs',[(a.name,a.shape) for a in s.get_outputs()],flush=True)
out=s.run(None,{a.name:ids if a.name=='input_ids' else mask for a in s.get_inputs()})
outputs=dict(zip([a.name for a in s.get_outputs()],out));emb=outputs['text_embeds'].astype(np.float32)
def norm(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
emb=norm(norm(emb).reshape(10,len(templates),-1).mean(1))
img=norm(np.load(P/('clipfp16_features.npz' if variant=='fp16both' else 'clip_features.npz'))['features'].mean(1))
logits=100*img@emb.T;p=np.exp(logits-logits.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
np.savez_compressed(P/('zero_shot_'+variant+'.npz' if variant!='q8' else 'zero_shot.npz'),logits=logits,prob=p,text_features=emb)
(P/'prompts.json').write_text(json.dumps({'classes':classes,'templates':templates,'token_ids':seq},indent=2))
print('zero shot ready',p.shape,flush=True)
