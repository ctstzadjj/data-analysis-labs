from pathlib import Path
import urllib.request,time,sys,hashlib,json
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).parent/'v3';P.mkdir(exist_ok=True)
spec={
 'dino':('Xenova/dinov2-base','onnx/model_quantized.onnx'),
 'clip':('Xenova/clip-vit-base-patch32','onnx/vision_model_quantized.onnx'),
 'cliptext':('Xenova/clip-vit-base-patch32','onnx/text_model_quantized.onnx'),
 'cliptextfp16':('Xenova/clip-vit-base-patch32','onnx/text_model_fp16.onnx'),
 'clipfp16':('Xenova/clip-vit-base-patch32','onnx/vision_model_fp16.onnx')}
spec={k:v for k,v in spec.items() if k in (sys.argv[1:] or ['dino','clip'])}
def get(url,path):
 if path.exists():
  try:
   if path.suffix=='.json':json.loads(path.read_text())
   elif path.suffix=='.onnx':
    import onnx
    onnx.load(path)
   else:raise ValueError('unknown file type')
   print('verified cached',path.name,flush=True);return
  except Exception:pass
 for attempt in range(6):
  try:
   offset=path.stat().st_size if path.exists() else 0
   req=urllib.request.Request(url,headers={'Range':f'bytes={offset}-'} if offset else {})
   with urllib.request.urlopen(req,timeout=45) as r:
    append=offset>0 and r.status==206
    if not append:offset=0
    total=offset+int(r.headers.get('Content-Length',0));last=offset
    with path.open('ab' if append else 'wb') as f:
     while True:
      chunk=r.read(1024*1024)
      if not chunk:break
      f.write(chunk);offset+=len(chunk)
      if offset-last>=8*1024*1024:
       print(path.name,round(offset/1e6,1),'MB',flush=True);last=offset
   if total and path.stat().st_size!=total:raise ValueError('incomplete')
   print('downloaded',path.name,path.stat().st_size,flush=True);return
  except Exception as e:
   print('retry',path.name,attempt+1,type(e).__name__,flush=True)
 raise RuntimeError('Download failed '+str(path))
def model(name):
 repo,file=spec[name]
 get(f'https://huggingface.co/{repo}/resolve/main/{file}',P/(name+'.onnx'))
 get(f'https://huggingface.co/{repo}/resolve/main/preprocessor_config.json',P/(name+'_preprocessor.json'))

 return name
with ThreadPoolExecutor(max_workers=2) as ex:list(ex.map(model,spec))
if any(k in spec for k in ('cliptext', 'cliptextfp16')):
 get('https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/tokenizer.json', P/'tokenizer.json')
manifest={k:{'repo':v[0],'file':v[1],'sha256':hashlib.sha256((P/(k+'.onnx')).read_bytes()).hexdigest()} for k,v in spec.items()}
(P/('model_sources_'+','.join(spec)+'.json')).write_text(json.dumps(manifest,indent=2))
