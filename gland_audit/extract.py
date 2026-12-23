"""Fresh inference on slices containing eligible patch centres only. Run from MedicalProhrust."""
import torch,numpy as np, SimpleITK as sitk,time,hashlib,sys
from torch.nn import functional as F
from audit import getmask,refnames,inside,cache,features
from paths import series,paths
from scripts.five_volume import ProViCNetEncoder,load_head,reference_grid,volume_inputs
import os
from pathlib import Path
out=cache/'masked'
out.mkdir(exist_ok=True)
raw=cache/'raw'
def eligible(im,masks):
 ref=reference_grid(im)
 z,y,x=np.indices((ref.GetDepth(),16,16))
 pix=np.stack([x*16+7.5,y*16+7.5,z],-1)
 xyz=ref.GetOrigin()+(pix*ref.GetSpacing())@np.array(ref.GetDirection()).reshape(3,3).T
 keep=np.logical_and.reduce([inside(m,xyz)[0] for m in masks])
 return xyz,keep
@torch.inference_mode()
def one(im,model,head,masks):
 xyz,keep=eligible(im,masks)
 x,mask,_=volume_inputs(im,series=model.sequence)
 use=np.flatnonzero(keep.any(axis=(1,2)))
 assert len(use)>0
 nb=np.clip(use[:,None]+[-1,0,1],0,len(x)-1)
 images=F.interpolate(x[nb],224,mode="bilinear",align_corners=False)
 pos=torch.tensor([[j,len(x)] for j in use],dtype=torch.float32)
 tokens=model.forward_tokens(images.to(model.device),pos)
 maps=head(tokens.transpose(1,2).reshape(-1,384,16,16)).softmax(1)[:,3].cpu()
 valid=F.interpolate(mask[use,None].float(),maps.shape[-2:],mode="nearest")[:,0]
 scores=F.avg_pool2d(maps*valid,8).numpy().ravel()
 ok=keep[use].ravel() & (F.avg_pool2d(valid,8).numpy().ravel()>=.99)
 ids=np.flatnonzero(ok)
 idx=ids[np.argsort(-scores[ids],kind='stable')[:26]]
 assert len(idx)>0
 return tokens.reshape(-1,384).cpu()[idx].numpy().mean(0,dtype=float),len(idx),len(ids),xyz[use].reshape(-1,3)[idx],scores[idx]
def main(limit=0):
 torch.set_num_threads(int(os.environ.get("NTH","4")))
 models=[ProViCNetEncoder(s,device=os.getenv('DEVICE','cpu')).eval() for s in series]
 for m in models:m.image_size=224
 heads=list(map(load_head,models))
 keys=np.load('outputs/single_center_comparison/pred.npz')['case']
 if os.getenv('DEVICE')=='mps':
  keys=keys[::-1]
  assert torch.backends.mps.is_available()
  for k in [p.stem for p in sorted(out.glob('*.npz'))[:3]]:
   masks=[getmask(k,r) for r in refnames]
   old=np.load(out/(k+'.npz'))
   for j,s in enumerate(series):
    f=paths(k)[j] or raw/(k+'_'+s+'.mha')
    v,n,nt,coords,scores=one(sitk.ReadImage(str(f)),models[j],heads[j],masks)
    print(s, np.max(abs(v-old[s])),flush=True)
    assert np.max(abs(v-old[s]))<.005
 started=time.time()
 count=0
 for k in keys[int(os.getenv('SHARD',0))::int(os.getenv('SHARDS',1))]:
  dest=out/(k+'.npz')
  if dest.exists():continue
  pp=[p or raw/(k+'_'+s+'.mha') for p,s in zip(paths(k),series)]
  if not all(p.is_file() for p in pp):continue
  masks=[getmask(k,r) for r in refnames]
  old=np.load(features(k))
  hashes=old['hashes']
  result={'backend':os.getenv('DEVICE','cpu')}
  for j,p in enumerate(pp):
   assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[j]
   im=sitk.ReadImage(str(p))
   x,n,nall,coords,scores=one(im,models[j],heads[j],masks)
   assert np.isfinite(x).all()
   result[series[j]]=x
   result[series[j]+'_coords']=coords
   result[series[j]+'_n']=nall
   result[series[j]+'_scores']=scores
   assert all(inside(m,coords)[0].all() for m in masks)
  temp=dest.with_suffix('.gpu.npz' if os.getenv('DEVICE')=='mps' else '.tmp.npz')
  np.savez(temp,**result)
  if not dest.exists():temp.replace(dest)
  count+=1
  if count<=3 or count%25==0:print(count,round(time.time()-started,1),flush=True)
  if limit and count>=limit:break
 print('done',count,flush=True)
if __name__=='__main__':main(*map(int,sys.argv[1:]))
