"""Run from MedicalProhrust. No training. The list of cases is taken from the saved predictions."""
from pathlib import Path
import numpy as np,pandas as pd,SimpleITK as sitk,hashlib,json
from concurrent.futures import ThreadPoolExecutor
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
out=Path(__file__).resolve().parent
cache=Path('outputs/masked_transfer')
cache.mkdir(exist_ok=True)
root=Path('/tmp/picai-labels-audit')
tree=json.loads(Path('/tmp/picai-labels-pinned.json').read_text())
hashes={v['path']:v['sha'] for v in tree['tree']}
refnames=['Bosma22b','Guerbet23']
seq=['T2W','ADC','HBV']
def getmask(k,r):
 rel=f'anatomical_delineations/whole_gland/AI/{r}/{k}.nii.gz'
 f=root/rel
 b=f.read_bytes()
 assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==hashes[rel]
 return sitk.ReadImage(str(f))
def features(k):
 a,b=[Path('outputs')/d/'volume'/f'{k}.npz' for d in ['five_hypotheses','t2_six']]
 assert a.is_file()!=b.is_file()
 return a if a.exists() else b
def inside(m,xyz):
 a=sitk.GetArrayFromImage(m)
 assert a.max()==1 and a.min()==0
 direction=np.array(m.GetDirection()).reshape(3,3)
 vox=(xyz-m.GetOrigin())@np.linalg.inv(direction).T/m.GetSpacing()
 idx=np.floor(vox+0.5).astype(int)
 valid=((idx>=0)&(idx<np.array(m.GetSize()))).all(axis=-1)
 hit=np.zeros_like(valid)
 x,y,z=idx[valid].T
 hit[valid]=a[z,y,x]>0
 return hit,~valid
def check(k):
 with np.load(features(k)) as f:
  xyz=f['xyz']
  assert xyz.shape==(3,26,3) and np.isfinite(xyz).all() and (np.diff(f['scores'],axis=1)<=0).all()
  X=f['t'].mean(axis=1,dtype=float)
 h,o=zip(*(inside(getmask(k,r),xyz) for r in refnames))
 return np.stack(h),np.stack(o),X
if __name__=='__main__':
 p=np.load('outputs/single_center_comparison/pred.npz')
 cases,site,y=p['case'],p['site'],p['y']
 assert len(set(k.split('_')[0] for k in cases))==len(cases)==1476
 with ThreadPoolExecutor(4) as pool:
  h,o,X=map(np.stack,zip(*pool.map(check,cases)))
 cfg=json.loads(Path('outputs/single_center_gcpa/config.json').read_text())
 assert hashlib.sha256(X[:,[0,2,1]].tobytes()).hexdigest()==cfg['features']
 np.savez(cache/'hits.npz',h=h,o=o)
 sets={'All':np.ones(len(y),bool),**{s:site==s for s in np.unique(site)},'ISUP<2':y==0,'ISUP>=2':y==1}
 records=[]
 for ref,hit in zip(refnames+['both','either'],[h[:,0],h[:,1],h.all(1),h.any(1)]):
  for g,ix in sets.items():
   for j,series in enumerate(seq):
    a=hit[ix,j]
    n=a.sum(1)
    records.append([ref,g,series,len(n),a.size,a.sum(),100*a.mean(),sum(n==0),100*np.mean(n==0),sum(n==26),np.median(n),100*a[:,0].mean(),100*o[ix,:,j].any(1).mean()])
 df=pd.DataFrame(records,columns='mask group series patients patches inside inside_pct zero_patients zero_pct all_inside_patients median_count top1_pct outside_fov_pct'.split())
 df.to_csv(out/'locations.csv',index=False)
 print(df.query("mask=='both' or group=='All'").round(2).to_string(index=False))
 print('both_any_one',sum((h.all(1).sum(2)>0).all(1)), 'either_any_one',sum((h.any(1).sum(2)>0).all(1)), 'sha',tree['sha'])
