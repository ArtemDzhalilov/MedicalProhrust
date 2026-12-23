"""Read only missing public PI-CAI images for fixed-weight extraction. Validate against original features."""
from paths import index,paths,series,features,np,Path
import hashlib,sys,concurrent.futures as cf
from scripts.picai_remote import extract_members
from tempfile import TemporaryDirectory
from audit import cache
raw=cache/'raw'
raw.mkdir(exist_ok=True)
def get(k):
 if (cache/'masked'/(k+'.npz')).exists():return 0
 entries={}
 original=np.load(features(k))['hashes']
 for i,(p,s) in enumerate(zip(paths(k),series)):
  name=k+'_'+s+'.mha'
  if p is None:p=raw/name
  if p.is_file():
   assert hashlib.sha256(p.read_bytes()).hexdigest()==original[i]
   continue
  d,e=index[name]
  assert d['url'].startswith('https://zenodo.org/records/6624726/files/picai_public_images_fold')
  entries[s]=e
 if not entries:return 0
 with TemporaryDirectory(dir=raw) as tmp:
  h=extract_members(d,entries,Path(tmp))
  for s in entries:
   assert h[s]==original[series.index(s)]
   (Path(tmp)/(s+'.mha')).replace(raw/(k+'_'+s+'.mha'))
 return len(entries)
if __name__=='__main__':
 keys=np.load('outputs/single_center_comparison/pred.npz')['case']
 if 'test' in sys.argv:
  import requests
  requests.head(next(iter(index.values()))[0]['url'],timeout=8)
 else:
  failed=[]
  with cf.ThreadPoolExecutor(5) as pool:
   jobs={pool.submit(get,k):k for k in keys}
   for i,future in enumerate(cf.as_completed(jobs)):
    try:future.result()
    except Exception as e:
     failed.append(jobs[future])
     print(type(e),str(e)[:150],flush=True)
    if i%100==99:print('done',i+1,'failed',len(failed),flush=True)
  print('failed',len(failed))
