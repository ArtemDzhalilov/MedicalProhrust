"""Retry incomplete public downloads in smaller chunks after a network interruption."""
import sys
from scripts.picai_remote import decode_member, fetch_range
from fetch import *
def repair(item):
 k,j,s=item
 name=k+'_'+s+'.mha'
 dest=raw/name
 if dest.exists() or paths(k)[j]:return
 d,e=index[name]
 assert d['url'].startswith('https://zenodo.org/records/6624726/files/picai_public_images_fold')
 end=min(e['next_offset'],e['offset']+e['compressed_size']+65536)
 step=4*1024*1024
 b=b''.join(fetch_range(d['url'],d['archive_size'],start,min(end,start+step)-1) for start in range(e['offset'],end,step))
 v=decode_member(b,e)
 assert hashlib.sha256(v).hexdigest()==np.load(features(k))['hashes'][j]
 temp=dest.with_suffix('.partial')
 temp.write_bytes(v)
 temp.replace(dest)
if __name__=='__main__':
 ks=np.load('outputs/single_center_comparison/pred.npz')['case'][:int(sys.argv[1])]
 todo=[(k,j,s) for k in ks for j,s in enumerate(series) if not paths(k)[j] and not (raw/(k+'_'+s+'.mha')).is_file()]
 print(len(todo),flush=True)
 with cf.ThreadPoolExecutor(3) as pool:
  for i,t in enumerate(cf.as_completed([pool.submit(repair,v) for v in todo])):
   try:t.result()
   except Exception as e:print(type(e),str(e)[:280],flush=True)
   if i%10==9:print(i+1,flush=True)
