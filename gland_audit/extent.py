"""Estimate actual patch area on the 256x256 reference grid using original per-series headers."""
from paths import paths,series
from audit import *
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
def extent(k):
 dest=cache/'areas'/(k+'.npz')
 if dest.exists():return True
 pp=[p or cache/'raw'/(k+'_'+s+'.mha') for p,s in zip(paths(k),series)]
 if not all(p.is_file() for p in pp):return False
 ms=[getmask(k,r) for r in refnames]
 data=np.load(features(k))
 D=np.arange(16)-7.5
 yy,xx=np.meshgrid(D,D,indexing='ij')
 xy=np.stack([xx.ravel(),yy.ravel(),np.zeros(256)],1)
 areas=[];fov=[]
 for i,p in enumerate(pp):
  im=sitk.ImageFileReader()
  im.SetFileName(str(p))
  im.ReadImageInformation()
  orientation=np.array(im.GetDirection()).reshape(3,3)
  sp=np.array(im.GetSpacing())*np.array(im.GetSize())/[256,256,im.GetSize()[2]]
  xyz=data['xyz'][i]
  pix=(xyz-im.GetOrigin())@np.linalg.inv(orientation).T
  xycell=(pix[:,:2]+np.array(im.GetSpacing()[:2])*.5)/sp[:2]/16-.5
  assert abs(xycell-xycell.round()).max()<1e-4
  sel=xyz[:,None,:]+(xy*sp)@orientation.T
  rgba=[inside(m,sel) for m in ms]
  hit=rgba[0][0]&rgba[1][0]
  areas.append(hit.sum(1))
  fov.append((rgba[0][1]|rgba[1][1]).sum(1))
 np.savez(dest,area=areas,off=fov)
 return True
if __name__=='__main__':
 (cache/'areas').mkdir(exist_ok=True)
 d=np.load('outputs/single_center_comparison/pred.npz')
 ks=d['case']
 with ThreadPoolExecutor(2) as pool:
  ok=list(pool.map(extent,ks))
 print('coverage',sum(ok),len(ks),flush=True)
 if not all(ok):quit()
 ar=np.stack([np.load(cache/'areas'/(k+'.npz'))['area'] for k in ks])/256
 records=[]
 for s in ['All',*np.unique(d['site'])]:
  selected=np.ones(len(ks),bool) if s=='All' else d['site']==s
  for i,name in enumerate(seq):
   a=ar[selected,i,:]
   records.append([s,name,len(a),100*(a>0).mean(),100*(a>=.5).mean(),100*(a==1).mean(),100*a.mean(),(a.max(1)==0).sum()])
 df=pd.DataFrame(records,columns='group series n any_overlap_pct majority_pct fully_inside_pct mean_area_pct patients_no_overlap'.split())
 df.to_csv(out/'area.csv',index=False)
 print(df.round(2).to_string(index=False))
