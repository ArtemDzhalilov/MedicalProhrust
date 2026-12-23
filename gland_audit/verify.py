"""Cross-check old and new fragment coordinates and scores for all retained hits."""
from audit import *
d=np.load('outputs/single_center_comparison/pred.npz')
h=np.load(cache/'hits.npz')['h'].all(1)
rec=[]
for i,k in enumerate(d['case']):
 with np.load(features(k)) as old, np.load(cache/'masked'/(k+'.npz')) as new:
  for j,s in enumerate(seq):
   pts=old['xyz'][j,h[i,j]]
   scores=old['scores'][j,h[i,j]]
   coords=new[s.lower()+'_coords']
   dist=np.linalg.norm(pts[:,None,:]-coords[None,:,:],axis=-1)
   matched=dist.min(1)<1e-4
   delta=np.abs(new[s.lower()+'_scores'][dist.argmin(1)]-scores)
   rec.append((s,len(pts),matched.sum(),delta[matched].max(initial=0),len(coords)))
df=pd.DataFrame(rec,columns=['series','hits','retained','max_score_error','kept'])
r=df.groupby('series').agg({'hits':'sum','retained':'sum','max_score_error':'max','kept':'sum'})
print(r)
r.to_csv(out/'verification.csv')
