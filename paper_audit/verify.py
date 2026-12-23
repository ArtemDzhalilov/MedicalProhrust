"""From MedicalProhrust: .venv/bin/python ../paper_audit/verify.py"""
import json, hashlib, zipfile, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from collections import Counter
out=Path(__file__).resolve().parent
paper=out.parent/'paper_short'
d=Path('outputs/single_center_comparison')
cfg=json.loads((d/'config.json').read_text())
for k,v in json.loads((d/'hashes.json').read_text()).items():
 assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==v,k
with zipfile.ZipFile(out.parent/'PI-CAI_short_RU.zip') as archive:
 for f in archive.namelist():
  assert archive.read(f)==(out.parent/f).read_bytes(),f
z=np.load(d/'pred.npz')
y,s,fold,p=z['y'],z['site'],z['fold'],z['p']
assert len(set(i.split('_')[0] for i in z['case']))==1476
print('n,positive,shape',len(y),sum(y),p.shape)
trials=[];vals=[]
for r in cfg['runs']:
 c,k=r['center'],r['k']
 tr,va=np.array(r['train']),np.array(r['val'])
 te=np.flatnonzero((s==c)&(fold==k))
 np.testing.assert_array_equal(np.sort(np.r_[tr,va,te]),np.flatnonzero(s==c))
 rec={'source':c,'fold':k+1}
 for key,ix in [('train',tr),('val',va),('test',te)]:
  assert (fold[ix]!=k).all() if key!='test' else (fold[ix]==k).all()
  rec.update({key+'_n':len(ix),key+'_pos':sum(y[ix]),key+'_neg':len(ix)-sum(y[ix])})
 for label,seq in [('C_GCPA',r['C']),('C_stack',[v['C'] for v in r['stack']])]:
  rec.update({label+'_'+str(seed):v for seed,v in zip(cfg['seeds'],seq)})
 for label,seq in [('C_probe',r['probe_C']),('weight',r['weights'])]:
  rec.update({label+'_'+key:v for key,v in zip(['T2W','HBV','ADC'],seq)})
 rec['C_RAW']=r['raw_C']
 trials.append(rec)
t=pd.DataFrame(trials)
t.to_csv(out/'splits_settings.csv',index=False)
print(t.iloc[:,:11].to_string(index=False))
print(Counter(t.filter(like='C_GCPA').values.flatten()),Counter(t.C_RAW))
print('weights',t.filter(like='weight').mean().values)
for f in ['transfer.csv','paired.csv']:
 assert (d/f).read_bytes()==(paper/'data'/f).read_bytes()
a=pd.read_csv(d/'transfer.csv')
for i,c in enumerate(z['sources']):
 for j,m in enumerate(z['models']):
    def score(sit):
        return np.array([roc_auc_score(y[ix],p[j,i,ix]) for k in range(5) if (ix:=(s==sit)&(fold==k)).any()])
    u=score(c)
    for target in z['sources']:
        v=score(target)
        vals.append([c,target,m,*v,v.mean(),v.std(ddof=1)])
        if target==c:continue
        row=a.query('source==@c and model==@m and target==@target').iloc[0]
        np.testing.assert_allclose([row.internal,row.external,row.loss],[u.mean(),v.mean(),(u-v).mean()],atol=1e-12)
    sub=a[(a.model==m)&(a.source!='Mean')]
    for col in ['internal','external','loss']:
        np.testing.assert_allclose(sub[col].mean(),a[(a.source=='Mean')&(a.model==m)][col].iat[0],atol=1e-12)
v=pd.DataFrame(vals,columns='source target method fold1 fold2 fold3 fold4 fold5 mean sample_sd'.split())
v.to_csv(out/'fold_auroc.csv',index=False)
print(v[v.method=='GCPA'].iloc[:,[0,1,-2,-1]].round(3))
t=pd.read_csv(d/'paired.csv').sort_values('p')
assert len(t)==21
np.testing.assert_allclose(t.holm,(t.p*np.arange(len(t),0,-1)).cummax().clip(upper=1))
print(t.holm.min())
text=' '.join(k.read_text() for k in [paper/'main.tex',*sorted((paper/'sections').glob('*.tex'))])
print(len(re.findall(r'\bмы\b',text,re.I)),text.count('?'))
