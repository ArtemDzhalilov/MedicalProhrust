"""Run from MedicalProhrust. No model fitting. Only aggregated data are exported."""
from pathlib import Path
import numpy as np
import pandas as pd
from medicalprohrust.experiments.metrics import SUBSETS
out=Path(__file__).resolve().parents[1]/'data'
a=np.load('outputs/single_center_gcpa/pred.npz')
b=np.load('outputs/single_center_comparison/pred.npz')
for key in ('case','site','fold','y'):
    np.testing.assert_array_equal(a[key],b[key])
p=a['p']
assert np.isfinite(p).all()
np.testing.assert_allclose(p[:,:,6],b['p'][list(b['models']).index('GCPA')])
meta=pd.read_csv('data/picai_metadata/marksheet.csv',dtype=str)
assert len(meta)==1500 and (meta.case_ISUP.astype(int)>=2).sum()==425
meta['key']=meta.patient_id+'_'+meta.study_id
first=meta.sort_values(['patient_id','mri_date','study_id']).drop_duplicates('patient_id')
assert set(first.key)==set(a['case'])
f=first.set_index('key').loc[a['case']]
np.testing.assert_array_equal(f.center,a['site'])
np.testing.assert_array_equal(f.case_ISUP.astype(int)>=2,a['y'])
print(pd.crosstab(f.center,f.case_ISUP),pd.crosstab(f.histopath_type,a['y']),sep='\n')
print(f.patient_age.astype(float).describe())
counts=pd.crosstab(f.center,f.case_ISUP).astype(int)
counts.insert(0,'visits',meta.groupby('center').size())
counts.to_csv(out/'cohort.csv')
rows=[]
for m,name in enumerate(['T2W','HBV','ADC']):
    ix=SUBSETS.index(tuple(j for j in range(3) if j!=m))
    groups=[]
    for i,src in enumerate(b['sources']):
        for dst in b['sources']:
            if src==dst:continue
            mask=a['site']==dst
            change=100*(p[i,mask,ix]-p[i,mask,6])
            groups.append((src,dst,change))
    pooled=np.concatenate([g[2] for g in groups])
    assert len(pooled)==2952
    for src,dst,x in groups+[('all','all',pooled)]:
        rows.append([name,src,dst,len(x),*np.quantile(np.abs(x),[.25,.5,.75]),int(sum(x>0)),int(sum(x<0)),int(sum(x==0))])
df=pd.DataFrame(rows,columns=['omitted','source','target','n','q25_pp','median_pp',"q75_pp","increase","decrease","unchanged"])
print(df.round(3))
df.to_csv(out/'sensitivity.csv',index=False)
