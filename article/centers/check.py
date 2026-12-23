"""Run from MedicalProhrust with PYTHONPATH=. .venv/bin/python ../article/centers/check.py"""
from scripts.final_missing import *
from pathlib import Path
with threadpool_limits(1):
    keys,x,site,_,meta=inputs("full")
    y=np.array([int(meta[k]["case_ISUP"])>=2 for k in keys],int)
    s=[]
    for i,k in enumerate(keys):
        with np.load((CACHE if i<644 else OUT)/'volume'/(k+'.npz')) as f:
            s.append(f['scores'].mean(1,dtype=float))
    s=np.stack(s)
    auc={r['model']:r for r in csv.DictReader(open(FOLDER/'auc.csv'))}
    print('center,model,auc,threshold,tp,fp,sens,spec')
    for c in CENTERS:
        t=site==c
        a=fit(x[~t],y[~t])(x,s,[0,1,2])
        z=Alignment("RAW",pca_dim=16).fit(x[~t]).standardizer_.transform(x)
        b=[np.mean([logistic(0.01).fit(z[~t,j],y[~t]).predict_proba(z[:,j])[:,1] for j in range(3)],axis=0)]
        for name,p in zip(['DTAH','LTAH','FTAH'],[a[2],a[0],b[0]]):
            u=roc_auc_score(y[t],p[t])
            assert abs(u-float(auc[name][c]))<1e-6
            neg=np.sort(p[(~t)&(y==0)])[::-1]
            h=neg[len(neg)//5]
            tp,fp=[sum((p>h)&t&(y==k)) for k in [1,0]]
            print(c,name,round(u,6),round(h,8),tp,fp,round(tp/sum(y[t]),4),round(1-fp/sum(1-y[t]),4),sep=',')
