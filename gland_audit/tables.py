from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parent
def table(name,rows):
 (root/(name+'.tex')).write_text(''.join(' & '.join(row)+r'\\'+'\n' for row in rows))
def fmt(v,k=2):
 return f'{v:.{k}f}'.replace('.',',').replace('-','−')
order=['T2W','HBV','ADC']
a=pd.read_csv(root/'locations.csv').query("mask=='both'").set_index(['group','series'])
b=pd.read_csv(root/'area.csv').query("group=='All'").set_index('series')
rows=[]
for g in ['PCNN','RUMC','ZGT','All']:
 rows.append([g if g!='All' else r'\midrule Все центры',str(a.loc[(g,'ADC'),'patients'])]+[fmt(a.loc[(g,s),'inside_pct']) for s in order])
table('centers',rows)
table('overlap',[[n]+[str(int(b.loc[s,key])) if k==0 else fmt(b.loc[s,key]) for s in order] for n,key,k in [('Хотя бы одна точка внутри, \\%','any_overlap_pct',2),('Не менее половины площади внутри, \\%','majority_pct',2),('Весь фрагмент внутри, \\%','fully_inside_pct',2),(r'\midrule Пациенты без пересечений','patients_no_overlap',0)]])
d=pd.read_csv(root/'change.csv')
rows=[]
for (x,y),t in d.groupby(['source','target'],sort=False):
 t=t.set_index('model')
 rows.append([x+r' $\to$ '+y if x!='Mean' else r'\midrule Среднее',fmt(t.loc['GCPA','before'],3)]+[fmt(t.loc[s,'after'],3) for s in ['GCPA','Weighted','Stacking','RAW']])
table('aucs',rows)
