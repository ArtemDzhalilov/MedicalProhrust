import csv
from pathlib import Path
def read(name):
    with open('data/'+name+'.csv') as f:
        return {r['method']:r for r in csv.DictReader(f)}
def emit(name,rows):
    with open(name+'.tex','w') as f:
        for title,values in rows:
            print(title+' & '+' & '.join(f'{float(v):.4f}'.replace('.',',') for v in values)+r'\\',file=f)
d=read('full')
names={'ensemble':'Ансамбль','concat':'Конкатенация','gpa':'GPA','unit':'GPA, единичная длина','gcpa':'GCPA','target_only':'Веса только в цели','fusion_only':'Веса только при слиянии','weighted':'Weighted GCPA','gcpa_norm':'GCPA с длиной','weighted_norm':'Weighted GCPA с длиной'}
emit('full',[(v,[d[k+'_TAH'][c] for c in ('PCNN','RUMC','ZGT','mean')]+[d[k+'_missing']['mean']]) for k,v in names.items()])
emit('missing',[(label,[d[k+'_'+s]['mean'] for k in ('ensemble','gpa','gcpa','weighted','gcpa_norm','weighted_norm')]) for s,label in zip(('TA','TH','AH','T','A','H'),('T2, ADC','T2, HBV','ADC, HBV','T2','ADC','HBV'))])
a=read('adapt')
emit('adapt',[(s,[a[k+s]['mean'] for k in ('local','concat','gcpa','weighted')]) for s in ('5','10','25','50','100','200')])
q=read('stress')
p=read('adc_only')
emit('stress',[(label,[p[s]['mean']]+[q[k+'_'+('TAH' if s=='clean' else s)]['mean'] for k in ('ensemble','gpa','gcpa','weighted')]) for s,label in zip(('clean','noise','blur','lowres','shift','damaged'),('Без искажений','Шум','Размытие','Низкое разрешение','Сдвиг','Среднее с искажениями'))])
