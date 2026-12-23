import csv
def read(name):
    with open('data/'+name+'.csv') as f:
        return {r['method']:r for r in csv.DictReader(f)}
d=read('full')
s=read('stress')
def emit(name,rows):
    with open(name+'.tex','w') as f:
        for label,vs in rows:
            print(label+' & '+' & '.join(f'{float(v):.4f}'.replace('.',',') for v in vs)+r'\\',file=f)
emit('norms',[(label,[d['norm_'+k][col] for col in ['PCNN','RUMC','ZGT','mean','low95','high95']]) for label,k in [('T2','T'),('ADC','A'),('HBV','H'),('Все три','TAH')]])
emit('alpha',[(label,[d[k]['mean'],d[k+'_matched']['mean'],s[k]['mean'],s[k+'_matched']['mean']]) for k,label in [('a0','0'),('a25','0,25'),('a50','0,50'),('a75','0,75'),('a100','1')]])
emit('control',[(label,[d[k]['mean'],d[k+'-vs-a100']['mean'],d[k+'-vs-a100']['low95'],d[k+'-vs-a100']['high95']]) for label,k in [('Единичные длины','a0'),('Общий масштаб','a0_matched'),('Средняя длина серии','mean_series'),('Перестановка в обеих группах','shuffle'),('Только в проверочной группе','shuffle_test')]])
emit('branches',[(v,[d['only_'+k]['mean'],d['personal_'+k]['mean'],d['replace_'+k]['mean'],s['only_'+k]['mean']]) for k,v in zip('TAH',['T2','ADC','HBV'])])
