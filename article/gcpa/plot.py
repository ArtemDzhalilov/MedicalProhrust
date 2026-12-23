import csv
from pathlib import Path
d={x['method']:x for x in csv.DictReader(open('auc.csv'))}
with open('figure.tex','w') as f:
    def emit(s): print(s,file=f)
    emit(r"""\begin{figure}[htbp]\centering
\setlength{\unitlength}{1mm}\small
\begin{picture}(152,66)
\put(0,60){Пациенты}
\put(48,60){ADC}\put(112,60){HBV}""")
    for j,key in enumerate(['ADC','HBV']):
        base=54+64*j
        emit(r'\multiput(%d,10)(0,2){24}{\line(0,1){1}}'%base)
        emit(r'\put(%d,10){\line(1,0){55}}'%(base-29))
        for t in [-.1,0,.1]:
            label=['$-0{,}10$','0','0,10'][round(t*10)+1]
            emit(r'\put(%d,4){\makebox(0,0){%s}}'%(base+200*t,label))
        for i,n in enumerate([5,10,25,50,100,200]):
            row=d[key+'_raw'+str(n)+'-gcpa']
            l,m,h=[base+200*float(row[k]) for k in ['low_adj6','mean','high_adj6']]
            y=54-7.5*i
            if not j:emit(r'\put(8,%.1f){\makebox(0,0){%d}}'%(y,n))
            emit(r'\put(%.3f,%.1f){\line(1,0){%.3f}}\put(%.3f,%.1f){\circle*{1.8}}'%(l,y,h-l,m,y))
    emit(r"""\end{picture}
\caption{Разность AUROC местной регрессии по 384 признакам и GCPA. Слева от нуля выше оценка переноса, справа --- местной регрессии. Отрезки показывают парные 99,17\%-е интервалы с поправкой на шесть бюджетов в каждой серии.}\label{contrast}
\end{figure}""")
