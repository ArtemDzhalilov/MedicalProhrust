from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
root=Path(__file__).resolve().parents[1]
a=pd.read_csv(root/'data/centers.csv')
b=pd.read_csv(root/'data/series.csv')
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(4.5,2.1))
for i,(row,label) in enumerate(zip([a.iloc[-2],a.iloc[-1],b.iloc[-1]],['Свой центр, 3 серии','Другой центр, 3 серии','Другой центр, 2 серии'],strict=True)):
    ax.errorbar(row.auc,i,xerr=[[row.auc-row.lo],[row.hi-row.auc]],fmt='o',ms=5,color='black',capsize=3,lw=1)
    ax.text(.718,i,f'{row.auc:.3f}'.replace('.',','),va='center')
ax.set(yticks=[0,1,2],yticklabels=['Свой центр, 3 серии','Другой центр, 3 серии','Другой центр, 2 серии'],ylim=(2.5,-.5),xlim=(.5,.76),xticks=[.5,.55,.6,.65,.7],xlabel='Средняя AUROC')
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.2f}'.replace('.',',')))
ax.spines[['right','top','left']].set_visible(False)
ax.tick_params(axis='y',length=0)
ax.grid(axis='x',color='.87',lw=.6)
fig.savefig(root/'comparison.pdf',bbox_inches='tight',pad_inches=.05)
