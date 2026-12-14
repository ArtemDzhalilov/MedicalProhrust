"""Generate the manuscript's paired forest plot using only the aggregated table."""
from pathlib import Path
import csv

with Path("data/delta.csv").open() as f:
    data = {r["delta"]:r for r in csv.DictReader(f)}

def at(x, y, obj):
    return r"\put(%.3f,%.3f){%s}" % (x, y, obj)

def lab(x, y, txt, align=""):
    return at(x, y, r"\makebox(0,0)[%s]{%s}" % (align, txt))

def line(x, y, width, height):
    return at(x, y, r"\rule{%.3fmm}{%.3fmm}" % (width, height))

def coord(delta):
    return 125+735*float(delta)

out = [r"\setlength{\unitlength}{1mm}\small\begin{picture}(162,78)"]
out += [line(coord(-.12),12,735*.16,.18),line(coord(0),12,.15,60)]
for tick in [-.12,-.08,-.04,0,.04]:
    x=coord(tick)
    out += [line(x,11,.17,1), lab(x,8.2,("%+.2f"%tick).replace(".",",").replace("-","−") if tick else "0")]
out.append(lab(95,2,"Разность AUROC относительно трёх входов"))
out.append(lab(1,75,"Доступные серии","l"))
for i,(k,name) in enumerate([("TA","T2 и ADC"),("TH","T2 и HBV"),("AH","ADC и HBV"),("T","Только T2"),("A","Только ADC"),("H","Только HBV")]):
    y=67-10*i
    out.append(lab(1,y,name,"l"))
    for m,h in [("L",1.65),("F",-1.65)]:
        row=data[m+k+"-"+m+"TAH"]
        a,b,v=[coord(row[key]) for key in ["low","high","mean"]]
        out.extend([line(a,y+h-.11,b-a,.22),line(a,y+h-1,.17,2),line(b,y+h-1,.17,2)])
        if m=="L":
            out.append(line(v-1.08,y+h-1.08,2.16,2.16))
        else:
            out.extend([line(v-1.45,y+h-.34,2.9,.68),line(v-.34,y+h-1.45,.68,2.9)])
out.append(r"\end{picture}")
Path("plot.tex").write_text("\n".join(out)+"\n")
