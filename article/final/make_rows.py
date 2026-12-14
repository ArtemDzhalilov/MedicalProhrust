from pathlib import Path
import csv

with Path("data/auc.csv").open() as f:
    data = {r["model"]:r for r in csv.DictReader(f)}

def show(r):
    return ("%.3f (%.3f)"%(float(r["mean"]),float(r["sd"]))).replace(".",",")

labels = {"TAH":"Все три","TA":"T2 и ADC","TH":"T2 и HBV","AH":"ADC и HBV","T":"T2","A":"ADC","H":"HBV","all":"Неполные"}
with Path("auc-rows.tex").open("w") as f:
    for key,label in labels.items():
        if key=="all":
            print(r"\midrule",file=f)
        row = ["---" if key=="TAH" and m in "GP" else show(data[m+key]) for m in "DLGFP"]
        print(" & ".join([label]+row)+r"\\",file=f)
