"""Диаграмма размаха исходных замеров для n=1600, p=16 и p=20."""
import argparse,csv
from pathlib import Path
from statistics import median, quantiles
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument("--input",default="results_original/raw_results.csv")
p.add_argument("--out-dir",default="results_original/graphs")
args=p.parse_args()
out=Path(args.out_dir);out.mkdir(exist_ok=True,parents=True)
with open(args.input,encoding="utf-8-sig",newline="") as f:
    rows=list(csv.DictReader(f))
fig, axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
for ax,method,label in zip(axes,("jacobi","seidel"),("Якоби","Блочный Зейдель III")):
    groups=[[float(r["parallel_time_s"])*1000 for r in rows if r["method"]==method and int(r["n"])==1600 and int(r["p"])==p] for p in (16,20)]
    ax.boxplot(groups,tick_labels=["16","20"],whis=(0,100),showfliers=False)
    for i, g in enumerate(groups,1):
        for j,v in enumerate(g):
            ax.scatter(i+((j%5)-2)*0.025,v,color="#3A73AE",alpha=.65,s=14)
    ax.set_yscale("log");ax.set_title(label);ax.set_xlabel("Количество потоков p")
    ax.set_ylabel("Время, мс (лог. шкала)");ax.grid(axis="y",alpha=.25)
fig.suptitle("Разброс времени при n = 1600 (12 повторов)")
fig.savefig(out/"06_stability.pdf")
fig.savefig(out/"06_stability.png",dpi=300)
