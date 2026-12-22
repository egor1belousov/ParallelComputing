"""Графики дополнительных экспериментов по данным Fedora."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def save(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=300)
    fig.savefig(out / (name + ".pdf"))
    plt.close(fig)

def main():
    out = Path("extra_graphs")
    out.mkdir(exist_ok=True)
    a = load("extra_accuracy/results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, method, title in zip(axes, ["jacobi", "seidel"], ["Якоби", "Блочный Зейдель III"]):
        for n, marker in zip([400, 800, 1600], ["o", "s", "^"]):
            rows = [r for r in a if r["method"] == method and int(r["n"]) == n]
            rows.sort(key=lambda r: int(r["p"]))
            ax.plot([int(r["p"]) for r in rows], [float(r["speedup"]) for r in rows],
                    marker=marker, label=f"n = {n}")
        ax.axhline(1, color="gray", linestyle="--", linewidth=1)
        ax.set(xticks=[1,8,16,20], xlabel="Число потоков p", ylabel="Ускорение", title=title)
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle("Ускорение до выполнения критерия остановки ($K_{\\mathrm{max}} = 10000$)")
    save(fig, out, "07_accuracy_speedup")
    old = load("results_original/raw_results.csv")
    new = load("extra_stability/raw_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    for ax, method, title in zip(axes, ["jacobi", "seidel"], ["Якоби", "Блочный Зейдель III"]):
        groups = [[float(r["parallel_time_s"])*1000 for r in data
                   if int(r["n"]) == 1600 and int(r["p"]) == p and r["method"] == method]
                  for data in (old,new) for p in (16,20)]
        bp = ax.boxplot(groups, tick_labels=["16, осн.", "20, осн.", "16, повт.", "20, повт."],
                        whis=(0,100), showfliers=False, patch_artist=True)
        for b,c in zip(bp["boxes"], ["#A6CEE3"]*2+["#FDBF6F"]*2):
            b.set_facecolor(c)
        ax.set_yscale("log")
        ax.set(title=title, xlabel="Число потоков и серия", ylabel="Время, мс (лог. шкала)")
        ax.grid(axis="y",alpha=.25)
    fig.suptitle("Сравнение двух серий при n = 1600, $K_{\\mathrm{max}} = 500$")
    save(fig, out, "08_repeat_stability")

if __name__ == "__main__":
    main()
