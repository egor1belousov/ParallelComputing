import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = {"jacobi": "Якоби", "seidel": "Блочный Зейдель III"}
COLORS = ["#2563a6", "#d57821", "#27846f", "#9854a0", "#b54344"]
MARKERS = ["o", "s", "^", "D", "v"]


def read_results(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    data = {}
    for row in rows:
        key = (row["method"], int(row["n"]), int(row["p"]))
        if key in data:
            raise ValueError(f"Повтор конфигурации: {key}")
        data[key] = row
    return data


def format_axes(ax, threads):
    ax.set_xlabel("Количество потоков p")
    ax.set_xticks(threads)
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_threads(data, sizes, threads, out_dir, field):
    is_time = field == "tp_s"
    is_efficiency = field == "efficiency_percent"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained", sharey=is_time)
    fig.suptitle("Время решения СЛАУ" if is_time else ("Параллельная эффективность" if is_efficiency else "Ускорение параллельных методов"),
                 fontsize=16, fontweight="bold")
    for ax, (method, name) in zip(axes, METHODS.items()):
        for i, n in enumerate(sizes):
            y = [float(data[method, n, p][field]) for p in threads]
            if is_time:
                y = [v * 1000 for v in y]
                low = [1000 * float(data[method, n, p]["tp_min_s"]) for p in threads]
                high = [1000 * float(data[method, n, p]["tp_max_s"]) for p in threads]
                ax.errorbar(threads, y, yerr=[[v-a for v,a in zip(y,low)], [b-v for v,b in zip(y,high)]],
                            fmt="none", ecolor=COLORS[i % len(COLORS)], alpha=0.25, capsize=2, linewidth=0.8)
            ax.plot(threads, y, marker=MARKERS[i % len(MARKERS)], color=COLORS[i % len(COLORS)],
                    linewidth=1.8, markersize=5, label=f"n = {n}")
        format_axes(ax, threads)
        ax.set_title(name)
        if is_time:
            ax.set_yscale("log")
            ax.set_ylabel("Медианное время, мс (лог. шкала)")
        elif is_efficiency:
            ax.set_ylabel("Эффективность, %")
            ax.set_ylim(bottom=0, top=max(105, ax.get_ylim()[1]))
        else:
            ax.axhline(1, color="#666666", linestyle="--", linewidth=1.1,
                       label="Без ускорения (S = 1)")
            ax.set_ylabel("Ускорение Sₚ = T₁ / Tₚ")
            ax.set_ylim(bottom=0)
        ax.legend(fontsize=9, frameon=False, loc="best")
    if is_time:
        fig.supxlabel("Вертикальные отрезки - минимум и максимум по повторам", fontsize=9)
    file = out_dir / ("01_time" if is_time else ("04_efficiency" if is_efficiency else "02_speedup"))
    save_plot(fig, file)
    plt.close(fig)


def plot_accuracy(data, sizes, threads, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    fig.suptitle("Точность и выполнение критерия остановки",
                 fontsize=16, fontweight="bold")
    for ax, (field, title, ylabel) in zip(axes, [
        ("delta", "Разность соседних итераций", "Равномерная норма разности"),
        ("error", "Погрешность численного решения", "Равномерная норма погрешности"),
    ]):
        for i, (method, name) in enumerate(METHODS.items()):
            # Сравнение на одном потоке плюс диапазон для всех p
            center = [float(data[method, n, 1][field]) for n in sizes]
            lower = [min(float(data[method, n, p][field]) for p in threads) for n in sizes]
            upper = [max(float(data[method, n, p][field]) for p in threads) for n in sizes]
            ax.fill_between(sizes, lower, upper, color=COLORS[i], alpha=0.2)
            ax.plot(sizes, center, color=COLORS[i], marker=MARKERS[i],
                    linewidth=1.8, label=f"{name}, p = 1")
        if field == "delta":
            ax.axhline(1e-4, linestyle="--", color="#666666", linewidth=1.1,
                       label="Критерий ε = 10⁻⁴")
        ax.set_yscale("log")
        ax.set_xticks(sizes)
        ax.set_xlabel("Размерность n")
        ax.set_ylabel(ylabel + " (лог. шкала)")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc="best")
    fig.supxlabel("Заливка — диапазон значений при всех исследованных p", fontsize=9)
    save_plot(fig, out_dir / "03_accuracy")
    plt.close(fig)


def save_plot(fig, stem):
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")


def plot_convergence(data, sizes, diag_file, out_dir):
    with open(diag_file, encoding="utf-8-sig", newline="") as file:
        by_n = {int(r["n"]): r for r in csv.DictReader(file)}
    q = [float(by_n[n]["q_jacobi"]) for n in sizes]
    k = [int(by_n[n]["iterations"]) for n in sizes]
    if not all(int(by_n[n]["converged"]) == 1 for n in sizes):
        raise ValueError("Не все дополнительные расчёты достигли критерия; уточните Kmax.")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    fig.suptitle("Сходимость метода Якоби", fontsize=16, fontweight="bold")
    axes[0].plot(sizes, q, marker="o", color=COLORS[0])
    axes[0].axhline(1, linestyle="--", color="#777777", label="q = 1")
    axes[0].set_ylabel("Норма итерационной матрицы q")
    axes[0].legend(frameon=False)
    axes[1].plot(sizes, k, marker="o", color=COLORS[1], label="До выполнения критерия")
    axes[1].axhline(500, linestyle="--", color="#777777", label="Основное ограничение")
    axes[1].set_ylabel("Количество итераций")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_xticks(sizes)
        ax.set_xlabel("Размерность n")
        ax.grid(True, alpha=0.25)
    save_plot(fig, out_dir / "05_convergence")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Графики по итогам вычислительных экспериментов")
    parser.add_argument("--input", default="results.csv")
    parser.add_argument("--out-dir", default="graphs")
    parser.add_argument("--diagnostics", default=None)
    args = parser.parse_args()
    data = read_results(args.input)
    sizes = sorted({key[1] for key in data})
    threads = sorted({key[2] for key in data})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_threads(data, sizes, threads, out_dir, "tp_s")
    plot_threads(data, sizes, threads, out_dir, "speedup")
    plot_accuracy(data, sizes, threads, out_dir)
    plot_threads(data, sizes, threads, out_dir, "efficiency_percent")
    diag_file = Path(args.diagnostics) if args.diagnostics else Path(args.input).with_name("diagnostics.csv")
    plot_convergence(data, sizes, diag_file, out_dir)
    print(f"Готово: 5 графиков (PNG и PDF) в папке {out_dir}")


if __name__ == "__main__":
    main()
