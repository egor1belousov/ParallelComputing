import argparse
import csv
import hashlib
import io
import math
import os
import platform
import random
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

METHODS = ("jacobi", "seidel")
TIMES = ("seq_time_s", "parallel_time_s")
NUMERIC = ("seq_delta", "delta", "seq_error", "error", "seq_residual",
           "residual", "solution_difference", "base_difference",
           "exact_residual", "q_jacobi")


def snapshot(path, env, args, phase):
    lines = [f"\n--- {phase}: {datetime.now().astimezone().isoformat()} ---"]
    if phase == "START":
        lines += [f"Command: {sys.argv!r}", f"Python: {sys.version}",
                  f"Platform: {platform.platform()}",
                  f"CPU affinity: {sorted(os.sched_getaffinity(0))}",
                  f"Executable SHA256: {hashlib.sha256(Path(args.exe).read_bytes()).hexdigest()}",
                  f"OpenMP environment: { {k: v for k, v in env.items() if k.startswith('OMP_')} }",
                  f"Power/load note (user): {args.note}"]
        for cmd in (["lscpu"], ["g++", "--version"], ["cat", "/etc/fedora-release"],
                    ["tuned-adm", "active"], ["powerprofilesctl", "get"], ["free", "-h"]):
            try:
                out = subprocess.run(cmd, text=True, capture_output=True, timeout=10)
                lines += ["$ " + " ".join(cmd), out.stdout.strip(), out.stderr.strip()]
            except (OSError, subprocess.TimeoutExpired) as e:
                lines += ["$ " + " ".join(cmd), str(e)]
    for pattern in ("/sys/class/power_supply/*/type", "/sys/class/power_supply/*/online",
                    "/sys/class/power_supply/*/status",
                    "/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor",
                    "/sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference",
                    "/sys/class/thermal/thermal_zone*/type", "/sys/class/thermal/thermal_zone*/temp"):
        import glob
        for name in sorted(glob.glob(pattern)):
            try:
                lines.append(f"{name}: {Path(name).read_text().strip()}")
            except OSError:
                pass
    lines.append(f"loadavg: {os.getloadavg()}")
    with path.open("a", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def execute(exe, n, p, env, log, order=0, diagnostic=False):
    cmd = [str(exe), "--csv", "--order", str(order)]
    if diagnostic:
        cmd += ["--diagnostic", "--kmax", "10000"]
    proc = subprocess.run(cmd, input=f"{n} {p}\n", text=True, encoding="utf-8",
                          capture_output=True, env=env, timeout=600)
    if proc.stderr.strip():
        with log.open("a", encoding="utf-8") as file:
            file.write(f"\n[n={n}, p={p}, order={order}] {proc.stderr}")
    if proc.returncode:
        raise RuntimeError(f"Ошибка программы n={n}, p={p}: {proc.stderr}")
    if "libgomp: Error" in proc.stderr:
        raise RuntimeError("Ошибка привязки OpenMP; см. environment.txt. "
                           "Не смешивайте режимы; при необходимости повторите с --bind false.")
    return list(csv.DictReader(io.StringIO(proc.stdout)))


def validate(rows, n, p, order):
    if len(rows) != 2 or {r["method"] for r in rows} != set(METHODS):
        raise ValueError(f"Неполный вывод: n={n}, p={p}")
    for r in rows:
        if (int(r["n"]) != n or int(r["p"]) != p or int(r["order"]) != order
                or int(r["build_threads"]) != p or int(r["parallel_threads"]) != p):
            raise ValueError(f"Параметры не совпали: {r}")
        if int(r["block_size"]) != (p if r["method"] == "seidel" else 0):
            raise ValueError("Размер блока не соответствует варианту.")
        if int(r["kmax"]) != 500 or float(r["eps"]) != 1e-4:
            raise ValueError("Изменены основные условия эксперимента.")
        if any(not math.isfinite(float(r[k])) or float(r[k]) <= 0 for k in TIMES):
            raise ValueError("Некорректное время.")
        if any(not math.isfinite(float(r[k])) or float(r[k]) < 0 for k in NUMERIC):
            raise ValueError("Некорректные численные результаты.")
        if float(r["solution_difference"]) > 1e-12:
            raise ValueError("Последовательное и параллельное решения различаются при одинаковом B.")
        if (r["seq_iterations"] != r["iterations"] or r["seq_converged"] != r["converged"]):
            raise ValueError("Разные число итераций или признак остановки.")
        if (r["method"] == "jacobi" or p == 1) and float(r["base_difference"]) > 1e-12:
            raise ValueError("Нарушена контрольная проверка с базовым решением.")
        if int(r["converged"]) != int(float(r["delta"]) <= 1e-4):
            raise ValueError("Некорректный признак сходимости.")
        if not int(r["converged"]) and int(r["iterations"]) != 500:
            raise ValueError("Преждевременная остановка.")
    return rows


def summary(groups):
    output = []
    for (n, p, method), group in sorted(groups.items()):
        baseline = groups[(n, 1, method)]
        base_times = [float(r["seq_time_s"]) for r in baseline]
        seq_times = [float(r["seq_time_s"]) for r in group]
        par_times = [float(r["parallel_time_s"]) for r in group]
        t1, ts, tpar = map(median, (base_times, seq_times, par_times))
        tp_times = base_times if p == 1 else par_times
        tp = median(tp_times)
        speedup = t1 / tp
        first = group[0]
        for r in group:
            for k in (*NUMERIC, "iterations", "converged"):
                if not math.isclose(float(r[k]), float(first[k]), rel_tol=1e-12, abs_tol=1e-15):
                    raise ValueError(f"Нестабильный результат: n={n}, p={p}, {method}, {k}")
        output.append({"n": n, "p": p, "method": method,
                       "block_size": first["block_size"], "repeats": len(group),
                       "t1_s": t1, "tp_s": tp, "tp_min_s": min(tp_times),
                       "tp_max_s": max(tp_times), "seq_same_block_s": ts,
                       "parallel_raw_median_s": tpar, "speedup": speedup,
                       "efficiency_percent": speedup / p * 100,
                       "speedup_same_block": ts / tpar,
                       "paired_ratio_median": median(s / a for s, a in zip(seq_times, par_times)),
                       **{k: first[k] for k in ("iterations", "converged", *NUMERIC)}})
    return output


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Вычислительные эксперименты OpenMP")
    parser.add_argument("--exe", default="./main")
    parser.add_argument("--sizes", nargs="+", type=int, default=[100, 200, 400, 800, 1600])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4, 6, 8, 14, 16, 20])
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--out-dir", default="audit_results")
    parser.add_argument("--seed", type=int, default=502)
    parser.add_argument("--bind", choices=["spread", "close", "false"], default="spread")
    parser.add_argument("--note", default="Не указано пользователем")
    args = parser.parse_args()
    sizes, threads = sorted(set(args.sizes)), sorted(set(args.threads))
    available = len(os.sched_getaffinity(0))
    if args.repeats < 1 or min(sizes) < 1 or min(threads) < 1 or 1 not in threads or max(threads) > available:
        parser.error(f"Недопустимые параметры; доступно {available} логических CPU, p=1 обязателен.")
    exe = Path(args.exe).resolve()
    if not exe.is_file():
        parser.error("Скомпилируйте main.cpp.")
    args.exe = str(exe)
    out = Path(args.out_dir)
    if out.exists():
        parser.error("Каталог уже существует; укажите новое имя, чтобы не потерять результаты.")
    out.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("OMP_") and k != "GOMP_CPU_AFFINITY"}
    env.update(OMP_DYNAMIC="FALSE", OMP_PROC_BIND=args.bind, OMP_THREAD_LIMIT=str(available))
    if args.bind != "false":
        env["OMP_PLACES"] = "threads"

    log = out / "environment.txt"
    snapshot(log, env, args, "START")
    configs = [(n, p) for n in sizes for p in threads]
    rng = random.Random(args.seed)
    groups = defaultdict(list)
    # Отдельный прогрев для каждой конфигурации, порядок перемешан.
    warmup = configs.copy()
    rng.shuffle(warmup)
    for i, (n, p) in enumerate(warmup):
        validate(execute(exe, n, p, env, log, i % 4), n, p, i % 4)
        print(f"Прогрев {i+1}/{len(warmup)}: n={n}, p={p}", flush=True)

    raw = out / "raw_results.csv"
    with raw.open("w", encoding="utf-8", newline="") as file:
        writer = None
        for repeat in range(1, args.repeats + 1):
            order_configs = configs.copy()
            rng.shuffle(order_configs)
            for i, (n, p) in enumerate(order_configs):
                # Сдвиг первой реализации меняется в каждом повторе.
                order = (repeat - 1 + configs.index((n, p))) % 4
                rows = validate(execute(exe, n, p, env, log, order), n, p, order)
                for r in rows:
                    row = {"repeat": repeat, "position": i + 1, **r}
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    groups[(n, p, r["method"])].append(r)
                file.flush()
                print(f"Повтор {repeat}/{args.repeats}, {i+1}/{len(configs)}: n={n}, p={p}", flush=True)
            snapshot(log, env, args, f"ROUND {repeat}")

    result = summary(groups)
    write_csv(out / "results.csv", result)

    # Дополнительное исследование сходимости, отдельное от основных замеров.
    diagnostics = []
    for n in sorted(set(sizes + [4, 103])):
        rows = execute(exe, n, 1, env, log, diagnostic=True)
        if len(rows) != 1 or int(rows[0]["n"]) != n:
            raise ValueError("Некорректная диагностика Якоби.")
        if not all(math.isfinite(float(value)) for value in rows[0].values()):
            raise ValueError("Некорректные численные результаты диагностики.")
        diagnostics.extend(rows)
    write_csv(out / "diagnostics.csv", diagnostics)
    # Дополнительный тест неполного блока (при наличии 4 CPU).
    p = min(4, available)
    write_csv(out / "check_nondivisible.csv",
              validate(execute(exe, 103, p, env, log), 103, p, 0))

    snapshot(log, env, args, "END")
    print(f"Готово: {len(result)} итоговых строк в {out}.", flush=True)


if __name__ == "__main__":
    main()
