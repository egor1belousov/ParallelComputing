"""Дополнительные измерения, отдельно от исходного эксперимента."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

from benchmark import snapshot, write_csv


def run(exe, n, p, order, kmax, env):
    proc = subprocess.run([str(exe), "--csv", "--order", str(order),
                           "--kmax", str(kmax)], input=f"{n} {p}\n",
                          capture_output=True, text=True, env=env, check=True,
                          timeout=600)
    if proc.stderr.strip():
        raise RuntimeError(proc.stderr)
    data = list(csv.DictReader(io.StringIO(proc.stdout)))
    if len(data) != 2 or {r["method"] for r in data} != {"jacobi", "seidel"}:
        raise ValueError("Неполный вывод")
    for r in data:
        if (int(r["n"]) != n or int(r["p"]) != p or int(r["kmax"]) != kmax
                or int(r["order"]) != order or int(r["build_threads"]) != p
                or int(r["parallel_threads"]) != p or float(r["eps"]) != 1e-4):
            raise ValueError("Несоответствие параметров")
        if int(r["block_size"]) != (p if r["method"] == "seidel" else 0):
            raise ValueError("Неверный размер блока")
        if (r["seq_iterations"] != r["iterations"]
                or r["seq_converged"] != r["converged"]
                or float(r["solution_difference"]) > 1e-12):
            raise ValueError("Последовательное и параллельное решения различаются")
        for key in ("seq_time_s", "parallel_time_s", "seq_delta", "delta",
                    "seq_error", "error", "residual", "base_difference", "q_jacobi"):
            v = float(r[key])
            if not math.isfinite(v) or v < 0 or (key.endswith("time_s") and v == 0):
                raise ValueError("Некорректное значение " + key)
        if int(r["converged"]) != int(float(r["delta"]) <= 1e-4):
            raise ValueError("Некорректный признак остановки")
        if kmax == 10000 and r["converged"] != "1":
            raise ValueError("Критерий не достигнут; результаты не сопоставимы")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", default="./main")
    parser.add_argument("--sizes", nargs="+", type=int, default=[400, 800, 1600])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 8, 16, 20])
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--kmax", type=int, choices=[500, 10000], default=10000)
    parser.add_argument("--out-dir", default="extra_accuracy")
    parser.add_argument("--bind", choices=["spread", "close", "false"], default="spread")
    parser.add_argument("--wait", choices=["default", "passive", "active"], default="default")
    parser.add_argument("--note", default="Не указано")
    args = parser.parse_args()
    available = len(os.sched_getaffinity(0))
    sizes, threads = sorted(set(args.sizes)), sorted(set(args.threads))
    if min(sizes) < 1 or min(threads) < 1 or max(threads) > available or 1 not in threads or args.repeats < 1:
        parser.error("Неверные параметры или недоступные CPU")
    exe = Path(args.exe).resolve()
    if not exe.is_file():
        parser.error("Скомпилируйте main.cpp")
    args.exe = str(exe)
    out = Path(args.out_dir)
    out.mkdir(exist_ok=False, parents=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith("OMP_") and k not in ("GOMP_CPU_AFFINITY", "GOMP_SPINCOUNT")}
    env.update(OMP_DYNAMIC="FALSE", OMP_PROC_BIND=args.bind, OMP_THREAD_LIMIT=str(available))
    if args.bind != "false":
        env["OMP_PLACES"] = "threads"
    if args.wait != "default":
        env["OMP_WAIT_POLICY"] = args.wait.upper()
    log = out / "environment.txt"
    snapshot(log, env, args, "START")
    with log.open("a", encoding="utf-8") as f:
        f.write("\nSource SHA256: " + hashlib.sha256(Path("main.cpp").read_bytes()).hexdigest() + "\n")
        for command in (["ldd", str(exe)], ["readelf", "-p", ".comment", str(exe)], ["lscpu", "-e=CPU,CORE,SOCKET,MAXMHZ"]):
            result = subprocess.run(command, capture_output=True, text=True)
            f.write("\n$ " + " ".join(command) + "\n" + result.stdout + result.stderr)
    configs = [(n,p) for n in sizes for p in threads]
    rng = random.Random(502)
    warmup = configs.copy()
    rng.shuffle(warmup)
    for i,(n,p) in enumerate(warmup):
        run(exe,n,p,i%4,args.kmax,env)
        print(f"Прогрев {i+1}/{len(warmup)} n={n} p={p}",flush=True)
    groups=defaultdict(list)
    with (out/"raw_results.csv").open("w",encoding="utf-8",newline="") as f:
        writer=None
        for rep in range(1,args.repeats+1):
            order=configs.copy();rng.shuffle(order)
            for pos,(n,p) in enumerate(order,1):
                for r in run(exe,n,p,(rep-1+configs.index((n,p)))%4,args.kmax,env):
                    row={"repeat":rep,"position":pos,**r}
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=row.keys());writer.writeheader()
                    writer.writerow(row);groups[n,p,r["method"]].append(row)
                f.flush()
                print(f"Повтор {rep}/{args.repeats} n={n} p={p}",flush=True)
            snapshot(log, env, args, f"ROUND {rep}")
    summary=[]
    for (n,p,m),rr in sorted(groups.items()):
        seq=[float(r["seq_time_s"]) for r in rr]
        par=[float(r["parallel_time_s"]) for r in rr]
        base=[float(r["seq_time_s"]) for r in groups[n,1,m]]
        selected=base if p==1 else par
        q1,q3=quantiles(selected,n=4,method="inclusive")[::2] if len(selected)>1 else (selected[0],selected[0])
        first=rr[0]
        if any(r[k]!=first[k] for r in rr for k in ("iterations","converged","delta","error","residual")):
            raise ValueError("Численные результаты изменились")
        summary.append({"n":n,"p":p,"method":m,"kmax":args.kmax,"repeats":len(rr),
                        "t1_s":median(base),"tp_s":median(selected),"seq_same_block_s":median(seq),
                        "parallel_raw_median_s":median(par),"min_s":min(selected),"q1_s":q1,
                        "q3_s":q3,"max_s":max(selected),"speedup":median(base)/median(selected),
                        "speedup_same_block":median(seq)/median(par),
                        "paired_ratio_median":median(a/b for a,b in zip(seq,par)),
                        **{k:first[k] for k in ("iterations","converged","delta","error","residual","base_difference")}})
    write_csv(out/"results.csv",summary)
    snapshot(log,env,args,"END")
    print(f"Готово: {out}",flush=True)


if __name__ == "__main__":
    main()
