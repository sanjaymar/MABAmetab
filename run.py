import argparse
import os
from pathlib import Path

os.environ["LANGUAGE"] = "en"
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import pandas as pd
import torch

from mabametab import correct, impute, pipeline
from mabametab.data import load_dataset
from mabametab.inference import load_model
from mabametab.paths import DATASETS, ROOT, SEEDS, WEIGHTS

TASKS = {
    "correct": (correct.run, correct.METRICS),
    "pipeline": (pipeline.run, ["impute_rmse_masked", *correct.METRICS]),
    "impute": (impute.run, ["Mean_RMSE"]),
}


def evaluate(args, ds, seed, task, folder, data, model):
    run, metrics = TASKS[task]
    folder.mkdir(exist_ok=True, parents=True)
    weights = args.weights / str(seed) / ds
    print(f"{DATASETS[ds]} | {task} | seed {seed} | {args.device} | {weights}", flush=True)
    if task == "impute":
        frame = pd.concat([
            run(data, model, args.device, folder / mech / str(rate), mechanism=mech, rate=rate)
            for mech in args.mechanisms for rate in args.rates
        ], ignore_index=True)
    else:
        frame = run(data, model, args.device, folder)
    frame = frame.assign(dataset=ds, seed=seed)
    if not np.isfinite(frame[metrics].values).all():
        raise ValueError("Nonfinite score")
    frame.to_csv(folder / "summary.csv", index=False)
    labels = [k for k in ("Method", "pipeline", "mechanism", "rate") if k in frame]
    print(frame[labels + metrics].to_string(index=False), flush=True)
    return frame


def main():
    p = argparse.ArgumentParser(description="Run MABAmetab inference on Amide and Bioheart.")
    p.add_argument("task", choices=[*TASKS, "all"])
    p.add_argument("dataset", choices=[*DATASETS, "all"])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--seed", type=int, choices=SEEDS, default=42)
    g.add_argument("--five-seeds", action="store_true")
    p.add_argument("--rates", type=float, nargs="+", choices=impute.RATES, default=[0.3])
    p.add_argument("--mechanisms", nargs="+", choices=impute.MECHANISMS, default=["mnar_lod_batch"])
    p.add_argument("--device", default="cuda:0", help="Inference device (default: cuda:0). Use cpu for CPU inference.")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    a = p.parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA unavailable. Use --device cpu or select an available GPU.")
    if a.task not in ("impute", "all") and (a.rates != [0.3] or a.mechanisms != ["mnar_lod_batch"]):
        p.error("Only standalone imputation supports changing the rate or mechanism")
    if len(set(a.rates)) != len(a.rates) or len(set(a.mechanisms)) != len(a.mechanisms):
        p.error("Repeated conditions")
    tasks = list(TASKS) if a.task == "all" else [a.task]
    datasets = list(DATASETS) if a.dataset == "all" else [a.dataset]
    out = a.out / "model" / ("five_seeds" if a.five_seeds else "single_seed")
    for ds in datasets:
        results = {task: [] for task in tasks}
        for seed in SEEDS if a.five_seeds else [a.seed]:
            data = load_dataset(ds, seed)
            file = a.weights / str(seed) / ds / "mabametab/best_model.pth"
            model = load_model(file, data[0].columns, seed, a.device)
            for task in tasks:
                folder = out / ds / str(seed) / task
                results[task].append(evaluate(a, ds, seed, task, folder, data, model))
        if a.five_seeds:
            for task, frames in results.items():
                table = pd.concat(frames, ignore_index=True)
                table.to_csv(out / ds / f"{task}_by_seed.csv", index=False)
                keys = [k for k in ("dataset", "Method", "pipeline", "mechanism", "rate") if k in table]
                grouped = table.groupby(keys, sort=False)
                if not (grouped.seed.nunique().eq(len(SEEDS)) & grouped.size().eq(len(SEEDS))).all():
                    raise ValueError("Incomplete seed coverage")
                summary = grouped[TASKS[task][1]].agg(["mean", "std"])
                summary.columns = ["_".join(pair) for pair in summary.columns]
                summary.to_csv(out / ds / f"{task}_summary.csv")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
