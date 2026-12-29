import numpy as np
import pandas as pd
import torch

from .inference import impute_diffusion
from .masking import build_mask

RATES = (0.05, 0.1, 0.2, 0.3)
MECHANISMS = ("mnar_lod_batch", "mcar")


def aggregate_cluster_errors(squared_errors, masked_cells, sample_ids, cluster_ids):
    row_sse = squared_errors.sum(axis=1)
    row_count = masked_cells.sum(axis=1)
    row_df = pd.DataFrame(
        {
            "Sample_ID": sample_ids,
            "Cluster_ID": cluster_ids,
            "SSE": row_sse,
            "N_Masked": row_count,
        }
    )
    row_df = row_df[row_df["N_Masked"] > 0]
    grouped = row_df.groupby("Cluster_ID", sort=False, as_index=False).agg(
        Sample_ID=("Sample_ID", lambda values: "|".join(pd.unique(values.astype(str)))),
        SSE=("SSE", "sum"),
        N_Masked=("N_Masked", "sum"),
    )
    grouped["RMSE"] = np.sqrt(grouped["SSE"] / grouped["N_Masked"])
    return grouped


def iter_imputations(data, model, device, *, mechanism="mnar_lod_batch", rate=0.3):
    features, meta, n = data
    frame = features.iloc[:n]
    bio = meta.iloc[:n]
    ids = bio["Name"].astype(str).to_numpy()
    unit_ids = bio["cluster_id"].to_numpy()
    seed = model.seed
    batch_ids = bio["batch_id"].to_numpy()
    batch = torch.as_tensor(batch_ids, device=device)
    values32 = frame.to_numpy(dtype=np.float32)
    scaler = model.scaler
    for repeat in range(10):
        masked, records = build_mask(frame, batch_ids, seed, mechanism=mechanism, rate=rate, repeat=repeat)
        torch.manual_seed(seed + repeat * 100003 + 5 * 1009)
        raw = np.where(masked, np.float32(0), values32)
        tensor = torch.as_tensor(scaler.transform(raw), dtype=torch.float32, device=device)
        known = torch.as_tensor(~masked, device=device)
        predicted = impute_diffusion(model.network, tensor, known, batch)
        values = scaler.inverse_transform(predicted.cpu().numpy())
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite predictions for MABAmetab")
        errors = np.where(masked, (values - values32) ** 2, 0.0)
        stats = aggregate_cluster_errors(errors, masked, ids, unit_ids)
        yield repeat, masked, records, values, errors, stats


def pooled_rmse(tab):
    by_unit = tab.groupby("Cluster_ID")[["SSE", "N_Masked"]].sum()
    return np.sqrt(by_unit.SSE / by_unit.N_Masked)


def run(data, model, device, out, *, mechanism, rate):
    features, meta, n = data
    frame = features.iloc[:n]
    bio = meta.iloc[:n]
    ids = bio["Name"].astype(str).to_numpy()
    unit_ids = bio["cluster_id"].to_numpy()
    test = bio["Split"].eq("test").to_numpy()
    details, manifest = [], []
    out.mkdir(parents=True, exist_ok=True)
    samples = iter_imputations(data, model, device, mechanism=mechanism, rate=rate)
    for repeat, masked, records, values, errors, stats in samples:
        manifest.extend(records)
        if repeat == 0:
            filled = frame.mask(masked, values)
            filled.to_csv(out / "imputed.csv", index=False)
            pd.DataFrame(
                {"sample": ids, "cluster": unit_ids, "batch_id": bio["batch_id"].to_numpy()}
            ).to_csv(out / "rows.csv", index=False)
            np.save(out / "missing.npy", masked)
        test_errors = aggregate_cluster_errors(
            errors[test], masked[test], ids[test], unit_ids[test]
        ).set_index("Cluster_ID")
        for column in ("SSE", "N_Masked"):
            stats["Test_" + column] = stats.Cluster_ID.map(test_errors[column]).fillna(0)
        details.append(stats.assign(Method="MABAmetab", Mask_Repeat=repeat))
    tab = pd.concat(details, ignore_index=True)
    tab.to_csv(out / "sample_scores.csv", index=False, float_format="%.8f")
    pd.DataFrame(manifest).to_csv(out / "mask.csv", index=False)
    test = tab.groupby(["Method", "Cluster_ID"])[["Test_SSE", "Test_N_Masked"]].sum()
    test = test.loc[test.Test_N_Masked > 0]
    rmse = np.sqrt(test.Test_SSE / test.Test_N_Masked)
    rmse.groupby(level="Method").agg(["count", "mean", "std"]).to_csv(out / "test_records.csv")
    values = pooled_rmse(tab)
    values.rename("MABAmetab").to_csv(out / "per_id.csv")
    return pd.DataFrame([dict(
        Method="MABAmetab", N_Clusters=len(values), Mean_RMSE=values.mean(),
        Std_RMSE=values.std(ddof=1), Difference_vs_MABAmetab=np.nan,
        Difference_CI_Low=np.nan, Difference_CI_High=np.nan, p_value=np.nan,
        p_value_holm=np.nan, mechanism=mechanism, rate=rate,
    )])
