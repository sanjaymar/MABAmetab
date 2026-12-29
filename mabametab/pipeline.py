import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .data import reference_batch
from .impute import iter_imputations, pooled_rmse
from .inference import correct_batch
from .metrics import calculate_all_metrics


def attach_meta(feature_df, meta_df):
    out = feature_df.copy()
    out["Class"] = meta_df["Class"].values
    out["Batch"] = meta_df["Batch"].values
    out["Order"] = meta_df["Order"].values
    return out


def evaluate_pipeline_correction(corrected_df, meta_df, corrected_qc_df):
    batch_ids = meta_df["batch_id"].to_numpy()
    group_labels = meta_df["Class"].astype(str).to_numpy()
    scores = calculate_all_metrics(corrected_df, corrected_qc_df, batch_ids, group_labels)
    return {
        "nMED": scores["qc_nMED"],
        "nBE": scores["nBE_batch"],
        "knn_purity_group": scores["knn_purity_group"],
        "graph_connectivity_group": scores["graph_connectivity_group"],
        "nMED_source": "qc_nMED",
        "n_qc_for_nMED": len(corrected_qc_df),
        "n_replicates_for_nMED": 0,
        "mRSD": scores["qc_median_RSD"],
        "pRSD15": scores.get("qc_pRSD15", np.nan),
        "pRSD30": scores.get("qc_pRSD30", np.nan),
        "aPCC": scores["qc_aPCC"],
    }


def run(data, model, device, out):
    features, meta, n = data
    full, bio = features.iloc[:n], meta.iloc[:n]
    reference_id = reference_batch(meta)
    name = "full_mabametab_pipeline"
    folder = out / name
    folder.mkdir(exist_ok=True)
    bio.to_csv(out / "rows.csv", index=False)
    details, manifest, rows = [], [], []
    for repeat, mask, records, values, _, stats in iter_imputations(data, model, device):
        details.append(stats.assign(Mask_Repeat=repeat))
        manifest.extend(records)
        filled = full.mask(mask, values)
        complete = pd.concat([filled, features.iloc[n:]], ignore_index=True) if len(features) > n else filled
        correction_scaler = StandardScaler().fit(complete.copy().to_numpy())
        result = correct_batch(model.network, complete.to_numpy(), correction_scaler, reference_id, device)
        if not np.isfinite(result).all():
            raise ValueError(f"Nonfinite correction output at repeat {repeat}")
        corrected = pd.DataFrame(result[:n], columns=full.columns)
        qc = pd.DataFrame(result[n:], columns=full.columns)
        rows.append(dict(
            Mask_Repeat=repeat, n_masked=int(mask.sum()), impute_rmse_masked=stats.RMSE.mean(),
            **evaluate_pipeline_correction(corrected, bio, qc),
        ))
        if repeat == 0:
            pd.DataFrame(mask, columns=full.columns).to_csv(out / "missing_mask.csv")
            attach_meta(full.mask(mask), bio).to_csv(folder / "simulated_data_with_missing.csv")
            attach_meta(filled, bio).to_csv(folder / "imputed_data.csv")
            attach_meta(corrected, bio).to_csv(folder / "corrected_data.csv")
            if not qc.empty:
                attach_meta(qc, meta.iloc[n:]).to_csv(folder / "corrected_qc_data.csv")
    tab = pd.concat(details, ignore_index=True)
    tab.to_csv(out / "sample_scores.csv", index=False, float_format="%.8f")
    pd.DataFrame(manifest).to_csv(out / "mask.csv", index=False)
    unit_rmse = pooled_rmse(tab)
    unit_rmse.rename("MABAmetab").to_csv(out / "per_id.csv")
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "repeat_scores.csv", index=False)
    metrics = ["nMED", "nBE", "knn_purity_group", "graph_connectivity_group",
               "mRSD", "pRSD15", "pRSD30", "aPCC"]
    return pd.DataFrame([dict(
        pipeline=name, status="ok", error="", n_masks=len(rows),
        impute_rmse_masked=unit_rmse.mean(), impute_rmse_sample_mean=unit_rmse.mean(),
        impute_rmse_sample_std=unit_rmse.std(ddof=1), impute_n_clusters=len(unit_rmse),
        impute_rmse_cellwise=np.sqrt(tab.SSE.sum() / tab.N_Masked.sum()),
        impute_rmse_definition="mean_cluster_rmse_from_pooled_masked_sse",
        correction_reference_batch=reference_id, nMED_source=rows[0]["nMED_source"],
        n_qc_for_nMED=rows[0]["n_qc_for_nMED"],
        n_replicates_for_nMED=rows[0]["n_replicates_for_nMED"],
        **scores[metrics].mean().to_dict(),
    )])
