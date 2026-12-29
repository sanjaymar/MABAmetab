import numpy as np
import pandas as pd

from .data import reference_batch
from .inference import correct_batch
from .metrics import calculate_all_metrics

METRICS = ["nMED", "nBE", "knn_purity_group", "graph_connectivity_group"]


def run(data, model, device, out):
    features, meta, n = data
    reference_id = reference_batch(meta)
    parts = [
        correct_batch(model.network, features.iloc[indices].to_numpy(), model.scaler, reference_id, device)
        for indices in meta.groupby("Split", sort=False).indices.values()
    ]
    values = np.vstack(parts)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite batch correction output")
    bio = meta.iloc[:n]
    pd.DataFrame(values[:n], columns=features.columns).to_csv(out / "corrected.csv", index=False)
    pd.DataFrame(dict(
        sample=bio["Name"], batch_id=bio["batch_id"],
        reference=meta.loc[meta["batch_id"] == reference_id, "Batch"].iloc[0],
    )).to_csv(out / "rows.csv", index=False)

    batch_ids = bio["batch_id"].to_numpy()
    _, group_ids = np.unique(bio["Class"].to_numpy(), return_inverse=True)
    scores = calculate_all_metrics(
        pd.DataFrame(values[:n]), pd.DataFrame(values[n:]), batch_ids, group_ids,
    )
    scores["nMED"] = scores["qc_nMED"]
    scores["nBE"] = scores["nBE_batch"]
    return pd.DataFrame([dict(Method="MABAmetab", **scores)])
