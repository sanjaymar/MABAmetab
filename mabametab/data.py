import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .paths import DATA_ROOT, DATASETS


def split_rows(rows, labels, batches, seed):
    def split(idx, fraction):
        strata = pd.DataFrame({"labels": labels[idx], "batches": batches[idx]})
        return train_test_split(idx, test_size=fraction, stratify=strata, random_state=seed)

    train, rest = split(rows, 0.2)
    valid, test = split(rest, 0.5)
    return train, valid, test


def reference_batch(meta):
    return int(np.bincount(meta["batch_id"]).argmax())


def load_dataset(dataset, seed):
    if dataset not in DATASETS:
        raise ValueError(f"Unsupported inference dataset: {dataset}")
    df = pd.read_csv(DATA_ROOT / dataset / f"{dataset}.csv")
    measurement_groups = df["group"]
    batches = df["batch"].to_numpy()
    _, batch_ids = np.unique(batches, return_inverse=True)
    if dataset == "amide":
        qc = measurement_groups.str.contains("QC", case=False, na=False)
    else:
        qc = measurement_groups.eq("QC")
    split_groups = measurement_groups.mask(qc, "pool").to_numpy()
    partitions = {}
    for suffix, selected in (("", ~qc), ("_pool", qc)):
        rows = np.flatnonzero(selected)
        if len(rows):
            for key, idx in zip(("train", "valid", "test"), split_rows(rows, split_groups, batches, seed)):
                partitions[key + suffix] = idx
    order = np.concatenate(list(partitions.values()))
    split = np.concatenate([np.repeat(key, len(idx)) for key, idx in partitions.items()])
    df = df.iloc[order].reset_index(drop=True)
    meta = pd.DataFrame({
        "Name": df["sample"], "Class": split_groups[order], "Batch": df["batch"],
        "batch_id": batch_ids[order], "Split": split, "replicate_name": "",
        "Order": np.arange(len(df)),
    })
    if "injection_order" in df:
        meta["injection_order"] = df["injection_order"]
    unit_field = "sample"
    if df[unit_field].isna().any():
        raise ValueError(f"Missing {unit_field} in {dataset}")
    meta["cluster_id"] = df[unit_field].astype(str)
    meta["cluster_field"] = unit_field
    features = df.drop(columns=["sample", "group", "batch", "injection_order"],
                       errors="ignore")
    return features, meta, int((~qc).sum())
