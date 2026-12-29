import numpy as np


def _sample(values, batches, count, seed, mechanism):
    rng = np.random.default_rng(seed)
    if mechanism == "mcar":
        return rng.choice(len(values), size=count, replace=False)
    if mechanism != "mnar_lod_batch":
        raise ValueError(f"Unsupported masking mechanism: {mechanism}")

    feature_lod = np.quantile(values, 0.1)
    feature_scale = np.std(values)
    if feature_scale < 1e-8:
        feature_scale = max(abs(feature_lod), 1.0)
    logits = np.empty(len(values), dtype=float)
    for batch in np.unique(batches):
        rows = batches == batch
        batch_values = values[rows]
        batch_lod, batch_scale = feature_lod, feature_scale
        if len(batch_values) >= 2:
            batch_lod = np.quantile(batch_values, 0.1)
            batch_scale = np.std(batch_values)
            if batch_scale < 1e-8:
                batch_scale = max(abs(batch_lod), feature_scale, 1.0)
        logits[rows] = (batch_lod - batch_values) / batch_scale * 8.0
    sampling_weights = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50))) + 1e-8
    return rng.choice(len(values), size=count, replace=False, p=sampling_weights / sampling_weights.sum())


def build_mask(frame, batches, seed, *, mechanism="mnar_lod_batch", rate=0.3, repeat=0):
    stream = seed + repeat * 100003
    rng = np.random.default_rng(stream)
    width = frame.shape[1]
    columns = rng.choice(width, max(1, int(width * 0.3)), replace=False)
    columns.sort()
    count = max(1, int(len(frame) * rate))
    mask = np.zeros(frame.shape, dtype=bool)
    records = []
    for j in columns:
        col_seed = stream + int(j)
        rows = _sample(frame.iloc[:, j].to_numpy(dtype=float), batches, count, col_seed, mechanism)
        mask[rows, j] = True
        records.append(dict(Mask_Repeat=repeat, Feature_Index=int(j),
                                Feature_Name=str(frame.columns[j]), Seed=col_seed, N_Masked=count))
    return mask, records
