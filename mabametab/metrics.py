import numpy as np
import pandas as pd
import torch
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    silhouette_score,
)
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

GROUP_PURITY_FIRST_RANK = 2


def compute_mmd_rbf(X, Y):
    X = torch.tensor(X, dtype=torch.float32)
    Y = torch.tensor(Y, dtype=torch.float32)

    def rbf_kernel(A, B, sigma):
        dist_sq = torch.cdist(A, B, p=2).pow(2)
        return torch.exp(-dist_sq / (2 * sigma**2))

    sigma = torch.median(torch.pdist(torch.cat([X, Y])))
    if sigma == 0:
        sigma = 1.0
    k_xx = rbf_kernel(X, X, sigma)
    k_yy = rbf_kernel(Y, Y, sigma)
    k_xy = rbf_kernel(X, Y, sigma)
    m, n = X.size(0), Y.size(0)
    if m < 2 or n < 2:
        return 0.0

    term_xx = (k_xx.sum() - k_xx.diag().sum()) / (m * (m - 1))
    term_yy = (k_yy.sum() - k_yy.diag().sum()) / (n * (n - 1))
    term_xy = k_xy.sum() / (m * n)

    mmd2 = term_xx + term_yy - 2 * term_xy
    return mmd2.item()


def batch_entropy(proba):

    entropies = []
    for batch_proportions in proba:
        entropy = 0
        for p in batch_proportions:
            entropy -= p * np.log(p + 1e-8)
        entropies.append(entropy)
    return np.mean(entropies)


def _compute_integration_metrics(data, labels, k_neighbors):
    metrics = {}
    n_batches = len(np.unique(labels))
    n_neighbors_safe = min(k_neighbors, data.shape[0] - 1)
    metrics["silhouette"] = silhouette_score(data, labels)

    knn = KNeighborsClassifier(n_neighbors=n_neighbors_safe)
    knn.fit(data, labels)

    batch_proportions = knn.predict_proba(data)
    mean_entropy = batch_entropy(batch_proportions)
    metrics["shannon"] = mean_entropy

    max_entropy = np.log(n_batches)
    normalized_batch_entropy = (
        (max_entropy - mean_entropy) / max_entropy if max_entropy > 0 else 0.0
    )
    metrics["nBE"] = normalized_batch_entropy

    preds = knn.predict(data)
    metrics["adjusted_rand_score"] = adjusted_rand_score(labels, preds)
    metrics["adjusted_mutual_info_score"] = adjusted_mutual_info_score(labels, preds)

    return metrics


def _compute_graph_connectivity(data, labels, k_neighbors):

    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or data.shape[0] < 3:
        return np.nan

    n_neighbors_safe = min(k_neighbors, data.shape[0] - 1)
    if n_neighbors_safe < 1:
        return np.nan

    knn = NearestNeighbors(n_neighbors=n_neighbors_safe + 1)
    knn.fit(data)
    graph = knn.kneighbors_graph(data, mode="connectivity")
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph = graph.maximum(graph.T)

    per_label_scores = []
    for label in unique_labels:
        mask = labels == label
        n_label = np.sum(mask)
        if n_label < 2:
            continue
        subgraph = graph[mask][:, mask]
        n_components, component_ids = connected_components(subgraph, directed=False, return_labels=True)
        if n_components == 0:
            continue
        largest_component = np.bincount(component_ids).max()
        per_label_scores.append(largest_component / n_label)

    return float(np.mean(per_label_scores)) if per_label_scores else np.nan


def _compute_knn_label_purity(data, labels, k_neighbors, *, first_rank=GROUP_PURITY_FIRST_RANK):
    if first_rank < 1:
        raise ValueError("Neighbor ranks start at 1")
    last_rank = min(first_rank + k_neighbors - 1, data.shape[0] - 1)
    if last_rank < first_rank:
        return np.nan

    knn = NearestNeighbors(n_neighbors=last_rank).fit(data)
    nonself_neighbors = knn.kneighbors(return_distance=False)
    neighbors_for_purity = nonself_neighbors[:, first_rank - 1:]

    neighbor_groups = labels[neighbors_for_purity]
    purity_per_sample = (neighbor_groups == labels[:, None]).mean(axis=1)
    return float(np.mean(purity_per_sample))


def _compute_biological_conservation_metrics(data, labels, k_neighbors):
    metrics = {}
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return {
            "silhouette_group": np.nan,
            "adjusted_rand_score_group": np.nan,
            "adjusted_mutual_info_score_group": np.nan,
            "knn_purity_group": np.nan,
            "graph_connectivity_group": np.nan,
        }

    metrics["silhouette_group"] = silhouette_score(data, labels)

    n_neighbors_safe = min(k_neighbors, data.shape[0] - 1)
    if n_neighbors_safe >= 1:
        knn = KNeighborsClassifier(n_neighbors=n_neighbors_safe)
        knn.fit(data, labels)
        preds = knn.predict(data)
        metrics["adjusted_rand_score_group"] = adjusted_rand_score(labels, preds)
        metrics["adjusted_mutual_info_score_group"] = adjusted_mutual_info_score(labels, preds)
        metrics["knn_purity_group"] = _compute_knn_label_purity(data, labels, k_neighbors)
        metrics["graph_connectivity_group"] = _compute_graph_connectivity(data, labels, k_neighbors)
    else:
        metrics["adjusted_rand_score_group"] = np.nan
        metrics["adjusted_mutual_info_score_group"] = np.nan
        metrics["knn_purity_group"] = np.nan
        metrics["graph_connectivity_group"] = np.nan

    return metrics


def _compute_mmd_metrics(bio_data, bio_batches):

    if bio_data is None or bio_data.shape[0] < 2:
        return {"batch_mean_MMD": np.nan, "batch_median_MMD": np.nan}
    data_used = bio_data.values if isinstance(bio_data, pd.DataFrame) else bio_data

    unique_batches = np.unique(bio_batches)
    if len(unique_batches) < 2:
        return {"batch_mean_MMD": 0.0, "batch_median_MMD": 0.0}
    data_by_batch = [data_used[bio_batches == b] for b in unique_batches]

    mmd_pairs = []
    for i in range(len(data_by_batch)):
        for j in range(i + 1, len(data_by_batch)):
            X = data_by_batch[i]
            Y = data_by_batch[j]

            if X.shape[0] > 1 and Y.shape[0] > 1:
                mmd_value = compute_mmd_rbf(X, Y)
                mmd_pairs.append(mmd_value)

    if not mmd_pairs:
        return {"batch_mean_MMD": np.nan, "batch_median_MMD": np.nan}

    return {"batch_mean_MMD": np.mean(mmd_pairs), "batch_median_MMD": np.median(mmd_pairs)}


def _compute_rsd_metrics(data):
    if data is None or data.shape[0] < 2:
        return {"median_RSD": np.nan, "pRSD15": np.nan, "pRSD30": np.nan, "rsd_values": None}

    values = data.values if isinstance(data, pd.DataFrame) else data
    mean_vals = np.mean(values, axis=0)
    std_vals = np.std(values, axis=0)
    rsd = np.divide(std_vals, mean_vals, out=np.full_like(mean_vals, np.nan), where=mean_vals != 0)
    rsd_clean = rsd[~np.isnan(rsd)]

    if rsd_clean.size == 0:
        return {"median_RSD": np.nan, "pRSD15": np.nan, "pRSD30": np.nan, "rsd_values": None}

    return {
        "median_RSD": np.median(rsd_clean),
        "pRSD15": np.sum(rsd_clean <= 0.15) / len(rsd_clean),
        "pRSD30": np.sum(rsd_clean <= 0.30) / len(rsd_clean),
        "rsd_values": rsd_clean,
    }


def calculate_all_metrics(bio_data, qc_data, bio_batches, bio_cats, k_neighbors=10):
    metrics = {}
    has_qc = qc_data is not None and not qc_data.empty and qc_data.shape[0] >= 2

    if has_qc:
        pcc = [
            pearsonr(qc_data.iloc[i], qc_data.iloc[j])[0]
            for i in range(len(qc_data))
            for j in range(i + 1, len(qc_data))
        ]
        metrics["qc_aPCC"] = np.mean(pcc) if pcc else np.nan

        qc_dist = np.median(pdist(qc_data, metric="euclidean"))
        bio_dist = np.median(pdist(bio_data, metric="euclidean")) if not bio_data.empty else 1.0
        metrics["qc_nMED"] = qc_dist / bio_dist if bio_dist > 1e-6 else np.nan

        rsd_metrics = _compute_rsd_metrics(qc_data)
        metrics["qc_median_RSD"] = rsd_metrics["median_RSD"]
        metrics["qc_pRSD15"] = rsd_metrics["pRSD15"]
        metrics["qc_pRSD30"] = rsd_metrics["pRSD30"]

    values = bio_data.to_numpy()
    integration = _compute_integration_metrics(values, bio_batches, k_neighbors)
    metrics.update({f"{key}_batch": value for key, value in integration.items()})
    metrics.update(_compute_mmd_metrics(bio_data, bio_batches))
    metrics.update(_compute_biological_conservation_metrics(values, bio_cats, k_neighbors))
    return metrics
