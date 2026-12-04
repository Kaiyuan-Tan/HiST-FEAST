"""Shared target selection and HEST dataset checks for training and evaluation."""
from importlib.metadata import version

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

CONTROL_PREFIXES = ("BLANK_", "NegControlCodeword_", "NegControlProbe_")
HMHVG_EXCLUDED_PREFIXES = ("MT", "mt", "RPS", "RPL")
GENE_SELECTION_PROTOCOL = {
    "method": "HMHVG: per-slide HVG union, pooled raw mean/std rank intersection",
    "scope": "training slides only; all expression rows in each selected slide",
    "hvg_n_top_genes": 2000,
    "hvg_flavor": "seurat",
    "hvg_normalize_target_sum": None,  # Scanpy default: median positive spot total.
    "hvg_transform": "normalize_total then log1p (selection copy only)",
    "excluded_prefixes": list(CONTROL_PREFIXES + HMHVG_EXCLUDED_PREFIXES),
    "cutoff": "smallest shared mean/std rank cutoff with at least the requested count",
    "boundary_tie_break": "rank sum, then gene name; final gene order alphabetical",
    "reference": "https://github.com/SichenZhu/Stem/blob/main/dataset_preprocess.ipynb",
}
GENE_SELECTION_PROTOCOLS = {
    "hmhvg": GENE_SELECTION_PROTOCOL,
    "hvg": {
        "method": "HiST HVG: pooled Seurat normalized dispersion",
        "scope": "training slides only; patch-matched spots with positive total counts",
        "hvg_flavor": "seurat",
        "hvg_normalize_target_sum": 10000,
        "hvg_transform": "normalize_total then log1p (selection copy only)",
        "excluded_prefixes": list(CONTROL_PREFIXES),
        "cutoff": "first requested count in descending dispersions_norm order",
        "reference": "https://github.com/wwyi1828/PatchPreprocess/blob/main/core/gene_utils.py",
    },
}


def _hmhvg_rank_intersection(mean_order, std_order, count):
    """Automate Stem's hand-chosen common top-k mean/std cutoff.

    If two genes enter at the boundary together, use rank sum then name to
    keep exactly count genes. Whenever the intersection has exactly count
    genes (as in Stem's PRAD k=241 example), this returns that exact set.
    """
    mean_rank = {gene: rank for rank, gene in enumerate(mean_order, 1)}
    std_rank = {gene: rank for rank, gene in enumerate(std_order, 1)}
    ranked = sorted(mean_rank, key=lambda gene: (
        max(mean_rank[gene], std_rank[gene]),
        mean_rank[gene] + std_rank[gene], gene,
    ))
    selected = ranked[:count]
    cutoff = max(max(mean_rank[g], std_rank[g]) for g in selected)
    return sorted(selected), cutoff


def _raw_mean_m2(matrix):
    """Float64 per-gene mean and centered sum of squares, without densifying CSR."""
    matrix = matrix.astype(np.float64)
    values = matrix.data if sp.issparse(matrix) else np.asarray(matrix)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("HMHVG selection requires finite, nonnegative raw expression counts.")
    if sp.issparse(matrix):
        mean = np.asarray(matrix.mean(axis=0)).ravel()
        squared_sum = np.asarray(matrix.power(2).sum(axis=0)).ravel()
        m2 = np.maximum(squared_sum - matrix.shape[0] * mean ** 2, 0)
    else:
        mean = matrix.mean(axis=0)
        m2 = np.sum((matrix - mean) ** 2, axis=0)
    return mean, m2


def _select_hist_hvg(root, patch_paths, common_genes, count, sc):
    """Rank all patch-matched training spots together, in shared gene order."""
    matrices = []
    for path in patch_paths:
        with h5py.File(path, "r") as patches:
            key = "barcodes" if "barcodes" in patches else "barcode"
            barcodes = patches[key].asstr()[:].reshape(-1)
        slide = ad.read_h5ad(root / "st" / f"{path.stem}.h5ad", backed="r")
        try:
            matched = slide.obs_names.isin(barcodes)
            if not matched.any():
                raise ValueError(f"{path.stem}: no expression spots match patch barcodes.")
            matrix = sp.csr_matrix(slide[:, common_genes].X[matched])
        finally:
            slide.file.close()
        if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
            raise ValueError(f"{path.stem}: HVG selection requires finite, nonnegative counts.")
        positive = np.asarray(matrix.sum(axis=1)).ravel() > 0
        matrices.append(matrix[positive])

    pooled = ad.AnnData(sp.vstack(matrices, format="csr"), var=pd.DataFrame(index=common_genes))
    matrices.clear()
    if pooled.n_obs < 2:
        raise ValueError("HVG selection requires at least two matched spots with positive counts.")
    sc.pp.normalize_total(pooled, target_sum=10000)
    sc.pp.log1p(pooled)
    sc.pp.highly_variable_genes(pooled, n_top_genes=count, flavor="seurat")
    scores = pooled.var["dispersions_norm"].to_numpy(dtype=np.float64)
    # HiST reverses a stable ascending sort and places missing scores last.
    order = np.argsort(np.nan_to_num(scores, nan=-np.inf), kind="mergesort")[::-1]
    print(f"HVG: selected {count} of {pooled.n_vars} shared genes; matched positive "
          f"spots={pooled.n_obs}; training slides={len(patch_paths)}", flush=True)
    return pooled.var_names[order[:count]].tolist()


def select_gene_names(root, count, method="hmhvg"):
    """Select a fixed panel from training slides using Stem HMHVGs or HiST HVGs."""
    if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count <= 0:
        raise ValueError("count must be a positive integer.")
    if method not in GENE_SELECTION_PROTOCOLS:
        raise ValueError(f"Unknown gene selection method {method!r}; expected 'hvg' or 'hmhvg'.")
    # Keep importing data checks/evaluation possible without loading Scanpy.
    try:
        import scanpy as sc
    except ImportError as exc:
        raise ImportError("Gene selection requires Scanpy; install requirements.txt.") from exc
    patch_paths = sorted((root / "patches").glob("*.h5"))
    if not patch_paths:
        raise FileNotFoundError(f"No patch files found in {root / 'patches'}")
    common_genes = None
    for path in patch_paths:
        data = ad.read_h5ad(root / "st" / f"{path.stem}.h5ad", backed="r")
        try:
            if not data.obs_names.is_unique or not data.var_names.is_unique:
                raise ValueError(f"{path.stem}: duplicate barcodes or feature names.")
            names = [g for g in data.var_names if not g.startswith(CONTROL_PREFIXES)]
            available = set(names)
            common_genes = available if common_genes is None else common_genes & available
        finally:
            data.file.close()
    common_genes = sorted(common_genes)
    if len(common_genes) < count:
        raise ValueError(f"Requested {count} genes, but only {len(common_genes)} targets are shared.")
    if method == "hvg":
        return _select_hist_hvg(root, patch_paths, common_genes, count, sc)

    union_hvg = set()
    total_spots = 0
    pooled_mean = np.zeros(len(common_genes), dtype=np.float64)
    pooled_m2 = np.zeros_like(pooled_mean)
    # One slide at a time: do not concatenate the full cohort's expression matrix.
    for path in patch_paths:
        backed = ad.read_h5ad(root / "st" / f"{path.stem}.h5ad", backed="r")
        try:
            data = backed[:, common_genes].to_memory()
        finally:
            backed.file.close()
        if data.n_obs == 0:
            raise ValueError(f"{path.stem}: no expression spots for HMHVG selection.")
        slide_mean, slide_m2 = _raw_mean_m2(data.X)
        # Chan's merge formula gives pooled spot-weighted stats, including zeros.
        new_total = total_spots + data.n_obs
        delta = slide_mean - pooled_mean
        pooled_m2 += slide_m2 + delta ** 2 * (total_spots * data.n_obs / new_total)
        pooled_mean += delta * (data.n_obs / new_total)
        total_spots = new_total

        sc.pp.filter_cells(data, min_genes=1)
        sc.pp.filter_genes(data, min_cells=1)
        if data.n_obs < 2 or data.n_vars < 2:
            raise ValueError(f"{path.stem}: insufficient nonzero spots/genes to calculate HVGs.")
        data.X = data.X.astype(np.float64)
        sc.pp.normalize_total(data, target_sum=None)
        sc.pp.log1p(data)
        sc.pp.highly_variable_genes(
            data, n_top_genes=GENE_SELECTION_PROTOCOL["hvg_n_top_genes"], flavor="seurat",
        )
        union_hvg.update(data.var_names[data.var["highly_variable"]])
        print(f"HMHVG {path.stem}: HVG union={len(union_hvg)}", flush=True)

    candidates = sorted(g for g in union_hvg if not g.startswith(HMHVG_EXCLUDED_PREFIXES))
    if len(candidates) < count:
        raise ValueError(
            f"Requested {count} HMHVGs, but only {len(candidates)} HVG-union candidates "
            "remain after control/mitochondrial/ribosomal filtering. "
            "Reduce --genes; no unranked genes are added as a fallback."
        )
    mean = pd.Series(pooled_mean, index=common_genes).loc[candidates]
    std = pd.Series(np.sqrt(pooled_m2 / (total_spots - 1)), index=common_genes).loc[candidates]
    mean_order = mean.sort_values(ascending=False).index.tolist()
    std_order = std.sort_values(ascending=False).index.tolist()
    selected, cutoff = _hmhvg_rank_intersection(mean_order, std_order, count)
    print(f"HMHVG: selected {len(selected)} from {len(candidates)} candidates; "
          f"shared mean/std top-k={cutoff}; training slides={len(patch_paths)}; "
          f"expression spots={total_spots}; scanpy={version('scanpy')}", flush=True)
    return selected


def check_dataset(dataset):
    for patch_path, gt_path in zip(dataset.path, dataset.gt_path):
        data = ad.read_h5ad(gt_path, backed="r")
        try:
            if not data.obs_names.is_unique or not data.var_names.is_unique:
                raise ValueError(f"{patch_path.stem}: duplicate barcodes or feature names.")
            with h5py.File(patch_path, "r") as handle:
                key = "barcodes" if "barcodes" in handle else "barcode"
                barcodes = handle[key].asstr()[:].reshape(-1)
                coords = handle["coords"][:]
                expected_shape = (len(barcodes), 224, 224, 3)
                if (not len(barcodes) or handle["img"].shape != expected_shape
                        or handle["img"].dtype != np.uint8):
                    raise ValueError(f"{patch_path.stem}: expected nonempty uint8 N x 224 x 224 x 3 images.")
                if len(np.unique(barcodes)) != len(barcodes):
                    raise ValueError(f"{patch_path.stem}: duplicate patch barcodes.")
                if (coords.shape != (len(barcodes), 2) or not np.isfinite(coords).all()):
                    raise ValueError(f"{patch_path.stem}: invalid patch coordinates.")
                if (data.obs_names.get_indexer(barcodes) < 0).any():
                    raise ValueError(f"{patch_path.stem}: unmatched patch barcodes.")
                missing = set(dataset.gene_names).difference(data.var_names)
                if missing:
                    raise ValueError(f"{patch_path.stem}: missing target genes: {sorted(missing)}")
                print(f"{patch_path.stem}: patches={expected_shape}, "
                      f"labels=({len(barcodes)}, {dataset.num_genes})", flush=True)
        finally:
            data.file.close()


def prepare_datasets(root, genes, radius, val_root=None, *, gene_method="hmhvg"):
    from torchvision.transforms import PILToTensor
    from dataloader.HESTDataset import HESTDataset

    # Target selection uses training slides only. Validation uses the same order.
    gene_names = select_gene_names(root, genes, method=gene_method)
    dataset = HESTDataset(root=root, gene_names=gene_names,
                          transform=PILToTensor(), radius=radius)
    val_dataset = None
    if val_root is not None:
        val_dataset = HESTDataset(root=val_root, gene_names=gene_names,
                                  transform=PILToTensor(), radius=radius)
        if not len(val_dataset):
            raise ValueError(f"No validation patch files found in {val_root / 'patches'}")
        overlap = {path.stem for path in dataset.path} & {path.stem for path in val_dataset.path}
        if overlap:
            raise ValueError(f"Train and validation slides overlap: {sorted(overlap)}")
    print("Checking training data:", flush=True)
    check_dataset(dataset)
    if val_dataset is not None:
        print("Checking validation data:", flush=True)
        check_dataset(val_dataset)
    return dataset, val_dataset
