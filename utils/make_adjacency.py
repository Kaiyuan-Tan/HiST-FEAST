import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

ADJACENCY_MODES = ("unnormalized", "symmetric", "row")
DEFAULT_ADJACENCY = "symmetric"


def normalize_adjacency(A, mode=DEFAULT_ADJACENCY):
    """Normalize a sparse adjacency matrix in float32.

    Supported modes:
    - "unnormalized": keep edge weights as-is (float32)
    - "symmetric": D^{-1/2} A D^{-1/2}
    - "row": D^{-1} A
    """
    if mode not in ADJACENCY_MODES:
        raise ValueError(
            f"Unsupported adjacency mode {mode!r}; expected one of {ADJACENCY_MODES}."
        )
    A = A.tocsr()
    if mode == "unnormalized":
        return A.astype(np.float32, copy=False)

    degree = np.asarray(A.sum(axis=1), dtype=np.float64).ravel()
    if mode == "symmetric":
        inv_sqrt = np.zeros_like(degree)
        np.power(degree, -0.5, out=inv_sqrt, where=degree > 0)
        d_inv_sqrt = sp.diags(inv_sqrt)
        return (d_inv_sqrt @ A @ d_inv_sqrt).astype(np.float32).tocsr()

    inv_degree = np.zeros_like(degree)
    np.divide(1.0, degree, out=inv_degree, where=degree > 0)
    d_inv = sp.diags(inv_degree)
    return (d_inv @ A).astype(np.float32).tocsr()


def make_adjacency(coords, r, normalization="unnormalized"):
    """
    coords: [N,2]，与 patch 顺序一致
    r: 距离阈值，单位与 coords 相同
    normalization: "unnormalized" | "symmetric" | "row"

    返回：包含自连接的稀疏邻接矩阵 [N,N]
    """
    if normalization not in ADJACENCY_MODES:
        raise ValueError(
            f"Unsupported adjacency mode {normalization!r}; expected one of {ADJACENCY_MODES}."
        )

    coords = np.asarray(coords, dtype=np.float64)

    if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) == 0:
        raise ValueError("coords must be [N, 2]")

    if not np.isfinite(coords).all():
        raise ValueError("coords must be limited")

    if not np.isfinite(r) or r <= 0:
        raise ValueError("r must be positive")

    neighbors = NearestNeighbors(radius=r).fit(coords)

    A = neighbors.radius_neighbors_graph(mode="connectivity")

    A = A.maximum(A.T).astype(np.uint8)
    A.setdiag(0)
    A.eliminate_zeros()
    A = A + sp.eye(A.shape[0], dtype=A.dtype, format="csr")

    if normalization != "unnormalized":
        A = normalize_adjacency(A, mode=normalization)

    return A