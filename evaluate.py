"""Evaluate a saved HiST-FEAST checkpoint on held-out HEST slides.

python evaluate.py --root hest_data_splits/mouse/test --checkpoint outputs/train_patch_mouse/best.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from typing import Callable, NamedTuple

import h5py
import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
from torchvision.transforms import PILToTensor
from tqdm.auto import tqdm

from dataloader.HESTDataset import HESTDataset, make_dataloader
from utils.checkpoints import load_checkpoint
from utils.data import check_dataset
from utils.features import extract_uni_features
from utils.load_model import build_model, resolve_device
from utils.paths import ROOT, project_path


def prepare_test_dataset(root, checkpoint):
    settings = checkpoint["settings"]
    dataset = HESTDataset(root=root, gene_names=checkpoint["gene_names"],
                          transform=PILToTensor(), radius=settings["radius"],
                          adjacency=settings["adjacency"])
    if not len(dataset):
        raise ValueError(f"No test patch files found in {root / 'patches'}")
    check_dataset(dataset)
    return dataset


def _r2(true, pred):
    return r2_score(true, pred) if true.size >= 2 else None


def _pearson(true, pred):
    if true.size < 2 or np.all(true == true[0]) or np.all(pred == pred[0]):
        return None
    return pearsonr(true, pred)[0]


def _in_log_space(score):
    def log_score(true, pred):
        if not true.size or (true <= -1).any() or (pred <= -1).any():
            return None
        return score(np.log2(1.0 + true), np.log2(1.0 + pred))
    return log_score


def _mae(true, pred):
    return np.mean(np.abs(pred - true))


def _mse(true, pred):
    return np.mean(np.square(pred - true))


def _rvd(true, pred):
    if np.all(true == true[0]):
        return None
    true_var = np.var(true)
    return ((np.var(pred) - true_var) / true_var) ** 2


class Metric(NamedTuple):
    score: Callable[[np.ndarray, np.ndarray], float | None]
    reduction: str
    description: str = ""
    valid_gene_column: str | None = None


# Register new metrics here. Each scorer takes two vectors of matching length.
METRICS = {
    "R2": Metric(_r2, "flatten", "R2 on flattened raw counts"),
    "PCC-spot": Metric(_pearson, "flatten", "Pearson correlation on flattened raw counts"),
    "PCC-gene": Metric(_in_log_space(_pearson), "gene_mean", "mean of defined per-gene Pearson correlations "
                       "across spots on log2(1+count)", valid_gene_column="valid_pcc_genes"),
    "MAE": Metric(_in_log_space(_mae), "flatten", "mean absolute error on log2(1+count)"),
    "MSE": Metric(_in_log_space(_mse), "flatten", "mean squared error on log2(1+count)"),
    "RVD": Metric(_in_log_space(_rvd), "gene_mean", "mean squared relative variance error across "
                  "genes with nonzero target variance on log2(1+count)"),
}


def validate_gene_metrics(metrics=None):
    requested = list(METRICS if metrics is None else metrics)
    unsupported = sorted(set(requested).difference(METRICS))
    if unsupported:
        raise ValueError(
            f"Unsupported gene-prediction metrics: {unsupported}. "
            f"Supported metrics: {list(METRICS)}"
        )
    return requested


def _registered_metrics(names=None):
    for name in validate_gene_metrics(names):
        yield name, Metric(*METRICS[name])


def _metric_results(true, pred, metrics=None, *, include_gene_rows=False):
    """Compute aggregate scores and retain the per-gene scores used for reporting."""
    true, pred = np.asarray(true), np.asarray(pred)
    if true.shape != pred.shape or true.ndim not in (1, 2):
        raise ValueError("Expected matching vectors or [spots, genes] matrices.")
    if true.ndim == 1:
        true, pred = true[:, None], pred[:, None]
    flat_true, flat_pred = true.ravel(), pred.ravel()
    results, per_gene = {}, {}
    for name, metric in _registered_metrics(metrics):
        if include_gene_rows or metric.reduction == "gene_mean" or metric.valid_gene_column:
            per_gene[name] = [_finite_score(metric.score(t, p)) for t, p in zip(true.T, pred.T)]
        if metric.reduction == "flatten":
            results[name] = _finite_score(metric.score(flat_true, flat_pred))
        elif metric.reduction == "gene_mean":
            valid = [v for v in per_gene[name] if v is not None]
            results[name] = float(np.mean(valid)) if valid else None
        else:
            raise ValueError(f"Unknown reduction {metric.reduction!r} for metric {name!r}.")
    return results, per_gene


def _finite_score(value):
    return float(value) if value is not None and math.isfinite(value) else None


def compute_gene_metrics(true, pred, metrics=None):
    """Evaluate all registered metrics or a requested subset."""
    results, _ = _metric_results(true, pred, metrics)
    return results


def format_metric(value):
    return "undefined" if value is None else f"{value:.6f}"


class TestMetrics:
    """Pooled and per-slide metrics, with an equal-gene-weight spatial correlation."""

    def __init__(self, gene_names):
        self.gene_names = list(gene_names)
        self.count = 0
        self.slides = []
        self.predictions = []
        self.targets = []

    def update(self, sample_id, prediction, target):
        prediction = np.array(prediction, dtype=np.float64, copy=True)
        target = np.array(target, dtype=np.float64, copy=True)
        if (prediction.ndim != 2 or prediction.shape != target.shape
                or prediction.shape[1] != len(self.gene_names) or not len(prediction)):
            raise ValueError("Predictions and targets must share nonempty [N, G] shape.")
        if not np.isfinite(prediction).all() or not np.isfinite(target).all():
            raise ValueError("Predictions and targets must be finite.")
        if (target < 0).any():
            raise ValueError("Targets must be nonnegative raw counts.")
        scores, per_gene = _metric_results(target, prediction)
        row = {"id": sample_id, "patches": len(prediction), **scores}
        for name, metric in _registered_metrics(per_gene):
            if metric.valid_gene_column:
                row[metric.valid_gene_column] = sum(value is not None for value in per_gene[name])
        self.slides.append(row)
        self.predictions.append(prediction)
        self.targets.append(target)
        self.count += len(prediction)

    def results(self):
        if not self.count:
            raise ValueError("No test predictions collected.")
        # Follow HiST: concatenate slides, flatten, then call sklearn/scipy.
        all_predictions = np.vstack(self.predictions)
        all_targets = np.vstack(self.targets)
        spot_metrics, per_gene = _metric_results(all_targets, all_predictions, include_gene_rows=True)
        gene_rows = [{"gene": gene, **{name: values[i] for name, values in per_gene.items()}}
                     for i, gene in enumerate(self.gene_names)]
        slide_avg, slide_std, slide_valid = {}, {}, {}
        for name in spot_metrics:
            values = [row[name] for row in self.slides]
            slide_valid[name] = sum(value is not None for value in values)
            # HiST uses np.mean/np.std rather than dropping NaNs. Represent an
            # undefined aggregate as JSON null and report how many slides are valid.
            defined = slide_valid[name] == len(values)
            slide_avg[name] = float(np.mean(values)) if defined else None
            slide_std[name] = float(np.std(values, ddof=0)) if defined else None
        summary = {
            "slides": len(self.slides), "patches": self.count, "genes": len(self.gene_names),
            "spot_metrics": spot_metrics, "slide_avg_metrics": slide_avg, "slide_std_metrics": slide_std,
            "valid_slide_metrics": slide_valid,
            "valid_gene_metrics": {name: sum(v is not None for v in values) for name, values in per_gene.items()},
            "metric_protocol": "; ".join(f"{name}: {metric.description or metric.reduction}"
                                         for name, metric in _registered_metrics())
                               + "; slide averages weight slides equally",
            "metric_implementation": "sklearn.metrics.r2_score, scipy.stats.pearsonr and NumPy",
            "metric_source": "https://github.com/wwyi1828/HiST/blob/main/tasks/gene_prediction/trainer.py",
            "pcc_gene_source": "https://github.com/SichenZhu/Stem/blob/main/eval.ipynb",
            "undefined_policy": "JSON null / blank CSV; undefined slides propagate to slide mean and std",
        }
        return summary, gene_rows


@torch.no_grad()
def evaluate(model, dataset, device, batch_size, prediction_dir=None):
    model.eval()
    metrics = TestMetrics(dataset.gene_names)
    loader = make_dataloader(dataset, batch_size=1, shuffle=False, num_workers=0)
    if prediction_dir is not None:
        prediction_dir.mkdir(parents=True, exist_ok=True)
    progress = tqdm(loader, desc="Test")
    for index, ((patches, adjacency), labels) in enumerate(progress):
        features = extract_uni_features(model.uni, patches, device, batch_size)
        adjacency = adjacency.coalesce().to(device)
        predictions = model.resnet(model.gcn(features, adjacency)).cpu().numpy()
        targets = labels.numpy()
        sample_id = dataset.path[index].stem
        metrics.update(sample_id, predictions, targets)
        row = metrics.slides[-1]
        progress.set_postfix(slide=sample_id, **{name: format_metric(row[name])
                                                for name in METRICS})
        if prediction_dir is not None:
            with h5py.File(dataset.path[index], "r") as handle:
                key = "barcodes" if "barcodes" in handle else "barcode"
                barcodes = np.asarray(handle[key].asstr()[:].reshape(-1), dtype=str)
            np.savez_compressed(
                prediction_dir / f"{sample_id}.npz", prediction=predictions, target=targets,
                gene_names=np.asarray(dataset.gene_names), barcodes=barcodes,
            )
        del patches, features, adjacency, labels, predictions, targets
    return metrics


def write_results(output_dir, metrics, provenance):
    summary, gene_rows = metrics.results()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps({**provenance, **summary}, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for name, rows, columns in (
        ("slide_metrics.csv", metrics.slides, metrics.slides[0].keys()),
        ("gene_metrics.csv", gene_rows, ["gene", *METRICS]),
    ):
        with (output_dir / name).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Test data containing patches/ and st/")
    parser.add_argument("--checkpoint", required=True, help="Saved best.pt or last.pt")
    parser.add_argument("--output-dir", default="outputs/test")
    parser.add_argument("--uni-batch-size", type=int, help="Override saved UNI batch size; fallback 64")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--check-data", action="store_true", help="Check checkpoint and test metadata only")
    parser.add_argument("--save-predictions", action="store_true", help="Save aligned per-slide prediction/target NPZ files")
    args = parser.parse_args(argv)
    if args.uni_batch_size is not None and args.uni_batch_size <= 0:
        parser.error("--uni-batch-size must be positive")
    root, checkpoint_path = project_path(args.root), project_path(args.checkpoint)
    checkpoint = load_checkpoint(checkpoint_path)
    dataset = prepare_test_dataset(root, checkpoint)
    settings = checkpoint["settings"]
    batch_size = args.uni_batch_size if args.uni_batch_size is not None else settings.get("uni_batch_size", 64)
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("Invalid UNI batch size in checkpoint; pass --uni-batch-size.")
    print(f"Checkpoint epoch={checkpoint.get('epoch')}, genes={dataset.num_genes}, "
          f"test_slides={len(dataset)}, radius={settings['radius']}, "
          f"adjacency={settings['adjacency']}, uni_batch_size={batch_size}", flush=True)
    if args.check_data:
        print("PASS: test data matches checkpoint genes and metadata.")
        return
    weights_path = ROOT / "ckpts" / "pytorch_model.bin"
    if not weights_path.is_file():
        raise FileNotFoundError(f"UNI weights required: {weights_path}")
    device = resolve_device(args.device)
    model = build_model(checkpoint, uni_weights=weights_path, device=device)
    epoch = checkpoint.get("epoch")
    del checkpoint
    output_dir = project_path(args.output_dir)
    metrics = evaluate(model, dataset, device, batch_size,
                       output_dir / "predictions" if args.save_predictions else None)
    summary = write_results(output_dir, metrics, {
        "checkpoint": str(checkpoint_path), "checkpoint_epoch": epoch, "test_root": str(root),
        "gene_names": dataset.gene_names, "test_slides": [path.stem for path in dataset.path],
        "radius": settings["radius"], "device": str(device), "uni_batch_size": batch_size,
        "label_transform": "raw", "adjacency": settings["adjacency"],
    })
    print("Pooled test metrics:")
    for name, value in summary["spot_metrics"].items():
        print(f"  {name}: {format_metric(value)}")
    print("Test slide metrics (unweighted mean +/- std):")
    for name in summary["slide_avg_metrics"]:
        print(f"  {name}: {format_metric(summary['slide_avg_metrics'][name])} +/- "
              f"{format_metric(summary['slide_std_metrics'][name])} "
              f"({summary['valid_slide_metrics'][name]}/{summary['slides']} defined)")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
