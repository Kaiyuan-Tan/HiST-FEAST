"""Regression checks for the two PCC reductions and saved metric names."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluate import METRICS, TestMetrics, compute_gene_metrics, write_results


class EvaluationMetricTests(unittest.TestCase):
    def test_log_errors_and_relative_variance(self):
        scores = compute_gene_metrics([[0, 3], [1, 3]], [[0, 3], [7, 3]], ["MAE", "MSE", "RVD"])
        self.assertEqual(scores, {"MAE": 0.5, "MSE": 1.0, "RVD": 64.0})
        self.assertIsNone(compute_gene_metrics([1, 1], [1, 3], ["RVD"])["RVD"])

    def test_exports_with_only_a_new_gene_metric_registered(self):
        def bias(truth, estimate):
            return np.mean(estimate - truth)

        with patch.dict(METRICS, {"Bias": (bias, "gene_mean")}, clear=True), tempfile.TemporaryDirectory() as folder:
            metrics = TestMetrics(["A", "B"])
            metrics.update("slide", [[3, 4], [3, 6]], [[1, 4], [1, 6]])
            path = Path(folder)
            summary = write_results(path, metrics, {})
            self.assertEqual(summary["spot_metrics"], {"Bias": 1.0})
            with (path / "slide_metrics.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(next(csv.DictReader(f)), {"id": "slide", "patches": "2", "Bias": "1.0"})

    def test_registration_alone_adds_metric_to_computation_and_exports(self):
        def mae(truth, estimate):
            return np.mean(np.abs(truth - estimate))

        truth = np.array([[1, 2], [3, 4]])
        pred = np.array([[1, 4], [3, 8]])
        with patch.dict(METRICS, {"TestMAE": (mae, "flatten")}), tempfile.TemporaryDirectory() as folder:
            self.assertEqual(compute_gene_metrics(truth, pred, ["TestMAE"]), {"TestMAE": 1.5})
            metrics = TestMetrics(["A", "B"])
            metrics.update("slide", pred, truth)
            path = Path(folder)
            summary = write_results(path, metrics, {})
            self.assertEqual(summary["spot_metrics"]["TestMAE"], 1.5)
            self.assertEqual(summary["slide_avg_metrics"]["TestMAE"], 1.5)
            for filename, expected in (("slide_metrics.csv", [1.5]), ("gene_metrics.csv", [0, 3])):
                with (path / filename).open(encoding="utf-8-sig") as f:
                    self.assertEqual([float(row["TestMAE"]) for row in csv.DictReader(f)], expected)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            compute_gene_metrics(truth, pred, ["TestMAE"])

    def test_gene_and_spot_correlation_and_exports(self):
        targets = np.array([[0, 10, 4], [1, 20, 4], [7, 40, 4], [40, 1, 4], [70, 5, 4]])
        preds = np.array([[1, 31, 2], [7, 11, 2], [5, 7, 2], [31, 2, 2], [81, 8, 2]])
        metrics = TestMetrics(["A", "B", "C"])
        slides = (slice(0, 3), slice(3, 5))
        for index, rows in enumerate(slides):
            metrics.update(str(index), preds[rows], targets[rows])
        def reference(rows):
            return [np.corrcoef(np.log2(1 + targets[rows, i]),
                                np.log2(1 + preds[rows, i]))[0, 1] for i in (0, 1)]

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            write_results(path, metrics, {})
            summary = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
            with (path / "gene_metrics.csv").open(encoding="utf-8-sig") as f:
                genes = list(csv.DictReader(f))
            with (path / "slide_metrics.csv").open(encoding="utf-8-sig") as f:
                slide_rows = list(csv.DictReader(f))
        pooled = summary["spot_metrics"]
        self.assertNotIn("PCC", pooled)
        self.assertAlmostEqual(pooled["PCC-spot"], np.corrcoef(targets.ravel(), preds.ravel())[0, 1])
        scores = reference(slice(None))
        self.assertAlmostEqual(pooled["PCC-gene"], np.mean(scores))
        self.assertEqual(summary["valid_gene_metrics"]["PCC-gene"], 2)
        self.assertEqual(compute_gene_metrics(targets, preds, ["PCC-gene"]), {"PCC-gene": pooled["PCC-gene"]})
        self.assertEqual(genes[2]["PCC-gene"], "")
        for row, score in zip(genes, scores):
            self.assertAlmostEqual(float(row["PCC-gene"]), score)
        slide_means = [np.mean(reference(rows)) for rows in slides]
        for row, score in zip(slide_rows, slide_means):
            self.assertAlmostEqual(float(row["PCC-gene"]), score)
            self.assertEqual(row["valid_pcc_genes"], "2")
        self.assertAlmostEqual(summary["slide_avg_metrics"]["PCC-gene"], np.mean(slide_means))

    def test_single_spot_has_no_gene_correlation(self):
        metrics = TestMetrics(["A", "B"])
        metrics.update("slide", [[0, 3]], [[0, 7]])
        summary, _ = metrics.results()
        self.assertAlmostEqual(summary["spot_metrics"]["PCC-spot"], 1)
        self.assertIsNone(summary["spot_metrics"]["PCC-gene"])
        self.assertEqual(summary["valid_gene_metrics"]["PCC-gene"], 0)
