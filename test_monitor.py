import sqlite3
import unittest
import numpy as np
import pandas as pd
from monitor import evaluate, metrics, prepare, psi, record, synthetic


class MonitorTests(unittest.TestCase):
    def test_chronology_repeated_dates(self):
        data = synthetic()
        extra = data.iloc[[359]].assign(id="repeat")
        train, valid, test = prepare(pd.concat([extra, data]).sample(frac=1, random_state=1))
        self.assertLess(train.day.max(), valid.day.min())
        self.assertLess(valid.day.max(), test.day.min())

    def test_no_test_label_leakage(self):
        data = synthetic()
        first, a = evaluate(data)
        data.loc[480:, "label"] = 1 - data.loc[480:, "label"]
        second, b = evaluate(data)
        self.assertEqual(first["threshold"], second["threshold"])
        np.testing.assert_allclose(a.score, b.score)
        self.assertNotEqual(first["test"]["cost"], second["test"]["cost"])

    def test_metrics_and_drift(self):
        m = metrics([0, 0, 1, 1], np.array([.1, .9, .2, .8]), .5)
        self.assertEqual([m[k] for k in ("tn", "fp", "fn", "tp", "cost")], [1, 1, 1, 1, 6])
        self.assertIsNone(metrics([1], np.array([.6]), .5)["roc_auc"])
        self.assertAlmostEqual(psi(np.arange(100), np.arange(100)), 0)
        self.assertGreater(psi(np.arange(100), np.arange(100) + 90), .2)

    def test_validation(self):
        for change in ({"id": "same"}, {"arrears": -1}, {"utilization": np.nan}, {"label": 2}):
            with self.assertRaises(ValueError):
                prepare(synthetic().assign(**change))

    def test_trace_replay(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        report, traces = evaluate(synthetic())
        run = record(db, report, traces)
        self.assertEqual(record(db, report, traces), run)
        self.assertEqual(db.execute("SELECT COUNT(*) FROM prediction").fetchone()[0], 120)
        self.assertIn("utilization", report["alerts"])
