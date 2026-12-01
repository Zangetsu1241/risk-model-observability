# Risk model evaluation and observability

Train a logistic risk model, choose a review threshold, and inspect the errors and feature drift in a later batch. Each run saves a report and one decision trace per held-out observation in SQLite.

## Run

From this directory, use Python 3.14 with a virtual environment.

```bash
python -m pip install -r requirements.txt
python monitor.py --db runs.sqlite
python -m unittest -v
```

Pass `--csv decisions.csv` to supply labeled decisions. Required columns are `id,day,segment,utilization,arrears,label`. IDs must be unique, utilization is in [0,1], arrears is nonnegative, and the label is binary. Use features available on the decision day and labels mature by each training or validation cutoff. The demo assumes immediate outcomes. CSVs with delayed labels require upstream point-in-time construction.

## Experiment

The built-in generator simulates 600 daily decisions with a utilization shift in the final period. The first 60% of distinct dates fit the scaler and classifier. The next 20% select a threshold from 0.01–0.99 minimizing five times false negatives plus false positives. Ties choose the lowest threshold. The final 20% supply the test report. Output includes confusion counts, ROC AUC, average precision, Brier score, and errors by segment.

Population stability index compares held-out features against training deciles with half-count smoothing. A PSI of 0.2 triggers an illustrative alert. Reports and traces are committed together and identical results reuse their run ID. Inspect false positives using SQL.

```sql
SELECT event, day, segment, score FROM prediction
WHERE run = ? AND label = 0 AND decision = 1 ORDER BY score DESC;
```

## What the local run showed

The 360/120/120 split selected a 0.10 threshold. Held-out ROC AUC was 0.798. All 120 decisions crossed the threshold, yielding 54 true positives and 66 false positives. At this operating point the model matched the cost of reviewing everyone. Utilization PSI was 1.917 and arrears PSI was 0.012. The simulation illustrates how a useful ranking can still exhaust review capacity.

Five tests cover chronological boundaries, changed test labels, drift, invalid records, confusion counts, segment-ready traces and replay. This is retrospective batch monitoring on synthetic, fully labeled data.

## Optional Opik export

The upstream notebook uses Opik for a RAG evaluation. The extension scores supervised financial risk decisions and stores the local traces and segment diagnostics. To also export an aggregate run, install `opik`, configure its client for your chosen endpoint, and run `python opik_export.py RUN_ID --db runs.sqlite`. This explicitly sends the report and its metrics to that endpoint. A live Opik upload was outside the local validation.

## Attribution

Original financial-risk implementation and synthetic fixtures for this repository. The design builds on [patchy631/ai-engineering-hub, eval-and-observability](https://github.com/patchy631/ai-engineering-hub/tree/042aeb5067384981eeba6a07fa882f436bb1660d/eval-and-observability). The linked revision contains the original tutorial and its setup. The upstream repository uses the [MIT license](https://github.com/patchy631/ai-engineering-hub/blob/042aeb5067384981eeba6a07fa882f436bb1660d/LICENSE).
