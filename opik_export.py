"""Export a stored aggregate monitoring report to the configured Opik project."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def export(client, run, report):
    scores = [{"name": key, "value": report["test"][key]}
              for key in ("roc_auc", "average_precision", "brier") if report["test"][key] is not None]
    trace = client.trace(name="risk model evaluation", project_name="risk-model-observability",
                         input={"run": run, "windows": report["windows"], "model": report["model"]},
                         output=report, feedback_scores=scores)
    trace.end()
    client.flush()


if __name__ == "__main__":
    from opik import Opik

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="Run identifier printed by monitor.py")
    parser.add_argument("--db", default="runs.sqlite")
    args = parser.parse_args()
    with closing(sqlite3.connect(Path(args.db).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT report FROM run WHERE id=?", (args.run,)).fetchone()
    if row is None:
        parser.error("Unknown run identifier")
    export(Opik(), args.run, json.loads(row[0]))
