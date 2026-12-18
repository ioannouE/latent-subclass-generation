"""Recompute some R-tables of existing representation results with the configuration each one recorded (its summary.json), after a metric
definition changes (docs/METRICS.md); the other tables are kept. A table already computed at the current git hash is skipped, so a job that
ran out of time can be resubmitted. Runs whose embeddings are gone are skipped and listed at the end (rebuild them with scripts/reembed.py).
    TABLES=r2_khat RUNS="reports/repr_maskcon_new/dinov3_*_256" sbatch slurm/rescore_repr.sh
"""
import argparse
import json
import logging
from pathlib import Path

from eval_representation import score
from lsgen.utils import git_hash, setup_logging

log = logging.getLogger("rescore_repr")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", nargs="+", required=True)
    ap.add_argument("runs", nargs="+", help="result directories <reports_root>/<report_dir>/<encoder>_<crop>")
    args = ap.parse_args()
    setup_logging()
    missing = []
    for run in map(Path, args.runs):
        s = json.loads((run / "summary.json").read_text())
        todo = [t for t in args.tables if s.get("table_git_hash", {}).get(t) != git_hash()]
        if not todo:
            log.info("%s: up to date", run)
            continue
        try:
            score(s["config"] | {"tables": todo, "_config_path": s.get("config_path")}, s["encoder"], run)
        except FileNotFoundError as e:
            log.warning("%s: %s", run, e)
            missing.append(str(run))
    if missing:
        log.warning("%d runs without embeddings, not rescored:\n%s", len(missing), "\n".join(missing))


if __name__ == "__main__":
    main()
