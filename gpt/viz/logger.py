"""Append-only CSV + markdown logger. Zero matplotlib usage — the hot path stays pure numpy."""
import csv
from pathlib import Path
from typing import Any


class RunLogger:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.run_dir / "log.csv"
        self.samples_path = self.run_dir / "samples.md"
        self._csv_writer = None
        self._csv_file = None
        self._fields: list[str] | None = None

    def _ensure_csv(self, fields: list[str]):
        new_file = not self.csv_path.exists()
        self._csv_file = self.csv_path.open("a", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        if new_file:
            self._csv_writer.writerow(fields)
        self._fields = fields

    def log(self, **row: Any):
        if self._csv_writer is None:
            self._ensure_csv(list(row.keys()))
        self._csv_writer.writerow([row.get(f, "") for f in self._fields])
        self._csv_file.flush()

    def log_sample(self, step: int, text: str):
        with self.samples_path.open("a") as f:
            f.write(f"\n---\n## step {step}\n\n{text}\n")

    def close(self):
        if self._csv_file is not None:
            self._csv_file.close()
