"""Plot loss curves and gradient-norm from a run's log.csv.

Usage: python -m gpt.viz.plot_curves runs/<run_dir>
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def _read(run_dir: Path):
    steps_train, train_loss = [], []
    steps_val, val_loss = [], []
    steps_gn, grad_norm = [], []
    with (run_dir / "log.csv").open() as f:
        for row in csv.DictReader(f):
            step = int(row["step"])
            if row.get("train_loss"):
                steps_train.append(step)
                train_loss.append(float(row["train_loss"]))
            if row.get("val_loss"):
                steps_val.append(step)
                val_loss.append(float(row["val_loss"]))
            if row.get("grad_norm"):
                steps_gn.append(step)
                grad_norm.append(float(row["grad_norm"]))
    return (steps_train, train_loss), (steps_val, val_loss), (steps_gn, grad_norm)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    run_dir = Path(sys.argv[1])
    (st, tl), (sv, vl), (sg, gn) = _read(run_dir)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(st, tl, label="train loss", alpha=0.6, linewidth=1)
    if sv:
        ax.plot(sv, vl, label="val loss", marker="o", linewidth=1.5)
    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(f"loss — {run_dir.name}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "loss.png", dpi=140)
    print(f"wrote {run_dir/'loss.png'}")

    fig2, ax2 = plt.subplots(figsize=(9, 4))
    ax2.plot(sg, gn, linewidth=1)
    ax2.set_yscale("log")
    ax2.set_xlabel("step")
    ax2.set_ylabel("global gradient L2 norm (log)")
    ax2.set_title(f"grad norm — {run_dir.name}")
    ax2.grid(alpha=0.3, which="both")
    fig2.tight_layout()
    fig2.savefig(run_dir / "grad_norm.png", dpi=140)
    print(f"wrote {run_dir/'grad_norm.png'}")


if __name__ == "__main__":
    main()
