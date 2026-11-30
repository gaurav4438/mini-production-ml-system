"""Draws reports/figures/architecture.png (system architecture & data flow).
Run: python reports/diagrams/draw_architecture.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "figures" / "architecture.png"
W, H = 7.0, 5.6  # inches == printed size, so 7pt text prints at 7pt

LANES = {  # name: (y0, y1, edge colour, fill, label)
    "train": (4.15, 5.45, "#7FA7CF", "#F3F7FB", "OFFLINE TRAINING  ·  src/"),
    "serve": (1.55, 3.30, "#7DBB93", "#F2F9F4", "SERVING  ·  serving/"),
    "mon":   (0.08, 1.30, "#B39BCB", "#F8F4FB", "MONITORING  ·  monitoring/"),
}


def lane(ax, key):
    y0, y1, ec, fc, lab = LANES[key]
    ax.add_patch(FancyBboxPatch((0.08, y0), W - 0.16, y1 - y0, boxstyle="round,pad=0,rounding_size=0.08",
                                ec=ec, fc=fc, lw=0.9, ls=(0, (4, 2))))
    ax.text(0.2, y1 - 0.12, lab, fontsize=7, color=ec, weight="bold", va="top")


def box(ax, x, y, w, h, title, body="", fc="white", ec="#5F6B7A", tc="#1F2933"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fc, ec=ec, lw=0.9))
    if body:
        ax.text(x, y + h / 2 - 0.08, title, ha="center", va="top", fontsize=7.2, weight="bold", color=tc)
        ax.text(x, y + h / 2 - 0.25, body, ha="center", va="top", fontsize=6.3, color="#3E4C59", linespacing=1.25)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=7, color=tc)
    return (x, y, w, h)


def arrow(ax, a, b, color="#5F6B7A", ls="-", label=None, rad=0.0, lx=0, ly=0.06):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=color, lw=0.9,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))
    if label:
        ax.text((a[0] + b[0]) / 2 + lx, (a[1] + b[1]) / 2 + ly, label, fontsize=6, color=color, ha="center")


def main():
    fig = plt.figure(figsize=(W, H), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    for k in LANES:
        lane(ax, k)

    # ---- training lane
    y = 4.66; h = 0.62; w = 1.22
    xs = [0.80, 2.17, 3.54, 4.91, 6.24]
    t = [
        box(ax, xs[0], y, w, h, "ULB card data", "284,807 tx\n492 fraud (0.17%)"),
        box(ax, xs[1], y, w, h, "data_pipeline.py", "time-cutoff split\nleakage audit"),
        box(ax, xs[2], y, w, h, "Preprocessor", "fit on TRAIN only\nclip · impute · scale"),
        box(ax, xs[3], y, w, h, "train.py", "rule · logistic ·\nLightGBM grid"),
        box(ax, xs[4], y, w - 0.1, h, "evaluate.py", "cost threshold (VAL)\none-shot TEST"),
    ]
    for a, b in zip(t, t[1:]):
        arrow(ax, (a[0] + a[2] / 2, y), (b[0] - b[2] / 2, y))

    # ---- artifacts (between lanes)
    art = box(ax, 4.2, 3.72, 3.9, 0.52, "artifacts/",
              "preprocessor.joblib · model.joblib · fallback_rule.json\nmodel_card.json · reference_profile.json",
              fc="#FFF6E5", ec="#C9A24A")
    arrow(ax, (xs[2], y - h / 2), (3.3, 3.72 + 0.26), ls="--")
    arrow(ax, (xs[4] - 0.2, y - h / 2), (5.7, 3.72 + 0.26), ls="--")

    # ---- serving lane
    box(ax, 0.72, 2.72, 1.1, 0.42, "Payment /\nauth service")
    box(ax, 0.72, 1.98, 1.1, 0.42, "Daily\ntransaction files")
    api = box(ax, 2.55, 2.72, 1.75, 0.66, "FastAPI  app.py",
              "/health · /metadata\n/predict · /predict/batch\nPydantic → structured 422")
    cli = box(ax, 2.55, 1.98, 1.75, 0.6, "predict_batch.py", "chunked CSV · REJECTED rows\nlogs · exit codes 0/2/3")
    svc = box(ax, 4.75, 2.35, 1.7, 0.72, "ModelService",
              "artifacts loaded once\ncompiled NumPy preprocessing\nLightGBM booster", fc="#E6F4EA", ec="#2E7D4F")
    fb = box(ax, 6.35, 2.35, 0.9, 0.72, "Fallback rule", "V17 < −2.73\nused if model\nload/score fails",
             fc="#FDECEA", ec="#B3261E", tc="#8C1D18")
    arrow(ax, (1.27, 2.72), (api[0] - api[2] / 2, 2.72), label="JSON")
    arrow(ax, (1.27, 1.98), (cli[0] - cli[2] / 2, 1.98), label="CSV")
    arrow(ax, (api[0] + api[2] / 2, 2.62), (svc[0] - svc[2] / 2, 2.48))
    arrow(ax, (cli[0] + cli[2] / 2, 2.05), (svc[0] - svc[2] / 2, 2.22))
    arrow(ax, (svc[0] + svc[2] / 2, 2.35), (fb[0] - fb[2] / 2, 2.35), color="#B3261E", ls="--")
    arrow(ax, (4.75, 3.72 - 0.26), (4.75, 2.35 + 0.36), label="load at startup", lx=-0.45, ly=-0.03)

    # ---- monitoring lane
    logs = box(ax, 1.7, 0.62, 2.0, 0.6, "logs/predictions.jsonl", "every request: inputs, score,\npath, latency, status code")
    drift = box(ax, 4.75, 0.62, 3.3, 0.86, "drift.py  —  tiered checks",
                "T1 data quality (missing / clipped)  →  page on-call\n"
                "T2 score PSI · alert-rate ratio  →  retrain review\n"
                "T3 feature PSI + KS  →  investigate\n"
                "T4 delayed chargeback labels  →  retrain")
    arrow(ax, (4.3, 2.35 - 0.36), (2.45, 0.62 + 0.3), ls="--", label="request log", lx=0.45, ly=-0.04)
    arrow(ax, (logs[0] + logs[2] / 2, 0.62), (drift[0] - drift[2] / 2, 0.62))
    # retrain loop up the right edge
    c = "#6C3483"
    ax.plot([6.40, 6.86, 6.86, xs[3] + 0.3], [0.62, 0.62, 4.06, 4.06], color=c, lw=0.9, ls="--")
    arrow(ax, (xs[3] + 0.3, 4.06), (xs[3] + 0.3, y - h / 2), color=c, ls="--")
    ax.text(6.76, 1.25, "retrain trigger", rotation=90, fontsize=6, color=c, va="center", ha="center")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT); plt.close(fig)


if __name__ == "__main__":
    main()
