"""Documents the natural covariate shift between day 1 and day 2 of the dataset,
which motivates the tiered monitoring design.

Run:  python -m monitoring.day_shift  -> reports/day_shift.json, reports/figures/day_shift.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIG_DIR, RAW_CSV, REPORT_DIR


def main():
    split = json.loads((REPORT_DIR / "split_summary.json").read_text())["splits"]
    d = pd.read_csv(RAW_CSV, usecols=["Time", "V1", "V3", "V14", "Class"])
    d["hour"] = (d["Time"] // 3600).astype(int)
    g = d.groupby("hour").agg(V1=("V1", "mean"), V3=("V3", "mean"), V14=("V14", "mean"), n=("V1", "size"))
    day1, day2 = d[d["hour"] < 24], d[d["hour"] >= 24]
    # Evidence that Time=0 is close to midnight: transaction volume per hour-of-day.
    hod = (d["Time"] % 86_400 // 3600).astype(int).value_counts().sort_index()
    out = {"hour_of_day_volume": hod.to_dict(),
           "night_share_01_07": round(float(hod.loc[1:6].sum() / hod.sum()), 4),
           "day1_mean": day1[["V1", "V3", "V14"]].mean().round(3).to_dict(),
           "day2_mean": day2[["V1", "V3", "V14"]].mean().round(3).to_dict(),
           "hourly": g.round(3).reset_index().to_dict("records")}
    (REPORT_DIR / "day_shift.json").write_text(json.dumps(out, indent=2))

    fig, ax = plt.subplots(figsize=(6.6, 2.5), dpi=220)
    for col, c in (("V1", "#4C78A8"), ("V3", "#E8A33D"), ("V14", "#1B7F5B")):
        ax.plot(g.index + 0.5, g[col], color=c, lw=1.5, label=f"{col} hourly mean")
    t1, t2 = split["val"]["time_start_h"], split["test"]["time_start_h"]
    ax.axvspan(0, t1, color="#4C78A8", alpha=0.06); ax.axvspan(t1, t2, color="#E8A33D", alpha=0.10)
    ax.axvspan(t2, 48, color="#B3261E", alpha=0.08)
    ymax = ax.get_ylim()[1]
    for x, lab in ((t1 / 2, "TRAIN"), ((t1 + t2) / 2, "VAL"), ((t2 + 48) / 2, "TEST")):
        ax.text(x, ymax * 0.92, lab, ha="center", fontsize=7, color="#3E4C59", weight="bold")
    ax.axvline(24, color="#5F6B7A", ls="--", lw=0.9)
    ax.text(23.6, ax.get_ylim()[0] * 0.85, "day boundary", fontsize=6.5, color="#5F6B7A", ha="right")
    ax.axhline(0, color="#CBD2D9", lw=0.6)
    ax.set_xlim(0, 48); ax.set_xlabel("Hours since start of dataset"); ax.set_ylabel("feature mean")
    ax.legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(FIG_DIR / "day_shift.png"); plt.close(fig)
    print(json.dumps({k: v for k, v in out.items() if k != "hourly"}, indent=2))


if __name__ == "__main__":
    main()
