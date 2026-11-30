"""Empirical latency / throughput profiling + edge-case robustness probe.

Run:  python -m serving.benchmark            # starts its own uvicorn server
      python -m serving.benchmark --url http://localhost:8000   # existing server

Measures
  1. API  /predict   sequential: p50/p95/p99 end-to-end client latency (keep-alive)
  2. API  /predict   under concurrent load (1, 4, 16 client threads): req/s + tail latency
  3. API  /predict/batch with 100 records per call
  4. In-process scoring latency (model only, no HTTP)
  5. Batch CLI throughput (records/sec) at increasing file sizes
  6. Robustness: status code + behaviour for malformed / edge-case payloads
Writes reports/benchmark.json and reports/figures/latency_*.png
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from serving import predict_batch
from serving.model_service import ModelService
from src.config import DATA_DIR, FIG_DIR, RAW_INPUT_FEATURES, REPORT_DIR, ROOT, SEED

UNSEEN = DATA_DIR / "processed" / "unseen_unlabeled.csv"


def pct(a) -> dict:
    a = np.asarray(a)
    return {"n": int(a.size), "mean_ms": round(float(a.mean()), 3),
            "p50_ms": round(float(np.percentile(a, 50)), 3), "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3), "max_ms": round(float(a.max()), 3)}


def payloads(n: int) -> list[dict]:
    df = pd.read_csv(UNSEEN).sample(n, replace=n > 40000, random_state=SEED)
    recs = df[["transaction_id", *RAW_INPUT_FEATURES]].to_dict("records")
    return [{k: (str(v) if k == "transaction_id" else float(v)) for k, v in r.items()} for r in recs]


def start_server(port: int) -> subprocess.Popen:
    env = {**os.environ, "LOG_LEVEL": "WARNING"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "serving.app:app", "--host", "127.0.0.1", "--port", str(port),
         "--workers", "1", "--log-level", "warning", "--no-access-log"],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(100):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.5).status_code == 200:
                return proc
        except httpx.HTTPError:
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("server did not start")


def sequential(url: str, reqs: list[dict]) -> tuple[list[float], list[float], int]:
    lat, server, errors = [], [], 0
    with httpx.Client(base_url=url, timeout=5) as c:
        for p in reqs[:100]:  # warm-up (not recorded)
            c.post("/predict", json=p)
        for p in reqs:
            t0 = time.perf_counter()
            r = c.post("/predict", json=p)
            lat.append((time.perf_counter() - t0) * 1000)
            if r.status_code != 200:
                errors += 1
            else:
                server.append(float(r.headers["x-latency-ms"]))
    return lat, server, errors


def concurrent(url: str, reqs: list[dict], workers: int) -> dict:
    chunks = np.array_split(np.arange(len(reqs)), workers)

    def worker(idx):
        out, err = [], 0
        with httpx.Client(base_url=url, timeout=10) as c:
            for i in idx:
                t0 = time.perf_counter()
                r = c.post("/predict", json=reqs[i])
                out.append((time.perf_counter() - t0) * 1000)
                err += r.status_code != 200
        return out, err

    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(worker, chunks))
    wall = time.perf_counter() - t0
    lat = [x for r in res for x in r[0]]
    errs = sum(r[1] for r in res)
    return {"concurrency": workers, "requests": len(lat), "throughput_rps": round(len(lat) / wall, 1),
            "error_rate": errs / len(lat), **pct(lat)}


def batch_endpoint(url: str, reqs: list[dict], size: int = 100, calls: int = 100) -> dict:
    lat = []
    with httpx.Client(base_url=url, timeout=10) as c:
        for k in range(calls):
            body = {"transactions": reqs[(k * size) % (len(reqs) - size):][:size]}
            t0 = time.perf_counter()
            r = c.post("/predict/batch", json=body)
            assert r.status_code == 200, r.text
            lat.append((time.perf_counter() - t0) * 1000)
    s = pct(lat)
    return {"records_per_call": size, **s, "records_per_s": round(size * 1000 / s["mean_ms"], 1)}


def robustness(url: str, base: dict) -> list[dict]:
    no_v = {k: v for k, v in base.items() if not k.startswith("V")}
    cases = [
        ("valid transaction", base),
        ("3 PCA features + Time missing", {k: v for k, v in base.items() if k not in ("V2", "V7", "V11", "Time")}),
        ("extreme outlier V14 = 1e5", {**base, "V14": 1e5}),
        ("extreme outlier Amount = 999,999", {**base, "Amount": 999_999.0}),
        ("Amount above limit (2e6)", {**base, "Amount": 2e6}),
        ("negative Amount", {**base, "Amount": -10.0}),
        ("Amount missing", {k: v for k, v in base.items() if k != "Amount"}),
        ("string in numeric field", {**base, "V1": "abc"}),
        ("unknown extra field", {**base, "card_number": "4111"}),
        ("all V1..V28 missing", no_v),
        ("empty body", {}),
    ]
    out = []
    with httpx.Client(base_url=url, timeout=5) as c:
        for name, body in cases:
            r = c.post("/predict", json=body)
            j = r.json()
            if r.status_code == 200:
                note = f"score={j['fraud_score']:.4f}, path={j['scoring_path']}" + (
                    f", warnings={j['warnings']}" if j["warnings"] else "")
            else:
                note = "; ".join(f"{'.'.join(map(str, d['loc'][1:])) or 'body'}: {d['msg']}" for d in j["detail"])[:140]
            out.append({"case": name, "status": r.status_code, "behaviour": note})
        raw = '{"transaction_id": "x", "Amount": NaN}'
        r = c.post("/predict", content=raw, headers={"content-type": "application/json"})
        out.append({"case": "NaN literal in JSON", "status": r.status_code, "behaviour": "rejected (allow_inf_nan=False)"})
        r = c.post("/predict", content=b"{broken", headers={"content-type": "application/json"})
        out.append({"case": "malformed JSON", "status": r.status_code, "behaviour": r.json()["error"]})
    return out


def in_process(n: int = 5000) -> dict:
    svc = ModelService.load()
    raw = pd.read_csv(UNSEEN)[RAW_INPUT_FEATURES].to_numpy()
    lat = []
    for i in range(n):
        t0 = time.perf_counter()
        svc.score_array(raw[i:i + 1])
        lat.append((time.perf_counter() - t0) * 1000)
    # Same single rows through the reference sklearn Pipeline + predict_proba, and the booster alone,
    # to quantify what the compiled NumPy path saves.
    df = pd.DataFrame(raw[:300], columns=RAW_INPUT_FEATURES)
    sk, bo = [], []
    X = svc.compiled.transform(raw[:300])[0]
    for i in range(300):
        t0 = time.perf_counter()
        svc.model.predict_proba(svc.preprocessor.transform(df.iloc[[i]]))
        sk.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        svc.model.booster_.predict(X[i:i + 1], num_threads=1)
        bo.append((time.perf_counter() - t0) * 1000)
    sizes = {}
    for size in (100, 1_000, 10_000, 42_721):
        x = raw[:size]
        t0 = time.perf_counter(); svc.score_array(x); dt = time.perf_counter() - t0
        sizes[str(size)] = round(size / dt, 1)
    return {"single_row": pct(lat), "sklearn_pipeline_single_row": pct(sk), "booster_only_single_row": pct(bo),
            "vectorized_records_per_s": sizes}


def batch_cli() -> list[dict]:
    df = pd.read_csv(UNSEEN)
    out = []
    with tempfile.TemporaryDirectory() as td:
        for mult in (1, 10):
            inp = Path(td) / f"in_{mult}.csv"
            big = pd.concat([df] * mult, ignore_index=True)
            big["transaction_id"] = [f"b{i:07d}" for i in range(len(big))]
            big.to_csv(inp, index=False)
            runs = [predict_batch.run(inp, Path(td) / "out.csv") for _ in range(3)]
            best = max(runs, key=lambda r: r["records_per_s_end_to_end"])
            out.append({"rows": best["rows"],
                        "records_per_s_end_to_end": best["records_per_s_end_to_end"],
                        "records_per_s_scoring_only": best["records_per_s_scoring_only"],
                        "elapsed_s": best["elapsed_s_end_to_end"]})
    return out


def plot(seq_lat, conc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), dpi=200)
    a = np.asarray(seq_lat)
    ax = axes[0]
    ax.hist(np.clip(a, 0, np.percentile(a, 99.5)), bins=60, color="#4C78A8")
    for q, c in ((50, "#1B7F5B"), (95, "#E8A33D"), (99, "#B3261E")):
        v = np.percentile(a, q); ax.axvline(v, color=c, ls="--", lw=1)
        ax.text(v, ax.get_ylim()[1] * (0.9 - q / 400), f" p{q}={v:.2f}ms", fontsize=6.5, color=c)
    ax.set_xlabel("End-to-end /predict latency (ms)"); ax.set_ylabel("requests")
    ax.set_title("Sequential requests (n=2,000)", fontsize=9)
    ax = axes[1]
    xs = [str(c["concurrency"]) for c in conc]
    ax.bar(xs, [c["throughput_rps"] for c in conc], color="#1B7F5B")
    for i, c in enumerate(conc):
        ax.text(i, c["throughput_rps"], f"{c['throughput_rps']:.0f} rps\np95 {c['p95_ms']:.1f}ms",
                ha="center", va="bottom", fontsize=6.5)
    ax.set_xlabel("Concurrent client threads"); ax.set_ylabel("requests / second")
    ax.set_title("Throughput under load", fontsize=9)
    ax.set_ylim(0, max(c["throughput_rps"] for c in conc) * 1.3)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(FIG_DIR / "latency_profile.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=None)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    proc = None
    url = args.url
    if url is None:
        proc = start_server(args.port); url = f"http://127.0.0.1:{args.port}"
    try:
        reqs = payloads(max(args.n, 3000))
        seq_lat, srv_lat, seq_err = sequential(url, reqs[: args.n])
        conc = [concurrent(url, reqs, w) for w in (1, 4, 16)]
        bat = batch_endpoint(url, reqs)
        rob = robustness(url, reqs[0])
    finally:
        if proc:
            proc.terminate(); proc.wait(10)
    res = {
        "environment": {"python": platform.python_version(), "cpu_count": os.cpu_count(),
                        "machine": platform.machine(), "platform": platform.platform(terse=True),
                        "server": "uvicorn, 1 worker, HTTP/1.1 keep-alive, client on same host"},
        "api_sequential": {**pct(seq_lat), "error_rate": seq_err / len(seq_lat)},
        "api_server_side": pct(srv_lat),
        "api_concurrency": conc,
        "api_batch_endpoint": bat,
        "in_process": in_process(),
        "batch_cli": batch_cli(),
        "robustness": rob,
    }
    plot(seq_lat, conc)
    (REPORT_DIR / "benchmark.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "robustness"}, indent=2))
    for r in rob:
        print(f"{r['status']}  {r['case']:36s} {r['behaviour']}")


if __name__ == "__main__":
    main()
