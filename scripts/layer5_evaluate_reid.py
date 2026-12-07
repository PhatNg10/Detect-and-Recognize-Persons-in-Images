"""Chấm Re-ID trên Market-1501 theo giao thức chuẩn: Rank-k (đường CMC) và mAP.

Chạy (PowerShell, tại thư mục repo):
    $env:PYTHONIOENCODING = "utf-8"
    python scripts/layer5_evaluate_reid.py configs/run_eval_reid.yaml                  (embedder default)
    python scripts/layer5_evaluate_reid.py configs/run_eval_reid_osnet_market.yaml     (OSNet, cùng miền)
    python scripts/layer5_evaluate_reid.py configs/run_eval_reid_osnet_msmt17.yaml     (OSNet, chéo miền)

Giao thức: mỗi ảnh query được so với toàn bộ gallery (bounding_box_test), bỏ ảnh rác (ID -1) và bỏ các ảnh
cùng ID cùng camera với query (vì quá dễ). Query không còn ảnh đúng nào trong gallery thì không tính.
Ghi benchmarks/reid/<tên>.json, .md và cập nhật benchmarks/reid/summary.csv.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # để import được gói src

from src.layer1_data.market1501 import JUNK_ID, read_split  # noqa: E402
from src.layer1_data.widerperson import imread  # noqa: E402
from src.layer4_postprocess.reid import build_embedder  # noqa: E402
from src.utils.paths import BENCHMARK_REID_DIR  # noqa: E402

DOMAIN = {"default": "ImageNet, chưa train Re-ID", "market": "cùng miền", "msmt17": "chéo miền"}


def embed_all(embedder, items, batch: int, label: str):
    feats, ms = [], 0.0
    for i in range(0, len(items), batch):
        crops = [imread(p) for p, _, _ in items[i:i + batch]]
        t0 = time.perf_counter()
        feats.append(embedder.embed(crops))
        ms += (time.perf_counter() - t0) * 1000
        done = min(i + batch, len(items))
        if done % (batch * 20) < batch or done == len(items):
            print(f"[{label}] {done}/{len(items)}", flush=True)
    return np.concatenate(feats), ms / max(len(items), 1)


def cmc_map(q_f, q_pid, q_cam, g_f, g_pid, g_cam, max_rank: int):
    sims = q_f @ g_f.T
    cmc_sum = np.zeros(max_rank)
    aps, n_valid = [], 0
    for i in range(len(q_f)):
        keep = ~((g_pid == q_pid[i]) & (g_cam == q_cam[i]))
        order = np.argsort(-sims[i, keep])
        match = (g_pid[keep][order] == q_pid[i]).astype(np.int32)
        if not match.any():
            continue
        n_valid += 1
        first = int(np.argmax(match))
        if first < max_rank:
            cmc_sum[first:] += 1
        hits = np.cumsum(match)
        aps.append(float((hits / np.arange(1, len(match) + 1))[match == 1].mean()))
    return cmc_sum / max(n_valid, 1), float(np.mean(aps)) if aps else float("nan"), n_valid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_config", type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.run_config.read_text(encoding="utf-8"))
    weights = cfg["osnet_weights"] if cfg["reid_embedder"] == "osnet" else "default"
    name = "default" if weights == "default" else f"osnet_{weights}"

    query = read_split("query")
    gallery = [g for g in read_split("bounding_box_test") if g[1] != JUNK_ID]
    if cfg["max_query"]:
        query = query[: cfg["max_query"]]
    print(f"{name}: {len(query)} query, {len(gallery)} gallery")
    embedder = build_embedder(cfg)
    q_f, q_ms = embed_all(embedder, query, cfg["batch_size"], "query")
    g_f, g_ms = embed_all(embedder, gallery, cfg["batch_size"], "gallery")
    to_arr = lambda items, k: np.array([it[k] for it in items])  # noqa: E731
    cmc, mAP, n_valid = cmc_map(q_f, to_arr(query, 1), to_arr(query, 2),
                                g_f, to_arr(gallery, 1), to_arr(gallery, 2), max(cfg["ranks"]))
    ranks = {f"rank{r}": float(cmc[r - 1]) for r in cfg["ranks"]}
    res = {"name": name, "reid_embedder": cfg["reid_embedder"], "weights": weights, "domain": DOMAIN[weights],
           **ranks, "mAP": mAP, "n_query_valid": n_valid, "n_gallery": len(gallery),
           "ms_per_crop": (q_ms * len(query) + g_ms * len(gallery)) / (len(query) + len(gallery)), "run_config": cfg}
    print(res)

    BENCHMARK_REID_DIR.mkdir(parents=True, exist_ok=True)
    out = BENCHMARK_REID_DIR / f"{name}.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    rank_txt = ", ".join(f"Rank-{r} {ranks[f'rank{r}']:.4f}" for r in cfg["ranks"])
    out.with_suffix(".md").write_text(
        f"# Re-ID: {name}\n\n- Embedder: {cfg['reid_embedder']}, trọng số: {weights} ({DOMAIN[weights]})\n"
        f"- Market-1501: {n_valid} query hợp lệ, {len(gallery)} ảnh gallery\n- {rank_txt}, mAP {mAP:.4f}\n"
        f"- Thời gian trích đặc trưng: {res['ms_per_crop']:.2f} ms/ảnh\n", encoding="utf-8")

    fields = ["name", "reid_embedder", "weights", "domain", *ranks, "mAP", "ms_per_crop"]
    summary = BENCHMARK_REID_DIR / "summary.csv"
    rows = []
    if summary.exists():
        with summary.open(encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["name"] != name]
    rows.append({k: (f"{res[k]:.4f}" if isinstance(res[k], float) else res[k]) for k in fields})
    with summary.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    print(f"Kết quả: {out}")


if __name__ == "__main__":
    main()
