#!/usr/bin/env python3
"""Generate a SYNTHETIC churn dataset matching the input contract of the demo serving models
shipped in production-ml-pipeline/api/models (churn-baseline, churn-classifier).

Those models declare:
    inputs.feature_names = ["tenure_months", "monthly_spend", "support_tickets", "usage_trend"]
    inputs.n_features = 4, classes = ["retained", "churned"], threshold = 0.5

Output (under <out>/churn_serving_contract/):
    churn_full.csv, train.csv, validation.csv, test.csv   raw features + label + label_name
    *_standardized.csv                                   same rows, features standardized with TRAIN mean/std
    split_assignments.csv, split_manifest.json, feature_schema.json
Fixed seeds; stratified 70/15/15 split; disjoint splits. Existing files are not overwritten unless --force.

Usage:
    python generate_churn_dataset.py [--out DIR] [--seed 20261218] [--n 6000] [--force]
"""
from pathlib import Path
import argparse, csv, hashlib, json, math, os, random
from collections import Counter

DEFAULT_OUT = str(Path(__file__).resolve().parent)
SEED = 20261218
N = 6000
RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
FEATURES = ["tenure_months", "monthly_spend", "support_tickets", "usage_trend"]
LABEL = "churned"
COLS = ["row_id"] + FEATURES + [LABEL, "label_name", "is_synthetic"]

def sigmoid(x): return 1 / (1 + math.exp(-x))

def generate(seed, n):
    rng = random.Random(seed + 7)
    rows = []
    for i in range(1, n + 1):
        tenure = min(72, int(rng.expovariate(1 / 20)) + 1)                  # months
        spend = round(min(400, max(9.99, rng.lognormvariate(math.log(60), 0.55))), 2)
        tickets = min(12, int(rng.expovariate(1 / 1.3)))
        trend = round(max(-1.0, min(1.0, rng.gauss(0.0, 0.35))), 3)          # relative usage change, last 3 months
        z = (-0.6 - 0.045 * tenure + 0.006 * (spend - 60) + 0.38 * tickets - 2.2 * trend
             + 0.05 * tickets * max(0, 12 - tenure) )
        y = 1 if rng.random() < sigmoid(z) else 0
        rows.append({"row_id": f"CUST-{i:06d}", "tenure_months": tenure, "monthly_spend": f"{spend:.2f}",
                     "support_tickets": tickets, "usage_trend": f"{trend:.3f}", LABEL: y,
                     "label_name": "churned" if y else "retained", "is_synthetic": "true"})
    return rows

def stratified_split(rows, seed):
    rng = random.Random(seed + 1007)
    splits = {k: [] for k in RATIOS}
    for label in (0, 1):
        g = [r for r in rows if r[LABEL] == label]
        rng.shuffle(g)
        n = len(g); n_tr = int(round(n * RATIOS["train"])); n_va = int(round(n * RATIOS["validation"]))
        splits["train"] += g[:n_tr]; splits["validation"] += g[n_tr:n_tr + n_va]; splits["test"] += g[n_tr + n_va:]
    for k in splits: splits[k].sort(key=lambda r: r["row_id"])
    return splits

def guard(p, force):
    if os.path.exists(p) and not force:
        raise SystemExit(f"Refusing to overwrite existing file: {p} (use --force)")

def write_csv(p, rows, cols, force):
    guard(p, force)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

def dist(rows):
    c = Counter(r[LABEL] for r in rows)
    return {"rows": len(rows), "retained_0": c[0], "churned_1": c[1], "churn_rate": round(c[1] / len(rows), 4)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = os.path.join(a.out, "churn_serving_contract")
    os.makedirs(out, exist_ok=True)
    rows = generate(a.seed, a.n)
    sp = stratified_split(rows, a.seed)
    write_csv(os.path.join(out, "churn_full.csv"), rows, COLS, a.force)
    for k, rs in sp.items():
        write_csv(os.path.join(out, f"{k}.csv"), rs, COLS, a.force)
    mean = [sum(float(r[c]) for r in sp["train"]) / len(sp["train"]) for c in FEATURES]
    std = []
    for c, m in zip(FEATURES, mean):
        std.append((sum((float(r[c]) - m) ** 2 for r in sp["train"]) / len(sp["train"])) ** 0.5 or 1.0)
    for k, rs in sp.items():
        std_rows = []
        for r in rs:
            d = {"row_id": r["row_id"]}
            for c, m, s in zip(FEATURES, mean, std):
                d[c] = f"{(float(r[c]) - m) / s:.6f}"
            d[LABEL] = r[LABEL]; d["label_name"] = r["label_name"]; d["is_synthetic"] = "true"
            std_rows.append(d)
        write_csv(os.path.join(out, f"{k}_standardized.csv"), std_rows, COLS, a.force)
    assign = sorted([{"row_id": r["row_id"], "split": k, LABEL: r[LABEL], "is_synthetic": "true"}
                     for k, rs in sp.items() for r in rs], key=lambda r: r["row_id"])
    write_csv(os.path.join(out, "split_assignments.csv"), assign, ["row_id", "split", LABEL, "is_synthetic"], a.force)
    schema = {"is_synthetic": True, "task": "binary_classification", "target": LABEL,
              "classes": {"0": "retained", "1": "churned"},
              "features": [
                  {"name": "tenure_months", "type": "integer", "description": "Months the fictional customer has been subscribed", "unit": "months"},
                  {"name": "monthly_spend", "type": "float", "description": "Average monthly spend", "unit": "USD"},
                  {"name": "support_tickets", "type": "integer", "description": "Support tickets opened in the last 90 days", "unit": "count"},
                  {"name": "usage_trend", "type": "float", "description": "Relative change in product usage over the last 3 months (-1..1)", "unit": "ratio"}],
              "serving_contract": {"n_features": 4, "feature_names": FEATURES, "feature_order": FEATURES,
                                   "classes": ["retained", "churned"],
                                   "source": "production-ml-pipeline/api/models/*/*/metadata.json"},
              "standardization": {"fit_on": "train.csv", "mean": [round(x, 6) for x in mean], "std": [round(x, 6) for x in std],
                                  "note": "The shipped demo models embed their own preprocessing mean/std (from their internal "
                                          "standardized synthetic data), so send RAW feature values to the API; the "
                                          "*_standardized.csv files are for training new models."}}
    p = os.path.join(out, "feature_schema.json"); guard(p, a.force); json.dump(schema, open(p, "w"), indent=2)
    files = ["churn_full.csv"] + [f"{k}.csv" for k in sp] + [f"{k}_standardized.csv" for k in sp] + ["split_assignments.csv"]
    manifest = {"dataset": "production-ml-pipeline synthetic churn (serving-contract compatible)", "is_synthetic": True,
                "seed": a.seed, "split_seed": a.seed + 1007, "total_rows": len(rows),
                "split_method": "stratified on label, 70/15/15", "ratios": RATIOS,
                "full": dist(rows), **{k: dist(v) for k, v in sp.items()},
                "sha256": {f: hashlib.sha256(open(os.path.join(out, f), "rb").read()).hexdigest() for f in files}}
    p = os.path.join(out, "split_manifest.json"); guard(p, a.force); json.dump(manifest, open(p, "w"), indent=2)
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}, indent=2))

if __name__ == "__main__":
    main()
