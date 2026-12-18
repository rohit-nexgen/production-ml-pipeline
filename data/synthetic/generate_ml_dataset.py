#!/usr/bin/env python3
"""Generate a SYNTHETIC tabular classification dataset with documented train/validation/test splits
for production-ml-pipeline (PyTorch / JAX training, evaluation, and deployment demo).

Task: predict whether a fictional industrial machine will fail within the next 7 days
(machine_failure_next_7d = 1) from sensor and operating features.

- Fixed seed (default 20261218).
- Stratified 70% train / 15% validation / 15% test split on the label.
- Splits are disjoint by construction (each row_id is assigned to exactly one split).
- Existing files are never overwritten unless --force is passed.

Usage:
    python generate_ml_dataset.py [--out DIR] [--seed 20261218] [--n 10000] [--force]
"""
from pathlib import Path
import argparse, csv, hashlib, json, math, os, random
from collections import Counter

DEFAULT_OUT = str(Path(__file__).resolve().parent)
SEED = 20261218
N = 10000
RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
LABEL = "machine_failure_next_7d"

MACHINE_TYPES = ["CNC Mill", "Hydraulic Press", "Conveyor Drive", "Air Compressor", "Injection Molder", "Packaging Line"]
SITES = ["Site-North", "Site-South", "Site-East", "Site-West"]

FEATURES = [
    # name, type, description, unit
    ("machine_type", "categorical", "Fictional machine class", ""),
    ("site", "categorical", "Fictional plant site", ""),
    ("machine_age_years", "float", "Age of the machine", "years"),
    ("operating_hours_total", "float", "Cumulative operating hours", "hours"),
    ("hours_since_maintenance", "float", "Operating hours since last maintenance", "hours"),
    ("ambient_temp_c", "float", "Ambient temperature near the machine", "degC"),
    ("process_temp_c", "float", "Process temperature", "degC"),
    ("vibration_mm_s", "float", "Vibration velocity (RMS), daily mean", "mm/s"),
    ("rotation_rpm", "float", "Rotational speed, daily mean", "rpm"),
    ("torque_nm", "float", "Torque, daily mean", "Nm"),
    ("pressure_bar", "float", "Hydraulic/pneumatic pressure, daily mean", "bar"),
    ("load_pct", "float", "Average load as percent of rated capacity", "percent"),
    ("error_count_7d", "integer", "Controller error/warning count in the last 7 days", "count"),
    ("sensor_dropout_flag", "integer", "1 if any sensor reading was missing that day", "0/1"),
]
COLUMNS = ["row_id"] + [f[0] for f in FEATURES] + [LABEL, "is_synthetic"]

def sigmoid(x): return 1 / (1 + math.exp(-x))

def generate(seed, n):
    rng = random.Random(seed)
    rows = []
    for i in range(1, n + 1):
        mtype = rng.choices(MACHINE_TYPES, weights=[25, 15, 20, 15, 15, 10])[0]
        site = rng.choice(SITES)
        age = round(min(25, rng.expovariate(1 / 6)), 2)
        hours_total = round(age * rng.uniform(1500, 3500) + rng.uniform(0, 500), 1)
        hsm = round(rng.expovariate(1 / 400), 1)
        ambient = round(rng.gauss(22, 5), 2)
        process = round(ambient + rng.gauss(12, 2.5), 2)
        load = round(min(110, max(10, rng.gauss(65, 15))), 1)
        rpm = round(max(300, rng.gauss(1500, 180) - 2 * load), 1)
        torque = round(max(3, rng.gauss(40, 10) + 0.25 * load), 2)
        vib = round(max(0.1, rng.gauss(2.2, 0.6) + 0.05 * age + 0.0008 * hsm + (0.3 if mtype == "Hydraulic Press" else 0)), 3)
        pressure = round(max(0.5, rng.gauss(6, 1.2) + (2 if mtype == "Hydraulic Press" else 0)), 2)
        errors = min(20, int(rng.expovariate(1 / 0.8) + (1 if vib > 3.5 else 0)))
        dropout = 1 if rng.random() < 0.04 else 0
        # latent failure risk (logit); interactions make it non-linear
        z = (-6.2
             + 0.9 * (vib - 2.2)
             + 0.0022 * hsm
             + 0.07 * age
             + 0.035 * (load - 65)
             + 0.45 * errors
             + 0.06 * max(0, process - 36)
             + 0.000012 * max(0, torque * rpm - 60000)
             + (0.35 if mtype in ("Hydraulic Press", "Injection Molder") else 0)
             + (0.25 if site == "Site-South" else 0)
             + 0.5 * dropout
             + 0.6 * (1 if (vib > 3.5 and hsm > 600) else 0))
        y = 1 if rng.random() < sigmoid(z) else 0
        rows.append({
            "row_id": f"MCH-{i:06d}", "machine_type": mtype, "site": site, "machine_age_years": f"{age:.2f}",
            "operating_hours_total": f"{hours_total:.1f}", "hours_since_maintenance": f"{hsm:.1f}",
            "ambient_temp_c": f"{ambient:.2f}", "process_temp_c": f"{process:.2f}", "vibration_mm_s": f"{vib:.3f}",
            "rotation_rpm": f"{rpm:.1f}", "torque_nm": f"{torque:.2f}", "pressure_bar": f"{pressure:.2f}",
            "load_pct": f"{load:.1f}", "error_count_7d": errors, "sensor_dropout_flag": dropout,
            LABEL: y, "is_synthetic": "true",
        })
    return rows

def stratified_split(rows, seed):
    rng = random.Random(seed + 1000)
    splits = {k: [] for k in RATIOS}
    for label in (0, 1):
        group = [r for r in rows if r[LABEL] == label]
        rng.shuffle(group)
        n = len(group)
        n_train = int(round(n * RATIOS["train"]))
        n_val = int(round(n * RATIOS["validation"]))
        splits["train"] += group[:n_train]
        splits["validation"] += group[n_train:n_train + n_val]
        splits["test"] += group[n_train + n_val:]
    for k in splits:
        splits[k].sort(key=lambda r: r["row_id"])
    return splits

def guard(p, force):
    if os.path.exists(p) and not force:
        raise SystemExit(f"Refusing to overwrite existing file: {p} (use --force)")

def write_csv(p, rows, force, cols=COLUMNS):
    guard(p, force)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def dist(rows):
    c = Counter(r[LABEL] for r in rows)
    return {"rows": len(rows), "label_0": c[0], "label_1": c[1],
            "positive_rate": round(c[1] / len(rows), 4) if rows else None}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = generate(a.seed, a.n)
    splits = stratified_split(rows, a.seed)
    write_csv(os.path.join(a.out, "machine_failure_full.csv"), rows, a.force)
    for k, rs in splits.items():
        write_csv(os.path.join(a.out, f"{k}.csv"), rs, a.force)
    assign = [{"row_id": r["row_id"], "split": k, LABEL: r[LABEL], "is_synthetic": "true"}
              for k, rs in splits.items() for r in rs]
    assign.sort(key=lambda r: r["row_id"])
    write_csv(os.path.join(a.out, "split_assignments.csv"), assign, a.force,
              ["row_id", "split", LABEL, "is_synthetic"])
    # Serving-compatible numeric encoding for api/serving adapters:
    # inputs are numeric vectors (n, n_features); categorical columns are one-hot encoded.
    numeric = [f[0] for f in FEATURES if f[1] != "categorical"]
    enc_names = numeric + [f"machine_type={v}" for v in MACHINE_TYPES] + [f"site={v}" for v in SITES]
    def encode(rs):
        out = []
        for r in rs:
            d = {"row_id": r["row_id"]}
            for c in numeric: d[c] = r[c]
            for v in MACHINE_TYPES: d[f"machine_type={v}"] = 1 if r["machine_type"] == v else 0
            for v in SITES: d[f"site={v}"] = 1 if r["site"] == v else 0
            d[LABEL] = r[LABEL]; d["label_name"] = "positive" if r[LABEL] == 1 else "negative"
            d["is_synthetic"] = "true"
            out.append(d)
        return out
    enc_dir = os.path.join(a.out, "encoded_for_serving"); os.makedirs(enc_dir, exist_ok=True)
    enc_cols = ["row_id"] + enc_names + [LABEL, "label_name", "is_synthetic"]
    for k, rs in splits.items():
        write_csv(os.path.join(enc_dir, f"{k}_encoded.csv"), encode(rs), a.force, enc_cols)
    tr = splits["train"]
    means, stds = [], []
    for c in enc_names:
        xs = [float(r[c]) for r in encode(tr)]
        m = sum(xs) / len(xs)
        sd = (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5
        means.append(round(m, 6)); stds.append(round(sd, 6) if sd > 0 else 1.0)
    contract = {
        "is_synthetic": True,
        "purpose": "Numeric encoding matching production-ml-pipeline/api/serving adapters "
                   "(PyTorch, JAX, NumPy): float feature vectors of shape (n, n_features), single logit per row, "
                   "binary classification.",
        "n_features": len(enc_names),
        "feature_names": enc_names,
        "encoding": {"numeric": "passed through unchanged",
                     "machine_type": "one-hot, columns machine_type=<value> in listed order",
                     "site": "one-hot, columns site=<value> in listed order"},
        "label": {"column": LABEL, "0": "negative", "1": "positive",
                  "note": "matches serving default classes ['negative', 'positive']; positive = failure within 7 days"},
        "suggested_metadata_json": {
            "task": "binary_classification", "classes": ["negative", "positive"], "threshold": 0.5,
            "inputs": {"n_features": len(enc_names), "feature_names": enc_names},
            "preprocessing": {"mean": means, "std": stds,
                              "note": "population mean/std computed on train_encoded.csv only; one-hot columns are "
                                      "included. Zero std would be replaced by 1.0."}},
        "request_example_note": "POST features must be JSON numbers in feature_names order (strings/bools are rejected).",
    }
    p = os.path.join(enc_dir, "serving_feature_contract.json"); guard(p, a.force)
    json.dump(contract, open(p, "w"), indent=2)
    ex = encode(splits["test"])[:3]
    p = os.path.join(enc_dir, "serving_request_examples.json"); guard(p, a.force)
    json.dump({"is_synthetic": True, "feature_names": enc_names,
               "batch_request": {"instances": [[float(r[c]) for c in enc_names] for r in ex]},
               "expected_labels_for_reference": [r["label_name"] for r in ex]}, open(p, "w"), indent=2)
    schema = {"is_synthetic": True, "task": "binary classification", "target": LABEL,
              "target_description": "1 = fictional machine fails within the next 7 days, 0 = no failure",
              "id_column": "row_id",
              "features": [{"name": n, "type": t, "description": d, "unit": u} for n, t, d, u in FEATURES],
              "categorical_values": {"machine_type": MACHINE_TYPES, "site": SITES},
              "leakage_notes": "No feature is derived from the label. Fit scalers/encoders on train.csv only; "
                               "use validation.csv for model selection and threshold tuning; report final metrics on test.csv."}
    p = os.path.join(a.out, "feature_schema.json"); guard(p, a.force)
    json.dump(schema, open(p, "w"), indent=2)
    files = ["machine_failure_full.csv"] + [f"{k}.csv" for k in splits] + ["split_assignments.csv"]
    manifest = {
        "dataset": "production-ml-pipeline synthetic machine failure classification", "is_synthetic": True,
        "seed": a.seed, "split_seed": a.seed + 1000, "total_rows": len(rows),
        "split_method": "stratified on label, random shuffle per class, ratios 70/15/15, largest-remainder-free rounding per class",
        "ratios": RATIOS,
        "full": dist(rows), **{k: dist(v) for k, v in splits.items()},
        "sha256": {f: sha256(os.path.join(a.out, f)) for f in files},
    }
    p = os.path.join(a.out, "split_manifest.json"); guard(p, a.force)
    json.dump(manifest, open(p, "w"), indent=2)
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}, indent=2))

if __name__ == "__main__":
    main()
