#!/usr/bin/env python3
"""Validate the SYNTHETIC dataset for production-ml-pipeline (read-only).

Paths are resolved relative to this file, so the check runs from any working
directory and inside a checkout of this repository alone. Uses only the Python
standard library. Exits with status 1 if any check fails.
"""
import csv, hashlib, json, os, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # <project>/data/synthetic
PROJECT = HERE.parent.parent                    # repository root
results = []

def check(name, cond, detail=""):
    results.append((bool(cond), name, detail))

def rd(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def close(a, b, tol):
    return abs(a - b) <= tol

def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def scan_personal_data():
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    phone_re = re.compile(r"\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b")
    hits = []
    for p in HERE.rglob("*"):
        if not p.is_file() or p.suffix == ".pyc" or "__pycache__" in p.parts:
            continue
        t = p.read_text(encoding="utf-8", errors="ignore")
        for e in email_re.findall(t):
            if e.split("@")[1] not in ("example.com", "example.org", "example.net"):
                hits.append((str(p.relative_to(HERE)), e))
        for ph in phone_re.findall(t):
            if "555-01" not in ph:
                hits.append((str(p.relative_to(HERE)), ph))
    check("no non-reserved emails or phone numbers in this project's data files", not hits, f"hits={hits[:5]}")

def finish():
    for ok, name, detail in results:
        print(("PASS" if ok else "FAIL"), "-", name, ("| " + detail) if detail else "")
    passed = sum(ok for ok, *_ in results)
    print(f"\n{passed}/{len(results)} checks passed")
    sys.exit(0 if passed == len(results) else 1)

ML = HERE
full = rd(ML / "machine_failure_full.csv")
sp = {k: rd(ML / f"{k}.csv") for k in ("train", "validation", "test")}
check("ml full rows == 10000", len(full) == 10000, str(len(full)))
check("ml row_id unique in full", len({r["row_id"] for r in full}) == len(full))
ids = {k: {r["row_id"] for r in v} for k, v in sp.items()}
check("ml splits pairwise disjoint", not (ids["train"] & ids["validation"]) and not (ids["train"] & ids["test"]) and not (ids["validation"] & ids["test"]))
check("ml splits union == full", ids["train"] | ids["validation"] | ids["test"] == {r["row_id"] for r in full})
check("ml split sizes 7000/1500/1500", [len(sp[k]) for k in sp] == [7000, 1500, 1500], str([len(sp[k]) for k in sp]))
fullmap = {r["row_id"]: r for r in full}
check("ml split rows identical to full rows", all(fullmap[r["row_id"]] == r for v in sp.values() for r in v))
rates = {k: sum(int(r["machine_failure_next_7d"]) for r in v) / len(v) for k, v in sp.items()}
fr = sum(int(r["machine_failure_next_7d"]) for r in full) / len(full)
check("ml stratified (positive rate within 0.5pp of full)", all(abs(x - fr) < 0.005 for x in rates.values()),
      f"full={fr:.4f} " + " ".join(f"{k}={x:.4f}" for k, x in rates.items()))
cols = list(full[0].keys())
check("ml schema consistent across splits", all(list(r.keys()) == cols for v in sp.values() for r in v) and
      all(r["machine_failure_next_7d"] in ("0", "1") for r in full))
man = json.load(open(ML / "split_manifest.json"))
check("ml manifest sha256 matches files", all(sha256(ML / fn) == h for fn, h in man["sha256"].items()))
check("ml is_synthetic true everywhere", all(r["is_synthetic"] == "true" for r in full))
enc = ML / "encoded_for_serving"
contract = json.load(open(enc / "serving_feature_contract.json"))
fn = contract["feature_names"]
ebad = 0
for k in sp:
    e = rd(enc / f"{k}_encoded.csv")
    if {r["row_id"] for r in e} != ids[k]: ebad += 1
    for r in e:
        vals = [float(r[c]) for c in fn]
        if len(vals) != contract["n_features"]: ebad += 1
        if sum(float(r[c]) for c in fn if c.startswith("machine_type=")) != 1: ebad += 1
        if sum(float(r[c]) for c in fn if c.startswith("site=")) != 1: ebad += 1
        if r["machine_failure_next_7d"] != fullmap[r["row_id"]]["machine_failure_next_7d"]: ebad += 1
check("ml encoded files numeric, n_features consistent, one-hot sums 1, labels match, same split ids", ebad == 0, f"n_features={contract['n_features']}")

# churn dataset matching the serving contract
CH = ML / "churn_serving_contract"
cfull = rd(CH / "churn_full.csv")
csp = {k: rd(CH / f"{k}.csv") for k in ("train", "validation", "test")}
cids = {k: {r["row_id"] for r in v} for k, v in csp.items()}
check("churn full rows == 6000", len(cfull) == 6000, str(len(cfull)))
check("churn split sizes 4200/900/900", [len(csp[k]) for k in csp] == [4200, 900, 900], str([len(csp[k]) for k in csp]))
check("churn splits pairwise disjoint", not (cids["train"] & cids["validation"]) and not (cids["train"] & cids["test"]) and not (cids["validation"] & cids["test"]))
check("churn splits union == full", cids["train"] | cids["validation"] | cids["test"] == {r["row_id"] for r in cfull})
cmap = {r["row_id"]: r for r in cfull}
check("churn split rows identical to full rows", all(cmap[r["row_id"]] == r for v in csp.values() for r in v))
cfr = sum(int(r["churned"]) for r in cfull) / len(cfull)
crates = {k: sum(int(r["churned"]) for r in v) / len(v) for k, v in csp.items()}
check("churn stratified", all(abs(x - cfr) < 0.005 for x in crates.values()), f"full={cfr:.4f} " + " ".join(f"{k}={x:.4f}" for k, x in crates.items()))
need = {"row_id", "tenure_months", "monthly_spend", "support_tickets", "usage_trend", "churned"}
check("churn columns match serving features", need <= set(cfull[0].keys()))
cman = json.load(open(CH / "split_manifest.json"))
check("churn manifest sha256 matches files", all(sha256(CH / f) == h for f, h in cman["sha256"].items()))
for k in csp:
    st = rd(CH / f"{k}_standardized.csv")
    check(f"churn standardized {k} has same row ids", {r["row_id"] for r in st} == cids[k])
check("churn is_synthetic true everywhere", all(r["is_synthetic"] == "true" for r in cfull))

AN = ML / "anonymization_example"
raw = rd(AN / "synthetic_leads_input.csv"); an = rd(AN / "synthetic_leads_anonymized.csv")
check("anon rows match", len(raw) == len(an) == 40)
check("anon input emails use reserved example domains", all(r["email"].split("@")[1] in ("example.com", "example.org", "example.net") for r in raw))
check("anon input phones use fictional 555-01xx range", all(re.search(r"555-01\d\d$", r["phone"]) for r in raw))
leak = [r["lead_id"] for a, r in zip(an, raw) if r["full_name"].lower() in json.dumps(a).lower()
        or r["email"].lower() in json.dumps(a).lower() or r["street_address"].lower() in json.dumps(a).lower()
        or r["phone"] in json.dumps(a)]
check("anon output contains no raw name/email/phone/street", not leak, f"leaks={leak}")
check("anon direct identifiers dropped", not ({"full_name", "email", "phone", "street_address", "notes", "age", "signup_date"} & set(an[0].keys())))

scan_personal_data()
finish()
