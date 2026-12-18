#!/usr/bin/env python3
"""SYNTHETIC anonymization example for the data-pipeline / anonymization part of the assignment.

The input records are generated HERE from a fixed seed using fictional names. Emails use the
reserved example.com / example.org / example.net domains and phone numbers use the reserved
fictional 555-01xx range. No real personal data is read, and no external file is opened as input.

Techniques demonstrated:
  - masking:          email local part -> first char + '***'; phone -> '(***) ***-1234' (last 4 kept)
  - salted hashing:   full name and email -> SHA-256(salt + value), truncated to 12 hex chars
                      (pseudonymization: deterministic, so records can still be joined/deduplicated)
  - generalization:   age -> 10-year band; signup date -> year-month; city kept, state kept
  - suppression:      street address and free-text notes dropped

Usage:
    python anonymize_synthetic_leads.py [--out DIR] [--seed 20261218] [--n 40] [--force]
"""
from pathlib import Path
import argparse, csv, hashlib, os, random
from datetime import date, timedelta

DEFAULT_OUT = str(Path(__file__).resolve().parent / "anonymization_example")
SEED = 20261218
# Demo-only salt, intentionally public. In production the salt/pepper must be a secret kept apart from the data.
DEMO_SALT = "demo-salt-not-secret-synthetic-only"

FIRST = ["Avery", "Blake", "Casey", "Dakota", "Emerson", "Finley", "Harper", "Jordan", "Kai", "Logan",
         "Morgan", "Quinn", "Reese", "Rowan", "Sage", "Taylor", "Alex", "Charlie", "Drew", "Jamie"]
LAST = ["Alden", "Briar", "Corwin", "Dunmore", "Ellery", "Fairfax", "Glenmoor", "Hartley", "Iverson", "Juniper",
        "Kestrel", "Linden", "Marlow", "Norwood", "Osprey", "Pemberly", "Quillon", "Ravenswood", "Sterling", "Thornbury"]
PLACES = [("Maplewood", "OH"), ("Riverton", "TX"), ("Cedar Falls", "IA"), ("Lakeview", "MI"), ("Fairview", "NC"),
          ("Brookfield", "WI"), ("Kingston", "NY"), ("Georgetown", "KY")]
STREETS = ["Fictional Way", "Example Lane", "Placeholder Ave", "Sample St", "Demo Blvd"]
SOURCES = ["web_form", "trade_show", "referral", "newsletter"]
DOMAINS = ["example.com", "example.org", "example.net"]

def make_synthetic_records(seed, n):
    rng = random.Random(seed)
    recs = []
    for i in range(1, n + 1):
        fn, ln = rng.choice(FIRST), rng.choice(LAST)
        city, state = rng.choice(PLACES)
        recs.append({
            "lead_id": f"SYNLEAD-{i:04d}",
            "full_name": f"{fn} {ln}",
            "email": f"{fn.lower()}.{ln.lower()}{rng.randint(1, 99)}@{rng.choice(DOMAINS)}",
            "phone": f"({rng.randint(200, 989)}) 555-01{rng.randint(0, 99):02d}",
            "street_address": f"{rng.randint(1, 999)} {rng.choice(STREETS)}",
            "city": city, "state": state,
            "age": rng.randint(21, 74),
            "signup_date": (date(2025, 1, 1) + timedelta(days=rng.randint(0, 700))).isoformat(),
            "lead_source": rng.choice(SOURCES),
            "notes": f"Fictional note for {fn}: requested a demo callback.",
            "is_synthetic": "true",
        })
    return recs

def h(value):
    return hashlib.sha256((DEMO_SALT + "|" + value.strip().lower()).encode()).hexdigest()[:12]

def mask_email(e):
    local, _, dom = e.partition("@")
    return f"{local[0]}***@{dom}"

def mask_phone(p):
    digits = "".join(c for c in p if c.isdigit())
    return f"(***) ***-{digits[-4:]}"

def age_band(a):
    lo = (a // 10) * 10
    return f"{lo}-{lo + 9}"

def anonymize(r):
    return {
        "lead_id": r["lead_id"],
        "name_hash": h(r["full_name"]),
        "email_masked": mask_email(r["email"]),
        "email_hash": h(r["email"]),
        "phone_masked": mask_phone(r["phone"]),
        "city": r["city"], "state": r["state"],
        "age_band": age_band(r["age"]),
        "signup_month": r["signup_date"][:7],
        "lead_source": r["lead_source"],
        "is_synthetic": "true",
    }

def guard(p, force):
    if os.path.exists(p) and not force:
        raise SystemExit(f"Refusing to overwrite existing file: {p} (use --force)")

def write(p, rows, force):
    guard(p, force)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    raw = make_synthetic_records(a.seed, a.n)
    anon = [anonymize(r) for r in raw]
    write(os.path.join(a.out, "synthetic_leads_input.csv"), raw, a.force)
    write(os.path.join(a.out, "synthetic_leads_anonymized.csv"), anon, a.force)
    print(f"wrote {len(raw)} synthetic input rows and {len(anon)} anonymized rows to {a.out}")

if __name__ == "__main__":
    main()
