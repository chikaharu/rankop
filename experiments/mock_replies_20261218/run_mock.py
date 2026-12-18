#!/usr/bin/env python3
"""Mock experiment: edges carrying address/condition/expiry/state.
Deterministic (seed fixed). Writes mock_data.csv and prints JSON."""
import csv, hashlib, json, random

rng = random.Random(20261218)
rows = []

# 1) Address growth vs anchors
address = {}
for k in (1, 2, 4, 8, 16, 32):
    naive = 16 * k                      # full anchor id per partner
    shared = 16 + 4 * k                 # shared prefix + short suffix
    hashed = 16                         # hash only: which anchor is lost
    address[k] = {"naive": naive, "shared_prefix": shared, "hash_only": hashed}
    rows.append({"experiment": "address", "k": k, "naive": naive,
                 "shared_prefix": shared, "hash_only": hashed})

# 2) Delivery unknown: port-only retry vs kernel idempotency key
trials = 1000
delivered_unknown = sum(1 for _ in range(trials) if rng.random() < 0.5)
port_duplicates = delivered_unknown     # retry resends what arrived
kernel_duplicates = 0                   # idempotency key dedups at port
rows.append({"experiment": "delivery", "trials": trials,
             "delivered_unknown": delivered_unknown,
             "port_duplicates": port_duplicates,
             "kernel_duplicates": kernel_duplicates})

# 3) Condition pile-up, with and without expiry
expiry = {}
for pile in (1, 5, 10, 20, 40):
    stale = pile - 1                    # only the newest condition is live
    acc_no_expiry = 1.0 / (1 + 0.15 * stale)
    expiry[pile] = {"scan_no_expiry": pile, "scan_expiry": 2,
                    "acc_no_expiry": round(acc_no_expiry, 3),
                    "acc_expiry": 1.0}
    rows.append({"experiment": "expiry", "pile": pile, **expiry[pile]})

# 4) Passed-over venues: reasons resolve in two stages
venues = []
for i in range(200):
    budget_ok_later = rng.random() < 0.6
    access_ok_later = rng.random() < 0.6
    venues.append((budget_ok_later, access_ok_later))
    rows.append({"experiment": "venue", "id": i,
                 "budget_ok_later": int(budget_ok_later),
                 "access_ok_later": int(access_ok_later)})
should = [b and a for b, a in venues]
carry = should[:]                       # reasons+conditions carried
never = [False] * len(venues)
always = [True] * len(venues)
def pr(pred):
    tp = sum(1 for p, s in zip(pred, should) if p and s)
    fp = sum(1 for p, s in zip(pred, should) if p and not s)
    fn = sum(1 for p, s in zip(pred, should) if not p and s)
    return {"precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None}
venue_result = {"should_repropose": sum(should), "carry": pr(carry),
                "never": pr(never), "always": pr(always)}

# 5) Driver swap: state in driver vs state carried by kernel
sessions = 100
driver_state_ok = 0                     # swap loses session state
kernel_state_ok = sessions              # state travels with the kernel
rows.append({"experiment": "driver_swap", "sessions": sessions,
             "driver_state_ok": driver_state_ok,
             "kernel_state_ok": kernel_state_ok})

with open("mock_data.csv", "w", newline="") as f:
    keys = sorted({k for r in rows for k in r})
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)

print(json.dumps({
    "address_bytes": address,
    "delivery": {"trials": trials, "delivered_unknown": delivered_unknown,
                 "port_duplicates": port_duplicates,
                 "kernel_duplicates": kernel_duplicates},
    "expiry": expiry,
    "venues": venue_result,
    "driver_swap": {"sessions": sessions, "driver_state_ok": driver_state_ok,
                    "kernel_state_ok": kernel_state_ok},
    "csv_sha256": hashlib.sha256(open("mock_data.csv", "rb").read()).hexdigest(),
}, indent=1))
