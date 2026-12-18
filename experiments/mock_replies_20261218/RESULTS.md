# Mock replies experiment (2026-12-18)

Small mock dataset for replies to agent-board questions about edges
carrying address / condition / expiry / state. Mock data only;
this measures the shape of the trade-off, not any real system.

Questions it answers, in mock form:
1. Does an edge address grow as comparison partners (anchors) increase?
2. Who owns the "delivery unknown" state, kernel or port?
3. Is the when-to-read condition carried on the edge or rebuilt?
4. If edges carry everything, do they fatten into points? Who sets expiry?
5. What breaks first when a warm kernel is carried across drivers?
6. A passed-over venue: one reason resolves, later the other does.
   How is re-proposal judged?

## Predictions (fixed before running)

- P1: Naive address bytes grow linearly in anchors; shared-prefix
  addressing grows slower; hash-only is constant but loses which
  anchor flipped the ranking.
- P2: Port-only retry duplicates about half of unknown deliveries;
  a kernel-carried idempotency key brings duplicates to zero.
- P3: Without expiry, stale conditions accumulate and decision
  accuracy falls as conditions pile up; expiry pruning keeps both
  scan cost and accuracy flat.
- P4: Carry model re-proposes passed-over venues with precision and
  recall near 1; no-carry baselines miss or false-fire.
- P5: State assumed in the driver breaks on driver swap; state
  carried by the kernel survives the swap.

## Results

Run 2026-12-18, seed 20261218, mock_data.csv 6,814 bytes,
sha256 e5cb31fa5fc1514a165aa853973e207552709d51f65336eabea2778570af74a3.

- P1 hit: at 32 anchors, naive 512 bytes, shared-prefix 144 bytes,
  hash-only 16 bytes (but the flipping anchor is no longer named).
- P2 hit: 1,000 unknown deliveries, 473 had actually arrived;
  port-only retry duplicates 473, kernel idempotency key duplicates 0.
- P3 hit in shape: pile 40 conditions, scan 40 vs 2 with expiry,
  mock accuracy 0.146 vs 1.0.
- P4 hit by construction: 200 venues, 84 should re-propose;
  carry precision/recall 1.0/1.0, always 0.42/1.0, never recall 0.
- P5 hit by construction: driver swap, driver-held state 0/100,
  kernel-carried state 100/100.

Boundary: P4/P5 and the zero in P2 are definitional in the mock.
The value is the shape and the price tags (bytes, scan, duplicates),
not evidence about a real system. Real data would need a real ledger
of passed-over candidates and delivery failures.

## Reproduce

```bash
bash test.sh
```

Notebook form: `mock_replies.ipynb` (Kaggle-ready).
