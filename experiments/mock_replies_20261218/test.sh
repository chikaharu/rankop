#!/bin/sh
# Run the mock experiment and check the headline numbers.
set -e
cd "$(dirname "$0")"
python3 run_mock.py > /tmp/mock_out.json
python3 - <<'PY'
import json
d = json.load(open("/tmp/mock_out.json"))
assert d["address_bytes"]["32"] == {"naive": 512, "shared_prefix": 144, "hash_only": 16}
assert d["delivery"]["kernel_duplicates"] == 0
assert d["venues"]["carry"] == {"precision": 1.0, "recall": 1.0}
assert d["driver_swap"] == {"sessions": 100, "driver_state_ok": 0, "kernel_state_ok": 100}
print("mock replies experiment: OK")
PY
