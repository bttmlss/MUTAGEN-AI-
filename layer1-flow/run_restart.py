#!/usr/bin/env python3
"""Restart driver: runs smoke tests, then the demo pass, then writes
the combined summary + DONE marker. Launched detached
(setsid nohup ... > restart.log 2>&1). Always writes results, even
on failure, so a waiter never hangs: DONE appears with a failure
flag instead of a success flag.
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE = os.path.join(HERE, "smoke_results.json")
DEMO = os.path.join(HERE, "demo_results.json")
OUT = os.path.join(HERE, "restart_results.json")
DONE = os.path.join(HERE, "DONE")


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def run_step(name, script):
    print(f"=== {name}: {script} ===", flush=True)
    proc = subprocess.run([sys.executable, script],
                          cwd=HERE, capture_output=True, text=True)
    print(proc.stdout, end="", flush=True)
    if proc.stderr:
        print(f"--- {name} stderr ---", flush=True)
        print(proc.stderr, end="", flush=True)
    print(f"=== {name} exit={proc.returncode} ===", flush=True)
    return proc.returncode


def main():
    smoke_code = run_step("smoke", os.path.join(HERE, "smoke.py"))
    demo_code = run_step("demo", os.path.join(HERE, "demo.py"))
    smoke_doc = None
    demo_doc = None
    if os.path.exists(SMOKE):
        with open(SMOKE) as f:
            smoke_doc = json.load(f)
    if os.path.exists(DEMO):
        with open(DEMO) as f:
            demo_doc = json.load(f)
    summary = {
        "smoke_exit": smoke_code,
        "demo_exit": demo_code,
        "smoke": ({"passed": smoke_doc["passed"], "total": smoke_doc["total"],
                   "all_pass": smoke_doc["all_pass"]} if smoke_doc else None),
        "demo": None,
    }
    if demo_doc:
        summary["demo"] = {
            "champion": demo_doc["champion"],
            "champion_seq": demo_doc["champion_seq"],
            "micro_survivors": demo_doc["micro"]["survivors"],
            "micro_bounty_count": demo_doc["micro"]["bounty_count"],
            "macro_bounty_count": demo_doc["macro"]["bounty_count"],
            "total_bounty_count": demo_doc["total_bounty_count"],
            "round2_micro_stalled": demo_doc["loop_back"]["round2_micro_stalled"],
            "round2_micro_survivors": demo_doc["loop_back"]["round2_micro_survivors"],
        }
    ok = (smoke_code == 0 and demo_code == 0
          and smoke_doc is not None and smoke_doc["all_pass"]
          and demo_doc is not None)
    summary["ok"] = ok
    atomic_json(OUT, summary)
    with open(DONE, "w") as f:
        f.write("ok\n" if ok else "failed\n")
    print(f"DRIVER done ok={ok}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
