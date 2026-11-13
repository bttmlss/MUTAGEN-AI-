#!/usr/bin/env python3
"""Watchdog for the parallel 50-round single-net run.

Relaunches any seed whose process died before finishing its 4 lines.
Liveness is exact: /proc/<pid>/environ carries NET_SEEDS, so we know
which seed each live process is running. Guards (to avoid a repeat of
the OOM kill that took seed 22):
  - only relaunch when fewer than 4 run_net_engine processes are alive
  - only relaunch when available memory is above 1500 MB
Runs for up to 3 hours, then exits. Logs to net50_watchdog.log.
"""
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [11, 22, 33, 44, 55]
LOG = os.path.join(HERE, "net50_watchdog.log")


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def live_seeds():
    """Map of seed -> pid for each running run_net_engine process."""
    out = subprocess.run(["pgrep", "-f", "run_net_engine.py"],
                         capture_output=True, text=True).stdout
    live = {}
    for pid_s in out.split():
        pid = pid_s.strip()
        if not pid:
            continue
        try:
            env = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
            kv = dict((p.decode().split("=", 1) for p in env if b"=" in p))
            seed = int(kv.get("NET_SEEDS", "0"))
            if seed in SEEDS:
                live[seed] = int(pid)
        except Exception:
            pass
    return live


def runs_done(seed):
    path = os.path.join(HERE, f"net_engine_results_single_net_50r_s{seed}.json")
    try:
        return len(json.load(open(path))["runs"])
    except Exception:
        return 0


def avail_mb():
    out = subprocess.run(["free", "-m"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("Mem:"):
            return int(line.split()[6])
    return 0


def launch(seed):
    out_path = f"net_engine_results_single_net_50r_s{seed}.json"
    full = os.path.join(HERE, out_path)
    if os.path.exists(full):
        os.remove(full)  # fresh file; redoing finished lines costs ~4 min
    logf = open(os.path.join(HERE, f"net50_single_s{seed}.log"), "a")
    env = dict(os.environ, PYTHONHASHSEED="0", NET_ARMS="random,net",
               NET_SEEDS=str(seed), NET_ROUNDS="50", NET_OUT=out_path)
    p = subprocess.Popen(["python3", "run_net_engine.py"], cwd=HERE,
                         env=env, stdout=logf, stderr=subprocess.STDOUT,
                         start_new_session=True)
    log(f"relaunched seed {seed} pid {p.pid}")
    return p.pid


log("watchdog started")
t_end = time.time() + 3 * 3600
while time.time() < t_end:
    time.sleep(60)
    if all(runs_done(s) >= 4 for s in SEEDS):
        log("all seeds done (4/4 runs each); watchdog exiting")
        break
    live = live_seeds()
    avail = avail_mb()
    for s in SEEDS:
        if runs_done(s) >= 4 or s in live:
            continue
        if len(live) < 4 and avail > 1500:
            log(f"seed {s} has no live process ({runs_done(s)}/4 runs, "
                f"{len(live)} procs alive, {avail} MB avail); relaunching")
            launch(s)
            time.sleep(5)
            live = live_seeds()
            avail = avail_mb()
        else:
            log(f"seed {s} dead but guards block relaunch "
                f"({len(live)} procs, {avail} MB avail); waiting")
log("watchdog done")
