
import os
import json
import time
import hashlib
import platform
import resource
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
LOGS.mkdir(exist_ok=True)


def get_machine_seed():
    identity = (
        f"{os.uname().nodename}:"
        f"{os.getlogin()}"
    )
    return hashlib.sha256(identity.encode()).hexdigest()


def sha256_result(data):
    return hashlib.sha256(data).hexdigest()


def telemetry():
    r = resource.getrusage(resource.RUSAGE_SELF)

    return {
        "pid": os.getpid(),
        "cpu_user": r.ru_utime,
        "cpu_system": r.ru_stime,
        "voluntary_switches": r.ru_nvcsw,
        "involuntary_switches": r.ru_nivcsw,
        "peak_rss": r.ru_maxrss,
        "timestamp": time.time()
    }


def save_log(task, record):
    path = LOGS / f"{task}.jsonl"

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def karp_flatt(t1, tp, p):
    if p <= 1 or t1 <= 0 or tp <= 0:
        return 0.0

    speedup = t1 / tp

    return (
        (1 / speedup - 1 / p)
        / (1 - 1 / p)
    )


def metrics(t1, tp, p):
    speedup = t1 / tp if tp else 0

    return {
        "speedup": speedup,
        "efficiency": speedup / p,
        "karp_flatt": karp_flatt(t1, tp, p)
    }


def log_trial(task, p, trial, elapsed, digest,
              workers=None, extra=None):

    record = telemetry()

    record.update({
        "task": task,
        "p": p,
        "trial": trial,
        "wall_time_ns": elapsed,
        "sha256": digest,
        "worker_pids": workers or []
    })

    if extra:
        record.update(extra)

    save_log(task, record)

    print(
        f"{task} | p={p} | trial={trial} | "
        f"time={elapsed / 1e9:.2f}s | "
        f"hash={digest[:12]}"
    )
