
import hashlib
import json
import os
import platform
import resource
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
LOGS.mkdir(exist_ok=True)


def machine_seed(worker_id):
    identity = (
        f"{platform.node()}:"
        f"{os.environ.get('USER', 'unknown')}:"
        f"{worker_id}"
    )
    return int(hashlib.sha256(identity.encode()).hexdigest()[:16], 16)


def digest(value):
    return hashlib.sha256(
        repr(value).encode("utf-8")
    ).hexdigest()


def usage():
    r = resource.getrusage(resource.RUSAGE_SELF)

    rss = int(
        r.ru_maxrss
        if platform.system() == "Darwin"
        else r.ru_maxrss * 1024
    )

    return {
        "cpu_user_s": r.ru_utime,
        "cpu_system_s": r.ru_stime,
        "peak_rss_bytes": rss,
        "ru_nvcsw": r.ru_nvcsw,
        "ru_nivcsw": r.ru_nivcsw
    }


def append_record(task, record):
    path = LOGS / f"{task}.jsonl"

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def base_record(
    task, p, trial,
    setup_ns, parallel_ns, reduce_ns,
    worker_pids, result_hash, extra=None
):
    total = setup_ns + parallel_ns + reduce_ns

    serial_fraction = (
        (setup_ns + reduce_ns) / total
        if total else 0.0
    )

    rec = {
        "task": task,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "platform": platform.platform(),
        "parent_pid": os.getpid(),
        "worker_pids": worker_pids,
        "p": p,
        "trial": trial,
        "Tsetup_ns": setup_ns,
        "Tparallel_ns": parallel_ns,
        "Treduce_ns": reduce_ns,
        "Tp_ns": total,
        "alpha_p": serial_fraction,
        "Eweak": None,
        "Sscaled": None,
        "sha256": result_hash,
        **usage()
    }

    if extra:
        rec.update(extra)

    return rec


def print_trial(rec):
    print(
        f"p={rec['p']} "
        f"trial={rec['trial']} "
        f"Tp={rec['Tp_ns']/1e9:.2f}s "
        f"alpha={rec['alpha_p']:.4f} "
        f"sha256={rec['sha256'][:12]}"
    )
