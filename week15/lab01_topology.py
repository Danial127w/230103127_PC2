
"""Lab 1.1 — Process Identity, Oversubscription & Pinning Telemetry."""

import os
import socket
from mpi4py import MPI
from common import machine_seed

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
seed = machine_seed()

try:
    affinity = sorted(os.sched_getaffinity(0))
except (AttributeError, OSError):
    try:
        import psutil
        affinity = psutil.Process().cpu_affinity()
    except Exception:
        affinity = ["unavailable on this platform"]

record = {
    "rank": rank,
    "pid": os.getpid(),
    "ppid": os.getppid(),
    "processor": MPI.Get_processor_name(),
    "affinity": affinity,
    "user_seed": seed,
    "host": socket.gethostname()
}

records = comm.gather(record, root=0)

if rank == 0:
    print(f"User seed S={seed}")
    print(f"Hostname={socket.gethostname()}")

    print(
        f"{'RANK':<6}{'PID':<10}"
        f"{'PPID':<10}{'PROCESSOR':<24}AFFINITY"
    )

    for x in sorted(records, key=lambda z: z["rank"]):
        print(
            f"{x['rank']:<6}{x['pid']:<10}"
            f"{x['ppid']:<10}{x['processor']:<24}"
            f"{x['affinity']}"
        )

    print("All MPI processes collected successfully.")
