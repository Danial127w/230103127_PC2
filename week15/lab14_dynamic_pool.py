
"""Lab 4.4 — Master-Worker Dynamic Task Pool."""

import math
import time
from mpi4py import MPI
from common import machine_seed

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

if size != 6:
    if rank == 0:
        print("Run with -np 6")
    raise SystemExit(1)

S = machine_seed()

TAG_WORK = 1
TAG_STOP = 2


def count_divisors_work(n):
    start = time.perf_counter()

    is_prime = True

    if n < 2:
        is_prime = False
    else:
        for d in range(2, math.isqrt(n) + 1):
            if n % d == 0:
                is_prime = False
                break

    return (
        n,
        is_prime,
        time.perf_counter() - start
    )


if rank == 0:
    tasks = [
        10**12 + (S % 10**6) + t * 9973
        for t in range(64)
    ]

    next_task = 0
    completed = 0
    stats = {}

    # Give initial tasks to workers.

    for worker in range(1, size):
        comm.send(
            tasks[next_task],
            dest=worker,
            tag=TAG_WORK
        )

        next_task += 1

    # Receive results and dynamically assign new work.

    while completed < len(tasks):
        status = MPI.Status()

        result = comm.recv(
            source=MPI.ANY_SOURCE,
            tag=3,
            status=status
        )

        worker = status.Get_source()

        stats.setdefault(worker, []).append(result[2])

        completed += 1

        if next_task < len(tasks):
            comm.send(
                tasks[next_task],
                dest=worker,
                tag=TAG_WORK
            )

            next_task += 1

        else:
            comm.send(
                None,
                dest=worker,
                tag=TAG_STOP
            )

    total_parallel = sum(
        sum(v) for v in stats.values()
    )

    t0 = time.perf_counter()

    for n in tasks:
        count_divisors_work(n)

    serial = time.perf_counter() - t0

    print("Worker load summary:")

    for worker in sorted(stats):
        print(
            f"Rank {worker}: "
            f"tasks={len(stats[worker])}, "
            f"busy_cpu={sum(stats[worker]):.4f}s"
        )

    print(f"Serial baseline: {serial:.4f}s")

    print(
        f"Summed worker compute: "
        f"{total_parallel:.4f}s"
    )

    print(
        f"Approx speedup: "
        f"{serial/max(total_parallel, 1e-12):.3f}x"
    )

else:
    while True:
        status = MPI.Status()

        task = comm.recv(
            source=0,
            tag=MPI.ANY_TAG,
            status=status
        )

        if status.Get_tag() == TAG_STOP:
            break

        result = count_divisors_work(task)

        comm.send(
            result,
            dest=0,
            tag=3
        )
