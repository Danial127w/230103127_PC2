
import os
import time
import hashlib
from concurrent.futures import (
    ThreadPoolExecutor,
    ProcessPoolExecutor
)

from lab_common import (
    get_machine_seed,
    log_trial,
    metrics
)

# FAST TEST MODE
TARGET_SECONDS = 5
CALIBRATION_PROBE = 1000

PS = (1, 2, 4, 8)
TRIALS = 1


def is_prime(n):
    if n < 2:
        return False

    if n % 2 == 0:
        return n == 2

    d = 3

    while d * d <= n:
        if n % d == 0:
            return False
        d += 2

    return True


def kernel(args):
    seed, start_index, iterations = args

    value = int(seed[:12], 16)
    checksum = 0

    for offset in range(iterations):
        i = start_index + offset

        a = value + i + 1000003
        b = 65537 + (i % 997)

        checksum ^= pow(a, b, 1000000007)

        candidate = 100003 + (i % 10000)

        if is_prime(candidate):
            checksum ^= candidate

    return os.getpid(), checksum


def calibrate(seed):
    print("Starting calibration...")

    start = time.perf_counter()

    kernel((seed, 0, CALIBRATION_PROBE))

    elapsed = time.perf_counter() - start

    if elapsed <= 0:
        raise RuntimeError("Calibration time is invalid")

    n = max(
        CALIBRATION_PROBE,
        int(CALIBRATION_PROBE * TARGET_SECONDS / elapsed)
    )

    print("Calibration completed")
    print(f"Probe time: {elapsed:.6f}s")
    print(f"Target time: {TARGET_SECONDS}s")
    print(f"Total iterations N: {n:,}")

    return n


def execute(executor, p, n, seed):
    jobs = []

    # Divide the workload into non-overlapping ranges.
    for worker in range(p):
        start = n * worker // p
        stop = n * (worker + 1) // p

        jobs.append(
            (seed, start, stop - start)
        )

    start_time = time.perf_counter_ns()

    with executor(max_workers=p) as pool:
        results = list(pool.map(kernel, jobs))

    elapsed = time.perf_counter_ns() - start_time

    # Combine checksums independently of worker count.
    combined_checksum = 0

    for pid, checksum in results:
        combined_checksum ^= checksum

    digest = hashlib.sha256(
        str(combined_checksum).encode()
    ).hexdigest()

    worker_pids = [
        pid for pid, checksum in results
    ]

    return elapsed, digest, worker_pids


def run_executor(executor_name, executor, n, seed):
    print()
    print("=" * 50)
    print(f"Executor: {executor_name}")
    print("=" * 50)

    baseline_times = []

    # Baseline p=1.
    for trial in range(1, TRIALS + 1):
        elapsed, h, pids = execute(
            executor,
            1,
            n,
            seed
        )

        baseline_times.append(elapsed)

        log_trial(
            "task1",
            1,
            trial,
            elapsed,
            h,
            pids,
            {
                "executor": executor_name,
                "iterations": n,
                "total_iterations": n,
                "baseline": True,
                "mode": "fast_test"
            }
        )

    baseline = sum(baseline_times) / len(baseline_times)

    print(
        f"{executor_name} baseline: "
        f"{baseline / 1_000_000_000:.2f}s"
    )

    # Parallel tests.
    for p in PS:
        if p == 1:
            continue

        for trial in range(1, TRIALS + 1):
            elapsed, h, pids = execute(
                executor,
                p,
                n,
                seed
            )

            result_metrics = metrics(
                baseline,
                elapsed,
                p
            )

            log_trial(
                "task1",
                p,
                trial,
                elapsed,
                h,
                pids,
                {
                    "executor": executor_name,
                    "iterations_per_worker": n // p,
                    "total_iterations": n,
                    "mode": "fast_test",
                    **result_metrics
                }
            )

            print(
                f"{executor_name} | p={p} | "
                f"time={elapsed / 1_000_000_000:.2f}s | "
                f"hash={h[:12]}"
            )


def main():
    print("=" * 50)
    print("TASK 1: GIL ANALYSIS")
    print("FAST TEST MODE")
    print("=" * 50)

    seed = get_machine_seed()

    n = calibrate(seed)

    run_executor(
        "Thread",
        ThreadPoolExecutor,
        n,
        seed
    )

    run_executor(
        "Process",
        ProcessPoolExecutor,
        n,
        seed
    )

    print()
    print("Task 1 completed")


if __name__ == "__main__":
    main()
