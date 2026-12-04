
import math
import os
import random
import time
import json

from concurrent.futures import ProcessPoolExecutor

from lab_common import (
    machine_seed, digest, append_record,
    base_record, print_trial
)

TARGET_SECONDS = 190
TRIALS = 3
PS = (1, 2, 4, 8)


def worker(args):
    worker_id, samples = args

    rng = random.Random(machine_seed(worker_id))

    total = 0.0

    for i in range(samples):
        x = (i + rng.random()) / samples
        total += math.exp(-(x * x))

    return os.getpid(), total


def calibrate():
    probe = 200_000

    t0 = time.perf_counter()

    worker((0, probe))

    elapsed = max(time.perf_counter() - t0, 1e-6)

    n1 = max(
        1,
        int(probe * TARGET_SECONDS / elapsed)
    )

    print(
        f"Calibration: {elapsed:.3f}s "
        f"N1={n1:,}"
    )

    return n1


def main():
    n1 = calibrate()

    baseline = None

    for p in PS:
        for trial in range(1, TRIALS + 1):

            t0 = time.perf_counter_ns()

            jobs = [(i, n1) for i in range(p)]

            t1 = time.perf_counter_ns()

            with ProcessPoolExecutor(max_workers=p) as ex:
                results = list(ex.map(worker, jobs))

            t2 = time.perf_counter_ns()

            value = sum(
                x[1] for x in results
            ) / (p * n1)

            h = digest((
                p,
                n1,
                [round(x[1], 12) for x in results],
                round(value, 12)
            ))

            t3 = time.perf_counter_ns()

            rec = base_record(
                "task1",
                p,
                trial,
                t1 - t0,
                t2 - t1,
                t3 - t2,
                [x[0] for x in results],
                h,
                {
                    "W_per_worker": n1,
                    "total_samples": p * n1,
                    "integral_estimate": value
                }
            )

            if baseline is None and p == 1:
                baseline = rec["Tp_ns"]

            if baseline:
                rec["Eweak"] = baseline / rec["Tp_ns"]
                rec["Sscaled"] = (
                    p - rec["alpha_p"] * (p - 1)
                )

            append_record("task1", rec)
            print_trial(rec)

    print("Task 1 completed.")


if __name__ == "__main__":
    main()
