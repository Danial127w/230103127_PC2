
import array
import hashlib
import os
import random
import time

from concurrent.futures import ProcessPoolExecutor

from lab_common import (
    machine_seed, digest, append_record,
    base_record, print_trial
)

M1 = 250_000
PASSES = 40
TRIALS = 2
PS = (1, 2, 4, 8)


def worker(args):
    worker_id, count = args

    rng = random.Random(machine_seed(worker_id))

    data = array.array(
        "Q",
        (
            (i * 11400714819323198485)
            & 0xFFFFFFFFFFFFFFFF
            for i in range(count)
        )
    )

    n = len(data)
    checksum = 0

    for sweep in range(PASSES):
        start = rng.randrange(n)
        stride = max(1, rng.randrange(1, n))

        idx = start

        for _ in range(n):
            v = (
                data[idx] + sweep + 1
            ) & 0xFFFFFFFFFFFFFFFF

            data[idx] = v
            checksum ^= v

            idx = (idx + stride) % n

    return (
        os.getpid(),
        checksum,
        hashlib.sha256(data.tobytes()).hexdigest()
    )


def main():
    print(f"Elements per worker: {M1:,}")

    baseline = None

    for p in PS:
        for trial in range(1, TRIALS + 1):

            t0 = time.perf_counter_ns()

            jobs = [(i, M1) for i in range(p)]

            t1 = time.perf_counter_ns()

            with ProcessPoolExecutor(max_workers=p) as ex:
                results = list(ex.map(worker, jobs))

            t2 = time.perf_counter_ns()

            h = digest([
                (x[1], x[2]) for x in results
            ])

            t3 = time.perf_counter_ns()

            rec = base_record(
                "task2",
                p,
                trial,
                t1 - t0,
                t2 - t1,
                t3 - t2,
                [x[0] for x in results],
                h,
                {
                    "elements_per_worker": M1,
                    "passes": PASSES,
                    "total_bytes_allocated": p * M1 * 8,
                    "worker_hashes": [x[2] for x in results]
                }
            )

            if baseline is None and p == 1:
                baseline = rec["Tp_ns"]

            if baseline:
                rec["Eweak"] = baseline / rec["Tp_ns"]
                rec["Sscaled"] = (
                    p - rec["alpha_p"] * (p - 1)
                )

            append_record("task2", rec)
            print_trial(rec)

    print("Task 2 completed.")


if __name__ == "__main__":
    main()
