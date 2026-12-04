
import os
import random
import time

from concurrent.futures import ProcessPoolExecutor

from lab_common import (
    machine_seed, digest, append_record,
    base_record, print_trial
)

K1 = 180_000
TRIALS = 2
PS = (1, 2, 4, 8)


def worker(args):
    worker_id, count = args

    rng = random.Random(machine_seed(worker_id))

    out = []

    for _ in range(count):
        a = rng.getrandbits(32)
        b = rng.getrandbits(32)

        if (a ^ b) & 0x3FF == 0:
            out.append((a, b))

    return os.getpid(), out


def main():
    baseline = None

    for p in PS:
        for trial in range(1, TRIALS + 1):

            t0 = time.perf_counter_ns()

            jobs = [(i, K1) for i in range(p)]

            t1 = time.perf_counter_ns()

            with ProcessPoolExecutor(max_workers=p) as ex:
                results = list(ex.map(worker, jobs))

            t2 = time.perf_counter_ns()

            # Centralized serial aggregation
            merged = set()

            for _, items in results:
                for item in items:
                    merged.add(item)

            ordered = sorted(merged)

            corr = 0

            for i in range(1, len(ordered)):
                corr ^= (
                    ordered[i - 1][0] * 31
                    + ordered[i][1]
                ) & 0xFFFFFFFF

            t3 = time.perf_counter_ns()

            h = digest((ordered, corr))

            rec = base_record(
                "task3",
                p,
                trial,
                t1 - t0,
                t2 - t1,
                t3 - t2,
                [x[0] for x in results],
                h,
                {
                    "candidates_per_worker": K1,
                    "candidate_count": sum(
                        len(x[1]) for x in results
                    ),
                    "unique_count": len(ordered),
                    "correlation_checksum": corr
                }
            )

            if baseline is None and p == 1:
                baseline = rec["Tp_ns"]

            if baseline:
                rec["Eweak"] = baseline / rec["Tp_ns"]
                rec["Sscaled"] = (
                    p - rec["alpha_p"] * (p - 1)
                )

            append_record("task3", rec)
            print_trial(rec)

    print("Task 3 completed.")


if __name__ == "__main__":
    main()
