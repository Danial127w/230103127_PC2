
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor

from lab_common import log_trial

M = 100_000
PS = (4, 8)
TRIALS = 2


def mandelbrot_task(args):
    index, x, y = args

    zx = 0.0
    zy = 0.0

    limit = 100 + (index % 500)

    iteration = 0

    while zx*zx + zy*zy < 4 and iteration < limit:
        zx, zy = (
            zx*zx - zy*zy + x,
            2*zx*zy + y
        )

        iteration += 1

    return index, iteration


def make_tasks():
    tasks = []

    for i in range(M):
        x = -2.0 + (i % 1000) / 250
        y = -1.0 + (i % 997) / 500

        tasks.append((i, x, y))

    return tasks


def execute(p, mode):
    tasks = make_tasks()

    if mode == "static":
        chunk = max(1, len(tasks) // p)

    elif mode == "medium":
        chunk = max(1, len(tasks) // (8 * p))

    else:
        chunk = 1

    start = time.perf_counter_ns()

    with ProcessPoolExecutor(max_workers=p) as pool:
        results = list(
            pool.map(
                mandelbrot_task,
                tasks,
                chunksize=chunk
            )
        )

    elapsed = time.perf_counter_ns() - start

    output = repr(results).encode()
    h = hashlib.sha256(output).hexdigest()

    return elapsed, h


def main():
    modes = ("static", "medium", "dynamic")

    for p in PS:
        for mode in modes:
            for trial in range(1, TRIALS + 1):

                elapsed, h = execute(p, mode)

                log_trial(
                    "task4",
                    p,
                    trial,
                    elapsed,
                    h,
                    extra={
                        "mode": mode,
                        "tasks": M,
                        "chunksize": (
                            max(1, M // p)
                            if mode == "static"
                            else max(1, M // (8 * p))
                            if mode == "medium"
                            else 1
                        )
                    }
                )

    print("Task 4 completed")


if __name__ == "__main__":
    main()
