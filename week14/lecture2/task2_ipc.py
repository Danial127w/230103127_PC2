
import hashlib
import multiprocessing as mp
import time

from lab_common import log_trial

SIZE = 100_000
STEPS = 500
PS = (1, 2, 4, 8)
TRIALS = 2


def update_chunk(args):
    chunk, left, right = args

    result = bytearray(len(chunk))

    for i in range(len(chunk)):
        l = left if i == 0 else chunk[i - 1]
        r = right if i == len(chunk) - 1 else chunk[i + 1]

        result[i] = (l + chunk[i] + r) // 3

    return bytes(result)


def simulate(p):
    grid = bytearray(
        (i * 17 + 31) % 256
        for i in range(SIZE)
    )

    chunk_size = (SIZE + p - 1) // p

    start = time.perf_counter_ns()

    with mp.get_context("spawn").Pool(p) as pool:

        for _ in range(STEPS):

            chunks = []

            for w in range(p):
                a = w * chunk_size
                b = min(a + chunk_size, SIZE)

                if a >= SIZE:
                    continue

                left = grid[a - 1] if a > 0 else grid[a]
                right = grid[b] if b < SIZE else grid[b - 1]

                chunks.append(
                    (
                        bytes(grid[a:b]),
                        left,
                        right
                    )
                )

            results = pool.map(update_chunk, chunks)

            grid = bytearray(
                b"".join(results)
            )

    elapsed = time.perf_counter_ns() - start

    digest = hashlib.sha256(grid).hexdigest()

    return elapsed, digest


def main():
    for p in PS:
        for trial in range(1, TRIALS + 1):

            elapsed, h = simulate(p)

            log_trial(
                "task2",
                p,
                trial,
                elapsed,
                h,
                extra={
                    "grid_size": SIZE,
                    "steps": STEPS,
                    "communication": "Pool.map"
                }
            )

    print("Task 2 completed")


if __name__ == "__main__":
    main()
