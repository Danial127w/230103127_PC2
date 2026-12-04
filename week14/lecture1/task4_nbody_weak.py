
import math
import multiprocessing as mp
import time

from multiprocessing import shared_memory

from lab_common import (
    digest, append_record,
    base_record, print_trial
)

N1 = 24
STEPS = 25
PS = (1, 2, 4, 8)


def initial_state(n):
    return [
        (
            math.sin(i * 0.71),
            math.cos(i * 0.37),
            math.sin(i * 0.19)
        )
        for i in range(n)
    ]


def force_chunk(args):
    start, stop, state = args

    out = []

    for i in range(start, stop):
        ax = ay = az = 0.0

        xi, yi, zi = state[i]

        for j, (xj, yj, zj) in enumerate(state):
            if i == j:
                continue

            dx = xj - xi
            dy = yj - yi
            dz = zj - zi

            r2 = dx*dx + dy*dy + dz*dz + 1e-9
            inv = 1.0 / (r2 * math.sqrt(r2))

            ax += dx * inv
            ay += dy * inv
            az += dz * inv

        out.append((ax, ay, az))

    return start, out


def simulate_ipc(p, n):
    state = initial_state(n)

    with mp.get_context("spawn").Pool(p) as pool:

        for step in range(STEPS):
            chunk = max(1, math.ceil(n / p))

            jobs = [
                (i, min(i + chunk, n), state)
                for i in range(0, n, chunk)
            ]

            pieces = pool.map(force_chunk, jobs)

            forces = [None] * n

            for start, vals in pieces:
                for k, v in enumerate(vals):
                    forces[start + k] = v

            state = [
                (
                    x + 0.001 * f[0],
                    y + 0.001 * f[1],
                    z + 0.001 * f[2]
                )
                for (x, y, z), f in zip(state, forces)
            ]

    return state


def shm_worker(
    shm_name, n, start, stop, barrier, steps
):
    shm = shared_memory.SharedMemory(name=shm_name)

    try:
        coords = shm.buf.cast("d")

        for _ in range(steps):
            local = []

            for i in range(start, stop):
                xi, yi, zi = coords[3*i:3*i+3]

                ax = ay = az = 0.0

                for j in range(n):
                    if i == j:
                        continue

                    xj, yj, zj = coords[3*j:3*j+3]

                    dx = xj - xi
                    dy = yj - yi
                    dz = zj - zi

                    r2 = dx*dx + dy*dy + dz*dz + 1e-9
                    inv = 1.0 / (r2 * math.sqrt(r2))

                    ax += dx * inv
                    ay += dy * inv
                    az += dz * inv

                local.append((i, ax, ay, az))

            barrier.wait()

            for i, ax, ay, az in local:
                base = 3 * i

                coords[base] += 0.001 * ax
                coords[base + 1] += 0.001 * ay
                coords[base + 2] += 0.001 * az

            barrier.wait()

    finally:
        shm.close()


def simulate_shm(p, n):
    state = initial_state(n)

    shm = shared_memory.SharedMemory(
        create=True,
        size=n * 3 * 8
    )

    try:
        coords = shm.buf.cast("d")

        for i, xyz in enumerate(state):
            coords[3*i:3*i+3] = xyz

        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(p)

        procs = []

        for w in range(p):
            start = (n * w) // p
            stop = (n * (w + 1)) // p

            proc = ctx.Process(
                target=shm_worker,
                args=(
                    shm.name, n,
                    start, stop,
                    barrier, STEPS
                )
            )

            proc.start()
            procs.append(proc)

        for proc in procs:
            proc.join()

        if any(proc.exitcode != 0 for proc in procs):
            raise RuntimeError("SharedMemory worker failed")

        return [
            tuple(coords[3*i:3*i+3])
            for i in range(n)
        ]

    finally:
        shm.close()
        shm.unlink()


def main():
    for p in PS:
        n = max(p, int(round(math.sqrt(p) * N1)))

        hashes = {}

        for mode in ("IPC", "SharedMemory"):

            t0 = time.perf_counter_ns()

            if mode == "IPC":
                state = simulate_ipc(p, n)
            else:
                state = simulate_shm(p, n)

            t1 = time.perf_counter_ns()

            h = digest([
                (
                    round(a, 12),
                    round(b, 12),
                    round(c, 12)
                )
                for a, b, c in state
            ])

            hashes[mode] = h

            rec = base_record(
                "task4",
                p,
                mode,
                0,
                t1 - t0,
                0,
                [],
                h,
                {
                    "mode": mode,
                    "particles": n,
                    "timesteps": STEPS
                }
            )

            append_record("task4", rec)
            print_trial(rec)

        if hashes["IPC"] == hashes["SharedMemory"]:
            print(f"p={p}: Hashes MATCH")
        else:
            print(f"p={p}: WARNING - Hashes DIFFER")


if __name__ == "__main__":
    main()
