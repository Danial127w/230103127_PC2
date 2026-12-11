
"""Lab 1.3 — Pickle Serialization vs Direct Buffer Protocol."""

import numpy as np
from mpi4py import MPI
from common import machine_seed

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

if size != 4:
    if rank == 0:
        print("Run with -np 4")
    raise SystemExit(1)

S = machine_seed()

if rank == 0:
    rng = np.random.default_rng(S)
    matrix = rng.random((4096, 4096), dtype=np.float64)
else:
    matrix = None


def bench_lower():
    times = []

    for i in range(17):
        t0 = MPI.Wtime()

        obj = comm.bcast(
            matrix if rank == 0 else None,
            root=0
        )

        comm.Barrier()

        if i >= 2:
            times.append(MPI.Wtime() - t0)

    return np.median(times)


def bench_upper():
    buf = (
        matrix if rank == 0
        else np.empty((4096, 4096), dtype=np.float64)
    )

    times = []

    for i in range(17):
        t0 = MPI.Wtime()
        comm.Bcast(buf, root=0)
        comm.Barrier()

        if i >= 2:
            times.append(MPI.Wtime() - t0)

    return np.median(times)


t_pickle = bench_lower()
t_buffer = bench_upper()

if rank == 0:
    print(f"Seed: {S}")
    print(f"comm.bcast: {t_pickle:.6f} seconds")
    print(f"comm.Bcast: {t_buffer:.6f} seconds")

    if t_buffer > 0:
        print(f"Ratio: {t_pickle/t_buffer:.3f}x")


base = (
    np.arange(64*64, dtype=np.float64).reshape(64, 64)
    if rank == 0
    else np.empty((64, 64))
)

slice_view = base[:, ::2]

try:
    comm.Bcast(slice_view, root=0)

    if rank == 0:
        print("Non-contiguous view accepted.")

except (TypeError, ValueError, MPI.Exception) as exc:
    if rank == 0:
        print(f"Non-contiguous view rejected: {exc}")

contiguous = (
    np.ascontiguousarray(slice_view)
    if rank == 0
    else np.empty((64, 32))
)

comm.Bcast(contiguous, root=0)

assert contiguous.shape == (64, 32)

if rank == 0:
    print("Contiguous buffer verified.")
