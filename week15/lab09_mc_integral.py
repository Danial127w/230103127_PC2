
"""Lab 3.2 — Parallel Monte Carlo Integration."""

import numpy as np
from mpi4py import MPI
from common import machine_seed

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

if size != 8:
    if rank == 0:
        print("Run with -np 8")
    raise SystemExit(1)

S = machine_seed()

children = np.random.SeedSequence(S).spawn(size)
rng = np.random.default_rng(children[rank])

n = 2_500_000

x = rng.random((n, 5))

f = (
    np.exp(-np.sum(x*x, axis=1))
    * np.cos(
        x[:, 0] * x[:, 1]
        + x[:, 2]
        - x[:, 3] * x[:, 4]
    )
)

local_sum = np.array([
    f.sum(dtype=np.float64),
    np.dot(f, f),
    n
], dtype=np.float64)

total = np.empty(3, dtype=np.float64)

comm.Allreduce(
    local_sum,
    total,
    op=MPI.SUM
)

if rank == 0:
    N = int(total[2])
    mean = total[0] / N

    variance = (
        total[1] - N * mean * mean
    ) / (N - 1)

    se = np.sqrt(variance / N)
    z = 2.5758293035489004

    print("Seed:", S)
    print("Integral estimate:", mean)
    print("Sample variance:", variance)

    print(
        f"99% confidence interval: "
        f"({mean-z*se:.12f}, {mean+z*se:.12f})"
    )
