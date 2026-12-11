
"""Lab 3.1 — Custom MPI Reduction Operator (Top-K Merge)."""

import numpy as np
from mpi4py import MPI
from common import machine_seed

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

if size != 6:
    if rank == 0:
        print("Run with -np 6")
    raise SystemExit(1)

S = machine_seed()
K = 12

rng = np.random.default_rng(S + rank * 7919)
values = rng.random(50_000)

local = np.sort(np.unique(values))[-K:]
local = np.pad(
    local,
    (K - len(local), 0),
    constant_values=-np.inf
)


def merge_top(a, b, datatype):
    merged = np.concatenate((a, b))
    unique = np.unique(merged)
    top = np.sort(unique)[-K:]

    out = np.full(K, -np.inf)
    out[-len(top):] = top

    a[:] = out


op = MPI.Op.Create(
    merge_top,
    commute=True
)

send = np.ascontiguousarray(
    local,
    dtype=np.float64
)

recv = np.empty(K, dtype=np.float64)

comm.Reduce(
    send,
    recv,
    op=op,
    root=0
)

if rank == 0:
    all_values = np.concatenate([
        np.random.default_rng(S + r * 7919).random(50_000)
        for r in range(size)
    ])

    expected = np.sort(np.unique(all_values))[-K:]

    assert np.array_equal(recv[-K:], expected)

    print("Distributed Top-12:", recv[-K:])
    print("Central verification: PASS")

op.Free()
