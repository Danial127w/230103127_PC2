
"""Lab 4.3 — Parallel Binary File I/O."""

import os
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
count = 25_000

local = (
    np.arange(count, dtype=np.int64)
    + S
    + rank * 100_000
)

path = f"output_{S}.bin"

fh = MPI.File.Open(
    comm,
    path,
    MPI.MODE_CREATE | MPI.MODE_WRONLY
)

fh.Set_size(size * count * 8)

fh.Set_view(
    rank * count * 8,
    etype=MPI.INT64_T,
    filetype=MPI.INT64_T
)

fh.Write_all(local)
fh.Close()

comm.Barrier()

if rank == 0:
    data = np.fromfile(
        path,
        dtype=np.int64
    )

    expected = np.concatenate([
        np.arange(count, dtype=np.int64)
        + S + r * 100_000
        for r in range(size)
    ])

    assert np.array_equal(data, expected)

    print(
        f"PASS: read back {len(data)} "
        f"int64 values from {path}"
    )

    os.remove(path)
