
"""Lab 2.2 — Uneven Scatterv / Gatherv."""

import numpy as np
from mpi4py import MPI
from common import machine_seed

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

S = machine_seed()
L = 1000 + (S % 313)

q, r = divmod(L, size)

counts = np.array(
    [q + (i < r) for i in range(size)],
    dtype=np.int32
)

displs = np.zeros(size, dtype=np.int32)
displs[1:] = np.cumsum(counts[:-1])

if rank == 0:
    global_arr = np.linspace(
        0, 1, L,
        dtype=np.float64
    )
    out = np.empty(L, dtype=np.float64)
else:
    global_arr = None
    out = None

local = np.empty(
    int(counts[rank]),
    dtype=np.float64
)

comm.Scatterv(
    [global_arr, counts, displs, MPI.DOUBLE]
    if rank == 0 else None,
    local,
    root=0
)

local = np.sin(local) + rank

comm.Gatherv(
    local,
    [out, counts, displs, MPI.DOUBLE]
    if rank == 0 else None,
    root=0
)

if rank == 0:
    expected = np.empty(L, dtype=np.float64)

    for i in range(size):
        start = int(displs[i])
        end = int(displs[i] + counts[i])

        expected[start:end] = (
            np.sin(global_arr[start:end]) + i
        )

    assert np.array_equal(out, expected)

    print(
        f"PASS: L={L}, P={size}, "
        f"counts={counts.tolist()}, "
        f"displacements={displs.tolist()}"
    )

    print("Scatterv and Gatherv verification passed.")
