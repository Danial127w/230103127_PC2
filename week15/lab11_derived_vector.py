
"""Lab 4.1 — Strided Column Extraction using MPI Vector Datatype."""

import numpy as np
import hashlib
from mpi4py import MPI
from common import machine_seed

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

if size != 2:
    if rank == 0:
        print("Run with -np 2")
    raise SystemExit(1)

S = machine_seed()

rows = 1000
cols = 1000
c = S % cols

dtype = MPI.DOUBLE.Create_vector(
    rows,
    1,
    cols
)

dtype.Commit()

if rank == 0:
    matrix = np.random.default_rng(S).random(
        (rows, cols),
        dtype=np.float64
    )

    comm.Send(
        [matrix, 1, dtype],
        dest=1,
        tag=7
    )

else:
    received = np.empty(rows, dtype=np.float64)

    comm.Recv(
        received,
        source=0,
        tag=7
    )

    expected = np.random.default_rng(S).random(
        (rows, cols),
        dtype=np.float64
    )[:, c]

    assert np.array_equal(received, expected)

    checksum = hashlib.sha256(
        received.tobytes()
    ).hexdigest()

    print(
        f"Column {c} verified successfully."
    )

    print("SHA256:", checksum)

dtype.Free()
