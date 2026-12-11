
"""Lab 1.2 — Eager Limit Threshold & Deadlock Trap."""

import os
import sys
import subprocess
import numpy as np
from mpi4py import MPI
from common import machine_seed, sha256_array

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
seed = machine_seed()


def probe_child(n):
    c = MPI.COMM_WORLD
    r = c.Get_rank()
    peer = 1 - r

    buf = np.full(n, r + 1, dtype=np.int64)
    c.Send(buf, dest=peer, tag=10)

    recv = np.empty_like(buf)
    c.Recv(recv, source=peer, tag=10)


if len(sys.argv) > 1 and sys.argv[1] == "--probe-child":
    probe_child(int(sys.argv[2]))
    raise SystemExit(0)


if comm.Get_size() != 2:
    if rank == 0:
        print("ERROR: Run with -np 2")
    raise SystemExit(1)


if rank == 0:
    print(f"Machine seed: {seed}")

    sizes = [2**k for k in range(4, 21)]
    boundary = None

    for n in sizes:
        cmd = [
            "mpirun",
            "-np", "2",
            sys.executable,
            os.path.abspath(__file__),
            "--probe-child",
            str(n)
        ]

        try:
            subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
                check=True
            )

        except subprocess.TimeoutExpired:
            boundary = n * 8
            print(
                f"Blocking Send timed out: "
                f"{n} values, {n*8} bytes"
            )
            break

        except subprocess.CalledProcessError:
            print("Nested MPI probe failed.")
            break

    if boundary is None:
        print("No deadlock observed in tested sizes.")
    else:
        print(f"First observed timeout: {boundary} bytes")


send = np.full(1024, seed + rank, dtype=np.int64)
recv = np.empty_like(send)

comm.Sendrecv(
    sendbuf=send,
    dest=1-rank,
    sendtag=20,
    recvbuf=recv,
    source=1-rank,
    recvtag=20
)

expected = np.full(
    1024,
    seed + (1-rank),
    dtype=np.int64
)

assert np.array_equal(recv, expected)

print(
    f"Rank {rank}: Sendrecv verified "
    f"SHA256={sha256_array(recv)}",
    flush=True
)
