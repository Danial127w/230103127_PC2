
import hashlib
import getpass
import socket
import os
import numpy as np
from mpi4py import MPI


def machine_seed():
    raw = f"{getpass.getuser()}@{socket.gethostname()}".encode()
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)


def print_identity(comm=MPI.COMM_WORLD, seed=None):
    if seed is None:
        seed = machine_seed()

    rank = comm.Get_rank()

    print(
        f"rank={rank} "
        f"user={getpass.getuser()} "
        f"host={socket.gethostname()} "
        f"seed={seed} "
        f"pid={os.getpid()}",
        flush=True
    )

    return seed


def sha256_array(a):
    return hashlib.sha256(
        np.ascontiguousarray(a).view(np.uint8)
    ).hexdigest()
