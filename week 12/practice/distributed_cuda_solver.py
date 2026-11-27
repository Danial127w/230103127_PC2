
import os
import sys
import json
import math
import hashlib
import subprocess
import numpy as np

from mpi4py import MPI
from numba import cuda, float64

# Compile-time constants
TILE_DIM = 16
SHARED_DIM = TILE_DIM + 2
GLOBAL_NX = 512
GLOBAL_NY = 512
STEPS = 400
LAMBDA_DAMP = 0.15


def get_gpu_uuid() -> str:
    """Query active NVIDIA GPU UUID via nvidia-smi."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
        encoding="utf-8"
    )
    return out.strip().splitlines()[0].strip()


def derive_student_seed(github_user: str, gpu_uuid: str) -> int:
    """Derive deterministic 64-bit seed."""
    digest = hashlib.sha256(
        f"{github_user.strip()}::{gpu_uuid}".encode("utf-8")
    ).hexdigest()
    return int(digest[:16], 16)


def init_distributed_context(github_user: str):

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if size != 4:
        raise RuntimeError(
            f"Expected exactly 4 MPI ranks, got {size}."
        )

    cuda.select_device(0)

    gpu_uuid = get_gpu_uuid() if rank == 0 else None
    gpu_uuid = comm.bcast(gpu_uuid, root=0)

    instance_seed = derive_student_seed(
        github_user, gpu_uuid
    )

    cart_comm = comm.Create_cart(
        dims=[2, 2],
        periods=[False, False],
        reorder=False
    )

    coords = cart_comm.Get_coords(rank)

    nbr_up, nbr_down = cart_comm.Shift(0, 1)
    nbr_left, nbr_right = cart_comm.Shift(1, 1)

    if rank == 0:
        print("MPI Cartesian topology initialized")
        print(f"GPU UUID: {gpu_uuid}")
        print(f"INSTANCE_SEED: {instance_seed}")

    return (
        comm,
        cart_comm,
        rank,
        coords,
        nbr_up,
        nbr_down,
        nbr_left,
        nbr_right,
        instance_seed,
        gpu_uuid
    )

# ==============================================================================
# TASK 2: Seeded Heterogeneous Subdomain Initialization
# ==============================================================================

def initialize_subdomains(coords, instance_seed, nbr_up, nbr_down,
                          nbr_left, nbr_right):

    # Local domain with one ghost cell on each side
    ny, nx = 256, 256

    dx = 1.0 / 513.0
    dy = 1.0 / 513.0

    # Global coordinates for this rank, including ghost cells
    global_rows = coords[0] * ny + np.arange(-1, ny + 1)
    global_cols = coords[1] * nx + np.arange(-1, nx + 1)

    y = global_rows * dy
    x = global_cols * dx

    X, Y = np.meshgrid(x, y)

    # Deterministic parameters derived from student seed
    rng = np.random.default_rng(instance_seed)

    centers = rng.uniform(0.2, 0.8, size=(3, 2))
    amplitudes = rng.uniform(0.5, 1.0, size=3)

    # Spatially heterogeneous diffusivity: 0.08 to 0.24
    kappa = (
        0.16
        + 0.08 * np.sin(2.0 * np.pi * X)
        * np.cos(2.0 * np.pi * Y)
    )

    kappa = np.clip(kappa, 0.08, 0.24).astype(np.float64)

    # Initial Gaussian thermal pulses
    u = np.zeros((ny + 2, nx + 2), dtype=np.float64)

    for (cx, cy), amplitude in zip(centers, amplitudes):
        u += amplitude * np.exp(
            -((X - cx)**2 + (Y - cy)**2) / 0.01
        )

    # Localized source term
    source = np.exp(
        -((X - 0.5)**2 + (Y - 0.5)**2) / 0.005
    ).astype(np.float64)

    u = u.astype(np.float64)

    # Physical Dirichlet boundaries: u = 0
    if nbr_up == MPI.PROC_NULL:
        u[0, :] = 0.0

    if nbr_down == MPI.PROC_NULL:
        u[-1, :] = 0.0

    if nbr_left == MPI.PROC_NULL:
        u[:, 0] = 0.0

    if nbr_right == MPI.PROC_NULL:
        u[:, -1] = 0.0

    return u, kappa, source, dx, dy

# ==============================================================================
# TASK 3: GPU Halo Pack/Unpack Kernels & Pinned MPI Exchange
# ==============================================================================

@cuda.jit
def pack_halos_kernel(u, send_buf, ny, nx):
    idx = cuda.grid(1)

    if idx < nx:
        send_buf[0, idx] = u[1, idx + 1]
        send_buf[1, idx] = u[ny, idx + 1]

    if idx < ny:
        send_buf[2, idx] = u[idx + 1, 1]
        send_buf[3, idx] = u[idx + 1, nx]


@cuda.jit
def unpack_halos_kernel(u, recv_buf, ny, nx):
    idx = cuda.grid(1)

    if idx < nx:
        u[0, idx + 1] = recv_buf[0, idx]
        u[ny + 1, idx + 1] = recv_buf[1, idx]

    if idx < ny:
        u[idx + 1, 0] = recv_buf[2, idx]
        u[idx + 1, nx + 1] = recv_buf[3, idx]


def exchange_halos_async(
    u, cart_comm, neighbors, stream_boundary
):
    ny, nx = 256, 256

    nbr_up, nbr_down, nbr_left, nbr_right = neighbors

    # Device buffers
    send_dev = cuda.device_array(
        (4, 256), dtype=np.float64
    )
    recv_dev = cuda.device_array(
        (4, 256), dtype=np.float64
    )

    # Page-locked host buffers
    send_host = cuda.pinned_array(
        (4, 256), dtype=np.float64
    )
    recv_host = cuda.pinned_array(
        (4, 256), dtype=np.float64
    )

    recv_host.fill(0.0)

    threads = 256
    blocks = 1

    # Stage A: Pack GPU boundaries
    pack_halos_kernel[blocks, threads, stream_boundary](
        u, send_dev, ny, nx
    )

    send_dev.copy_to_host(
        send_host, stream=stream_boundary
    )

    stream_boundary.synchronize()

    # Stage B: Non-blocking MPI exchange
    requests = [
        cart_comm.Irecv(recv_host[0], source=nbr_up, tag=11),
        cart_comm.Irecv(recv_host[1], source=nbr_down, tag=10),
        cart_comm.Irecv(recv_host[2], source=nbr_left, tag=13),
        cart_comm.Irecv(recv_host[3], source=nbr_right, tag=12),

        cart_comm.Isend(send_host[0], dest=nbr_up, tag=10),
        cart_comm.Isend(send_host[1], dest=nbr_down, tag=11),
        cart_comm.Isend(send_host[2], dest=nbr_left, tag=12),
        cart_comm.Isend(send_host[3], dest=nbr_right, tag=13),
    ]

    return requests, recv_host, recv_dev, stream_boundary


def finish_halo_exchange(
    u, exchange_data
):
    requests, recv_host, recv_dev, stream_boundary = exchange_data

    # Stage C: Complete MPI communication
    MPI.Request.Waitall(requests)

    # Transfer received halos to GPU
    recv_dev.copy_to_device(
        recv_host, stream=stream_boundary
    )

    # Unpack received halos
    unpack_halos_kernel[1, 256, stream_boundary](
        u, recv_dev, 256, 256
    )

    stream_boundary.synchronize()

# ==============================================================================
# TASK 4: 2D Shared-Memory Tiled Stencil & Dual-Stream Orchestrator
# ==============================================================================

@cuda.jit
def tiled_stencil_kernel(
    u, kappa, source, out,
    dx, dy, dt,
    r_start, r_end, c_start, c_end
):
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y

    col = cuda.blockIdx.x * 16 + tx + 1
    row = cuda.blockIdx.y * 16 + ty + 1

    smem = cuda.shared.array(
        shape=(18, 18), dtype=float64
    )

    # Center cells
    smem[ty + 1, tx + 1] = u[row, col]

    # Top and bottom halo apron
    if ty == 0:
        smem[0, tx + 1] = u[row - 1, col]

    if ty == 15:
        smem[17, tx + 1] = u[row + 1, col]

    # Left and right halo apron
    if tx == 0:
        smem[ty + 1, 0] = u[row, col - 1]

    if tx == 15:
        smem[ty + 1, 17] = u[row, col + 1]

    # Corner apron cells
    if tx == 0 and ty == 0:
        smem[0, 0] = u[row - 1, col - 1]

    if tx == 15 and ty == 0:
        smem[0, 17] = u[row - 1, col + 1]

    if tx == 0 and ty == 15:
        smem[17, 0] = u[row + 1, col - 1]

    if tx == 15 and ty == 15:
        smem[17, 17] = u[row + 1, col + 1]

    # Synchronize all threads
    cuda.syncthreads()

    if (row >= r_start and row < r_end and
        col >= c_start and col < c_end):

        center = smem[ty + 1, tx + 1]

        up = smem[ty, tx + 1]
        down = smem[ty + 2, tx + 1]
        left = smem[ty + 1, tx]
        right = smem[ty + 1, tx + 2]

        kc = kappa[row, col]

        kup = 0.5 * (kc + kappa[row - 1, col])
        kdown = 0.5 * (kc + kappa[row + 1, col])
        kleft = 0.5 * (kc + kappa[row, col - 1])
        kright = 0.5 * (kc + kappa[row, col + 1])

        flux_x = (
            kright * (right - center)
            - kleft * (center - left)
        ) / (dx * dx)

        flux_y = (
            kdown * (down - center)
            - kup * (center - up)
        ) / (dy * dy)

        reaction = -LAMBDA_DAMP * center**3

        value = center + dt * (
            flux_x + flux_y
            + reaction + source[row, col]
        )

        out[row, col] = value


def step_overlapped(
    u, kappa, source, dx, dy,
    stream_interior, stream_boundary
):
    ny, nx = 256, 256

    dt = 1.0e-6

    out = cuda.device_array(
        (ny + 2, nx + 2), dtype=np.float64
    )

    # Preserve ghost cells
    out.copy_to_device(u, stream=stream_interior)

    threads = (16, 16)
    blocks = (16, 16)

    # Deep interior computation
    tiled_stencil_kernel[blocks, threads, stream_interior](
        u, kappa, source, out,
        dx, dy, dt,
        2, ny, 2, nx
    )

    # Boundary ring computation
    tiled_stencil_kernel[blocks, threads, stream_boundary](
        u, kappa, source, out,
        dx, dy, dt,
        1, ny + 1, 1, nx + 1
    )

    stream_interior.synchronize()
    stream_boundary.synchronize()

    return out

# ==============================================================================
# TASK 4 FIX: Correct Interior/Boundary Separation and MPI Overlap
# ==============================================================================

def step_overlapped(
    u, kappa, source, dx, dy,
    cart_comm, neighbors,
    stream_interior, stream_boundary,
    dt=1.0e-6
):
    ny, nx = 256, 256

    out = cuda.device_array(
        (ny + 2, nx + 2), dtype=np.float64
    )

    # Preserve existing values and ghost cells
    out.copy_to_device(u)

    # Stage A: Pack halos and start non-blocking MPI exchange
    exchange_data = exchange_halos_async(
        u, cart_comm, neighbors, stream_boundary
    )

    threads = (16, 16)
    blocks = (16, 16)

    # Stage B: Compute deep interior while MPI transfers are active
    tiled_stencil_kernel[blocks, threads, stream_interior](
        u, kappa, source, out,
        dx, dy, dt,
        2, ny, 2, nx
    )

    # Stage C: Wait for MPI and unpack received halos
    finish_halo_exchange(u, exchange_data)

    # Compute top boundary row
    tiled_stencil_kernel[blocks, threads, stream_boundary](
        u, kappa, source, out,
        dx, dy, dt,
        1, 2, 1, nx + 1
    )

    # Compute bottom boundary row
    tiled_stencil_kernel[blocks, threads, stream_boundary](
        u, kappa, source, out,
        dx, dy, dt,
        ny, ny + 1, 1, nx + 1
    )

    # Compute left boundary column
    tiled_stencil_kernel[blocks, threads, stream_boundary](
        u, kappa, source, out,
        dx, dy, dt,
        2, ny, 1, 2
    )

    # Compute right boundary column
    tiled_stencil_kernel[blocks, threads, stream_boundary](
        u, kappa, source, out,
        dx, dy, dt,
        2, ny, nx, nx + 1
    )

    stream_interior.synchronize()
    stream_boundary.synchronize()

    return out

# ==============================================================================
# TASK 2 FIX: Correct Global Coordinates
# ==============================================================================

def initialize_subdomains(coords, instance_seed, nbr_up, nbr_down,
                          nbr_left, nbr_right):

    ny, nx = 256, 256

    dx = 1.0 / 513.0
    dy = 1.0 / 513.0

    # Include ghost cells in the global coordinate mapping
    global_rows = coords[0] * ny + np.arange(258)
    global_cols = coords[1] * nx + np.arange(258)

    y = global_rows * dy
    x = global_cols * dx

    X, Y = np.meshgrid(x, y)

    rng = np.random.default_rng(instance_seed)

    centers = rng.uniform(0.2, 0.8, size=(3, 2))
    amplitudes = rng.uniform(0.5, 1.0, size=3)

    kappa = (
        0.16
        + 0.08 * np.sin(2.0 * np.pi * X)
        * np.cos(2.0 * np.pi * Y)
    )
    kappa = np.clip(kappa, 0.08, 0.24).astype(np.float64)

    u = np.zeros((258, 258), dtype=np.float64)

    for (cx, cy), amplitude in zip(centers, amplitudes):
        u += amplitude * np.exp(
            -((X - cx)**2 + (Y - cy)**2) / 0.01
        )

    source = np.exp(
        -((X - 0.5)**2 + (Y - 0.5)**2) / 0.005
    ).astype(np.float64)

    if nbr_up == MPI.PROC_NULL:
        u[0, :] = 0.0
    if nbr_down == MPI.PROC_NULL:
        u[-1, :] = 0.0
    if nbr_left == MPI.PROC_NULL:
        u[:, 0] = 0.0
    if nbr_right == MPI.PROC_NULL:
        u[:, -1] = 0.0

    return u, kappa, source, dx, dy

# ==============================================================================
# TASK 5A: Serialized Step and Distributed Metrics
# ==============================================================================

def step_serialized(
    u, kappa, source, dx, dy,
    cart_comm, neighbors,
    stream_boundary,
    dt=1.0e-6
):
    ny, nx = 256, 256

    # Exchange halos and wait for communication to finish
    exchange_data = exchange_halos_async(
        u, cart_comm, neighbors, stream_boundary
    )
    finish_halo_exchange(u, exchange_data)

    # Allocate output and preserve ghost cells
    out = cuda.device_array(
        (ny + 2, nx + 2), dtype=np.float64
    )
    out.copy_to_device(u)

    threads = (16, 16)
    blocks = (16, 16)

    # Update the complete local interior
    tiled_stencil_kernel[blocks, threads, stream_boundary](
        u, kappa, source, out,
        dx, dy, dt,
        1, ny + 1, 1, nx + 1
    )

    stream_boundary.synchronize()

    return out


def calculate_global_metrics(
    u, previous_u, dx, dy, cart_comm
):
    # Copy local arrays from GPU to CPU
    u_host = u.copy_to_host()
    previous_host = previous_u.copy_to_host()

    # Exclude ghost cells
    current = u_host[1:257, 1:257]
    previous = previous_host[1:257, 1:257]

    local_energy = np.sum(current) * dx * dy
    local_residual_sq = np.sum((current - previous) ** 2)

    local_values = np.array(
        [local_energy, local_residual_sq],
        dtype=np.float64
    )

    global_values = np.zeros(2, dtype=np.float64)

    cart_comm.Allreduce(
        local_values,
        global_values,
        op=MPI.SUM
    )

    global_energy = float(global_values[0])
    global_l2_residual = float(np.sqrt(global_values[1]))

    return global_energy, global_l2_residual

# ==============================================================================
# TASK 5B: Run Solver in Serialized and Overlapped Modes
# ==============================================================================

def run_solver(
    u_initial, kappa, source, dx, dy,
    cart_comm, neighbors,
    mode, dt=1.0e-6
):
    stream_interior = cuda.stream()
    stream_boundary = cuda.stream()

    u = cuda.to_device(u_initial.copy())
    energy_trace = []
    residual_trace = []

    previous_checkpoint = u.copy_to_host()

    start_time = MPI.Wtime()

    for step in range(1, STEPS + 1):
        previous_u = u

        if mode == "serialized":
            u = step_serialized(
                u, kappa, source, dx, dy,
                cart_comm, neighbors,
                stream_boundary, dt
            )

        elif mode == "overlapped":
            u = step_overlapped(
                u, kappa, source, dx, dy,
                cart_comm, neighbors,
                stream_interior, stream_boundary,
                dt
            )

        else:
            raise ValueError(f"Unknown execution mode: {mode}")

        if step % 100 == 0:
            energy, residual = calculate_global_metrics(
                u, previous_u, dx, dy, cart_comm
            )

            energy_trace.append(energy)
            residual_trace.append(residual)

            if cart_comm.Get_rank() == 0:
                print(
                    f"{mode} | Step {step:3d} | "
                    f"Energy: {energy:.12e} | "
                    f"L2 residual: {residual:.12e}"
                )

    elapsed = MPI.Wtime() - start_time

    return u, energy_trace, residual_trace, elapsed

# ==============================================================================
# TASK 5C: Main Execution and Result Comparison
# ==============================================================================

def main():
    github_user = sys.argv[1] if len(sys.argv) > 1 else "Danial127w"

    (
        comm, cart_comm, rank, coords,
        nbr_up, nbr_down, nbr_left, nbr_right,
        instance_seed, gpu_uuid
    ) = init_distributed_context(github_user)

    neighbors = (nbr_up, nbr_down, nbr_left, nbr_right)

    u_np, kappa_np, source_np, dx, dy = initialize_subdomains(
        coords, instance_seed,
        nbr_up, nbr_down, nbr_left, nbr_right
    )

    u_initial = u_np.copy()
    kappa = cuda.to_device(kappa_np)
    source = cuda.to_device(source_np)

    # Check the global maximum diffusion coefficient
    local_kappa_max = np.max(kappa_np[1:257, 1:257])
    global_kappa_max = cart_comm.allreduce(
        local_kappa_max, op=MPI.MAX
    )

    dt_max = min(dx * dx, dy * dy) / (4.0 * global_kappa_max)

    if rank == 0:
        print(f"Global kappa max: {global_kappa_max:.8f}")
        print(f"Chosen dt:        1.0e-6")
        print(f"Estimated dt max: {dt_max:.8e}")

    if 1.0e-6 >= dt_max:
        raise RuntimeError("Time step violates the diffusion stability limit.")

    # Run serialized mode
    if rank == 0:
        print("\\nStarting serialized execution...")

    u_serial, energy_serial, residual_serial, time_serial = run_solver(
        u_initial, kappa_np_device := kappa, source,
        dx, dy, cart_comm, neighbors, "serialized"
    )

    # Run overlapped mode from the same initial condition
    if rank == 0:
        print("\\nStarting overlapped execution...")

    u_overlap, energy_overlap, residual_overlap, time_overlap = run_solver(
        u_initial, kappa, source,
        dx, dy, cart_comm, neighbors, "overlapped"
    )

    # Compare final local arrays
    serial_host = u_serial.copy_to_host()
    overlap_host = u_overlap.copy_to_host()

    # Compare owned interior cells only; exclude ghost halos.
    serial_interior = serial_host[1:257, 1:257]
    overlap_interior = overlap_host[1:257, 1:257]
    difference = np.abs(serial_interior - overlap_interior)
    local_max_diff = np.max(difference)
    local_index = np.unravel_index(np.argmax(difference), difference.shape)

    print(
        f"Rank {rank}: interior max diff={local_max_diff:.12e}, "
        f"interior position={local_index}",
        flush=True
    )

    global_max_diff = cart_comm.allreduce(
        local_max_diff, op=MPI.MAX
    )

    # Use the slowest rank as the total execution time
    global_serial_time = cart_comm.allreduce(
        time_serial, op=MPI.MAX
    )
    global_overlap_time = cart_comm.allreduce(
        time_overlap, op=MPI.MAX
    )

    if rank == 0:
        print("\\n========== FINAL RESULTS ==========")
        print(f"Serialized time: {global_serial_time:.6f} seconds")
        print(f"Overlapped time: {global_overlap_time:.6f} seconds")
        print(f"Maximum final-state difference: {global_max_diff:.16e}")
        print(f"Parity check (< 1e-12): {global_max_diff < 1e-12}")
        print(f"Speedup: {global_serial_time / global_overlap_time:.4f}x")
        print("\\nOverlapped energy trace:")
        for i, value in enumerate(energy_overlap):
            print(f"Step {(i + 1) * 100}: {value:.12e}")

    # TASK 5: PTX assembly audit
    ptx_data = tiled_stencil_kernel.inspect_asm()
    ptx_text = "\\n".join(
        value if isinstance(value, str) else str(value)
        for value in ptx_data.values()
    ) if isinstance(ptx_data, dict) else str(ptx_data)

    ptx_counts = {
        "st.shared": ptx_text.count("st.shared"),
        "ld.shared": ptx_text.count("ld.shared"),
        "bar.sync": ptx_text.count("bar.sync"),
    }

    if rank == 0:
        print("\\n========== PTX AUDIT ==========")
        print(json.dumps(ptx_counts, indent=2))
        ptx_passed = all(value > 0 for value in ptx_counts.values())
        print(f"PTX audit passed: {ptx_passed}")

    cart_comm.Barrier()

if __name__ == "__main__":
    main()
