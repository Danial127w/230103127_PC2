
# MPI Parallel Computing Lab

## Requirements

- Python 3.10
- Open MPI
- mpi4py
- NumPy
- psutil

## Installation

Install Open MPI:

```bash
brew install open-mpi
```

Install Python dependencies:

```bash
python -m pip install mpi4py numpy psutil
```

## Project Structure

```text
MPI_Parallel_Computing_Lab/
├── common.py
├── lab01_topology.py
├── lab02_eager_probe.py
├── lab03_buffer_bench.py
├── lab04_ring_overlap.py
├── lab05_tag_forensics.py
├── lab06_scatterv_repair.py
├── lab07_collective_sync.py
├── lab08_custom_op.py
├── lab09_mc_integral.py
├── lab10_stencil_2d.py
├── lab11_derived_vector.py
├── lab12_comm_split.py
├── lab13_mpi_io.py
└── lab14_dynamic_pool.py
```

## Execution

Run the scripts using mpirun.

Example:

```bash
mpirun -np 6 python lab01_topology.py
```

## Author

Danial Narbayev

