# OpenMP Python Lab — Demo Project

Student: Narbayev Danial  
Student ID: 230103127  
Instructor: Sufyan bin Uzayr

## Run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

On macOS Apple Silicon, install an OpenMP runtime first:
```bash
brew install libomp
export DYLD_LIBRARY_PATH="$(brew --prefix libomp)/lib:$DYLD_LIBRARY_PATH"
python main.py
```

The script writes `results/verification_bundle.json` and `results/benchmark_results.json`.

## Important demo notes
- `N_T1` is capped to 1.5 million items in this demo to reduce runtime. Remove `min(...)` in `main.py` to use the full assignment-sized input.
- Task 3 uses deterministic cyclic chunk distribution, not a lock-free atomic work queue. The diagnostic states this explicitly.
- Timing, thread participation, and the verification digest are generated only when run on the local machine. Do not treat example or predicted timings as measured results.
- The OpenMP backend must initialize successfully; the script intentionally fails rather than silently falling back to another threading layer.
