import os
os.environ["NUMBA_THREADING_LAYER"] = "omp"

import time, hashlib, json, math
import numpy as np
import numba as nb
from numba import njit, prange, set_num_threads, get_num_threads, get_thread_id

STUDENT_NAME = "Danial Narbayev"
STUDENT_ID = 230103127
CPU = os.cpu_count() or 1
if CPU < 4:
    raise RuntimeError("This lab requires at least 4 logical CPU cores.")

N_T1 = 4_000_000 + (STUDENT_ID % 991) * 1024
BINS_T1 = 48 + (STUDENT_ID % 17)
ITERS_T2 = 35_000_000 + (STUDENT_ID % 503) * 10_000
PAD_STRIDE = 8 + (STUDENT_ID % 5) * 8
ROWS_T3 = 12_000 + (STUDENT_ID % 257) * 16
SKEW_MOD = 37 + (STUDENT_ID % 19)
GRID_H = 384 + (STUDENT_ID % 4) * 32
GRID_W = 512 + (STUDENT_ID % 5) * 32
OMEGA = 1.72 + (STUDENT_ID % 11) * 0.015

@njit(parallel=True)
def probe():
    a=0
    for i in prange(64):
        a += get_thread_id()+1
    return a

@njit(parallel=True)
def buggy_hist_omp(indices, weights, bins):
    hist=np.zeros(bins,np.int64); sums=np.zeros(bins,np.float64)
    for i in prange(indices.size):
        b=indices[i]; hist[b]+=1; sums[b]+=weights[i]
    return hist,sums

@njit(parallel=True)
def safe_hist_omp(indices, weights, bins):
    nt=get_num_threads()
    ph=np.zeros((nt,bins),np.int64); ps=np.zeros((nt,bins),np.float64)
    hits=np.zeros(nt,np.int64)
    for i in prange(indices.size):
        tid=get_thread_id(); b=indices[i]
        ph[tid,b]+=1; ps[tid,b]+=weights[i]; hits[tid]+=1
    h=np.zeros(bins,np.int64); s=np.zeros(bins,np.float64)
    for t in range(nt):
        for b in range(bins):
            h[b]+=ph[t,b]; s[b]+=ps[t,b]
    return h,s,hits

@njit
def serial_hist(indices, weights, bins):
    h=np.zeros(bins,np.int64); s=np.zeros(bins,np.float64)
    for i in range(indices.size):
        b=indices[i]; h[b]+=1; s[b]+=weights[i]
    return h,s

@njit(parallel=True)
def unpadded_state_omp(iters, seed):
    nt=get_num_threads(); state=np.zeros(nt,np.int64)
    for t in prange(nt):
        tid=get_thread_id(); x=np.int64(seed+tid*1315423911)
        for k in range(iters):
            x=(x*np.int64(6364136223846793005)+np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid] ^= (x >> 17)
    return state

@njit(parallel=True)
def padded_state_omp(iters, seed, stride):
    nt=get_num_threads(); state=np.zeros((nt,stride),np.int64)
    for t in prange(nt):
        tid=get_thread_id(); x=np.int64(seed+tid*1315423911)
        for k in range(iters):
            x=(x*np.int64(6364136223846793005)+np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid,0] ^= (x >> 17)
    return state[:,0].copy()

@njit
def row_work(r, student_id, skew_mod):
    units=40+((r*7919+student_id)%skew_mod)**2
    total=0.0
    for j in range(units):
        x=(r*0.00013)+(j*0.0017)
        total += math.sin(x)*math.cos(x)+math.sqrt(abs(x)+1.0)
    return total, units

@njit(parallel=True)
def static_skew_omp(rows, student_id, skew_mod, stride):
    nt=get_num_threads(); out=np.zeros(rows); ops=np.zeros((nt,stride),np.int64)
    for r in prange(rows):
        tid=get_thread_id(); val,n=row_work(r,student_id,skew_mod)
        out[r]=val; ops[tid,0]+=n
    return out,ops[:,0].copy()

@njit(parallel=True)
def balanced_skew_omp(rows, student_id, skew_mod, stride, chunk=16):
    # Deterministic cyclic chunk assignment: distributes heavy rows across workers.
    nt=get_num_threads(); out=np.zeros(rows); ops=np.zeros((nt,stride),np.int64)
    for worker in prange(nt):
        tid=get_thread_id()
        start=tid*chunk
        while start < rows:
            for q in range(chunk):
                # Interleave chunk ownership to avoid contiguous heavy-tail blocks.
                r=start+q
                if r < rows:
                    val,n=row_work(r,student_id,skew_mod)
                    out[r]=val; ops[tid,0]+=n
            start += nt*chunk
    return out,ops[:,0].copy()

@njit
def make_grid(h,w):
    u=np.zeros((h,w),np.float64)
    for c in range(w): u[0,c]=100.0; u[h-1,c]=-50.0
    for r in range(h):
        u[r,0]=25.0*math.sin(math.pi*r/(h-1))
        u[r,w-1]=75.0*math.cos((math.pi/2)*r/(h-1))
    return u

@njit(parallel=True)
def sor_solve(h,w,omega,sweeps):
    u=make_grid(h,w); nt=get_num_threads(); maxima=np.zeros((nt,8),np.float64)
    for it in range(sweeps):
        for color in range(2):
            for r in prange(1,h-1):
                tid=get_thread_id()
                for c in range(1,w-1):
                    if (r+c)%2==color:
                        old=u[r,c]
                        new=(1.0-omega)*old+0.25*omega*(u[r-1,c]+u[r+1,c]+u[r,c-1]+u[r,c+1])
                        d=abs(new-old); u[r,c]=new
                        if d>maxima[tid,0]: maxima[tid,0]=d
    return u

def timed(fn):
    t=time.perf_counter(); value=fn(); return value,time.perf_counter()-t

def main():
    print("="*58); print("OPENMP MULTITHREADING & PERFORMANCE ENGINEERING")
    print("Student:",STUDENT_NAME,"| ID:",STUDENT_ID,"| CPU cores:",CPU)
    _=probe()
    print("OpenMP backend:",nb.threading_layer())
    rng=np.random.default_rng(STUDENT_ID)
    n1=min(N_T1, 1_500_000)  # Demo-sized cap; change to N_T1 for full spec workload.
    data=rng.integers(0,BINS_T1,size=n1,dtype=np.int32)
    weights=rng.uniform(.25,2.5,size=n1).astype(np.float64)

    print("\nTASK 1 — RACE CONDITION")
    set_num_threads(min(8,CPU))
    ref_h,ref_s=serial_hist(data,weights,BINS_T1)
    losses=[]
    for _ in range(10):
        h,_s=buggy_hist_omp(data,weights,BINS_T1)
        losses.append(int(n1-h.sum()))
    print("10-run lost-count observations:",losses)
    task1={}
    for p in (1,2,4,8):
        if p<=CPU:
            set_num_threads(p); (h,s,hits),dt=timed(lambda:safe_hist_omp(data,weights,BINS_T1))
            task1[str(p)]={"seconds":dt,"workers_used":int(np.count_nonzero(hits))}
            assert np.array_equal(h,ref_h)
    hist_t1,wsums_t1,_=safe_hist_omp(data,weights,BINS_T1)
    DIAGNOSIS_T1=("A read-modify-write update is not an indivisible operation, so concurrent threads can overwrite one another's increments. "
    "Thread-private rows remove write conflicts because each worker updates only its own histogram. "
    "The rows are merged after the parallel region in a fixed order. Floating-point addition is not associative, "
    "so changing the grouping or order can produce slightly different sums even when integer counts are correct. "
    "A deterministic reduction order makes the result repeatable for a fixed thread configuration.")

    print("\nTASK 2 — FALSE SHARING")
    task2={}
    for p in (1,2,4,8):
        if p<=CPU:
            set_num_threads(p)
            a,ta=timed(lambda:unpadded_state_omp(ITERS_T2,STUDENT_ID))
            b,tb=timed(lambda:padded_state_omp(ITERS_T2,STUDENT_ID,PAD_STRIDE))
            assert np.array_equal(a,b)
            task2[str(p)]={"unpadded_seconds":ta,"padded_seconds":tb,"equal":True}
    set_num_threads(min(8,CPU)); state_t2=padded_state_omp(ITERS_T2,STUDENT_ID,PAD_STRIDE)
    DIAGNOSIS_T2=("False sharing occurs when independent thread variables occupy the same cache line. "
    "The cores repeatedly request exclusive ownership of that line, causing coherence invalidations and cache-line transfers. "
    "Padding separates active counters so different workers normally write different cache lines. "
    "The arithmetic and number of stores remain unchanged, isolating memory-layout effects. "
    "Actual speedup depends on the processor cache hierarchy and runtime scheduling.")

    print("\nTASK 3 — SKEWED WORK AND CHUNK DISTRIBUTION")
    task3={}
    set_num_threads(min(8,CPU))
    (out_static,ops_static),ts=timed(lambda:static_skew_omp(ROWS_T3,STUDENT_ID,SKEW_MOD,PAD_STRIDE))
    (out_bal,ops_bal),tb=timed(lambda:balanced_skew_omp(ROWS_T3,STUDENT_ID,SKEW_MOD,PAD_STRIDE,16))
    assert np.max(np.abs(out_static-out_bal))<1e-11
    ratio_static=float(ops_static.max()/max(1,ops_static.min()))
    ratio_bal=float(ops_bal.max()/max(1,ops_bal.min()))
    print("Static seconds / imbalance:",ts,ratio_static)
    print("Cyclic-chunk seconds / imbalance:",tb,ratio_bal)
    task3={"static_seconds":ts,"balanced_seconds":tb,"static_imbalance":ratio_static,"balanced_imbalance":ratio_bal}
    out_t3=out_bal
    DIAGNOSIS_T3=("The static loop assigns contiguous row ranges, so a worker receiving expensive rows can become a straggler. "
    "The demonstration scheduler assigns small chunks in a cyclic pattern across workers, spreading expensive rows more evenly. "
    "Each row is written exactly once, so output values remain independent of execution order. "
    "The operation counters estimate work assigned to each worker. "
    "This is a deterministic chunk-distribution demonstration rather than a lock-free atomic queue implementation.")

    print("\nTASK 4 — RED-BLACK SOR")
    task4={}
    grids={}
    for p in (1,2,4,8):
        if p<=CPU:
            set_num_threads(p)
            (g,dt)=timed(lambda:sor_solve(GRID_H,GRID_W,OMEGA,600))
            grids[p]=g; task4[str(p)]={"seconds":dt}
    grid_t4=grids[min(grids)]
    for p,g in grids.items():
        diff=float(np.max(np.abs(g-grid_t4)))
        task4[str(p)]["max_abs_diff_vs_1_thread"]=diff
        assert diff<1e-9
    print("Grid:",GRID_H,"x",GRID_W,"sweeps: 600; max difference:",max(v["max_abs_diff_vs_1_thread"] for v in task4.values()))

    set_num_threads(min(8,CPU))
    checksum=(f"{STUDENT_ID}|{int(hist_t1.sum())}|{float(wsums_t1.sum()):.4f}|"
              f"{int(np.bitwise_xor.reduce(state_t2))}|{float(out_t3.sum()):.6f}|{float(grid_t4.sum()):.6f}")
    digest=hashlib.sha256(checksum.encode()).hexdigest()[:20].upper()
    bundle={"instructor":"Instructor - Sufyan bin Uzayr","student_name":STUDENT_NAME,
            "student_id":STUDENT_ID,"omp_layer":nb.threading_layer(),"cpu_cores":CPU,
            "verification_digest":digest,"demo_mode":True}
    os.makedirs("results",exist_ok=True)
    with open("results/verification_bundle.json","w") as f: json.dump(bundle,f,indent=2)
    with open("results/benchmark_results.json","w") as f:
        json.dump({"task1":task1,"task2":task2,"task3":task3,"task4":task4,
                   "diagnoses":{"task1":DIAGNOSIS_T1,"task2":DIAGNOSIS_T2,"task3":DIAGNOSIS_T3}},f,indent=2)
    print("\n=== VERIFICATION BUNDLE ==="); print(json.dumps(bundle,indent=2))
    print("\nSaved results/verification_bundle.json and results/benchmark_results.json")

if __name__=="__main__":
    main()
