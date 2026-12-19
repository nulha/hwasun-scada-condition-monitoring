"""Process pool whose load follows the other analysis runs.
The pool has `cap` processes, but at most limit() jobs are in flight: `cap` while no rev1_det_* or rev1_acc_* job is running (no
process whose command line matches 'rev1_det_|rev1_acc_'), otherwise `low`. The limit is re-evaluated every 30 s; pool processes
without a job wait on a queue and use no computing time. The jobs themselves are not touched (one job per process, as before)."""
import subprocess, time
from multiprocessing import Pool

def limit(cap=15, low=11):
    try: n = int(subprocess.run(["pgrep", "-fc", "rev1_det_|rev1_acc_"], capture_output=True, text=True).stdout.strip() or 0)
    except Exception: n = 1
    return cap if n == 0 else min(low, cap)

def run(job, jobs, init, cap=15, low=11, every=250):
    """Generator over the results of job(a) for a in jobs, in the order of completion."""
    it = iter(jobs); pending = []; t0 = tl = time.time(); done = 0; n = len(jobs); lim = limit(cap, low)
    print(f"pool of {cap} processes, {lim} jobs in flight at the start, {n} jobs", flush=True)
    with Pool(cap, initializer=init) as pool:
        while True:
            if time.time() - tl > 30:
                new = limit(cap, low); tl = time.time()
                if new != lim: print(f"{time.strftime('%H:%M:%S')} jobs in flight: {lim} -> {new}", flush=True)
                lim = new
            while len(pending) < lim:
                a = next(it, None)
                if a is None: break
                pending.append(pool.apply_async(job, (a,)))
            if not pending: break
            ready = [r for r in pending if r.ready()]
            if not ready: time.sleep(.1); continue
            for r in ready:
                pending.remove(r); done += 1
                if done % every == 0: print(f"{done}/{n} done, {time.time() - t0:.0f}s", flush=True)
                yield r.get()
