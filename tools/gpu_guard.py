"""GPU / RAM guard for long jobs on the laptop (8 Dec 2026): keeps runs from cooking the GPU or exhausting RAM.

Every POLL seconds it reads GPU temperature, utilisation and memory (nvidia-smi) and free RAM (psutil) and logs them.
  GPU too hot:   temperature >= HOT_C for HOT_FOR seconds -> SUSPEND the watched Python processes; RESUME when
                 temperature <= COOL_C. (Suspend, not kill: every job here is resumable but a pause loses nothing.)
  RAM too low:   free RAM < MIN_FREE_GB -> log a warning (jobs already retry on MemoryError; suspending would not
                 free memory).
Watched processes: python.exe processes whose command line contains any of the given substrings (default: any
script under studies/ or tests/), excluding this guard itself.

Usage (repository root):  python -I tools/gpu_guard.py [substring ...]        (Ctrl-C to stop; log: tools/gpu_guard_log.txt)
"""
import os, subprocess, sys, time

import psutil

POLL, HOT_C, HOT_FOR, COOL_C, MIN_FREE_GB = 30, 87, 120, 75, 1.5
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_guard_log.txt")


def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        t, u, mu, mt = (float(x) for x in out.strip().splitlines()[0].split(","))
        return t, u, mu, mt
    except Exception:
        return None


def watched(subs):
    me = os.getpid(); out = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["pid"] == me or "python" not in (p.info["name"] or "").lower():
                continue
            cl = " ".join(p.info["cmdline"] or [])
            if "gpu_guard" not in cl and any(s in cl for s in subs):
                out.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return out


def log(msg):
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


def main(subs):
    hot_since, paused = None, []
    log(f"guard start: hot >= {HOT_C} C for {HOT_FOR}s -> suspend, resume <= {COOL_C} C; watching {subs}")
    while True:
        g = gpu(); free = psutil.virtual_memory().available / 2 ** 30
        if g:
            t, u, mu, mt = g
            log(f"gpu {t:.0f} C {u:.0f}% {mu:.0f}/{mt:.0f} MiB | ram free {free:.1f} GB" + (" | PAUSED" if paused else ""))
            if t >= HOT_C and not paused:
                hot_since = hot_since or time.time()
                if time.time() - hot_since >= HOT_FOR:
                    paused = watched(subs)
                    for p in paused:
                        try: p.suspend()
                        except psutil.Error: pass
                    log(f"HOT: suspended {len(paused)} process(es)")
            elif t < HOT_C:
                hot_since = None
            if paused and t <= COOL_C:
                for p in paused:
                    try: p.resume()
                    except psutil.Error: pass
                log(f"cool again: resumed {len(paused)} process(es)"); paused = []
        else:
            log(f"nvidia-smi unavailable | ram free {free:.1f} GB")
        if free < MIN_FREE_GB:
            log(f"WARNING: free RAM {free:.1f} GB < {MIN_FREE_GB} GB")
        time.sleep(POLL)


if __name__ == "__main__":
    try:
        main(sys.argv[1:] or ["studies", "tests"])
    except KeyboardInterrupt:
        log("guard stopped")
