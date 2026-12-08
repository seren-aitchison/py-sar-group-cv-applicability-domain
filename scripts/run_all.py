import subprocess
import sys
import time

scripts = ["scripts/01_sar_group_cv_and_ad.py"]
for scr in scripts:
    t0 = time.perf_counter()
    res = subprocess.run([sys.executable, scr], check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Failed running {scr} (exit code {res.returncode})")
    print(f"Completed {scr} in {time.perf_counter() - t0:.2f}s")
