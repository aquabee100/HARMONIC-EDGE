from __future__ import annotations
import argparse, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
from r6_e2_objective_weights import METHODS, PROFILES

ap = argparse.ArgumentParser()
ap.add_argument('--output', required=True)
ap.add_argument('--job-dir', required=True)
ap.add_argument('--seeds', nargs='+', type=int, required=True)
ap.add_argument('--scales', nargs='+', default=['N30'])
ap.add_argument('--profiles', nargs='+', default=list(PROFILES))
ap.add_argument('--methods', nargs='+', default=list(METHODS))
ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--timeout', type=int, default=180)
a = ap.parse_args()

out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
job_dir = Path(a.job_dir); job_dir.mkdir(parents=True, exist_ok=True)
old = pd.read_csv(out) if out.exists() else pd.DataFrame()
done = set(zip(old.scale, old.seed.astype(int), old.profile, old.method)) if not old.empty else set()
rows = old.to_dict('records') if not old.empty else []

def job_path(scale, seed, profile, method):
    return job_dir / f'{scale}__{seed}__{profile}__{method}.json'

jobs=[]
for scale in a.scales:
    for seed in a.seeds:
        for profile in a.profiles:
            for method in a.methods:
                key=(scale,seed,profile,method)
                jp=job_path(*key)
                if key in done:
                    continue
                if jp.exists():
                    try:
                        row=json.loads(jp.read_text()); rows.append(row); done.add(key); continue
                    except Exception:
                        jp.unlink(missing_ok=True)
                jobs.append(key)

def run(job):
    scale,seed,profile,method=job
    jp=job_path(*job)
    cmd=[sys.executable,'r6_e2_single.py','--scale',scale,'--seed',str(seed),'--profile',profile,'--method',method,'--output',str(jp)]
    cp=subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
    if cp.returncode != 0:
        raise RuntimeError(f'{job} failed: {cp.stderr[-1200:]}')
    return json.loads(jp.read_text()), cp.stdout.strip()

failures=[]
with ThreadPoolExecutor(max_workers=a.workers) as ex:
    futs={ex.submit(run,j):j for j in jobs}
    for i,fut in enumerate(as_completed(futs),1):
        job=futs[fut]
        try:
            row,msg=fut.result(); rows.append(row)
            df=pd.DataFrame(rows).drop_duplicates(['scale','seed','profile','method'],keep='last').sort_values(['scale','profile','seed','method'])
            df.to_csv(out,index=False)
            print(f'[{i}/{len(jobs)}] {msg}',flush=True)
        except Exception as e:
            failures.append((job,str(e))); print(f'FAILED {job}: {e}',flush=True)
if failures:
    Path(str(out)+'.failures.json').write_text(json.dumps(failures,indent=2))
    print(f'{len(failures)} failures recorded',flush=True)
