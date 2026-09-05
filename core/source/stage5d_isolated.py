"""Subprocess isolation for stable repeated SciPy optimization runs."""
from __future__ import annotations
import json, os, subprocess, sys, tempfile
from pathlib import Path


def run_isolated(trace_dir,scale,seed,method,demand_scale,config_hash,temp_dir):
    temp_dir=Path(temp_dir); temp_dir.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix=f'{scale}_{seed}_{method}_',suffix='.json',dir=temp_dir)
    os.close(fd)
    output=Path(name)
    output.unlink(missing_ok=True)
    script=Path(__file__).resolve().with_name('stage5d_single_run.py')
    cmd=[
        sys.executable,str(script),'--trace-dir',str(Path(trace_dir).resolve()),
        '--scale',str(scale),'--seed',str(int(seed)),'--method',str(method),
        '--demand-scale',str(float(demand_scale)),'--config-hash',str(config_hash),
        '--output-json',str(output),
    ]
    env=os.environ.copy()
    env['OMP_NUM_THREADS']='1'
    env['OPENBLAS_NUM_THREADS']='1'
    env['MKL_NUM_THREADS']='1'
    env['NUMEXPR_NUM_THREADS']='1'
    proc=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=3600)
    if proc.returncode!=0:
        output.unlink(missing_ok=True)
        raise RuntimeError(
            f'isolated run failed ({scale}, seed={seed}, {method})\n'
            f'stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}'
        )
    if not output.exists():
        raise RuntimeError('isolated run completed without output JSON')
    data=json.loads(output.read_text(encoding='utf-8'))
    output.unlink(missing_ok=True)
    return data['summary'],data['strata'],data['priority']
