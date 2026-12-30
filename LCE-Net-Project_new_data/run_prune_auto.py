"""Keep prune_pipeline.py running until it writes the final model.

- Starts the pipeline if it is not running, and does not start a second copy if one already is.
- Restarts it after a crash, waiting 60 s between attempts (up to 20 restarts).
- Output is appended to prune_results_log.txt.
- prune_pipeline.py skips runs already in prune_results/results.json, so a restart
  picks up at the next unfinished run. A run that was interrupted part-way starts over.

Usage:
  python run_prune_auto.py
"""
import datetime as dt
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = r'C:\Users\rishi\AppData\Local\Programs\Python\Python313\python.exe'
PIPELINE_ARGS = ['--data', './dataset_extracted', '--ckpt', 'best_model_final_new.pth',
                 '--budget', '90000', '--out_dir', 'prune_results']
LOG = os.path.join(HERE, 'prune_results_log.txt')
RESULTS = os.path.join(HERE, 'prune_results', 'results.json')
LOCK = os.path.join(HERE, 'run_prune_auto.pid')
MAX_RESTARTS = 20


def stamp(msg):
    line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def finished():
    try:
        with open(RESULTS, encoding='utf-8') as f:
            return 'final' in json.load(f)
    except (OSError, json.JSONDecodeError):
        return False


def pipeline_running():
    cmd = ("(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and "
           "$_.CommandLine -like '*prune_pipeline*' } | Measure-Object).Count")
    out = subprocess.run(['powershell', '-NoProfile', '-Command', cmd],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    return out.isdigit() and int(out) > 0


def another_supervisor_alive():
    if not os.path.exists(LOCK):
        return False
    try:
        with open(LOCK) as f:
            pid = int(f.read().strip())
    except ValueError:
        return False
    out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'],
                         capture_output=True, text=True).stdout
    return str(pid) in out


def main():
    if another_supervisor_alive():
        print('Another run_prune_auto.py is already running. Exiting.')
        return
    with open(LOCK, 'w') as f:
        f.write(str(os.getpid()))
    try:
        restarts = 0
        while not finished():
            if pipeline_running():
                time.sleep(60)
                continue
            stamp(f'starting prune_pipeline.py (attempt {restarts + 1})')
            with open(LOG, 'a', encoding='utf-8') as lf:
                proc = subprocess.Popen([PY, '-u', 'prune_pipeline.py', *PIPELINE_ARGS],
                                        cwd=HERE, stdout=lf, stderr=subprocess.STDOUT)
                rc = proc.wait()
            if finished():
                stamp(f'prune_pipeline.py finished (exit code {rc}); final model written')
                break
            restarts += 1
            stamp(f'prune_pipeline.py exited with code {rc} before finishing')
            if restarts > MAX_RESTARTS:
                stamp('too many restarts; giving up. Check the log above.')
                break
            time.sleep(60)
    finally:
        if os.path.exists(LOCK):
            os.remove(LOCK)


if __name__ == '__main__':
    sys.exit(main())
