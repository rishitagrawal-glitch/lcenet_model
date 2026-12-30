"""Watch Google Antigravity and the pruning job, and keep a status log.

Each poll records:
  - how many Antigravity.exe processes are running
  - the newest step in Antigravity's active conversation transcript
  - whether prune_pipeline.py is running, which runs are finished, and the last log line

A row is appended to antigravity_status.md only when something changed.

Usage:
  python antigravity_watch.py            # poll every 60 s until stopped
  python antigravity_watch.py --once     # one poll, print the result, exit
  python antigravity_watch.py --interval 300
"""
import argparse
import datetime as dt
import glob
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
AG_ROOT = os.path.join(os.environ.get('USERPROFILE', ''), '.gemini', 'antigravity')
STATUS = os.path.join(HERE, 'antigravity_status.md')
PRUNE_LOG = os.path.join(HERE, 'prune_results_log.txt')
PRUNE_RESULTS = os.path.join(HERE, 'prune_results', 'results.json')


def now():
    return dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def powershell(cmd):
    out = subprocess.run(['powershell', '-NoProfile', '-Command', cmd],
                         capture_output=True, text=True, timeout=60)
    return out.stdout.strip()


def antigravity_process_count():
    out = powershell('(Get-Process Antigravity -ErrorAction SilentlyContinue | Measure-Object).Count')
    return int(out) if out.isdigit() else 0


def prune_process_count():
    cmd = ("(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and "
           "$_.CommandLine -like '*prune_pipeline*' } | Measure-Object).Count")
    out = powershell(cmd)
    return int(out) if out.isdigit() else 0


def latest_transcript():
    paths = glob.glob(os.path.join(AG_ROOT, 'brain', '*', '.system_generated', 'logs', 'transcript.jsonl'))
    return max(paths, key=os.path.getmtime) if paths else None


def last_json_line(path):
    last = None
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.strip():
                last = line
    if last is None:
        return None
    try:
        return json.loads(last)
    except json.JSONDecodeError:
        return None


def describe_step(step):
    tools = [c.get('name') for c in (step.get('tool_calls') or [])]
    text = (step.get('content') or step.get('thinking') or '').strip().replace('\n', ' ')
    parts = [f"step {step.get('step_index')} {step.get('source')}/{step.get('type')}",
             f"at {step.get('created_at')} (UTC)"]
    if tools:
        parts.append(f"tools={','.join(tools)}")
    if text:
        parts.append(':: ' + text[:140])
    return ' '.join(parts)


def prune_progress():
    runs, final = [], False
    if os.path.exists(PRUNE_RESULTS):
        try:
            with open(PRUNE_RESULTS, encoding='utf-8') as f:
                results = json.load(f)
            runs = sorted(results.get('runs', {}).keys())
            final = 'final' in results
        except (json.JSONDecodeError, OSError):
            pass
    last_line, n_lines = '', 0
    if os.path.exists(PRUNE_LOG):
        with open(PRUNE_LOG, encoding='utf-8', errors='replace') as f:
            lines = [ln.rstrip() for ln in f if ln.strip()]
        n_lines = len(lines)
        last_line = lines[-1].strip() if lines else ''
    return runs, final, last_line, n_lines


def snapshot():
    tp = latest_transcript()
    step = last_json_line(tp) if tp else None
    runs, final, last_line, n_lines = prune_progress()
    return dict(
        ag_procs=antigravity_process_count(),
        ag_step=step.get('step_index') if step else None,
        ag_desc=describe_step(step) if step else 'no transcript found',
        prune_procs=prune_process_count(),
        prune_runs=runs,
        prune_final=final,
        prune_last=last_line,
        prune_log_lines=n_lines,
    )


def signature(s):
    return (s['ag_procs'], s['ag_step'], s['prune_procs'], tuple(s['prune_runs']), s['prune_final'])


def append_row(s):
    header = not os.path.exists(STATUS)
    clean = lambda t: str(t).replace('|', '/')
    with open(STATUS, 'a', encoding='utf-8') as f:
        if header:
            f.write('# Antigravity and pruning status log\n\n')
            f.write('| time | Antigravity procs | Antigravity last step | prune running | prune runs done | final | last prune log line |\n')
            f.write('|---|---|---|---|---|---|---|\n')
        f.write(f"| {now()} | {s['ag_procs']} | {clean(s['ag_desc'])} | {s['prune_procs']} | "
                f"{clean(', '.join(s['prune_runs']) or '-')} | {'yes' if s['prune_final'] else 'no'} | "
                f"{clean(s['prune_last'])} |\n")


def poll_once(last_sig):
    s = snapshot()
    print(f"[{now()}] Antigravity procs={s['ag_procs']} step={s['ag_step']} | "
          f"prune procs={s['prune_procs']} runs={len(s['prune_runs'])} final={s['prune_final']}")
    sig = signature(s)
    if sig != last_sig:
        append_row(s)
        print(f"  logged change -> {STATUS}")
    return sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--interval', type=int, default=60)
    a = ap.parse_args()
    last_sig = None
    while True:
        try:
            last_sig = poll_once(last_sig)
        except Exception as e:  # keep watching even if one poll fails
            print(f'[{now()}] poll failed: {e!r}')
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == '__main__':
    main()
