#!/usr/bin/env python
"""Watchdog for the local-judge RFT data chain (WD = /opt/huawei/schedule-train/rft_work).

Checks every tick (cron, 10m):
  - chain done?
  - judge_chain*.sh alive (else auto-restart judge_chain6.sh)
  - head :8301 and worker :8302 judge35b healthy (else restart them)
  - rewrite/filter progress moving (parse logs); stall -> alert, long stall -> auto-restart chain
Silent when healthy; stdout only when something is wrong or was fixed.
"""
import json, os, re, subprocess, sys, time, urllib.request

WD = '/opt/huawei/schedule-train/rft_work'
ROOT = '/opt/huawei/dataset/lhy/reasoning_RL'
PY = '/usr/local/python3.12.13/bin/python'
CLOG = f'{ROOT}/rft/judge_chain.log'
STATE_F = f'{WD}/.judge_watch_state.json'
now = time.time()


def load_state():
    try:
        return json.load(open(STATE_F))
    except Exception:
        return {}


def save_state(st):
    try:
        json.dump(st, open(STATE_F, 'w'))
    except Exception:
        pass


def alert(sig, msg, st, dedupe=7200):
    if st.get('sig') == sig and now - st.get('sig_ts', 0) < dedupe:
        return
    st['sig'], st['sig_ts'] = sig, now
    save_state(st)
    print(f'[judge-watch {time.strftime("%F %T")}] {msg}', flush=True)


def run(cmd, timeout=30, shell=False):
    try:
        return subprocess.run(cmd, shell=shell, capture_output=True, text=True, timeout=timeout)
    except Exception as e:
        return subprocess.CompletedProcess(cmd, 1, '', repr(e))


def http_models(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return 'judge35b' in r.read(400).decode()
    except Exception:
        return False


def main():
    st = load_state()
    st.setdefault('stall_ticks', 0)

    # 1) all done
    tail = run(['tail', '-1', CLOG]).stdout
    if 'JUDGE CHAIN DONE' in tail:
        alert('done', f'JUDGE CHAIN DONE: {tail.strip()[:150]}', st)
        return

    # 2) chain alive?
    chain_alive = bool(run(['pgrep', '-f', 'judge_chain[0-9]*\\.sh']).stdout.strip())
    worker_py = bool(run(['pgrep', '-f', 'rewrite_failed\\.py|filter_selected\\.py|build_sft_data2\\.py']).stdout.strip())
    if not chain_alive:
        if not worker_py:
            # nothing running at all -> auto-restart the chain (resumes from gen ckpt)
            p = subprocess.Popen(['bash', f'{WD}/judge_chain6.sh'], start_new_session=True,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            alert('chain_restarted', f'chain NOT running and no worker py -> restarted judge_chain6.sh (pid {p.pid}); last chain log: {tail.strip()[:140]}', st, dedupe=600)
        else:
            alert('chain_bash_missing', f'worker python running but judge_chain*.sh missing; last chain log: {tail.strip()[:140]}', st)
        # still continue to check judges

    # 3) judges
    if not http_models('http://127.0.0.1:8301/v1/models'):
        run(['bash', f'{ROOT}/rft/serve_judge35b.sh'], timeout=60)
        alert('local_judge_down', 'head judge35b :8301 DOWN -> restarted serve_judge35b.sh', st)
    if not http_models('http://172.16.18.116:8302/v1/models'):
        r = run([PY, f'{WD}/launch_judge_worker_via_ray.py'], timeout=120)
        alert('worker_judge_down', f'worker judge35b :8302 DOWN -> relaunched via ray: {(r.stdout or r.stderr)[-160:]}', st)

    # 4) progress: pick the phase that is actually running
    procs = run(['pgrep', '-af', 'rewrite_failed\\.py|filter_selected\\.py|build_sft_data2\\.py']).stdout
    if 'rewrite_failed.py' in procs:
        log = run(['tail', '-4', f'{WD}/rewrite_hard.log']).stdout
        if 'verifying' in log or '[rewrite] verified' in log:
            vm = re.findall(r'\[rewrite\] verified (\d+)/(\d+)', log)
            k = int(vm[-1][0]) if vm else 0
            prog_cnt = ('verify', k)
        else:
            m = None
            for line in log.splitlines()[::-1]:
                m = re.search(r'\[rewrite\] (\d+)/(\d+) generated', line)
                if m:
                    break
            prog_cnt = ('rewrite', int(m.group(1))) if m else ('rewrite', 0)
    elif 'filter_selected.py' in procs:
        flog = run(['tail', '-2', f'{WD}/filter_reasoning.log']).stdout
        fm = re.findall(r'\[filter_selected\] (\d+)/(\d+)', flog)
        prog_cnt = ('filter', int(fm[-1][0])) if fm else ('filter', 0)
    elif 'build_sft_data2.py' in procs:
        prog_cnt = 'build'
    else:
        prog_cnt = 'idle'

    sig_prog = '/'.join(map(str, prog_cnt)) if isinstance(prog_cnt, tuple) else str(prog_cnt)
    if st.get('last_prog') == sig_prog:
        st['stall_ticks'] = st.get('stall_ticks', 0) + 1
    else:
        st['stall_ticks'] = 0

    # running requests on both judges
    def running(port):
        t = run(['curl', '-s', '-m', '4', f'http://{"127.0.0.1" if port == 8301 else "172.16.18.116"}:{port}/metrics']).stdout
        return sum(int(float(x)) for x in re.findall(r'^vllm:num_requests_running\{[^}]*\} (\S+)', t, re.M))

    try:
        rq = running(8301) + running(8302)
    except Exception:
        rq = -1

    if st['stall_ticks'] >= 1:
        alert('stall', f'no progress for ~{st["stall_ticks"]*30}m: prog={sig_prog} running_req={rq} chain_alive={chain_alive}; chainlog={tail.strip()[:120]}', st, dedupe=3600)
    if st['stall_ticks'] >= 3:
        # ~90 min stuck -> hard restart: kill chain/worker pythons, relaunch chain6 (ckpt safe)
        for pat in ['judge_chain[0-9]*\\.sh', 'rewrite_failed\\.py']:
            pids = run(['pgrep', '-f', pat]).stdout.split()
            if pids:
                run(['kill'] + pids)
        time.sleep(2)
        p = subprocess.Popen(['bash', f'{WD}/judge_chain6.sh'], start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        alert('stall_restart', f'stalled ~{st["stall_ticks"]*30}m -> killed and relaunched judge_chain6.sh (pid {p.pid})', st, dedupe=600)
        st['stall_ticks'] = 0

    # error accumulation in gen ckpt (non-empty error messages only)
    ck = f'{WD}/rewrite_hard_traces.jsonl.gen_ckpt.jsonl'
    if os.path.exists(ck):
        r = run(['grep', '-cE', '"error": "[^"]', ck])
        try:
            ne = int(r.stdout.strip() or 0)
        except Exception:
            ne = 0
        nl = sum(1 for _ in open(ck, 'rb'))
        if nl and ne > 0.03 * nl and st.get('last_err_alert_ne') != ne:
            st['last_err_alert_ne'] = ne
            print(f'[judge-watch {time.strftime("%F %T")}] gen ckpt has {ne}/{nl} ({100*ne/nl:.1f}%) error rows; errored lines will be stripped and retried after phase2b', flush=True)

    st['last_prog'] = sig_prog
    save_state(st)


if __name__ == '__main__':
    main()
