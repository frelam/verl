#!/usr/bin/env python
"""Launch the second judge35b instance (16 NPUs) on the worker node via Ray (no ssh).

Pinned to 172.16.18.116, runs serve_judge35b_worker.sh detached (setsid) so it survives the
Ray task, then waits for its HTTP endpoint to answer /v1/models.
"""
import sys, time
import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

WORKER_IP = "172.16.18.116"
SCRIPT = "/opt/huawei/schedule-train/rft_work/serve_judge35b_worker.sh"
PORT = 8302

ray.init(address="auto", ignore_reinit_error=True)
wid = [n["NodeID"] for n in ray.nodes() if n["NodeManagerAddress"] == WORKER_IP]
assert wid, "worker node not in ray.nodes()"
wid = wid[0]

@ray.remote(num_cpus=1)
def launch():
    import subprocess, socket
    p = subprocess.Popen(["bash", SCRIPT], start_new_session=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(3)
    out = ""
    if p.poll() is not None:
        out = p.stdout.read()[-2000:]
    return socket.gethostname(), p.pid, out

@ray.remote(num_cpus=1)
def probe(port):
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
            return r.read(200).decode()
    except Exception as e:
        return "ERR " + repr(e)[:100]

print(ray.get(launch.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=wid, soft=False)).remote(), timeout=60))
t0 = time.time()
last = ""
while time.time() - t0 < 900:
    try:
        last = ray.get(probe.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=wid, soft=False)).remote(), timeout=30)
    except Exception as e:
        last = "probe err " + repr(e)[:100]
    print(f"[{time.time()-t0:.0f}s] {last[:160]}", flush=True)
    if "judge35b" in last:
        print("WORKER JUDGE READY")
        break
    time.sleep(15)
