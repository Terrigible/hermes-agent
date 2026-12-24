"""What the restart-safe worker loads and walks before its job runs.

Most fires end without waking an agent, so the worker's own startup is their cost. Collection is
paused while the process loads and the loaded heap is frozen for the run, and the gateway's startup
module is loaded only for a profile whose config declares hooks (the positive case is
test_external_worker_config_hooks.py). Runs in a fresh interpreter: this one has collected, and
already holds whatever other tests imported.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]

_WORKER = r"""
import gc, json, os, sys
home, tmp = sys.argv[1:]
os.environ["HERMES_HOME"] = home
import cron.scheduler as sched
loading = gc.isenabled()
from cron import executions
executions.adopt_claimed_execution = lambda execution_id: {"id": execution_id, "status": "running"}
seen = {}
def run_one_job(job, **_kw):
    seen.update(collecting=gc.isenabled(), frozen=gc.get_freeze_count() > 0,
                gateway_startup="gateway.run_startup" in sys.modules)
    return True
sched.run_one_job = run_one_job
payload = os.path.join(tmp, "payload.json")
with open(payload, "w", encoding="utf-8") as f:
    json.dump({"job": {"id": "job-1", "execution_id": "exec-1"}, "profile_home": home, "multiplex_active": False}, f)
from pathlib import Path
assert sched._run_external_worker_payload(Path(payload), Path(tmp) / "exec-1.ready") is True
print(json.dumps(dict(seen, collecting_while_loading=loading)))
"""


def _worker(tmp_path, env_marker: dict) -> dict:
    home = tmp_path / "home"
    home.mkdir()
    proc = subprocess.run([sys.executable, "-c", _WORKER, str(home), str(tmp_path)], capture_output=True, text=True,
                          timeout=120, cwd=_REPO, check=False, env={**os.environ, **env_marker})
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_worker_loads_without_collecting_and_runs_with_the_loaded_heap_frozen(tmp_path):
    seen = _worker(tmp_path, {"_HERMES_CRON_WORKER_BOOT": "1"})
    assert seen["collecting_while_loading"] is False
    assert (seen["collecting"], seen["frozen"]) == (True, True)
    assert seen["gateway_startup"] is False, "a profile without hooks loaded the gateway's startup module"


def test_importing_cron_outside_the_worker_leaves_collection_alone(tmp_path):
    seen = _worker(tmp_path, {})
    assert (seen["collecting_while_loading"], seen["collecting"], seen["frozen"]) == (True, True, False)
