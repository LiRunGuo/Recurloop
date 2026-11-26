"""Entrypoint inside the isolated scorer container."""
import json
import os
import resource
import subprocess
import sys


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (21, 21))
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024**2, 1024**2))


case = json.loads(sys.stdin.read())
runner = case.pop("child")
try:
    result = subprocess.run([sys.executable, "-I", "-B", "-c", runner],
        input=json.dumps(case), text=True, capture_output=True, timeout=20,
        env={**os.environ, "OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},
        cwd="/tmp", preexec_fn=limits)
    verdict = json.loads(result.stdout) if result.returncode == 0 else {"passed":False}
except (subprocess.TimeoutExpired, json.JSONDecodeError):
    verdict = {"passed":False}
print(json.dumps(verdict))

