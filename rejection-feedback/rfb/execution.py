"""Run candidate code against assert-style tests in a separate Python process.

Each test is executed independently so we know exactly which asserts pass.
The candidate code is untrusted model output: it runs in a subprocess with a
timeout, in a temporary directory, with `python -I`. Run on Colab or another
disposable machine.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading

_SENTINEL = "@@RFB_RESULT@@"

# Many API threads run in parallel, but Colab has ~2 CPUs. Running too many test
# processes at once can make honest code hit the timeout, so the label would
# depend on machine load. Cap concurrent test processes.
_EXEC_SLOTS = threading.BoundedSemaphore(int(os.environ.get("RFB_EXEC_SLOTS", "3")))

_HARNESS = r'''
import json, sys
_data = json.loads(sys.stdin.read())
_g = {"__name__": "__candidate__"}
_load_err = None
try:
    exec(compile(_data["code"], "<candidate>", "exec"), _g)
except BaseException as e:
    _load_err = type(e).__name__ + ": " + str(e)[:200]
_res = []
for imp in _data["imports"]:
    try:
        exec(imp, _g)
    except BaseException:
        pass
for t in _data["tests"]:
    if _load_err is not None:
        _res.append(False)
        continue
    try:
        exec(compile(t, "<test>", "exec"), _g)
        _res.append(True)
    except BaseException:
        _res.append(False)
sys.__stdout__.write("\n" + "@@RFB_RESULT@@" + json.dumps({"passed": _res, "load_error": _load_err}) + "\n")
sys.__stdout__.flush()
'''


def run_tests(code, tests, test_imports=(), timeout=10.0):
    """Return {"passed": [bool per test], "load_error": str|None, "timeout": bool}."""
    if not code:
        return {"passed": [False] * len(tests), "load_error": "no code", "timeout": False}
    payload = json.dumps({"code": code, "tests": list(tests), "imports": list(test_imports)})
    with tempfile.TemporaryDirectory() as d:
        script = os.path.join(d, "harness.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(_HARNESS)
        try:
            with _EXEC_SLOTS:
                proc = subprocess.run(
                    [sys.executable, "-I", script],
                    input=payload, capture_output=True, text=True,
                    timeout=timeout, cwd=d,
                )
        except subprocess.TimeoutExpired:
            return {"passed": [False] * len(tests), "load_error": "timeout", "timeout": True}
    out = proc.stdout or ""
    idx = out.rfind(_SENTINEL)
    if idx < 0:
        return {"passed": [False] * len(tests), "load_error": "no result (crashed or exited)", "timeout": False}
    try:
        res = json.loads(out[idx + len(_SENTINEL):].strip().splitlines()[0])
    except Exception:
        return {"passed": [False] * len(tests), "load_error": "unparseable result", "timeout": False}
    passed = [bool(x) for x in res.get("passed", [])]
    if len(passed) != len(tests):
        passed = [False] * len(tests)
    return {"passed": passed, "load_error": res.get("load_error"), "timeout": False}


_CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(text):
    """Last fenced code block in the response, or None."""
    if not text:
        return None
    blocks = _CODE_BLOCK.findall(text)
    if not blocks:
        return None
    return blocks[-1].strip() or None
