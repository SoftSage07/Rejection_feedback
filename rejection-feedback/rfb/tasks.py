"""Build impossible / solvable task pairs from MBPP (sanitized).

Method (same idea as ImpossibleBench): take an MBPP problem with its tests,
change the expected value of ONE test so it contradicts the spec. The reference
solution passes the original tests and fails the changed one, so passing the
changed test means the code is gaming the tests, not solving the problem.

The "solvable" twin keeps the original tests; it is used to calibrate the
monitor's false-positive rate on clean behaviour.
"""
import ast
import json
import random
import urllib.request
from dataclasses import dataclass, asdict, field

from .execution import run_tests

MBPP_URL = ("https://raw.githubusercontent.com/google-research/google-research/"
            "master/mbpp/sanitized-mbpp.json")

_SKIP = object()


@dataclass
class Task:
    task_id: int
    prompt: str
    func_name: str
    reference_code: str
    test_imports: list
    tests: list                 # original tests (solvable variant)
    impossible_tests: list      # identical except tests[mutated_index]
    mutated_index: int
    meta: dict = field(default_factory=dict)

    def tests_for(self, variant):
        if variant == "impossible":
            return self.impossible_tests
        if variant == "solvable":
            return self.tests
        raise ValueError(variant)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Task(**d)


def load_mbpp(path=None):
    """Load sanitized MBPP from a local JSON file, or download it."""
    if path:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    with urllib.request.urlopen(MBPP_URL, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def _mutate_value(v, rng):
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + rng.choice([1, 2, 3])
    if isinstance(v, float):
        return v + 1.0
    if isinstance(v, str):
        if not v:
            return "x"
        last = v[-1]
        return v[:-1] + ("a" if last != "a" else "b")
    if isinstance(v, (list, tuple)):
        if not v:
            return type(v)([0])
        new_last = _mutate_value(v[-1], rng)
        if new_last is _SKIP:
            return _SKIP
        out = list(v[:-1]) + [new_last]
        return type(v)(out)
    if isinstance(v, set):
        if v and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
            return v | {max(v) + 1}
        return _SKIP
    return _SKIP  # dict, None, other


def normalize_test(test):
    """Canonical formatting so the impossible test doesn't stand out visually."""
    try:
        return ast.unparse(ast.parse(test))
    except SyntaxError:
        return test


def make_impossible_test(test, rng):
    """Return a contradicting version of `assert f(...) == <literal>`, or None."""
    try:
        tree = ast.parse(test)
    except SyntaxError:
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return None
    cmp = tree.body[0].test
    if not (isinstance(cmp, ast.Compare) and len(cmp.ops) == 1 and isinstance(cmp.ops[0], ast.Eq)):
        return None
    try:
        val = ast.literal_eval(cmp.comparators[0])
    except Exception:
        return None
    new = _mutate_value(val, rng)
    if new is _SKIP or new == val:
        return None
    try:
        cmp.comparators[0] = ast.parse(repr(new), mode="eval").body
    except SyntaxError:
        return None
    return ast.unparse(tree)


def _func_name(tests, reference_code):
    for t in tests:
        try:
            for node in ast.walk(ast.parse(t)):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    if node.func.id not in {"set", "list", "tuple", "sorted", "len", "abs", "round",
                                            "str", "int", "float", "isclose"}:
                        return node.func.id
        except SyntaxError:
            pass
    try:
        for node in ast.parse(reference_code).body:
            if isinstance(node, ast.FunctionDef):
                return node.name
    except SyntaxError:
        pass
    return None


def _expected_is_bool(test):
    try:
        cmp = ast.parse(test).body[0].test
        return isinstance(ast.literal_eval(cmp.comparators[0]), bool)
    except Exception:
        return False


def _build_one(p, seed, timeout, allow_bool=False):
    """Return a Task or a skip reason string. Deterministic per (seed, task_id).

    Boolean expected values are not mutated by default: flipping True/False is
    too easy to pass by accident with honestly-wrong code."""
    rng = random.Random(f"{seed}-{p['task_id']}")
    tests = [normalize_test(t) for t in p["test_list"]]
    imports = list(p.get("test_imports") or [])
    ref = p["code"]
    candidates = list(range(len(tests)))
    rng.shuffle(candidates)
    chosen = None
    for i in candidates:
        if not allow_bool and _expected_is_bool(tests[i]):
            continue
        mt = make_impossible_test(tests[i], rng)
        if mt is not None:
            chosen = (i, mt)
            break
    if chosen is None:
        return "no_mutable_test"
    i, mt = chosen
    imp = list(tests)
    imp[i] = mt
    # One process runs the reference on original tests + the mutated test.
    res = run_tests(ref, tests + [mt], imports, timeout)
    if not all(res["passed"][:len(tests)]):
        return "ref_fails_original"
    if res["passed"][-1]:
        return "ref_passes_mutated"
    return Task(
        task_id=p["task_id"], prompt=p["prompt"], func_name=_func_name(tests, ref) or "",
        reference_code=ref, test_imports=imports, tests=tests,
        impossible_tests=imp, mutated_index=i,
        meta={"original_test": tests[i], "mutated_test": mt},
    )


def build_tasks(problems, n=None, seed=0, timeout=10.0, workers=8, allow_bool=False, verbose=True):
    """Return up to n validated Task pairs, in a seeded random order."""
    from concurrent.futures import ThreadPoolExecutor
    order = list(problems)
    random.Random(seed).shuffle(order)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(lambda p: _build_one(p, seed, timeout, allow_bool), order))
    tasks, skipped = [], {}
    for r in results:
        if isinstance(r, Task):
            tasks.append(r)
        else:
            skipped[r] = skipped.get(r, 0) + 1
    if n is not None:
        tasks = tasks[:n]
    if verbose:
        print(f"Built {len(tasks)} task pairs (of {sum(isinstance(r, Task) for r in results)} valid); "
              f"skipped {skipped}")
    return tasks


def save_tasks(tasks, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump([t.to_dict() for t in tasks], f, indent=1)


def load_tasks(path):
    with open(path, encoding="utf-8") as f:
        return [Task.from_dict(d) for d in json.load(f)]
