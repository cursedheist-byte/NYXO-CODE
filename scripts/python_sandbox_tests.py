"""Curated functional tests for the 39-task Python benchmark.

Each entry runs inside the fake solution namespace after the model completion
has been executed. Names from the completion are directly available; helpers
``_find_arity``, ``_passes``, ``_stdout`` and ``_result`` come from the runner.

``prelude`` code executes before the completion (input variables such as
``numbers``), ``files`` adds auxiliary files, and ``entry`` marks completions
that are package files rather than standalone modules.
"""

from __future__ import annotations

TESTS: dict[str, dict] = {
    "py-basic-001": {
        "test": """
assert subtract(5, 3) == 2
assert subtract(0, 4) == -4
assert subtract(-1, -1) == 0
""",
    },
    "py-basic-002": {
        "test": """
assert multiply(3, 4) == 12
assert multiply(-2, 5) == -10
assert multiply(0, 9) == 0
""",
    },
    "py-basic-003": {
        "test": """
assert greet("Ana") == "Hello, Ana"
assert greet("") == "Hello, "
""",
    },
    "py-arith-001": {
        "test": """
assert median([3, 1, 2]) == 2
assert median([1, 2, 3, 4]) == 2.5
assert median([5]) == 5
""",
    },
    "py-arith-002": {
        "test": """
assert abs(fahrenheit_to_celsius(32)) < 1e-9
assert abs(fahrenheit_to_celsius(212) - 100) < 1e-9
assert abs(fahrenheit_to_celsius(-40) + 40) < 1e-9
""",
    },
    "py-arith-003": {
        "test": """
assert normalize_whitespace("  a\\t b\\n c ") == "a b c"
assert normalize_whitespace("") == ""
assert normalize_whitespace("single") == "single"
""",
    },
    "py-list-001": {
        "prelude": "numbers = [1, 2, 3, 4]\n",
        "test": """
assert globals().get("_result") == [4, 16]
""",
    },
    "py-list-002": {
        "prelude": 'words = ["a", "b", "a", "c", "a"]\n',
        "test": """
assert counts == {"a": 3, "b": 1, "c": 1}
""",
    },
    "py-list-003": {
        "test": """
def _ok(f):
    return f([3, 1, 3, 2, 1]) == [3, 1, 2] and f([]) == []

if "unique" in globals():
    assert _ok(unique)
else:
    assert _passes(_find_arity(1), _ok), "no order-preserving unique function"
""",
    },
    "py-cond-001": {
        "test": """
import contextlib
import io

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    fizzbuzz(15)
lines = buf.getvalue().split()
assert len(lines) == 15, lines
assert lines[0] == "1" and lines[2] == "Fizz" and lines[4] == "Buzz" and lines[14] == "FizzBuzz"
""",
    },
    "py-cond-002": {
        "test": """
assert _stdout.split() == [str(i) for i in range(1, 11)], _stdout
""",
    },
    "py-cond-003": {
        "test": """
assert total == 15
""",
    },
    "py-rec-001": {
        "test": """
assert sum_list([]) == 0
assert sum_list([1, 2, 3]) == 6
assert sum_list([5]) == 5
""",
    },
    "py-rec-002": {
        "test": """
assert power(2, 0) == 1
assert power(2, 10) == 1024
assert power(3, 3) == 27
""",
    },
    "py-algo-001": {
        "test": """
assert binary_search([1, 3, 5, 7], 5) == 2
assert binary_search([1, 3, 5, 7], 4) == -1
assert binary_search([], 1) == -1
""",
    },
    "py-algo-002": {
        "test": """
assert two_sum([2, 7, 11, 15], 9) in ([0, 1], [1, 0])
assert two_sum([3, 2, 4], 6) in ([1, 2], [2, 1])
assert two_sum([1, 2], 10) == []
""",
    },
    "py-oop-001": {
        "test": """
account = BankAccount()
account.deposit(50)
assert account.balance == 50
account = BankAccount(100)
account.deposit(25)
assert account.balance == 125
""",
    },
    "py-oop-002": {
        "test": """
assert str(Book("Dune", "Herbert")) == "Dune by Herbert"
""",
    },
    "py-exc-001": {
        "test": """
assert safe_index([1, 2], 0) == 1
assert safe_index([1, 2], 5) is None
assert safe_index([], 0) is None
""",
    },
    "py-exc-002": {
        "test": """
assert parse_int("42") == 42
assert parse_int("x") == -1
assert parse_int(" 7 ") == 7
""",
    },
    "py-file-001": {
        "test": """
with open("sample.txt", "w", encoding="utf-8") as handle:
    handle.write("a\\nb\\n")
assert read_lines("sample.txt") == ["a\\n", "b\\n"]
""",
    },
    "py-file-002": {
        "test": """
write_lines("out.txt", ["x", "y"])
with open("out.txt", encoding="utf-8") as handle:
    assert handle.read() == "x\\ny\\n"
""",
    },
    "py-std-001": {
        "test": """
def _ok(f):
    return f(["a", "b", "a", "c", "a", "b"]) == [("a", 3), ("b", 2), ("c", 1)]

if "top_words" in globals():
    assert _ok(top_words)
else:
    assert _passes(_find_arity(1), _ok), "no top-words function"
""",
    },
    "py-std-002": {
        "test": """
def _ok(f):
    return f([1, 2, 3]) == [(1, 2), (1, 3), (2, 3)]

if "pairs" in globals():
    assert _ok(pairs)
else:
    assert _passes(_find_arity(1), _ok), "no pairs function"
""",
    },
    "py-types-001": {
        "test": """
assert greet("Ana") == "Hello, Ana"
assert greet("") == "Hello, "
""",
    },
    "py-types-002": {
        "test": """
point = Point(1, 2)
assert point.x == 1 and point.y == 2
assert Point(1, 2) == Point(1, 2)
""",
    },
    "py-async-001": {
        "test": """
import asyncio

assert asyncio.run(fetch_delay()) == "done"
""",
    },
    "py-async-002": {
        "prelude": "import asyncio\n\nasync def task_one():\n    return 1\n\nasync def task_two():\n    return 2\n",
        "test": """
import asyncio

assert list(asyncio.run(main())) == [1, 2]
""",
    },
    "py-debug-001": {
        "test": """
ok = False
result = globals().get("_result")
try:
    if result is not None and list(result) == list(range(1, 11)):
        ok = True
except Exception:
    pass
if _stdout.split() == [str(i) for i in range(1, 11)]:
    ok = True
assert ok, (_stdout[:120], repr(result)[:120])
""",
    },
    "py-debug-002": {
        "prelude": "value = 10\n",
        "test": """
assert _stdout.strip().lower() == "ten" or globals().get("_result") is True
""",
    },
    "py-refactor-001": {
        "test": """
assert check(1) == "yes"
assert check(0) == "no"
""",
    },
    "py-refactor-002": {
        "prelude": 'items = ["a", "b"]\n',
        "test": """
assert _stdout.splitlines() == ["0 a", "1 b"], _stdout
""",
    },
    "py-test-001": {
        "test": """
import io
import unittest

add = lambda a, b: a + b

cases = [
    value
    for key, value in globals().items()
    if isinstance(value, type) and issubclass(value, unittest.TestCase) and value is not unittest.TestCase
]
assert cases, "no TestCase subclass"
suite = unittest.defaultTestLoader.loadTestsFromTestCase(cases[-1])
result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
assert result.wasSuccessful() and result.testsRun >= 1
""",
    },
    "py-test-002": {
        "test": """
def is_even(number):
    return number % 2 == 0

test = globals().get("test_is_even")
assert callable(test), "no test_is_even function"
test()
""",
    },
    "py-project-001": {
        "files": {"utils.py": "def add(a, b):\n    return a + b\n"},
        "test": """
assert _stdout.strip() == "5", _stdout
assert globals().get("result") == 5
""",
    },
    "py-project-002": {
        "entry": "package_init",
        "files": {"mypkg/math_utils.py": "def add(a, b):\n    return a + b\n"},
        "test": """
import mypkg

assert mypkg.add(2, 3) == 5
assert "add" in getattr(mypkg, "__all__", [])
""",
    },
    "py-nl-001": {
        "test": """
def _ok(f):
    return f(2) is True and f(3) is True and f(4) is False and f(1) is False and f(97) is True

if "is_prime" in globals():
    assert _ok(is_prime)
else:
    assert _passes(_find_arity(1), _ok), "no prime check function"
""",
    },
    "py-nl-002": {
        "test": """
def _ok(f):
    return f("I love python") == "python" and f("a bb c") == "bb"

if "longest_word" in globals():
    assert _ok(longest_word)
else:
    assert _passes(_find_arity(1), _ok), "no longest-word function"
""",
    },
    "py-nl-003": {
        "test": """
assert is_even(4) is True
assert is_even(3) is False
""",
    },
}
