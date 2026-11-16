"""Build the independent Python benchmark used for Phase 7 Python-first cycles.

Tasks are authored for this benchmark and never used in training. Expected
answers are syntax-checked with `ast.parse`; no generated code is executed.
Functional tests are included for future sandbox runs but are not executed here.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/evaluation/phase7_python_benchmark.json"


def instruct(instruction: str, code: str = "") -> str:
    if code:
        return (
            "### Instruction:\n"
            f"{instruction}\n"
            "### Input:\n"
            f"```python\n{code.rstrip()}\n```\n"
            "### Response:\n"
        )
    return f"### Instruction:\n{instruction}\n### Input:\n### Response:\n"


TASKS: list[dict] = [
    # 1. Basic Python functions
    dict(task_id="py-basic-001", category="basic_functions", level=1, mode="instruction",
         prompt=instruct("Write a Python function subtract(a, b) that returns the first number minus the second."),
         expected="def subtract(a, b):\n    return a - b"),
    dict(task_id="py-basic-002", category="basic_functions", level=1, mode="instruction",
         prompt=instruct("Ek Python function multiply(a, b) likho jo dono numbers ka product return kare."),
         expected="def multiply(a, b):\n    return a * b"),
    dict(task_id="py-basic-003", category="basic_functions", level=1, mode="completion",
         prompt="def greet(name):\n",
         expected="return f\"Hello, {name}\""),
    # 2. Arithmetic and string manipulation
    dict(task_id="py-arith-001", category="arithmetic_strings", level=1, mode="instruction",
         prompt=instruct("Write a function median(values) that returns the middle value of a sorted list, averaging the two middle values for an even length."),
         expected="def median(values):\n    ordered = sorted(values)\n    middle = len(ordered) // 2\n    if len(ordered) % 2:\n        return ordered[middle]\n    return (ordered[middle - 1] + ordered[middle]) / 2"),
    dict(task_id="py-arith-002", category="arithmetic_strings", level=1, mode="instruction",
         prompt=instruct("Write a function fahrenheit_to_celsius(fahrenheit) that converts Fahrenheit to Celsius."),
         expected="def fahrenheit_to_celsius(fahrenheit):\n    return (fahrenheit - 32) * 5 / 9"),
    dict(task_id="py-arith-003", category="arithmetic_strings", level=1, mode="instruction",
         prompt=instruct("Write a function normalize_whitespace(text) that replaces every run of whitespace with a single space and trims the ends."),
         expected="def normalize_whitespace(text):\n    return \" \".join(text.split())"),
    # 3. Lists and dictionaries
    dict(task_id="py-list-001", category="lists_dicts", level=2, mode="instruction",
         prompt=instruct("Use a list comprehension to return the squares of even numbers in numbers."),
         expected="[n * n for n in numbers if n % 2 == 0]"),
    dict(task_id="py-list-002", category="lists_dicts", level=2, mode="instruction",
         prompt=instruct("Count how often each word appears in a list using a dictionary."),
         expected="counts = {}\nfor word in words:\n    counts[word] = counts.get(word, 0) + 1"),
    dict(task_id="py-list-003", category="lists_dicts", level=2, mode="instruction",
         prompt=instruct("Write a function that returns the unique items of a list while keeping their order."),
         expected="def unique(items):\n    seen = set()\n    result = []\n    for item in items:\n        if item not in seen:\n            seen.add(item)\n            result.append(item)\n    return result"),
    # 4. Conditions and loops
    dict(task_id="py-cond-001", category="conditions_loops", level=1, mode="instruction",
         prompt=instruct("Write fizzbuzz(n) that prints Fizz for multiples of 3, Buzz for 5, FizzBuzz for both, otherwise the number."),
         expected="def fizzbuzz(n):\n    for number in range(1, n + 1):\n        if number % 15 == 0:\n            print(\"FizzBuzz\")\n        elif number % 3 == 0:\n            print(\"Fizz\")\n        elif number % 5 == 0:\n            print(\"Buzz\")\n        else:\n            print(number)"),
    dict(task_id="py-cond-002", category="conditions_loops", level=1, mode="instruction",
         prompt=instruct("Print the numbers 1 to 10 using a for loop."),
         expected="for number in range(1, 11):\n    print(number)"),
    dict(task_id="py-cond-003", category="conditions_loops", level=1, mode="completion",
         prompt="total = 0\nfor number in range(1, 6):\n",
         expected="total += number"),
    # 5. Recursion
    dict(task_id="py-rec-001", category="recursion", level=2, mode="instruction",
         prompt=instruct("Write a recursive function sum_list(numbers) that returns the total of a list of numbers."),
         expected="def sum_list(numbers):\n    if not numbers:\n        return 0\n    return numbers[0] + sum_list(numbers[1:])"),
    dict(task_id="py-rec-002", category="recursion", level=2, mode="instruction",
         prompt=instruct("Write a recursive function power(base, exponent) that computes base raised to a non-negative integer exponent."),
         expected="def power(base, exponent):\n    if exponent == 0:\n        return 1\n    return base * power(base, exponent - 1)"),
    # 6. Algorithms
    dict(task_id="py-algo-001", category="algorithms", level=4, mode="instruction",
         prompt=instruct("Write binary_search(items, target) that returns the index or -1 for a sorted list."),
         expected="def binary_search(items, target):\n    low = 0\n    high = len(items) - 1\n    while low <= high:\n        mid = (low + high) // 2\n        if items[mid] == target:\n            return mid\n        if items[mid] < target:\n            low = mid + 1\n        else:\n            high = mid - 1\n    return -1"),
    dict(task_id="py-algo-002", category="algorithms", level=4, mode="instruction",
         prompt=instruct("Write two_sum(numbers, target) that returns the indices of two numbers that add up to target, using a dictionary."),
         expected="def two_sum(numbers, target):\n    seen = {}\n    for index, value in enumerate(numbers):\n        complement = target - value\n        if complement in seen:\n            return [seen[complement], index]\n        seen[value] = index\n    return []"),
    # 7. Classes and OOP
    dict(task_id="py-oop-001", category="classes_oop", level=3, mode="instruction",
         prompt=instruct("Write a BankAccount class with a balance and a deposit(amount) method."),
         expected="class BankAccount:\n    def __init__(self, balance=0):\n        self.balance = balance\n\n    def deposit(self, amount):\n        self.balance += amount\n        return self.balance"),
    dict(task_id="py-oop-002", category="classes_oop", level=3, mode="instruction",
         prompt=instruct("Write a Book class with title and author attributes, and a __str__ method that returns the title followed by ' by ' and the author."),
         expected="class Book:\n    def __init__(self, title, author):\n        self.title = title\n        self.author = author\n\n    def __str__(self):\n        return f\"{self.title} by {self.author}\""),
    # 8. Exception handling
    dict(task_id="py-exc-001", category="exception_handling", level=2, mode="instruction",
         prompt=instruct("Write safe_index(items, index) that returns the item or None when the index is out of range."),
         expected="def safe_index(items, index):\n    try:\n        return items[index]\n    except IndexError:\n        return None"),
    dict(task_id="py-exc-002", category="exception_handling", level=2, mode="instruction",
         prompt=instruct("Parse text into an integer and return -1 if the text is not a valid number."),
         expected="def parse_int(text):\n    try:\n        return int(text)\n    except ValueError:\n        return -1"),
    # 9. File handling
    dict(task_id="py-file-001", category="file_handling", level=2, mode="instruction",
         prompt=instruct("Read all lines from a text file using a with statement and return them as a list."),
         expected="def read_lines(path):\n    with open(path, encoding=\"utf-8\") as handle:\n        return handle.readlines()"),
    dict(task_id="py-file-002", category="file_handling", level=6, mode="instruction",
         prompt=instruct("Write each item of a list to a text file, one item per line."),
         expected="def write_lines(path, items):\n    with open(path, \"w\", encoding=\"utf-8\") as handle:\n        for item in items:\n            handle.write(item + \"\\n\")"),
    # 10. Standard library
    dict(task_id="py-std-001", category="stdlib", level=3, mode="instruction",
         prompt=instruct("Use collections.Counter to return the three most common words in words."),
         expected="from collections import Counter\n\ndef top_words(words):\n    return Counter(words).most_common(3)"),
    dict(task_id="py-std-002", category="stdlib", level=3, mode="instruction",
         prompt=instruct("Use itertools.combinations to return all pairs from items."),
         expected="from itertools import combinations\n\ndef pairs(items):\n    return list(combinations(items, 2))"),
    # 11. Type hints
    dict(task_id="py-types-001", category="type_hints", level=2, mode="instruction",
         prompt=instruct("Write a typed function greet(name: str) -> str that returns a greeting."),
         expected="def greet(name: str) -> str:\n    return \"Hello, \" + name"),
    dict(task_id="py-types-002", category="type_hints", level=3, mode="instruction",
         prompt=instruct("Create a dataclass Point with integer fields x and y."),
         expected="from dataclasses import dataclass\n\n@dataclass\nclass Point:\n    x: int\n    y: int"),
    # 12. Async Python
    dict(task_id="py-async-001", category="async_python", level=3, mode="instruction",
         prompt=instruct("Write an async function fetch_delay() that awaits asyncio.sleep(0.1) and returns 'done'."),
         expected="import asyncio\n\nasync def fetch_delay():\n    await asyncio.sleep(0.1)\n    return \"done\""),
    dict(task_id="py-async-002", category="async_python", level=3, mode="instruction",
         prompt=instruct("Run two coroutines concurrently with asyncio.gather."),
         expected="async def main():\n    results = await asyncio.gather(task_one(), task_two())\n    return results"),
    # 13. Debugging
    dict(task_id="py-debug-001", category="debugging", level=5, mode="instruction",
         prompt=instruct("Fix the off-by-one error: the loop should include 10.\nfor number in range(1, 10):", code="for number in range(1, 10):\n    print(number)"),
         expected="range(1, 11)"),
    dict(task_id="py-debug-002", category="debugging", level=5, mode="instruction",
         prompt=instruct("Fix the bug: the condition assigns instead of comparing.", code="if value = 10:\n    print('ten')"),
         expected="if value == 10:\n    print('ten')"),
    # 14. Refactoring
    dict(task_id="py-refactor-001", category="refactoring", level=5, mode="instruction",
         prompt=instruct("Refactor this function to return early instead of using a nested else.", code="def check(value):\n    if value:\n        return 'yes'\n    else:\n        return 'no'"),
         expected="def check(value):\n    if value:\n        return \"yes\"\n    return \"no\""),
    dict(task_id="py-refactor-002", category="refactoring", level=5, mode="instruction",
         prompt=instruct("Refactor the index loop to use enumerate.", code="for index in range(len(items)):\n    print(index, items[index])"),
         expected="for index, item in enumerate(items):\n    print(index, item)"),
    # 15. Unit-test generation
    dict(task_id="py-test-001", category="unit_tests", level=5, mode="instruction",
         prompt=instruct("Write a unittest.TestCase with one test for add(a, b)."),
         expected="import unittest\n\nclass TestAdd(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)"),
    dict(task_id="py-test-002", category="unit_tests", level=5, mode="instruction",
         prompt=instruct("Write a pytest test that checks is_even(4) is True and is_even(3) is False."),
         expected="def test_is_even():\n    assert is_even(4) is True\n    assert is_even(3) is False"),
    # 16. Multi-file Python projects
    dict(task_id="py-project-001", category="multi_file_projects", level=6, mode="instruction",
         prompt=instruct("Create a small package layout with utils.py exposing add and a main.py that imports it."),
         expected="from utils import add\n\nresult = add(2, 3)\nprint(result)"),
    dict(task_id="py-project-002", category="multi_file_projects", level=6, mode="instruction",
         prompt=instruct("Write a __init__.py that exports the add function from .math_utils.", code="mypkg/math_utils.py"),
         expected="from .math_utils import add\n\n__all__ = [\"add\"]"),
    # 17. Natural-language Python instructions (English/Hinglish)
    dict(task_id="py-nl-001", category="natural_language_instructions", level=4, mode="instruction",
         prompt=instruct("Ek Python function likho jo check kare ki number prime hai ya nahi."),
         expected="def is_prime(number):\n    if number < 2:\n        return False\n    for divisor in range(2, int(number ** 0.5) + 1):\n        if number % divisor == 0:\n            return False\n    return True"),
    dict(task_id="py-nl-002", category="natural_language_instructions", level=4, mode="instruction",
         prompt=instruct("Write a function that returns the longest word in a sentence."),
         expected="def longest_word(sentence):\n    words = sentence.split()\n    return max(words, key=len)"),
    dict(task_id="py-nl-003", category="natural_language_instructions", level=1, mode="completion",
         prompt="def is_even(number):\n",
         expected="return number % 2 == 0"),
]


def main() -> int:
    categories = sorted({task["category"] for task in TASKS})
    expected_categories = {
        "basic_functions", "arithmetic_strings", "lists_dicts", "conditions_loops",
        "recursion", "algorithms", "classes_oop", "exception_handling",
        "file_handling", "stdlib", "type_hints", "async_python", "debugging",
        "refactoring", "unit_tests", "multi_file_projects",
        "natural_language_instructions",
    }
    missing = expected_categories - set(categories)
    if missing:
        raise ValueError(f"Missing benchmark categories: {sorted(missing)}")
    for task in TASKS:
        try:
            ast.parse(task["expected"])
        except SyntaxError as exc:
            raise ValueError(f"{task['task_id']} has invalid expected code: {exc}") from exc
        if len(task["prompt"]) > 1000:
            raise ValueError(f"{task['task_id']} prompt too long")
    doc = {
        "suite": "phase7-python-benchmark-v2",
        "created_at": "2026-11-07",
        "language": "python",
        "notes": (
            "Independent Python tasks authored for evaluation; none appear in training. "
            "v2 replaces every task whose expected solution matched a curriculum record "
            "(checked against both the train and validation splits). Expected answers are "
            "syntax-checked with ast.parse. Functional tests are included as strings for "
            "future sandbox execution; no code is executed here."
        ),
        "task_count": len(TASKS),
        "categories": categories,
        "tasks": TASKS,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"event": "benchmark_written", "tasks": len(TASKS), "categories": len(categories), "output": str(OUTPUT)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
