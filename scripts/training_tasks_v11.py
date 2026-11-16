"""Authored training tasks for corpus v11 (not held out, not benchmark tasks).

Cycle 11 left the frozen benchmark at 2/39 while every held-out split improved.
The dominant benchmark failure is the response not defining the identifier the
tests call: wrong case (``fizzBuzz`` for ``fizzbuzz``), a renamed helper, or no
function at all for prompts that describe behaviour without naming it. These
tasks give the model three new concept groups:

- ``fundamentals``: short arithmetic, string, list and conditional functions
  whose instruction states the exact function name and signature;
- ``functions``: defaults, ``*args``, ``**kwargs``, closures, higher-order
  helpers and decorators, again keyed on an exact name;
- ``unnamed``: prompts that describe behaviour without naming the function, so
  the reference solution has to introduce a conventional top-level name
  (a file reader, a file writer, an async coroutine, a module-level tally);
- ``imports``: solutions that must carry their own ``import`` statement, with
  no prelude available.

Every reference solution is executed against its tests in the WSL2 sandbox by
``build_python_corpus_v11.py``; tasks that fail verification are dropped and
never reach training. Nothing here is derived from model output, from the
frozen benchmark, or from the held-out suite in ``docs/evaluation``.
"""

from __future__ import annotations

TASKS: list[dict] = []


def add(
    task_id: str,
    kind: str,
    instruction: str,
    solution: str,
    tests: list[str],
) -> None:
    prompt = "### Instruction:\n" + instruction.strip() + "\n### Input:\n### Response:\n"
    TASKS.append(
        {
            "task_id": task_id,
            "kind": kind,
            "prompt": prompt,
            "solution": solution.strip("\n") + "\n",
            "tests": tests,
        }
    )


# --------------------------------------------------------------- fundamentals
add(
    "c11-fnd-01",
    "fundamentals",
    "Write a function `add_two_numbers(a, b)` that returns the sum of a and b. "
    "Define exactly that function name.",
    """
def add_two_numbers(a, b):
    return a + b
""",
    ["assert add_two_numbers(2, 3) == 5", "assert add_two_numbers(-1, 1) == 0"],
)
add(
    "c11-fnd-02",
    "fundamentals",
    "Write a function `subtract(a, b)` that returns a minus b. Define exactly "
    "that function name.",
    """
def subtract(a, b):
    return a - b
""",
    ["assert subtract(10, 4) == 6", "assert subtract(0, 5) == -5"],
)
add(
    "c11-fnd-03",
    "fundamentals",
    "Write a function `multiply(a, b)` that returns the product of a and b. "
    "Define exactly that function name.",
    """
def multiply(a, b):
    return a * b
""",
    ["assert multiply(3, 4) == 12", "assert multiply(0, 9) == 0"],
)
add(
    "c11-fnd-04",
    "fundamentals",
    "Write a function `average(numbers)` that returns the mean of a non-empty "
    "list. Define exactly that function name.",
    """
def average(numbers):
    return sum(numbers) / len(numbers)
""",
    ["assert average([2, 4, 6]) == 4.0", "assert average([5]) == 5.0"],
)
add(
    "c11-fnd-05",
    "fundamentals",
    "Write a function `max_of_three(a, b, c)` that returns the largest of three "
    "numbers. Define exactly that function name.",
    """
def max_of_three(a, b, c):
    return max(a, b, c)
""",
    ["assert max_of_three(1, 9, 4) == 9", "assert max_of_three(-3, -1, -2) == -1"],
)
add(
    "c11-fnd-06",
    "fundamentals",
    "Write a function `is_even(number)` that returns True when the number is "
    "even. Define exactly that function name.",
    """
def is_even(number):
    return number % 2 == 0
""",
    ["assert is_even(4) is True", "assert is_even(7) is False"],
)
add(
    "c11-fnd-07",
    "fundamentals",
    "Write a function `reverse_string(text)` that returns the text reversed. "
    "Define exactly that function name.",
    """
def reverse_string(text):
    return text[::-1]
""",
    ['assert reverse_string("abc") == "cba"', 'assert reverse_string("") == ""'],
)
add(
    "c11-fnd-08",
    "fundamentals",
    "Write a function `count_vowels(text)` that counts the vowels a, e, i, o, u "
    "in lowercase text. Define exactly that function name.",
    """
def count_vowels(text):
    return sum(1 for character in text if character in "aeiou")
""",
    ['assert count_vowels("hello") == 2', 'assert count_vowels("xyz") == 0'],
)
add(
    "c11-fnd-09",
    "fundamentals",
    "Write a function `capitalize_words(text)` that returns the text with each "
    "word capitalised and joined by single spaces. Define exactly that function "
    "name.",
    """
def capitalize_words(text):
    return " ".join(word.capitalize() for word in text.split())
""",
    ['assert capitalize_words("hello world") == "Hello World"'],
)
add(
    "c11-fnd-10",
    "fundamentals",
    "Write a function `is_palindrome(text)` that returns True when the text "
    "reads the same forwards and backwards. Define exactly that function name.",
    """
def is_palindrome(text):
    return text == text[::-1]
""",
    ['assert is_palindrome("level") is True', 'assert is_palindrome("abc") is False'],
)
add(
    "c11-fnd-11",
    "fundamentals",
    "Write a function `first_and_last(items)` that returns a tuple of the first "
    "and last element. Define exactly that function name.",
    """
def first_and_last(items):
    return items[0], items[-1]
""",
    ["assert first_and_last([1, 2, 3]) == (1, 3)"],
)
add(
    "c11-fnd-12",
    "fundamentals",
    "Write a function `list_sum(numbers)` that returns the total of a list "
    "without using the built-in sum. Define exactly that function name.",
    """
def list_sum(numbers):
    total = 0
    for number in numbers:
        total += number
    return total
""",
    ["assert list_sum([1, 2, 3]) == 6", "assert list_sum([]) == 0"],
)
add(
    "c11-fnd-13",
    "fundamentals",
    "Write a function `min_and_max(numbers)` that returns a tuple of the "
    "smallest and largest value. Define exactly that function name.",
    """
def min_and_max(numbers):
    return min(numbers), max(numbers)
""",
    ["assert min_and_max([3, 1, 4]) == (1, 4)"],
)
add(
    "c11-fnd-14",
    "fundamentals",
    "Write a function `remove_duplicates(items)` that returns the items with "
    "duplicates removed, keeping the first occurrence order. Define exactly "
    "that function name.",
    """
def remove_duplicates(items):
    result = []
    for item in items:
        if item not in result:
            result.append(item)
    return result
""",
    ['assert remove_duplicates(["a", "b", "a"]) == ["a", "b"]'],
)
add(
    "c11-fnd-15",
    "fundamentals",
    "Write a function `index_of(items, target)` that returns the index of the "
    "first occurrence of target, or -1 when it is missing. Define exactly that "
    "function name.",
    """
def index_of(items, target):
    for index, item in enumerate(items):
        if item == target:
            return index
    return -1
""",
    ["assert index_of([4, 5, 6], 5) == 1", "assert index_of([1], 9) == -1"],
)
add(
    "c11-fnd-16",
    "fundamentals",
    "Write a function `even_numbers(numbers)` that returns only the even values "
    "in order. Define exactly that function name.",
    """
def even_numbers(numbers):
    return [number for number in numbers if number % 2 == 0]
""",
    ["assert even_numbers([1, 2, 3, 4]) == [2, 4]"],
)
add(
    "c11-fnd-17",
    "fundamentals",
    "Write a function `count_positive(numbers)` that returns how many values "
    "are greater than zero. Define exactly that function name.",
    """
def count_positive(numbers):
    return len([number for number in numbers if number > 0])
""",
    ["assert count_positive([-1, 0, 3, 5]) == 2", "assert count_positive([]) == 0"],
)
add(
    "c11-fnd-18",
    "fundamentals",
    "Write a function `grade_for_score(score)` that returns \"A\" for 90 or "
    "more, \"B\" for 80 or more, \"C\" for 70 or more and \"F\" otherwise. "
    "Define exactly that function name.",
    """
def grade_for_score(score):
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    return "F"
""",
    ['assert grade_for_score(95) == "A"', 'assert grade_for_score(71) == "C"', 'assert grade_for_score(10) == "F"'],
)
add(
    "c11-fnd-19",
    "fundamentals",
    "Write a function `sign_label(number)` that returns \"positive\", "
    "\"negative\" or \"zero\". Define exactly that function name.",
    """
def sign_label(number):
    if number > 0:
        return "positive"
    if number < 0:
        return "negative"
    return "zero"
""",
    ['assert sign_label(3) == "positive"', 'assert sign_label(0) == "zero"'],
)
add(
    "c11-fnd-20",
    "fundamentals",
    "Write a function `is_leap_year(year)` that returns True for leap years. "
    "Define exactly that function name.",
    """
def is_leap_year(year):
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
""",
    ["assert is_leap_year(2024) is True", "assert is_leap_year(1900) is False", "assert is_leap_year(2000) is True"],
)
add(
    "c11-fnd-21",
    "fundamentals",
    "Write a function `celsius_to_fahrenheit(celsius)` that converts a "
    "temperature. Define exactly that function name.",
    """
def celsius_to_fahrenheit(celsius):
    return celsius * 9 / 5 + 32
""",
    ["assert celsius_to_fahrenheit(0) == 32", "assert celsius_to_fahrenheit(100) == 212"],
)
add(
    "c11-fnd-22",
    "fundamentals",
    "Write a function `rectangle_area(width, height)` that returns width times "
    "height. Define exactly that function name.",
    """
def rectangle_area(width, height):
    return width * height
""",
    ["assert rectangle_area(3, 4) == 12"],
)
add(
    "c11-fnd-23",
    "fundamentals",
    "Write a function `clamp(value, low, high)` that limits value to the range "
    "from low to high. Define exactly that function name.",
    """
def clamp(value, low, high):
    return max(low, min(value, high))
""",
    ["assert clamp(5, 0, 3) == 3", "assert clamp(-1, 0, 3) == 0", "assert clamp(2, 0, 3) == 2"],
)
add(
    "c11-fnd-24",
    "fundamentals",
    "Write a function `join_with_commas(items)` that joins the items into one "
    "string separated by \", \". Define exactly that function name.",
    """
def join_with_commas(items):
    return ", ".join(items)
""",
    ['assert join_with_commas(["a", "b"]) == "a, b"', 'assert join_with_commas([]) == ""'],
)
add(
    "c11-fnd-25",
    "fundamentals",
    "Write a function `word_lengths(text)` that returns the length of each word "
    "in the text. Define exactly that function name.",
    """
def word_lengths(text):
    return [len(word) for word in text.split()]
""",
    ['assert word_lengths("hi there") == [2, 5]'],
)
add(
    "c11-fnd-26",
    "fundamentals",
    "Write a function `sum_even_squares(numbers)` that returns the sum of the "
    "squares of the even values. Define exactly that function name.",
    """
def sum_even_squares(numbers):
    return sum(number * number for number in numbers if number % 2 == 0)
""",
    ["assert sum_even_squares([1, 2, 3, 4]) == 20"],
)
add(
    "c11-fnd-27",
    "fundamentals",
    "Write a function `flatten_once(items)` that flattens one level of nested "
    "lists. Define exactly that function name.",
    """
def flatten_once(items):
    result = []
    for item in items:
        if isinstance(item, list):
            result.extend(item)
        else:
            result.append(item)
    return result
""",
    ["assert flatten_once([1, [2, 3], 4]) == [1, 2, 3, 4]"],
)
add(
    "c11-fnd-28",
    "fundamentals",
    "Write a function `split_even_odd(numbers)` that returns two lists: the even "
    "values and the odd values, in their original order. Define exactly that "
    "function name.",
    """
def split_even_odd(numbers):
    evens = [number for number in numbers if number % 2 == 0]
    odds = [number for number in numbers if number % 2 != 0]
    return evens, odds
""",
    ["assert split_even_odd([1, 2, 3, 4]) == ([2, 4], [1, 3])"],
)
add(
    "c11-fnd-29",
    "fundamentals",
    "Count how often each item appears in `values` and store the mapping in the "
    "module-level variable `counts`. Define `counts` exactly.",
    """
values = ["a", "b", "a", "c", "a"]
counts = {}
for value in values:
    counts[value] = counts.get(value, 0) + 1
""",
    ['assert counts == {"a": 3, "b": 1, "c": 1}'],
)
add(
    "c11-fnd-30",
    "fundamentals",
    "Build the list of squares for 1 through 5 and store it in the module-level "
    "variable `squares`. Define `squares` exactly.",
    """
squares = [number * number for number in range(1, 6)]
""",
    ["assert squares == [1, 4, 9, 16, 25]"],
)

# ------------------------------------------------------------------ functions
add(
    "c11-fun-01",
    "functions",
    "Write a function `greet(name=\"world\")` that returns \"Hello, \" followed "
    "by the name. Define exactly that function name and default.",
    """
def greet(name="world"):
    return "Hello, " + name
""",
    ['assert greet() == "Hello, world"', 'assert greet("Ada") == "Hello, Ada"'],
)
add(
    "c11-fun-02",
    "functions",
    "Write a function `power(base, exponent=2)` that returns base raised to "
    "exponent. Define exactly that function name and default.",
    """
def power(base, exponent=2):
    return base ** exponent
""",
    ["assert power(3) == 9", "assert power(2, 3) == 8"],
)
add(
    "c11-fun-03",
    "functions",
    "Write a function `join_words(words, separator=\"-\")` that joins the words "
    "with the separator. Define exactly that function name and default.",
    """
def join_words(words, separator="-"):
    return separator.join(words)
""",
    ['assert join_words(["a", "b"]) == "a-b"', 'assert join_words(["a", "b"], "+") == "a+b"'],
)
add(
    "c11-fun-04",
    "functions",
    "Write a function `total(*numbers)` that returns the sum of any number of "
    "arguments. Define exactly that function name.",
    """
def total(*numbers):
    return sum(numbers)
""",
    ["assert total() == 0", "assert total(1, 2, 3) == 6"],
)
add(
    "c11-fun-05",
    "functions",
    "Write a function `describe_person(**details)` that returns the key-value "
    "pairs sorted by key as \"key=value\" joined by \", \". Define exactly that "
    "function name.",
    """
def describe_person(**details):
    return ", ".join(f"{key}={details[key]}" for key in sorted(details))
""",
    ['assert describe_person(name="Ada", age=36) == "age=36, name=Ada"'],
)
add(
    "c11-fun-06",
    "functions",
    "Write a function `make_multiplier(factor)` that returns a function "
    "multiplying its argument by factor. Define exactly that function name.",
    """
def make_multiplier(factor):
    def multiply(value):
        return value * factor

    return multiply
""",
    ["assert make_multiplier(3)(4) == 12", "assert make_multiplier(2)(5) == 10"],
)
add(
    "c11-fun-07",
    "functions",
    "Write a function `apply_twice(function, value)` that applies the function "
    "to the value twice. Define exactly that function name.",
    """
def apply_twice(function, value):
    return function(function(value))
""",
    ["assert apply_twice(lambda number: number + 1, 3) == 5"],
)
add(
    "c11-fun-08",
    "functions",
    "Write a function `compose(first, second)` that returns a function applying "
    "second then first. Define exactly that function name.",
    """
def compose(first, second):
    def composed(value):
        return first(second(value))

    return composed
""",
    ["assert compose(str.upper, str.strip)(\"  ab  \") == \"AB\""],
)
add(
    "c11-fun-09",
    "functions",
    "Write a function `make_counter()` that returns a function which increments "
    "and returns an internal count starting at 1. Define exactly that function "
    "name.",
    """
def make_counter():
    count = 0

    def increment():
        nonlocal count
        count += 1
        return count

    return increment
""",
    ["counter = make_counter()", "assert counter() == 1", "assert counter() == 2"],
)
add(
    "c11-fun-10",
    "functions",
    "Write a function `safe_divide(a, b)` that returns None when b is zero and "
    "otherwise a divided by b. Define exactly that function name.",
    """
def safe_divide(a, b):
    if b == 0:
        return None
    return a / b
""",
    ["assert safe_divide(6, 3) == 2", "assert safe_divide(1, 0) is None"],
)
add(
    "c11-fun-11",
    "functions",
    "Write a function `tag_wrap(text, tag=\"p\")` that returns the text inside "
    "the given HTML tag. Define exactly that function name and default.",
    """
def tag_wrap(text, tag="p"):
    return f"<{tag}>{text}</{tag}>"
""",
    ['assert tag_wrap("hi") == "<p>hi</p>"', 'assert tag_wrap("hi", "b") == "<b>hi</b>"'],
)
add(
    "c11-fun-12",
    "functions",
    "Write a function `repeat_text(text, times=1, separator=\" \")` that repeats "
    "the text. Define exactly that function name and defaults.",
    """
def repeat_text(text, times=1, separator=" "):
    return separator.join([text] * times)
""",
    ['assert repeat_text("a") == "a"', 'assert repeat_text("a", 3, "-") == "a-a-a"'],
)
add(
    "c11-fun-13",
    "functions",
    "Write a function `collect_keywords(**keywords)` that returns the sorted "
    "list of keyword names. Define exactly that function name.",
    """
def collect_keywords(**keywords):
    return sorted(keywords)
""",
    ['assert collect_keywords(b=1, a=2) == ["a", "b"]', "assert collect_keywords() == []"],
)
add(
    "c11-fun-14",
    "functions",
    "Write a function `add_all(first, *rest)` that returns first plus all the "
    "remaining arguments. Define exactly that function name.",
    """
def add_all(first, *rest):
    return first + sum(rest)
""",
    ["assert add_all(1) == 1", "assert add_all(1, 2, 3) == 6"],
)
add(
    "c11-fun-15",
    "functions",
    "Write a function `apply_to_all(function, values)` that returns a list with "
    "the function applied to each value. Define exactly that function name.",
    """
def apply_to_all(function, values):
    return [function(value) for value in values]
""",
    ["assert apply_to_all(abs, [-1, 2]) == [1, 2]"],
)
add(
    "c11-fun-16",
    "functions",
    "Write a function `filter_by(function, values)` that returns only the values "
    "for which the function returns True. Define exactly that function name.",
    """
def filter_by(function, values):
    return [value for value in values if function(value)]
""",
    ["assert filter_by(bool, [0, 1, 2]) == [1, 2]"],
)
add(
    "c11-fun-17",
    "functions",
    "Write a function `make_adder(amount)` that returns a function adding amount "
    "to its argument. Define exactly that function name.",
    """
def make_adder(amount):
    def add(value):
        return value + amount

    return add
""",
    ["assert make_adder(5)(10) == 15"],
)
add(
    "c11-fun-18",
    "functions",
    "Write a function `retry(times, function, value)` that calls the function "
    "with the value at most `times` times and returns the first non-None result, "
    "otherwise None. Define exactly that function name.",
    """
def retry(times, function, value):
    for _ in range(times):
        result = function(value)
        if result is not None:
            return result
    return None
""",
    ["assert retry(3, lambda value: value + 1, 2) == 3", "assert retry(2, lambda value: None, 1) is None"],
)
add(
    "c11-fun-19",
    "functions",
    "Write a function `memoize(function)` that returns a wrapper caching results "
    "in a dictionary keyed by the argument. Define exactly that function name.",
    """
def memoize(function):
    cache = {}

    def wrapper(value):
        if value not in cache:
            cache[value] = function(value)
        return cache[value]

    return wrapper
""",
    ["calls = []", "def double(value):\n    calls.append(value)\n    return value * 2", "wrapped = memoize(double)", "assert wrapped(3) == 6", "assert wrapped(3) == 6", "assert calls == [3]"],
)
add(
    "c11-fun-20",
    "functions",
    "Write a function `apply_pair(first, second, value)` that returns a tuple of "
    "the two functions applied to the value. Define exactly that function name.",
    """
def apply_pair(first, second, value):
    return first(value), second(value)
""",
    ["assert apply_pair(abs, lambda number: number + 1, -2) == (2, -1)"],
)
add(
    "c11-fun-21",
    "functions",
    "Write a function `format_price(amount, currency=\"$\")` that returns the "
    "currency followed by the amount with two decimals. Define exactly that "
    "function name and default.",
    """
def format_price(amount, currency="$"):
    return f"{currency}{amount:.2f}"
""",
    ['assert format_price(3) == "$3.00"', 'assert format_price(3.5, "EUR ") == "EUR 3.50"'],
)
add(
    "c11-fun-22",
    "functions",
    "Write a function `nested_defaults(name, tags=None)` that returns the name "
    "and tags, using an empty list when tags is None. Define exactly that "
    "function name.",
    """
def nested_defaults(name, tags=None):
    if tags is None:
        tags = []
    return name, tags
""",
    ['assert nested_defaults("a") == ("a", [])', 'assert nested_defaults("a", ["x"]) == ("a", ["x"])'],
)
add(
    "c11-fun-23",
    "functions",
    "Write a function `call_with_kwargs(function, **kwargs)` that calls the "
    "function with the keyword arguments and returns the result. Define exactly "
    "that function name.",
    """
def call_with_kwargs(function, **kwargs):
    return function(**kwargs)
""",
    ["def add_values(a, b):\n    return a + b", "assert call_with_kwargs(add_values, a=2, b=3) == 5"],
)
add(
    "c11-fun-24",
    "functions",
    "Write a decorator function `count_calls(function)` that returns a wrapper "
    "incrementing an attribute named `calls` on the wrapper each time it is "
    "called, and returns the function result. Define exactly that function "
    "name.",
    """
def count_calls(function):
    def wrapper(*args, **kwargs):
        wrapper.calls += 1
        return function(*args, **kwargs)

    wrapper.calls = 0
    return wrapper
""",
    ["def identity(value):\n    return value", "wrapped = count_calls(identity)", "assert wrapped(1) == 1", "assert wrapped(2) == 2", "assert wrapped.calls == 2"],
)

# -------------------------------------------------------------------- unnamed
add(
    "c11-unn-01",
    "unnamed",
    "Read the contents of a UTF-8 text file and return it as one string. "
    "Provide a complete function definition.",
    """
def read_text(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()
""",
    ['import os, tempfile, pathlib', 'directory = tempfile.mkdtemp()', 'path = os.path.join(directory, "note.txt")', 'pathlib.Path(path).write_text("hello", encoding="utf-8")', 'assert read_text(path) == "hello"'],
)
add(
    "c11-unn-02",
    "unnamed",
    "Write the given lines to a UTF-8 text file, one line per entry. Provide a "
    "complete function definition.",
    """
def save_lines(path, lines):
    with open(path, "w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line + "\\n")
""",
    ['import os, tempfile', 'directory = tempfile.mkdtemp()', 'path = os.path.join(directory, "out.txt")', 'save_lines(path, ["x", "y"])', 'with open(path, encoding="utf-8") as handle:\n    assert handle.read() == "x\\ny\\n"'],
)
add(
    "c11-unn-03",
    "unnamed",
    "Wait briefly and then return the string \"ready\" from an asynchronous "
    "coroutine. Provide a complete definition.",
    """
import asyncio


async def wait_ready():
    await asyncio.sleep(0)
    return "ready"
""",
    ['import asyncio', 'assert asyncio.run(wait_ready()) == "ready"'],
)
add(
    "c11-unn-04",
    "unnamed",
    "Convert a comma-separated string of integers into a list of ints, ignoring "
    "empty parts. Provide a complete function definition.",
    """
def parse_ints(text):
    return [int(part) for part in text.split(",") if part.strip()]
""",
    ['assert parse_ints("1,2,3") == [1, 2, 3]', 'assert parse_ints("") == []'],
)
add(
    "c11-unn-05",
    "unnamed",
    "Print each name from a list on its own line with a running number, "
    "starting at 1. Provide a complete function definition.",
    """
def print_numbered(names):
    for position, name in enumerate(names, start=1):
        print(position, name)
""",
    ['import io, contextlib', 'buffer = io.StringIO()', 'with contextlib.redirect_stdout(buffer):\n    print_numbered(["a", "b"])', 'assert buffer.getvalue() == "1 a\\n2 b\\n"'],
)
add(
    "c11-unn-06",
    "unnamed",
    "Read a file line by line and return the lines without their trailing "
    "newline characters. Provide a complete function definition.",
    """
def read_stripped_lines(path):
    with open(path, encoding="utf-8") as handle:
        return [line.rstrip("\\n") for line in handle]
""",
    ['import os, tempfile, pathlib', 'directory = tempfile.mkdtemp()', 'path = os.path.join(directory, "lines.txt")', 'pathlib.Path(path).write_text("a\\nb\\n", encoding="utf-8")', 'assert read_stripped_lines(path) == ["a", "b"]'],
)

# -------------------------------------------------------------------- imports
add(
    "c11-imp-01",
    "imports",
    "Write a function `mean_of(values)` that returns the arithmetic mean using "
    "the `statistics` module. Include the import statement in the solution.",
    """
import statistics


def mean_of(values):
    return statistics.mean(values)
""",
    ["assert mean_of([1, 2, 3]) == 2"],
)
add(
    "c11-imp-02",
    "imports",
    "Write a function `largest_three(values)` that returns the three largest "
    "values using `heapq.nlargest`. Include the import statement.",
    """
import heapq


def largest_three(values):
    return heapq.nlargest(3, values)
""",
    ["assert largest_three([5, 1, 4, 2, 3]) == [5, 4, 3]"],
)
add(
    "c11-imp-03",
    "imports",
    "Write a function `product(values)` that returns the product of all values "
    "using `functools.reduce`. Include the import statement.",
    """
import functools


def product(values):
    return functools.reduce(lambda a, b: a * b, values, 1)
""",
    ["assert product([2, 3, 4]) == 24", "assert product([]) == 1"],
)
add(
    "c11-imp-04",
    "imports",
    "Write a function `chain_lists(first, second)` that returns the joined list "
    "using `itertools.chain`. Include the import statement.",
    """
import itertools


def chain_lists(first, second):
    return list(itertools.chain(first, second))
""",
    ["assert chain_lists([1], [2, 3]) == [1, 2, 3]"],
)
add(
    "c11-imp-05",
    "imports",
    "Write a function `title_text(text)` that capitalises each word using "
    "`string.capwords`. Include the import statement.",
    """
import string


def title_text(text):
    return string.capwords(text)
""",
    ['assert title_text("hello world") == "Hello World"'],
)
add(
    "c11-imp-06",
    "imports",
    "Write a function `gcd_of(a, b)` that returns the greatest common divisor "
    "using the `math` module. Include the import statement.",
    """
import math


def gcd_of(a, b):
    return math.gcd(a, b)
""",
    ["assert gcd_of(12, 18) == 6"],
)
add(
    "c11-imp-07",
    "imports",
    "Write a function `group_by_first_letter(words)` that returns a dictionary "
    "from first letter to list of words using `collections.defaultdict`. Include "
    "the import statement.",
    """
import collections


def group_by_first_letter(words):
    groups = collections.defaultdict(list)
    for word in words:
        groups[word[0]].append(word)
    return dict(groups)
""",
    ['assert group_by_first_letter(["apple", "avocado", "banana"]) == {"a": ["apple", "avocado"], "b": ["banana"]}'],
)
add(
    "c11-imp-08",
    "imports",
    "Write a function `split_words(text)` that splits the text on runs of "
    "whitespace, commas or semicolons using the `re` module. Include the import "
    "statement.",
    """
import re


def split_words(text):
    return [part for part in re.split(r"[\\s,;]+", text) if part]
""",
    ['assert split_words("a, b; c") == ["a", "b", "c"]'],
)
add(
    "c11-imp-09",
    "imports",
    "Write a function `top_two(items)` that returns the two most common items "
    "using `collections.Counter`. Include the import statement.",
    """
import collections


def top_two(items):
    return collections.Counter(items).most_common(2)
""",
    ['assert top_two(["a", "b", "a", "c", "a", "b"]) == [("a", 3), ("b", 2)]'],
)
add(
    "c11-imp-10",
    "imports",
    "Write a function `round_up(value)` that returns the smallest integer not "
    "less than the value using the `math` module. Include the import statement.",
    """
import math


def round_up(value):
    return math.ceil(value)
""",
    ["assert round_up(2.1) == 3", "assert round_up(2.0) == 2"],
)
