"""Authored held-out Python tasks for the Phase 7 mastery benchmark (v1).

Every task here was written for NYXO-CODE from the stated behaviour, with its
reference solution and behavioural tests authored from the specification. None
of it is derived from model output, and none of it is in any training corpus.
The build script executes each reference solution against its tests inside the
WSL2 sandbox and drops any task that fails before the benchmark is frozen.
"""

from __future__ import annotations

TASKS: list[dict] = []


def add(
    task_id: str,
    category: str,
    level: str,
    title: str,
    description: str,
    solution: str,
    tests: list[str],
    *,
    examples: str = "",
    kind: str = "function",
) -> None:
    signature = title
    if kind == "function":
        head = (
            "### Instruction:\n"
            f"Write a Python function `{title}` with the signature `def {title}:`.\n"
        )
    elif kind == "class":
        head = "### Instruction:\n" f"Write a Python class `{title}`.\n"
    else:
        head = "### Instruction:\n"
    body = description.strip() + "\n"
    if examples:
        body += "Examples:\n" + examples.strip() + "\n"
    prompt = head + body + "### Input:\n### Response:\n"
    TASKS.append(
        {
            "task_id": task_id,
            "category": category,
            "level": level,
            "dataset": "authored",
            "source_id": task_id,
            "entry_point": signature.split("(")[0],
            "prompt": prompt,
            "solution": solution.strip("\n") + "\n",
            "prelude": "",
            "tests": tests,
            "license_spdx": "LicenseRef-Authored-NYXO",
            "origin": "authored_for_nyxo_code",
            "split": "heldout",
        }
    )


# ---------------------------------------------------------------- fundamentals
add(
    "auth-v1-f01", "fundamentals", "easy", "sum_even(numbers)",
    "Return the sum of all even integers in the list. Return 0 for an empty list.",
    """
def sum_even(numbers):
    return sum(value for value in numbers if value % 2 == 0)
""",
    [
        "assert sum_even([]) == 0",
        "assert sum_even([1, 3, 5]) == 0",
        "assert sum_even([2, 4, 6]) == 12",
        "assert sum_even([-2, 3, -4]) == -6",
    ],
    examples="sum_even([2, 4, 6]) == 12",
)
add(
    "auth-v1-f02", "fundamentals", "easy", "normalize_spaces(text)",
    "Collapse every run of whitespace in the string into one space and strip "
    "leading and trailing whitespace.",
    """
def normalize_spaces(text):
    return " ".join(text.split())
""",
    [
        'assert normalize_spaces("  a   b \\n c ") == "a b c"',
        'assert normalize_spaces("") == ""',
        'assert normalize_spaces("abc") == "abc"',
        'assert normalize_spaces("a\\t\\tb") == "a b"',
    ],
    examples='normalize_spaces("  a   b ") == "a b"',
)
add(
    "auth-v1-f03", "fundamentals", "easy", "invert_dict(mapping)",
    "Return a new dictionary with keys and values swapped. The input values are "
    "guaranteed to be unique.",
    """
def invert_dict(mapping):
    return {value: key for key, value in mapping.items()}
""",
    [
        "assert invert_dict({1: 'a', 2: 'b'}) == {'a': 1, 'b': 2}",
        "assert invert_dict({}) == {}",
    ],
    examples="invert_dict({1: 'a'}) == {'a': 1}",
)
add(
    "auth-v1-f04", "fundamentals", "easy", "unique_in_order(items)",
    "Return the items with duplicates removed, keeping the order of their first "
    "occurrence.",
    """
def unique_in_order(items):
    seen = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen
""",
    [
        "assert unique_in_order([3, 1, 3, 2, 1]) == [3, 1, 2]",
        "assert unique_in_order([]) == []",
        "assert unique_in_order(['a', 'a']) == ['a']",
    ],
    examples="unique_in_order([3, 1, 3, 2, 1]) == [3, 1, 2]",
)
add(
    "auth-v1-f05", "fundamentals", "easy", "word_lengths(sentence)",
    "Return a dictionary mapping each lowercased word in the sentence to its "
    "length. Split on whitespace.",
    """
def word_lengths(sentence):
    return {word.lower(): len(word) for word in sentence.split()}
""",
    [
        'assert word_lengths("Hello world") == {"hello": 5, "world": 5}',
        'assert word_lengths("") == {}',
        'assert word_lengths("A  bb   ccc") == {"a": 1, "bb": 2, "ccc": 3}',
    ],
    examples='word_lengths("Hello world") == {"hello": 5, "world": 5}',
)
add(
    "auth-v1-f06", "fundamentals", "easy", "safe_divide(a, b)",
    "Return a divided by b as a float, or None when b is zero.",
    """
def safe_divide(a, b):
    if b == 0:
        return None
    return a / b
""",
    [
        "assert safe_divide(6, 3) == 2.0",
        "assert safe_divide(1, 0) is None",
        "assert safe_divide(1, 4) == 0.25",
    ],
    examples="safe_divide(6, 3) == 2.0",
)
add(
    "auth-v1-f07", "fundamentals", "easy", "tuple_stats(values)",
    "Return a tuple (minimum, maximum, total). For an empty list return "
    "(None, None, 0).",
    """
def tuple_stats(values):
    if not values:
        return (None, None, 0)
    return (min(values), max(values), sum(values))
""",
    [
        "assert tuple_stats([3, 1, 2]) == (1, 3, 6)",
        "assert tuple_stats([]) == (None, None, 0)",
        "assert tuple_stats([-5, -1]) == (-5, -1, -6)",
    ],
    examples="tuple_stats([3, 1, 2]) == (1, 3, 6)",
)
add(
    "auth-v1-f08", "fundamentals", "easy", "common_elements(left, right)",
    "Return the sorted list of elements that appear in both lists, without "
    "duplicates.",
    """
def common_elements(left, right):
    return sorted(set(left) & set(right))
""",
    [
        "assert common_elements([1, 2, 3], [2, 3, 4]) == [2, 3]",
        "assert common_elements([], [1]) == []",
        "assert common_elements([3, 1], [1, 3]) == [1, 3]",
    ],
    examples="common_elements([1, 2, 3], [2, 3, 4]) == [2, 3]",
)
add(
    "auth-v1-f09", "fundamentals", "medium", "apply_discount(price, percent)",
    "Return the price after applying the percentage discount, rounded to two "
    "decimal places. Clamp the percentage to the range 0 to 100.",
    """
def apply_discount(price, percent):
    percent = max(0, min(100, percent))
    return round(price * (100 - percent) / 100, 2)
""",
    [
        "assert apply_discount(100, 10) == 90.0",
        "assert apply_discount(100, 150) == 0.0",
        "assert apply_discount(50, -5) == 50.0",
        "assert apply_discount(19.99, 10) == 17.99",
    ],
    examples="apply_discount(100, 10) == 90.0",
)
add(
    "auth-v1-f10", "fundamentals", "easy", "longest_word(sentence)",
    "Return the first longest word in the sentence, or an empty string when "
    "there are no words.",
    """
def longest_word(sentence):
    words = sentence.split()
    if not words:
        return ""
    return max(words, key=len)
""",
    [
        'assert longest_word("I love programming") == "programming"',
        'assert longest_word("") == ""',
        'assert longest_word("ab cd") == "ab"',
    ],
    examples='longest_word("I love programming") == "programming"',
)

# ------------------------------------------------------------------- functions
add(
    "auth-v1-f11", "functions", "easy", "repeat_text(text, times=2, sep='-')",
    "Return the text repeated the given number of times, joined by the "
    "separator.",
    """
def repeat_text(text, times=2, sep="-"):
    return sep.join([text] * times)
""",
    [
        'assert repeat_text("a") == "a-a"',
        'assert repeat_text("x", 3) == "x-x-x"',
        'assert repeat_text("ab", 2, "") == "abab"',
    ],
    examples='repeat_text("x", 3) == "x-x-x"',
)
add(
    "auth-v1-f12", "functions", "easy", "sum_all(*numbers)",
    "Return the sum of all positional arguments, and 0 when called with no "
    "arguments.",
    """
def sum_all(*numbers):
    return sum(numbers)
""",
    [
        "assert sum_all() == 0",
        "assert sum_all(1, 2, 3) == 6",
        "assert sum_all(2.5, 2.5) == 5.0",
    ],
    examples="sum_all(1, 2, 3) == 6",
)
add(
    "auth-v1-f13", "functions", "medium", "describe_person(name, **attrs)",
    "Return a description. With no attributes return the name. Otherwise "
    "return the name followed by the attributes as key=value pairs in "
    "alphabetical key order inside parentheses, separated by a comma and a "
    "space.",
    """
def describe_person(name, **attrs):
    if not attrs:
        return name
    parts = [f"{key}={attrs[key]}" for key in sorted(attrs)]
    return name + " (" + ", ".join(parts) + ")"
""",
    [
        'assert describe_person("Ann") == "Ann"',
        'assert describe_person("Ann", age=30, city="X") == "Ann (age=30, city=X)"',
    ],
    examples='describe_person("Ann", age=30) == "Ann (age=30)"',
)
add(
    "auth-v1-f14", "functions", "medium", "factorial(n)",
    "Return n factorial computed recursively. Raise ValueError for a negative "
    "input.",
    """
def factorial(n):
    if n < 0:
        raise ValueError("negative")
    if n <= 1:
        return 1
    return n * factorial(n - 1)
""",
    [
        "assert factorial(0) == 1",
        "assert factorial(1) == 1",
        "assert factorial(5) == 120",
        "try:\n    factorial(-1)\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('expected ValueError')",
    ],
    examples="factorial(5) == 120",
)
add(
    "auth-v1-f15", "functions", "medium", "compose(f, g)",
    "Return a function that applies g first and then f to its argument.",
    """
def compose(f, g):
    return lambda value: f(g(value))
""",
    [
        "assert compose(lambda x: x + 1, lambda x: x * 2)(3) == 7",
        'assert compose(str, len)("abc") == "3"',
    ],
    examples="compose(str, len)('abc') == '3'",
)
add(
    "auth-v1-f16", "functions", "medium", "make_counter()",
    "Return a function with no arguments that returns 1 on the first call, 2 on "
    "the second call, and so on. Each counter keeps its own state.",
    """
def make_counter():
    count = 0

    def counter():
        nonlocal count
        count += 1
        return count

    return counter
""",
    [
        "c = make_counter()",
        "assert c() == 1",
        "assert c() == 2",
        "d = make_counter()",
        "assert d() == 1",
    ],
    examples="c = make_counter(); c() == 1",
)
add(
    "auth-v1-f17", "functions", "medium", "uppercase_result(func)",
    "Return a decorator that converts the decorated function's string result to "
    "uppercase.",
    """
def uppercase_result(func):
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs).upper()

    return wrapper
""",
    [
        "def shout(text):\n    return text",
        "decorated = uppercase_result(shout)",
        'assert decorated("hello") == "HELLO"',
        'assert decorated("mix") == "MIX"',
    ],
    examples='uppercase_result(lambda s: s)("hi") == "HI"',
)
add(
    "auth-v1-f18", "functions", "medium", "safe_call(func, *args)",
    "Call the function with the given arguments. Return a tuple ('ok', result) "
    "on success, or ('error', exception type name) when it raises.",
    """
def safe_call(func, *args):
    try:
        return ("ok", func(*args))
    except Exception as exc:
        return ("error", type(exc).__name__)
""",
    [
        'assert safe_call(int, "4") == ("ok", 4)',
        'assert safe_call(int, "x") == ("error", "ValueError")',
        'assert safe_call(len) == ("error", "TypeError")',
    ],
    examples='safe_call(int, "4") == ("ok", 4)',
)

# ------------------------------------------------------------------- algorithms
add(
    "auth-v1-f19", "algorithms", "medium", "binary_search(values, target)",
    "Return the index of the target in the sorted list, or -1 when it is not "
    "present. Do not use the list index method.",
    """
def binary_search(values, target):
    low = 0
    high = len(values) - 1
    while low <= high:
        mid = (low + high) // 2
        if values[mid] == target:
            return mid
        if values[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
""",
    [
        "assert binary_search([1, 3, 5], 3) == 1",
        "assert binary_search([1, 3, 5], 4) == -1",
        "assert binary_search([], 1) == -1",
        "assert binary_search([7], 7) == 0",
    ],
    examples="binary_search([1, 3, 5], 3) == 1",
)
add(
    "auth-v1-f20", "algorithms", "medium", "bubble_sort(numbers)",
    "Return a new list with the numbers sorted in ascending order.",
    """
def bubble_sort(numbers):
    values = list(numbers)
    for end in range(len(values) - 1, 0, -1):
        for index in range(end):
            if values[index] > values[index + 1]:
                values[index], values[index + 1] = values[index + 1], values[index]
    return values
""",
    [
        "assert bubble_sort([3, 1, 2]) == [1, 2, 3]",
        "assert bubble_sort([]) == []",
        "assert bubble_sort([2, 2, 1]) == [1, 2, 2]",
        "original = [2, 1]\nbubble_sort(original)\nassert original == [2, 1]",
    ],
    examples="bubble_sort([3, 1, 2]) == [1, 2, 3]",
)
add(
    "auth-v1-f21", "algorithms", "medium", "two_sum(numbers, target)",
    "Return the indices of the first two numbers that add up to the target, or "
    "None when no such pair exists.",
    """
def two_sum(numbers, target):
    seen = {}
    for index, value in enumerate(numbers):
        need = target - value
        if need in seen:
            return (seen[need], index)
        seen[value] = index
    return None
""",
    [
        "assert two_sum([2, 7, 11, 15], 9) == (0, 1)",
        "assert two_sum([1, 2], 10) is None",
        "assert two_sum([3, 3], 6) == (0, 1)",
    ],
    examples="two_sum([2, 7, 11, 15], 9) == (0, 1)",
)
add(
    "auth-v1-f22", "algorithms", "medium", "is_balanced(text)",
    "Return True when the round, square and curly brackets in the text are "
    "correctly nested and closed, otherwise False.",
    """
def is_balanced(text):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for char in text:
        if char in "([{":
            stack.append(char)
        elif char in pairs:
            if not stack or stack.pop() != pairs[char]:
                return False
    return not stack
""",
    [
        'assert is_balanced("()[]{}") is True',
        'assert is_balanced("(]") is False',
        'assert is_balanced("([)]") is False',
        'assert is_balanced("") is True',
        'assert is_balanced("(") is False',
    ],
    examples='is_balanced("()[]{}") == True',
)
add(
    "auth-v1-f23", "algorithms", "medium", "fib(n)",
    "Return the n-th Fibonacci number with fib(0) equal to 0 and fib(1) equal "
    "to 1. Use iteration, not recursion.",
    """
def fib(n):
    previous = 0
    current = 1
    for _ in range(n):
        previous, current = current, previous + current
    return previous
""",
    [
        "assert fib(0) == 0",
        "assert fib(1) == 1",
        "assert fib(10) == 55",
        "assert fib(20) == 6765",
    ],
    examples="fib(10) == 55",
)
add(
    "auth-v1-f24", "algorithms", "hard", "max_subarray(numbers)",
    "Return the largest sum of a contiguous non-empty subarray.",
    """
def max_subarray(numbers):
    best = numbers[0]
    current = numbers[0]
    for value in numbers[1:]:
        current = max(value, current + value)
        best = max(best, current)
    return best
""",
    [
        "assert max_subarray([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6",
        "assert max_subarray([-1]) == -1",
        "assert max_subarray([-2, -3]) == -2",
        "assert max_subarray([1, 2, 3]) == 6",
    ],
    examples="max_subarray([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6",
)
add(
    "auth-v1-f25", "algorithms", "easy", "reverse_words(text)",
    "Return the words of the text in reverse order, separated by one space.",
    """
def reverse_words(text):
    return " ".join(reversed(text.split()))
""",
    [
        'assert reverse_words("hello world") == "world hello"',
        'assert reverse_words("  a  b ") == "b a"',
        'assert reverse_words("") == ""',
    ],
    examples='reverse_words("hello world") == "world hello"',
)
add(
    "auth-v1-f26", "algorithms", "hard", "merge_intervals(intervals)",
    "Return the intervals with overlapping or touching intervals merged, sorted "
    "by start.",
    """
def merge_intervals(intervals):
    ordered = sorted(intervals, key=lambda pair: pair[0])
    merged = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
""",
    [
        "assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]",
        "assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]",
        "assert merge_intervals([]) == []",
    ],
    examples="merge_intervals([[1, 3], [2, 6]]) == [[1, 6]]",
)
add(
    "auth-v1-f27", "algorithms", "easy", "gcd(a, b)",
    "Return the greatest common divisor of two integers using the Euclidean "
    "algorithm. Negative inputs are treated as their absolute values.",
    """
def gcd(a, b):
    a = abs(a)
    b = abs(b)
    while b:
        a, b = b, a % b
    return a
""",
    [
        "assert gcd(12, 18) == 6",
        "assert gcd(0, 5) == 5",
        "assert gcd(7, 13) == 1",
        "assert gcd(-4, 6) == 2",
    ],
    examples="gcd(12, 18) == 6",
)
add(
    "auth-v1-f28", "algorithms", "hard", "graph_distances(graph, start)",
    "Return a dictionary mapping every node reachable from start, including "
    "start, to its shortest distance in edges. graph maps a node to its list of "
    "neighbours. Return {} when start is not in the graph.",
    """
def graph_distances(graph, start):
    if start not in graph:
        return {}
    distances = {start: 0}
    queue = [start]
    while queue:
        node = queue.pop(0)
        for neighbour in graph.get(node, []):
            if neighbour not in distances:
                distances[neighbour] = distances[node] + 1
                queue.append(neighbour)
    return distances
""",
    [
        "assert graph_distances({'a': ['b'], 'b': ['c'], 'c': []}, 'a') == {'a': 0, 'b': 1, 'c': 2}",
        "assert graph_distances({'a': []}, 'a') == {'a': 0}",
        "assert graph_distances({'a': ['b'], 'c': []}, 'a') == {'a': 0, 'b': 1}",
        "assert graph_distances({'a': []}, 'z') == {}",
    ],
    examples="graph_distances({'a': ['b'], 'b': []}, 'a') == {'a': 0, 'b': 1}",
)

# --------------------------------------------------------- object orientation
add(
    "auth-v1-o01", "oop", "medium", "Stack",
    "Implement a stack class with push(item), pop(), peek(), is_empty() and "
    "size(). pop and peek on an empty stack raise IndexError.",
    """
class Stack:
    def __init__(self):
        self._items = []

    def push(self, item):
        self._items.append(item)

    def pop(self):
        return self._items.pop()

    def peek(self):
        return self._items[-1]

    def is_empty(self):
        return not self._items

    def size(self):
        return len(self._items)
""",
    [
        "stack = Stack()",
        "assert stack.is_empty() is True",
        "stack.push(1)",
        "stack.push(2)",
        "assert stack.size() == 2",
        "assert stack.peek() == 2",
        "assert stack.pop() == 2",
        "assert stack.pop() == 1",
        "assert stack.is_empty() is True",
        "try:\n    stack.pop()\nexcept IndexError:\n    pass\nelse:\n    raise AssertionError('expected IndexError')",
    ],
    examples="stack = Stack(); stack.push(1); stack.peek() == 1",
    kind="class",
)
add(
    "auth-v1-o02", "oop", "easy", "Rectangle",
    "Implement a class with constructor Rectangle(width, height) that stores "
    "width and height, an area() method and a perimeter() method.",
    """
class Rectangle:
    def __init__(self, width, height):
        self.width = width
        self.height = height

    def area(self):
        return self.width * self.height

    def perimeter(self):
        return 2 * (self.width + self.height)
""",
    [
        "rectangle = Rectangle(3, 4)",
        "assert rectangle.area() == 12",
        "assert rectangle.perimeter() == 14",
        "assert rectangle.width == 3",
    ],
    examples="Rectangle(3, 4).area() == 12",
    kind="class",
)
add(
    "auth-v1-o03", "oop", "medium", "BankAccount",
    "Implement a class with constructor BankAccount(balance=0). deposit(amount) "
    "adds money and returns the new balance. withdraw(amount) subtracts money "
    "and returns the new balance. Both raise ValueError for a non-positive "
    "amount, and withdraw also raises ValueError when the balance is too low.",
    """
class BankAccount:
    def __init__(self, balance=0):
        self.balance = balance

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("amount")
        self.balance += amount
        return self.balance

    def withdraw(self, amount):
        if amount <= 0:
            raise ValueError("amount")
        if amount > self.balance:
            raise ValueError("insufficient")
        self.balance -= amount
        return self.balance
""",
    [
        "account = BankAccount()",
        "assert account.deposit(50) == 50",
        "assert account.withdraw(20) == 30",
        "assert account.balance == 30",
        "try:\n    account.withdraw(100)\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('expected ValueError')",
        "try:\n    account.deposit(0)\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('expected ValueError')",
    ],
    examples="BankAccount(10).deposit(5) == 15",
    kind="class",
)
add(
    "auth-v1-o04", "oop", "medium", "Animal",
    "Implement Animal(name) with speak() returning '<name> makes a sound'. "
    "Implement Dog(name) overriding speak() to return '<name> says Woof' and "
    "Cat(name) overriding speak() to return '<name> says Meow'.",
    """
class Animal:
    def __init__(self, name):
        self.name = name

    def speak(self):
        return f"{self.name} makes a sound"


class Dog(Animal):
    def speak(self):
        return f"{self.name} says Woof"


class Cat(Animal):
    def speak(self):
        return f"{self.name} says Meow"
""",
    [
        'assert Animal("Rex").speak() == "Rex makes a sound"',
        'assert Dog("Rex").speak() == "Rex says Woof"',
        'assert Cat("Mia").speak() == "Mia says Meow"',
        'assert isinstance(Dog("Rex"), Animal) is True',
    ],
    examples='Dog("Rex").speak() == "Rex says Woof"',
    kind="class",
)
add(
    "auth-v1-o05", "oop", "medium", "Vector",
    "Implement Vector(x, y) with addition, equality and repr. Adding two "
    "vectors returns a new Vector with the summed coordinates. Two vectors are "
    "equal when both coordinates match. repr returns 'Vector(x, y)'.",
    """
class Vector:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __add__(self, other):
        return Vector(self.x + other.x, self.y + other.y)

    def __eq__(self, other):
        return isinstance(other, Vector) and self.x == other.x and self.y == other.y

    def __repr__(self):
        return f"Vector({self.x}, {self.y})"
""",
    [
        "assert Vector(1, 2) + Vector(3, 4) == Vector(4, 6)",
        "assert (Vector(1, 2) == Vector(1, 2)) is True",
        "assert (Vector(1, 2) == Vector(2, 1)) is False",
        'assert repr(Vector(4, 6)) == "Vector(4, 6)"',
    ],
    examples="Vector(1, 2) + Vector(3, 4) == Vector(4, 6)",
    kind="class",
)
add(
    "auth-v1-o06", "oop", "medium", "Temperature",
    "Implement Temperature(celsius) storing celsius. Add classmethod "
    "from_fahrenheit(value) converting to Celsius and staticmethod "
    "is_freezing(celsius) returning True when the value is zero or below.",
    """
class Temperature:
    def __init__(self, celsius):
        self.celsius = celsius

    @classmethod
    def from_fahrenheit(cls, value):
        return cls((value - 32) * 5 / 9)

    @staticmethod
    def is_freezing(celsius):
        return celsius <= 0
""",
    [
        "assert Temperature.from_fahrenheit(32).celsius == 0",
        "assert Temperature.from_fahrenheit(212).celsius == 100",
        "assert Temperature.is_freezing(0) is True",
        "assert Temperature.is_freezing(1) is False",
    ],
    examples="Temperature.from_fahrenheit(32).celsius == 0",
    kind="class",
)
add(
    "auth-v1-o07", "oop", "medium", "Library",
    "Implement Library with add_book(title, author) and find_by_author(author) "
    "returning the matching titles sorted alphabetically.",
    """
class Library:
    def __init__(self):
        self.books = []

    def add_book(self, title, author):
        self.books.append((title, author))

    def find_by_author(self, author):
        return sorted(title for title, writer in self.books if writer == author)
""",
    [
        "library = Library()",
        'library.add_book("B", "Ann")',
        'library.add_book("A", "Ann")',
        'library.add_book("C", "Bob")',
        'assert library.find_by_author("Ann") == ["A", "B"]',
        'assert library.find_by_author("Bob") == ["C"]',
        'assert library.find_by_author("Zed") == []',
    ],
    examples='library.find_by_author("Ann") == ["A", "B"]',
    kind="class",
)
add(
    "auth-v1-o08", "oop", "hard", "Shape",
    "Implement Shape with area() raising NotImplementedError, Circle(radius) "
    "with area() using 3.14159 * radius ** 2, Square(side) with area() using "
    "side ** 2, and a function total_area(shapes) returning the sum of the "
    "areas.",
    """
class Shape:
    def area(self):
        raise NotImplementedError


class Circle(Shape):
    def __init__(self, radius):
        self.radius = radius

    def area(self):
        return 3.14159 * self.radius ** 2


class Square(Shape):
    def __init__(self, side):
        self.side = side

    def area(self):
        return self.side ** 2


def total_area(shapes):
    return sum(shape.area() for shape in shapes)
""",
    [
        "assert Square(3).area() == 9",
        "assert abs(Circle(1).area() - 3.14159) < 0.0001",
        "assert abs(total_area([Square(2), Circle(1)]) - (4 + 3.14159)) < 0.0001",
        "try:\n    Shape().area()\nexcept NotImplementedError:\n    pass\nelse:\n    raise AssertionError('expected NotImplementedError')",
    ],
    examples="Square(3).area() == 9",
    kind="class",
)

# ------------------------------------------------------------------ engineering
add(
    "auth-v1-e01", "engineering", "easy", "read_lines(path)",
    "Return the stripped, non-empty lines of the text file at path.",
    """
def read_lines(path):
    with open(path, encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]
""",
    [
        "import tempfile, os",
        "handle = tempfile.NamedTemporaryFile('w', delete=False, suffix='.txt')",
        "handle.write('  one  \\n\\n two \\n')",
        "handle.close()",
        "assert read_lines(handle.name) == ['one', 'two']",
        "os.unlink(handle.name)",
    ],
    examples="read_lines('file.txt') == ['one', 'two']",
)
add(
    "auth-v1-e02", "engineering", "easy", "write_json(path, data)",
    "Write data to path as JSON using UTF-8 and return the path.",
    """
import json


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle)
    return path
""",
    [
        "import json, tempfile, os",
        "path = os.path.join(tempfile.mkdtemp(), 'data.json')",
        "assert write_json(path, {'a': 1}) == path",
        "with open(path, encoding='utf-8') as handle:\n    assert json.load(handle) == {'a': 1}",
    ],
    examples="write_json('out.json', {'a': 1})",
)
add(
    "auth-v1-e03", "engineering", "medium", "parse_csv(text)",
    "Parse CSV text with a header row and return a list of dictionaries. Use "
    "the standard csv module.",
    """
import csv
import io


def parse_csv(text):
    return list(csv.DictReader(io.StringIO(text)))
""",
    [
        "rows = parse_csv('name,age\\nAnn,30\\nBob,25\\n')",
        "assert len(rows) == 2",
        "assert rows[0]['name'] == 'Ann'",
        "assert rows[1]['age'] == '25'",
        "assert parse_csv('') == []",
    ],
    examples="parse_csv('name\\nAnn\\n') == [{'name': 'Ann'}]",
)
add(
    "auth-v1-e04", "engineering", "easy", "safe_int(value, default=0)",
    "Return the integer value, or the default when conversion fails.",
    """
def safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
""",
    [
        "assert safe_int('12') == 12",
        "assert safe_int('x') == 0",
        "assert safe_int(None, -1) == -1",
        "assert safe_int(3.9) == 3",
    ],
    examples="safe_int('12') == 12",
)
add(
    "auth-v1-e05", "engineering", "medium", "retry(func, attempts=3)",
    "Call func with no arguments and return its result. When it raises, retry "
    "until the given number of attempts is used, then re-raise the last error.",
    """
def retry(func, attempts=3):
    last = None
    for _ in range(attempts):
        try:
            return func()
        except Exception as exc:
            last = exc
    raise last
""",
    [
        "calls = []",
        "def flaky():\n    calls.append(1)\n    if len(calls) < 3:\n        raise ValueError('again')\n    return 'ok'",
        "assert retry(flaky) == 'ok'",
        "assert len(calls) == 3",
        "try:\n    retry(lambda: (_ for _ in ()).throw(ValueError('bad')), attempts=2)\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('expected ValueError')",
    ],
    examples="retry(flaky) == 'ok'",
)
add(
    "auth-v1-e06", "engineering", "easy", "format_log(level, message)",
    "Return '[LEVEL] message' with the level uppercased. Raise ValueError for "
    "a level outside debug, info, warning and error (case-insensitive).",
    """
def format_log(level, message):
    name = str(level).lower()
    if name not in ("debug", "info", "warning", "error"):
        raise ValueError("level")
    return f"[{name.upper()}] {message}"
""",
    [
        "assert format_log('info', 'started') == '[INFO] started'",
        "assert format_log('ERROR', 'boom') == '[ERROR] boom'",
        "try:\n    format_log('trace', 'x')\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('expected ValueError')",
    ],
    examples="format_log('info', 'started') == '[INFO] started'",
)
add(
    "auth-v1-e07", "engineering", "medium", "load_config(path, defaults)",
    "Load a JSON object from path and return the defaults updated with its "
    "keys. When the file does not exist return a copy of the defaults.",
    """
import json


def load_config(path, defaults):
    result = dict(defaults)
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return result
    result.update(data)
    return result
""",
    [
        "import json, os, tempfile",
        "base = {'retries': 1, 'timeout': 5}",
        "missing = os.path.join(tempfile.mkdtemp(), 'none.json')",
        "assert load_config(missing, base) == {'retries': 1, 'timeout': 5}",
        "path = os.path.join(tempfile.mkdtemp(), 'c.json')",
        "with open(path, 'w', encoding='utf-8') as handle:\n    json.dump({'timeout': 9}, handle)",
        "assert load_config(path, base) == {'retries': 1, 'timeout': 9}",
        "assert base == {'retries': 1, 'timeout': 5}",
    ],
    examples="load_config('config.json', {'a': 1})",
)
add(
    "auth-v1-e08", "engineering", "medium", "chunks(items, size)",
    "Return a generator that yields consecutive lists of at most size items. "
    "Raise ValueError when size is not positive.",
    """
def chunks(items, size):
    if size <= 0:
        raise ValueError("size")
    for start in range(0, len(items), size):
        yield items[start:start + size]
""",
    [
        "assert list(chunks([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]",
        "assert list(chunks([], 3)) == []",
        "try:\n    list(chunks([1], 0))\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('expected ValueError')",
    ],
    examples="list(chunks([1, 2, 3], 2)) == [[1, 2], [3]]",
)
add(
    "auth-v1-e09", "engineering", "medium", "read_text(path)",
    "Implement a context manager class read_text(path) whose with-statement "
    "value is the file content as a string, and which closes the file on exit.",
    """
class read_text:
    def __init__(self, path):
        self.path = path
        self.handle = None

    def __enter__(self):
        self.handle = open(self.path, encoding="utf-8")
        return self.handle.read()

    def __exit__(self, exc_type, exc, traceback):
        self.handle.close()
        return False
""",
    [
        "import tempfile, os",
        "path = os.path.join(tempfile.mkdtemp(), 'a.txt')",
        "with open(path, 'w', encoding='utf-8') as handle:\n    handle.write('hello')",
        "manager = read_text(path)",
        "with manager as content:\n    assert content == 'hello'",
        "assert manager.handle.closed is True",
    ],
    examples="with read_text('a.txt') as text: print(text)",
    kind="class",
)
add(
    "auth-v1-e10", "engineering", "medium", "run_async(values)",
    "Implement an async function run_async(values) that awaits one coroutine "
    "per value and returns the list of their squares in input order.",
    """
import asyncio


async def run_async(values):
    async def square(value):
        return value * value

    return list(await asyncio.gather(*(square(value) for value in values)))
""",
    [
        "import asyncio",
        "assert asyncio.run(run_async([1, 2, 3])) == [1, 4, 9]",
        "assert asyncio.run(run_async([])) == []",
    ],
    examples="asyncio.run(run_async([2, 3])) == [4, 9]",
)
add(
    "auth-v1-e11", "engineering", "medium", "word_frequencies(text)",
    "Return a dictionary counting lowercased alphanumeric words in the text.",
    """
import re
from collections import Counter


def word_frequencies(text):
    return dict(Counter(re.findall(r"[a-z0-9]+", text.lower())))
""",
    [
        "assert word_frequencies('Hello, hello world!') == {'hello': 2, 'world': 1}",
        "assert word_frequencies('') == {}",
        "assert word_frequencies('a1 A1 a1') == {'a1': 3}",
    ],
    examples="word_frequencies('a a b') == {'a': 2, 'b': 1}",
)

# -------------------------------------------------------------------- debugging
add(
    "auth-v1-d01", "debugging", "easy", "sum_to(n)",
    "The function below should return the sum of all integers from 0 to n "
    "inclusive, but it is off by one. Return a corrected implementation.\n\n"
    "def sum_to(n):\n    total = 0\n    for value in range(n):\n        total += value\n    return total",
    """
def sum_to(n):
    total = 0
    for value in range(n + 1):
        total += value
    return total
""",
    [
        "assert sum_to(5) == 15",
        "assert sum_to(1) == 1",
        "assert sum_to(0) == 0",
    ],
    examples="sum_to(5) == 15",
)
add(
    "auth-v1-d02", "debugging", "easy", "is_even(n)",
    "The function below returns the wrong parity. Return a corrected "
    "implementation.\n\n"
    "def is_even(n):\n    return n % 2 == 1",
    """
def is_even(n):
    return n % 2 == 0
""",
    [
        "assert is_even(2) is True",
        "assert is_even(3) is False",
        "assert is_even(0) is True",
    ],
    examples="is_even(2) == True",
)
add(
    "auth-v1-d03", "debugging", "medium", "append_item(item, items=None)",
    "The function below shares one default list between calls. Return a "
    "corrected implementation so every call without a list starts empty.\n\n"
    "def append_item(item, items=[]):\n    items.append(item)\n    return items",
    """
def append_item(item, items=None):
    if items is None:
        items = []
    items.append(item)
    return items
""",
    [
        "assert append_item(1) == [1]",
        "assert append_item(2) == [2]",
        "assert append_item(3, [9]) == [9, 3]",
    ],
    examples="append_item(1) == [1]",
)
add(
    "auth-v1-d04", "debugging", "easy", "find_max(values)",
    "The function below returns the smallest value instead of the largest. "
    "Return a corrected implementation.\n\n"
    "def find_max(values):\n    best = values[0]\n    for value in values:\n        if value < best:\n            best = value\n    return best",
    """
def find_max(values):
    best = values[0]
    for value in values:
        if value > best:
            best = value
    return best
""",
    [
        "assert find_max([1, 5, 3]) == 5",
        "assert find_max([-2, -5]) == -2",
        "assert find_max([7]) == 7",
    ],
    examples="find_max([1, 5, 3]) == 5",
)
add(
    "auth-v1-d05", "debugging", "medium", "count_vowels(text)",
    "The function below only counts lowercase vowels. Return a corrected "
    "implementation that ignores case.\n\n"
    "def count_vowels(text):\n    return sum(1 for ch in text if ch in 'aeiou')",
    """
def count_vowels(text):
    return sum(1 for ch in text.lower() if ch in "aeiou")
""",
    [
        "assert count_vowels('AEiou') == 5",
        "assert count_vowels('xyz') == 0",
        "assert count_vowels('Hello') == 2",
    ],
    examples="count_vowels('AEiou') == 5",
)
add(
    "auth-v1-d06", "debugging", "medium", "average(values)",
    "The function below raises NameError because it never sums the values. "
    "Return a corrected implementation that returns 0.0 for an empty list.\n\n"
    "def average(values):\n    return total / len(values)",
    """
def average(values):
    if not values:
        return 0.0
    return sum(values) / len(values)
""",
    [
        "assert average([2, 4]) == 3.0",
        "assert average([]) == 0.0",
        "assert average([1, 2, 3, 4]) == 2.5",
    ],
    examples="average([2, 4]) == 3.0",
)

# ---------------------------------------------------------------- software dev
add(
    "auth-v1-s01", "software_development", "medium", "parse_args(argv)",
    "Implement a command-line parser returning the argparse namespace. It "
    "accepts a required --name string and an optional --count integer that "
    "defaults to 1.",
    """
import argparse


def parse_args(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--count", type=int, default=1)
    return parser.parse_args(argv)
""",
    [
        "args = parse_args(['--name', 'x'])",
        "assert args.name == 'x'",
        "assert args.count == 1",
        "assert parse_args(['--name', 'x', '--count', '3']).count == 3",
    ],
    examples="parse_args(['--name', 'x']).name == 'x'",
)
add(
    "auth-v1-s02", "software_development", "medium", "process_records(rows)",
    "Given row dictionaries with name and active keys, return new dictionaries "
    "for active rows only, with the name uppercased.",
    """
def process_records(rows):
    return [
        {"name": row["name"].upper(), "active": row["active"]}
        for row in rows
        if row["active"]
    ]
""",
    [
        "rows = [{'name': 'ann', 'active': True}, {'name': 'bob', 'active': False}]",
        "assert process_records(rows) == [{'name': 'ANN', 'active': True}]",
        "assert process_records([]) == []",
    ],
    examples="process_records([{'name': 'ann', 'active': True}])",
)
add(
    "auth-v1-s03", "software_development", "medium", "word_count(path)",
    "Return a dictionary of lowercased whitespace-separated words and their "
    "counts in the text file at path.",
    """
def word_count(path):
    counts = {}
    with open(path, encoding="utf-8") as handle:
        for word in handle.read().lower().split():
            counts[word] = counts.get(word, 0) + 1
    return counts
""",
    [
        "import tempfile, os",
        "path = os.path.join(tempfile.mkdtemp(), 'w.txt')",
        "with open(path, 'w', encoding='utf-8') as handle:\n    handle.write('One one two')",
        "assert word_count(path) == {'one': 2, 'two': 1}",
    ],
    examples="word_count('words.txt')",
)
add(
    "auth-v1-s04", "software_development", "medium", "dedupe_records(records, key)",
    "Return the records with only the first record for each value of key, "
    "preserving input order.",
    """
def dedupe_records(records, key):
    seen = set()
    result = []
    for record in records:
        value = record[key]
        if value in seen:
            continue
        seen.add(value)
        result.append(record)
    return result
""",
    [
        "rows = [{'id': 1, 'v': 'a'}, {'id': 1, 'v': 'b'}, {'id': 2, 'v': 'c'}]",
        "assert dedupe_records(rows, 'id') == [{'id': 1, 'v': 'a'}, {'id': 2, 'v': 'c'}]",
        "assert dedupe_records([], 'id') == []",
    ],
    examples="dedupe_records(rows, 'id')",
)

# ------------------------------------------------------- natural-language specs
add(
    "auth-v1-n01", "natural_language", "easy", "count_vowels(text)",
    "Ek Python function likho jo diye gaye string mein vowels (a, e, i, o, u) "
    "ki ginti lautaaye. Case ignore karo, matlab 'A' bhi vowel hai.",
    """
def count_vowels(text):
    return sum(1 for char in text.lower() if char in "aeiou")
""",
    [
        "assert count_vowels('AEiou') == 5",
        "assert count_vowels('xyz') == 0",
        "assert count_vowels('Hello') == 2",
    ],
    examples="count_vowels('AEiou') == 5",
)
add(
    "auth-v1-n02", "natural_language", "medium", "second_largest(numbers)",
    "Ek Python function likho jo list mein doosra sabse bada unique number "
    "lautaaye. Agar do unique numbers nahi hain to None lautaao.",
    """
def second_largest(numbers):
    unique = sorted(set(numbers), reverse=True)
    if len(unique) < 2:
        return None
    return unique[1]
""",
    [
        "assert second_largest([1, 2, 3]) == 2",
        "assert second_largest([5, 5, 4]) == 4",
        "assert second_largest([1]) is None",
        "assert second_largest([2, 2]) is None",
    ],
    examples="second_largest([1, 2, 3]) == 2",
)

add(
    "auth-v1-a29", "algorithms", "easy", "is_palindrome(text)",
    "Return True when the text reads the same forwards and backwards after "
    "lowercasing and removing every character that is not a letter or digit.",
    """
def is_palindrome(text):
    cleaned = [char.lower() for char in text if char.isalnum()]
    return cleaned == cleaned[::-1]
""",
    [
        "assert is_palindrome('A man, a plan, a canal: Panama') is True",
        "assert is_palindrome('hello') is False",
        "assert is_palindrome('') is True",
        "assert is_palindrome('12 21') is True",
    ],
    examples="is_palindrome('Racecar') == True",
)
add(
    "auth-v1-a30", "algorithms", "medium", "running_sum(numbers)",
    "Return a list where each position holds the sum of the numbers up to and "
    "including that position.",
    """
def running_sum(numbers):
    total = 0
    result = []
    for value in numbers:
        total += value
        result.append(total)
    return result
""",
    [
        "assert running_sum([1, 2, 3]) == [1, 3, 6]",
        "assert running_sum([]) == []",
        "assert running_sum([-1, 1]) == [-1, 0]",
    ],
    examples="running_sum([1, 2, 3]) == [1, 3, 6]",
)
add(
    "auth-v1-a31", "algorithms", "easy", "is_prime(n)",
    "Return True when the integer n is a prime number, otherwise False.",
    """
def is_prime(n):
    if n < 2:
        return False
    divisor = 2
    while divisor * divisor <= n:
        if n % divisor == 0:
            return False
        divisor += 1
    return True
""",
    [
        "assert is_prime(2) is True",
        "assert is_prime(17) is True",
        "assert is_prime(1) is False",
        "assert is_prime(9) is False",
    ],
    examples="is_prime(17) == True",
)
add(
    "auth-v1-a32", "algorithms", "easy", "is_anagram(left, right)",
    "Return True when the two strings are anagrams ignoring case and spaces.",
    """
def is_anagram(left, right):
    clean = lambda text: sorted(text.replace(" ", "").lower())
    return clean(left) == clean(right)
""",
    [
        "assert is_anagram('Listen', 'Silent') is True",
        "assert is_anagram('a b', 'ba') is True",
        "assert is_anagram('abc', 'abd') is False",
    ],
    examples="is_anagram('Listen', 'Silent') == True",
)
add(
    "auth-v1-f19b", "fundamentals", "easy", "rotate_list(items, k)",
    "Return the list rotated to the right by k positions. k may be larger than "
    "the list length and may be zero.",
    """
def rotate_list(items, k):
    if not items:
        return []
    shift = k % len(items)
    if shift == 0:
        return list(items)
    return list(items[-shift:]) + list(items[:-shift])
""",
    [
        "assert rotate_list([1, 2, 3, 4], 1) == [4, 1, 2, 3]",
        "assert rotate_list([1, 2, 3], 0) == [1, 2, 3]",
        "assert rotate_list([1, 2, 3], 5) == [2, 3, 1]",
        "assert rotate_list([], 3) == []",
    ],
    examples="rotate_list([1, 2, 3, 4], 1) == [4, 1, 2, 3]",
)
add(
    "auth-v1-f20b", "fundamentals", "easy", "capitalize_words(sentence)",
    "Return the sentence with the first letter of every whitespace-separated "
    "word uppercased and the rest lowercased.",
    """
def capitalize_words(sentence):
    return " ".join(word.capitalize() for word in sentence.split())
""",
    [
        'assert capitalize_words("hello WORLD") == "Hello World"',
        'assert capitalize_words("") == ""',
        'assert capitalize_words("a  b") == "A B"',
    ],
    examples='capitalize_words("hello WORLD") == "Hello World"',
)
add(
    "auth-v1-e12", "engineering", "medium", "flatten(nested)",
    "Return a flat list containing every non-list value from the arbitrarily "
    "nested lists, in order.",
    """
def flatten(nested):
    result = []
    for item in nested:
        if isinstance(item, list):
            result.extend(flatten(item))
        else:
            result.append(item)
    return result
""",
    [
        "assert flatten([1, [2, [3, 4]], 5]) == [1, 2, 3, 4, 5]",
        "assert flatten([]) == []",
        "assert flatten([[], [1]]) == [1]",
    ],
    examples="flatten([1, [2, [3]]]) == [1, 2, 3]",
)
add(
    "auth-v1-e13", "engineering", "easy", "merge_dicts(*mappings)",
    "Merge any number of dictionaries into one dictionary. Later dictionaries "
    "override earlier keys.",
    """
def merge_dicts(*mappings):
    result = {}
    for mapping in mappings:
        result.update(mapping)
    return result
""",
    [
        "assert merge_dicts({'a': 1}, {'b': 2}) == {'a': 1, 'b': 2}",
        "assert merge_dicts({'a': 1}, {'a': 2}) == {'a': 2}",
        "assert merge_dicts() == {}",
    ],
    examples="merge_dicts({'a': 1}, {'b': 2}) == {'a': 1, 'b': 2}",
)
add(
    "auth-v1-o09", "oop", "medium", "Queue",
    "Implement a first-in-first-out queue class with enqueue(item), dequeue(), "
    "is_empty() and size(). dequeue on an empty queue raises IndexError.",
    """
class Queue:
    def __init__(self):
        self._items = []

    def enqueue(self, item):
        self._items.append(item)

    def dequeue(self):
        return self._items.pop(0)

    def is_empty(self):
        return not self._items

    def size(self):
        return len(self._items)
""",
    [
        "queue = Queue()",
        "assert queue.is_empty() is True",
        "queue.enqueue('a')",
        "queue.enqueue('b')",
        "assert queue.size() == 2",
        "assert queue.dequeue() == 'a'",
        "assert queue.dequeue() == 'b'",
        "try:\n    queue.dequeue()\nexcept IndexError:\n    pass\nelse:\n    raise AssertionError('expected IndexError')",
    ],
    examples="queue = Queue(); queue.enqueue(1); queue.dequeue() == 1",
    kind="class",
)
