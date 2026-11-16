"""Authored training tasks for corpus v10 (not held out, not benchmark tasks).

Cycle 10 left four measurable residues: undefined locals, missing imports,
truncated implementations and non-terminating recursion. These tasks target the
first two directly and stay inside the 140-token generation budget:

- ``module`` tasks require a stated module-level variable name (the
  ``py-list-002`` failure mode, rebuilt as new concepts, not the benchmark task);
- ``import`` tasks require a module that a fresh namespace does not provide;
- ``compact`` tasks are short implementations whose reference solutions fit in
  a few lines.

Every reference solution is executed against its tests in the WSL2 sandbox by
``build_python_corpus_v10.py``; tasks that fail verification are dropped and
never reach training. Nothing here is derived from model output, from the frozen
benchmark, or from the held-out suite in ``docs/evaluation``.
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


# ------------------------------------------------- module-level variable names
add(
    "c10-mod-01",
    "module",
    "Compute the sum of the values in the list `prices` and store it in the "
    "module-level variable `total`.",
    """
prices = [4.5, 10.0, 2.25]
total = sum(prices)
""",
    ["assert total == 16.75"],
)
add(
    "c10-mod-02",
    "module",
    "Count how often each word appears in `words` and store the mapping in the "
    "module-level variable `inventory`.",
    """
words = ["apple", "banana", "apple", "cherry", "apple"]
inventory = {}
for word in words:
    inventory[word] = inventory.get(word, 0) + 1
""",
    ['assert inventory == {"apple": 3, "banana": 1, "cherry": 1}'],
)
add(
    "c10-mod-03",
    "module",
    "Build the list of even numbers from `numbers` and store it in the "
    "module-level variable `evens`.",
    """
numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
evens = [number for number in numbers if number % 2 == 0]
""",
    ["assert evens == [2, 4, 6, 8, 10]"],
)
add(
    "c10-mod-04",
    "module",
    "Build a dictionary from each value in `values` to its square and store it "
    "in the module-level variable `squares`.",
    """
values = [1, 2, 3, 4, 5]
squares = {value: value * value for value in values}
""",
    ["assert squares == {1: 1, 2: 4, 3: 9, 4: 16, 5: 25}"],
)
add(
    "c10-mod-05",
    "module",
    "Reverse the order of the words in `sentence` and store the result in the "
    "module-level variable `reversed_words`.",
    """
sentence = "learn python every day"
reversed_words = " ".join(reversed(sentence.split()))
""",
    ['assert reversed_words == "day every python learn"'],
)
add(
    "c10-mod-06",
    "module",
    "Collect the distinct lowercase words of `text` into the module-level set "
    "`unique_words`.",
    """
text = "One fish two Fish red fish"
unique_words = {word.lower() for word in text.split()}
""",
    ['assert unique_words == {"one", "fish", "two", "red"}'],
)
add(
    "c10-mod-07",
    "module",
    "Count the occurrences of each grade in `grades` and store the counts in the "
    "module-level variable `grade_counts`.",
    """
grades = ["A", "B", "A", "C", "B", "A"]
grade_counts = {}
for grade in grades:
    grade_counts[grade] = grade_counts.get(grade, 0) + 1
""",
    ['assert grade_counts == {"A": 3, "B": 2, "C": 1}'],
)
add(
    "c10-mod-08",
    "module",
    "Convert `message` to upper case and store it in the module-level variable "
    "`uppercased`.",
    """
message = "hello world"
uppercased = message.upper()
""",
    ['assert uppercased == "HELLO WORLD"'],
)
add(
    "c10-mod-09",
    "module",
    "Pair the numbers in `xs` with the letters in `ys` and store the list of "
    "tuples in the module-level variable `pairs`.",
    """
xs = [1, 2, 3]
ys = ["a", "b", "c"]
pairs = list(zip(xs, ys))
""",
    ['assert pairs == [(1, "a"), (2, "b"), (3, "c")]'],
)
add(
    "c10-mod-10",
    "module",
    "Compute the mean of `scores` and store it in the module-level variable "
    "`average`.",
    """
scores = [10, 20, 30, 40]
average = sum(scores) / len(scores)
""",
    ["assert average == 25.0"],
)
add(
    "c10-mod-11",
    "module",
    "Store the items of `items` in reverse order in the module-level variable "
    "`reversed_items`.",
    """
items = [1, 2, 3]
reversed_items = items[::-1]
""",
    ["assert reversed_items == [3, 2, 1]"],
)
add(
    "c10-mod-12",
    "module",
    "Count how often each character appears in `word` and store the counts in "
    "the module-level variable `char_counts`.",
    """
word = "banana"
char_counts = {}
for char in word:
    char_counts[char] = char_counts.get(char, 0) + 1
""",
    ['assert char_counts == {"b": 1, "a": 3, "n": 2}'],
)
add(
    "c10-mod-13",
    "module",
    "Keep only the positive values of `values` and store them in the "
    "module-level variable `positive_numbers`.",
    """
values = [-3, 5, 0, 7, -1]
positive_numbers = [value for value in values if value > 0]
""",
    ["assert positive_numbers == [5, 7]"],
)
add(
    "c10-mod-14",
    "module",
    "Merge `left` and `right` into one dictionary, letting `right` win on "
    "conflicts, and store it in the module-level variable `merged`.",
    """
left = {"a": 1, "b": 2}
right = {"b": 3, "c": 4}
merged = {**left, **right}
""",
    ['assert merged == {"a": 1, "b": 3, "c": 4}'],
)
add(
    "c10-mod-15",
    "module",
    "Join the lower-cased words of `words` with hyphens and store the result in "
    "the module-level variable `slug`.",
    """
words = ["Hello", "World"]
slug = "-".join(word.lower() for word in words)
""",
    ['assert slug == "hello-world"'],
)
add(
    "c10-mod-16",
    "module",
    "Sort `names` alphabetically and store the ordered list in the module-level "
    "variable `ordered`.",
    """
names = ["perry", "anna", "zoe"]
ordered = sorted(names)
""",
    ['assert ordered == ["anna", "perry", "zoe"]'],
)
add(
    "c10-mod-17",
    "module",
    "Store the keys of `ages` in alphabetical order in the module-level "
    "variable `sorted_keys`.",
    """
ages = {"ana": 12, "ben": 9, "cy": 15}
sorted_keys = sorted(ages)
""",
    ['assert sorted_keys == ["ana", "ben", "cy"]'],
)
add(
    "c10-mod-18",
    "module",
    "Store the largest value of `numbers` in the module-level variable `largest`.",
    """
numbers = [4, 9, 2, 7]
largest = max(numbers)
""",
    ["assert largest == 9"],
)
add(
    "c10-mod-19",
    "module",
    "Build the list of squares of the even values of `numbers` and store it in "
    "the module-level variable `even_squares`.",
    """
numbers = [1, 2, 3, 4, 5, 6]
even_squares = [number * number for number in numbers if number % 2 == 0]
""",
    ["assert even_squares == [4, 16, 36]"],
)
add(
    "c10-mod-20",
    "module",
    "Map each distinct word of `phrase` to its length and store the dictionary "
    "in the module-level variable `lengths`.",
    """
phrase = "red blue red"
lengths = {word: len(word) for word in phrase.split()}
""",
    ['assert lengths == {"red": 3, "blue": 4}'],
)

# ------------------------------------------------------------------- imports
add(
    "c10-imp-01",
    "import",
    "Return only the digits of `text`, in order, using the `re` module.",
    """
import re

def extract_digits(text):
    return "".join(re.findall(r"\\d", text))
""",
    ['assert extract_digits("a1b2c3") == "123"', 'assert extract_digits("none") == ""'],
)
add(
    "c10-imp-02",
    "import",
    "Return the alphabetic words of `text` using the `re` module.",
    """
import re

def word_tokens(text):
    return re.findall(r"[A-Za-z]+", text)
""",
    ['assert word_tokens("Hi there, two!") == ["Hi", "there", "two"]'],
)
add(
    "c10-imp-03",
    "import",
    "Return the sum of the square roots of `numbers` using the `math` module.",
    """
import math

def sqrt_sum(numbers):
    return sum(math.sqrt(number) for number in numbers)
""",
    ["assert sqrt_sum([4, 9]) == 5.0", "assert sqrt_sum([]) == 0"],
)
add(
    "c10-imp-04",
    "import",
    "Return the floor of `a` divided by `b` using the `math` module.",
    """
import math

def floor_div(a, b):
    return math.floor(a / b)
""",
    ["assert floor_div(7, 2) == 3", "assert floor_div(-7, 2) == -4"],
)
add(
    "c10-imp-05",
    "import",
    "Return the most frequent word in `words` using `collections.Counter`.",
    """
from collections import Counter

def top_word(words):
    return Counter(words).most_common(1)[0][0]
""",
    ['assert top_word(["a", "b", "a"]) == "a"'],
)
add(
    "c10-imp-06",
    "import",
    "Rotate `items` left by `n` positions using `collections.deque`.",
    """
from collections import deque

def rotate_left(items, n):
    values = deque(items)
    values.rotate(-n)
    return list(values)
""",
    ["assert rotate_left([1, 2, 3, 4], 1) == [2, 3, 4, 1]", "assert rotate_left([], 3) == []"],
)
add(
    "c10-imp-07",
    "import",
    "Return the `n` largest values of `numbers`, largest first, using `heapq`.",
    """
import heapq

def largest_values(numbers, n):
    return heapq.nlargest(n, numbers)
""",
    ["assert largest_values([1, 5, 4, 2], 2) == [5, 4]"],
)
add(
    "c10-imp-08",
    "import",
    "Return the product of `numbers` using `math.prod`.",
    """
import math

def product(numbers):
    return math.prod(numbers)
""",
    ["assert product([2, 3, 4]) == 24", "assert product([]) == 1"],
)
add(
    "c10-imp-09",
    "import",
    "Return the greatest common divisor of `a` and `b` using `math.gcd`.",
    """
import math

def gcd_pair(a, b):
    return math.gcd(a, b)
""",
    ["assert gcd_pair(12, 18) == 6", "assert gcd_pair(7, 13) == 1"],
)
add(
    "c10-imp-10",
    "import",
    "Return the median of `numbers` using the `statistics` module.",
    """
import statistics

def median_value(numbers):
    return statistics.median(numbers)
""",
    ["assert median_value([1, 3, 2]) == 2", "assert median_value([1, 2, 3, 4]) == 2.5"],
)
add(
    "c10-imp-11",
    "import",
    "Remove every punctuation character from `text` using `string.punctuation`.",
    """
import string

def strip_punctuation(text):
    return text.translate(str.maketrans("", "", string.punctuation))
""",
    ['assert strip_punctuation("Hello, world!") == "Hello world"'],
)
add(
    "c10-imp-12",
    "import",
    "Split `text` on commas or semicolons followed by optional spaces using the "
    "`re` module.",
    """
import re

def split_words(text):
    return re.split(r"[,;]\\s*", text)
""",
    ['assert split_words("a,b; c") == ["a", "b", "c"]'],
)
add(
    "c10-imp-13",
    "import",
    "Group `words` by their length using `collections.defaultdict` and return a "
    "plain dictionary.",
    """
from collections import defaultdict

def group_by_length(words):
    groups = defaultdict(list)
    for word in words:
        groups[len(word)].append(word)
    return dict(groups)
""",
    ['assert group_by_length(["a", "bb", "cc"]) == {1: ["a"], 2: ["bb", "cc"]}'],
)
add(
    "c10-imp-14",
    "import",
    "Return the number of ways to choose `k` items from `n` using `math.comb`.",
    """
import math

def combinations_count(n, k):
    return math.comb(n, k)
""",
    ["assert combinations_count(5, 2) == 10", "assert combinations_count(3, 3) == 1"],
)
add(
    "c10-imp-15",
    "import",
    "Return the integer square root of `n` using `math.isqrt`.",
    """
import math

def isqrt_value(n):
    return math.isqrt(n)
""",
    ["assert isqrt_value(17) == 4", "assert isqrt_value(16) == 4"],
)
add(
    "c10-imp-16",
    "import",
    "Return the mean of `numbers` using the `statistics` module.",
    """
import statistics

def mean_value(numbers):
    return statistics.mean(numbers)
""",
    ["assert mean_value([2, 4, 6]) == 4"],
)
add(
    "c10-imp-17",
    "import",
    "Return the running totals of `numbers` using `itertools.accumulate`.",
    """
import itertools

def running_totals(numbers):
    return list(itertools.accumulate(numbers))
""",
    ["assert running_totals([1, 2, 3]) == [1, 3, 6]"],
)
add(
    "c10-imp-18",
    "import",
    "Flatten one level of `lists` using `itertools.chain`.",
    """
import itertools

def flatten_once(lists):
    return list(itertools.chain.from_iterable(lists))
""",
    ["assert flatten_once([[1, 2], [3]]) == [1, 2, 3]"],
)
add(
    "c10-imp-19",
    "import",
    "Return the `n` most common words of `words` as (word, count) tuples using "
    "`collections.Counter`.",
    """
from collections import Counter

def most_common_words(words, n):
    return Counter(words).most_common(n)
""",
    ['assert most_common_words(["a", "a", "b", "c", "c", "c"], 2) == [("c", 3), ("a", 2)]'],
)
add(
    "c10-imp-20",
    "import",
    "Round `value` half up to the nearest integer using the `math` module.",
    """
import math

def round_half_up(value):
    return math.floor(value + 0.5)
""",
    ["assert round_half_up(2.5) == 3", "assert round_half_up(2.4) == 2"],
)

# ------------------------------------------------------------------- compact
add(
    "c10-cmp-01",
    "compact",
    "Write a function `clamp(value, low, high)` that limits `value` to the "
    "inclusive range `low`..`high`.",
    """
def clamp(value, low, high):
    return max(low, min(value, high))
""",
    ["assert clamp(5, 1, 3) == 3", "assert clamp(0, 1, 3) == 1", "assert clamp(2, 1, 3) == 2"],
)
add(
    "c10-cmp-02",
    "compact",
    "Write a function `sign(value)` that returns -1, 0 or 1 for negative, zero "
    "and positive input.",
    """
def sign(value):
    return (value > 0) - (value < 0)
""",
    ["assert sign(-4) == -1", "assert sign(0) == 0", "assert sign(9) == 1"],
)
add(
    "c10-cmp-03",
    "compact",
    "Write a function `digit_sum(n)` that returns the sum of the decimal digits "
    "of the absolute value of `n`.",
    """
def digit_sum(n):
    return sum(int(digit) for digit in str(abs(n)))
""",
    ["assert digit_sum(123) == 6", "assert digit_sum(-45) == 9", "assert digit_sum(0) == 0"],
)
add(
    "c10-cmp-04",
    "compact",
    "Write a function `celsius_to_fahrenheit(celsius)` that converts Celsius to "
    "Fahrenheit.",
    """
def celsius_to_fahrenheit(celsius):
    return celsius * 9 / 5 + 32
""",
    ["assert celsius_to_fahrenheit(0) == 32", "assert celsius_to_fahrenheit(100) == 212"],
)
add(
    "c10-cmp-05",
    "compact",
    "Write a function `abs_diff(a, b)` that returns the absolute difference.",
    """
def abs_diff(a, b):
    return abs(a - b)
""",
    ["assert abs_diff(3, 10) == 7", "assert abs_diff(-2, 2) == 4"],
)
add(
    "c10-cmp-06",
    "compact",
    "Write a function `min_max(values)` that returns the minimum and maximum as "
    "a tuple.",
    """
def min_max(values):
    return min(values), max(values)
""",
    ["assert min_max([3, 1, 4]) == (1, 4)", "assert min_max([7]) == (7, 7)"],
)
add(
    "c10-cmp-07",
    "compact",
    "Write a function `swap_case(text)` that swaps the case of every letter.",
    """
def swap_case(text):
    return "".join(char.lower() if char.isupper() else char.upper() for char in text)
""",
    ['assert swap_case("AbC") == "aBc"'],
)
add(
    "c10-cmp-08",
    "compact",
    "Write a function `is_power_of_two(n)` that returns True only for positive "
    "powers of two.",
    """
def is_power_of_two(n):
    return n > 0 and n & (n - 1) == 0
""",
    ["assert is_power_of_two(8)", "assert not is_power_of_two(6)", "assert not is_power_of_two(0)"],
)
add(
    "c10-cmp-09",
    "compact",
    "Write a function `count_ones(n)` that returns how many set bits the binary "
    "form of `n` has.",
    """
def count_ones(n):
    return bin(n).count("1")
""",
    ["assert count_ones(7) == 3", "assert count_ones(0) == 0"],
)
add(
    "c10-cmp-10",
    "compact",
    "Write a function `first_unique_char(text)` that returns the first character "
    "appearing once, or None.",
    """
def first_unique_char(text):
    for char in text:
        if text.count(char) == 1:
            return char
    return None
""",
    ['assert first_unique_char("aabbc") == "c"', 'assert first_unique_char("aabb") is None'],
)
add(
    "c10-cmp-11",
    "compact",
    "Write a function `run_length_encode(text)` that encodes runs as character "
    "plus count.",
    """
def run_length_encode(text):
    encoded = []
    for char in text:
        if encoded and encoded[-1][0] == char:
            encoded[-1][1] += 1
        else:
            encoded.append([char, 1])
    return "".join(char + str(count) for char, count in encoded)
""",
    ['assert run_length_encode("aab") == "a2b1"', 'assert run_length_encode("") == ""'],
)
add(
    "c10-cmp-12",
    "compact",
    "Write a function `zip_sum(left, right)` that sums element pairs.",
    """
def zip_sum(left, right):
    return [a + b for a, b in zip(left, right)]
""",
    ["assert zip_sum([1, 2], [3, 4]) == [4, 6]", "assert zip_sum([], [1]) == []"],
)
add(
    "c10-cmp-13",
    "compact",
    "Write a function `dot_product(left, right)` that returns the dot product.",
    """
def dot_product(left, right):
    return sum(a * b for a, b in zip(left, right))
""",
    ["assert dot_product([1, 2, 3], [4, 5, 6]) == 32", "assert dot_product([], []) == 0"],
)
add(
    "c10-cmp-14",
    "compact",
    "Write a function `transpose(matrix)` that returns the matrix with rows and "
    "columns swapped.",
    """
def transpose(matrix):
    return [list(row) for row in zip(*matrix)]
""",
    ["assert transpose([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]", "assert transpose([]) == []"],
)
add(
    "c10-cmp-15",
    "compact",
    "Write a function `is_sorted(values)` that reports whether the list is in "
    "non-decreasing order.",
    """
def is_sorted(values):
    return all(values[index] <= values[index + 1] for index in range(len(values) - 1))
""",
    ["assert is_sorted([1, 2, 2])", "assert not is_sorted([2, 1])", "assert is_sorted([])"],
)
add(
    "c10-cmp-16",
    "compact",
    "Write a function `median_of_three(a, b, c)` that returns the middle value.",
    """
def median_of_three(a, b, c):
    return sorted([a, b, c])[1]
""",
    ["assert median_of_three(3, 1, 2) == 2", "assert median_of_three(5, 5, 1) == 5"],
)
add(
    "c10-cmp-17",
    "compact",
    "Write a function `leap_year(year)` that reports whether a year is a leap "
    "year.",
    """
def leap_year(year):
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
""",
    ["assert leap_year(2024)", "assert not leap_year(1900)", "assert leap_year(2000)"],
)
add(
    "c10-cmp-18",
    "compact",
    "Write a function `binary_to_decimal(text)` that converts a binary string to "
    "an integer.",
    """
def binary_to_decimal(text):
    return int(text, 2)
""",
    ['assert binary_to_decimal("101") == 5', 'assert binary_to_decimal("0") == 0'],
)
add(
    "c10-cmp-19",
    "compact",
    "Write a function `list_product(numbers)` that multiplies the values and "
    "returns 1 for an empty list.",
    """
def list_product(numbers):
    result = 1
    for number in numbers:
        result *= number
    return result
""",
    ["assert list_product([2, 3, 4]) == 24", "assert list_product([]) == 1"],
)
add(
    "c10-cmp-20",
    "compact",
    "Write a function `max_index(values)` that returns the index of the first "
    "largest value.",
    """
def max_index(values):
    return values.index(max(values))
""",
    ["assert max_index([3, 9, 9]) == 1", "assert max_index([5]) == 0"],
)
add(
    "c10-cmp-21",
    "compact",
    "Write a function `sum_positive(values)` that sums only the positive values.",
    """
def sum_positive(values):
    return sum(value for value in values if value > 0)
""",
    ["assert sum_positive([-2, 3, 4]) == 7", "assert sum_positive([-1, -2]) == 0"],
)
add(
    "c10-cmp-22",
    "compact",
    "Write a function `count_multiples(n, factor)` that counts how many numbers "
    "from 1 to `n` are divisible by `factor`.",
    """
def count_multiples(n, factor):
    return n // factor
""",
    ["assert count_multiples(10, 3) == 3", "assert count_multiples(0, 5) == 0"],
)
add(
    "c10-cmp-23",
    "compact",
    "Write a function `alternating_sum(numbers)` that adds even-indexed values "
    "and subtracts odd-indexed ones.",
    """
def alternating_sum(numbers):
    return sum(value if index % 2 == 0 else -value for index, value in enumerate(numbers))
""",
    ["assert alternating_sum([1, 2, 3]) == 2", "assert alternating_sum([]) == 0"],
)
add(
    "c10-cmp-24",
    "compact",
    "Write a function `repeat_list(items, times)` that returns the list repeated "
    "`times` times.",
    """
def repeat_list(items, times):
    return items * times
""",
    ["assert repeat_list([1, 2], 2) == [1, 2, 1, 2]", "assert repeat_list([1], 0) == []"],
)
add(
    "c10-cmp-25",
    "compact",
    "Write a function `index_of(values, target)` that returns the index of the "
    "first match or -1.",
    """
def index_of(values, target):
    for index, value in enumerate(values):
        if value == target:
            return index
    return -1
""",
    ["assert index_of([4, 5, 6], 5) == 1", "assert index_of([4], 9) == -1"],
)
add(
    "c10-cmp-26",
    "compact",
    "Write a function `percentage(part, whole)` that returns the percentage "
    "rounded to one decimal place, or 0.0 when `whole` is zero.",
    """
def percentage(part, whole):
    if whole == 0:
        return 0.0
    return round(part * 100 / whole, 1)
""",
    ["assert percentage(1, 4) == 25.0", "assert percentage(2, 3) == 66.7", "assert percentage(1, 0) == 0.0"],
)
add(
    "c10-cmp-27",
    "compact",
    "Write a function `next_multiple(value, factor)` that returns the smallest "
    "multiple of `factor` that is at least `value`.",
    """
def next_multiple(value, factor):
    return -(-value // factor) * factor
""",
    ["assert next_multiple(10, 4) == 12", "assert next_multiple(12, 4) == 12"],
)
add(
    "c10-cmp-28",
    "compact",
    "Write a function `seconds_to_hms(seconds)` that returns hours, minutes and "
    "seconds as a tuple.",
    """
def seconds_to_hms(seconds):
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return hours, minutes, secs
""",
    ["assert seconds_to_hms(3661) == (1, 1, 1)", "assert seconds_to_hms(59) == (0, 0, 59)"],
)
add(
    "c10-cmp-29",
    "compact",
    "Write a function `consonants_count(text)` that counts letters that are not "
    "vowels.",
    """
def consonants_count(text):
    vowels = set("aeiouAEIOU")
    return sum(1 for char in text if char.isalpha() and char not in vowels)
""",
    ['assert consonants_count("abc") == 2', 'assert consonants_count("aei") == 0'],
)
add(
    "c10-cmp-30",
    "compact",
    "Write a function `wrap_index(index, size)` that wraps an index into "
    "0..size-1 using modulo.",
    """
def wrap_index(index, size):
    return index % size
""",
    ["assert wrap_index(5, 4) == 1", "assert wrap_index(-1, 4) == 3"],
)
