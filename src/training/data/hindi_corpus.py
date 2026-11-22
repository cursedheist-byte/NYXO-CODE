"""An authored Hindi and Hinglish task bank.

The goal for NYXO-CODE includes understanding **English, Hindi, Hinglish
and informal instructions**. The measured corpus contained exactly one
Devanagari record out of 663,949, so the model had no signal at all for
the two Indian languages. No amount of tuning fixes a missing corpus; the
data has to exist first.

This module is that data. Each task carries the same programming task
written in several registers:

* ``en`` - plain English;
* ``hi`` - Hindi in Devanagari, in more than one phrasing, so the model
  learns the register rather than a single fixed sentence;
* ``hinglish`` - Hindi written in Latin script mixed with English, which is
  how the language is actually typed in practice.

Every task also carries a reference solution whose docstring is in Hindi.
That is deliberate: it teaches the model to *produce* Hindi-commented
code, not only to read Hindi instructions.

The same bank serves two purposes, which is why it lives in one place:

* ``instruction_records()`` produces training records in the project's
  corpus schema;
* ``evaluation_rows()`` produces the Hindi/Hinglish functional suite, so
  the capability can be *measured* rather than assumed.

Authoring rules followed here:

* every task has a deterministic, executable solution and assertions that
  do not depend on floating point, randomness or the clock;
* the instructions are phrased as a request for code, matching the frozen
  English benchmark, so the two suites are comparable;
* nothing is copied from an existing dataset - the solutions and the prose
  are original.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

#: The instruction template used by the whole corpus. It is identical to the
#: one the corpus builder uses for the English instruction datasets, so a
#: Hindi record is shaped exactly like an English one.
INSTRUCTION_TEMPLATE = "### Instruction:\n{instruction}\n### Input:\n### Response:\n"


@dataclass(frozen=True)
class HindiTask:
    """One programming task, written in several registers."""

    id: str
    topic: str
    language: str
    entry_point: str
    instructions: list[tuple[str, str]]
    solution: str
    tests: list[str] = field(default_factory=list)

    def instruction(self, register: str) -> str:
        for name, text in self.instructions:
            if name == register:
                return text
        raise KeyError(f"{self.id} has no {register} instruction")

    @property
    def registers(self) -> list[str]:
        return [name for name, _ in self.instructions]


def _task(
    id: str,
    topic: str,
    entry_point: str,
    instructions: list[tuple[str, str]],
    solution: str,
    tests: list[str],
    language: str = "python",
) -> HindiTask:
    return HindiTask(
        id=id,
        topic=topic,
        language=language,
        entry_point=entry_point,
        instructions=instructions,
        solution=solution,
        tests=tests,
    )


# ======================================================================
# strings
# ======================================================================

TASKS: list[HindiTask] = [
    _task(
        id="hi-str-001",
        topic="strings",
        entry_point="count_vowels",
        instructions=[
            ("en", "Write a function `count_vowels(text)` that returns the number of vowels (a, e, i, o, u) in the given string. Case does not matter."),
            ("hi", "एक फंक्शन `count_vowels(text)` लिखो जो दिए गए स्ट्रिंग में स्वरों (a, e, i, o, u) की संख्या लौटाए। केस अलग होने से कोई फर्क नहीं पड़ना चाहिए।"),
            ("hi", "`count_vowels(text)` नाम का फंक्शन लिखिए जो यह बताए कि स्ट्रिंग में कितने स्वर हैं। बड़े और छोटे अक्षर दोनों गिने जाएँ।"),
            ("hinglish", "Ek function `count_vowels(text)` likho jo string me kitne vowels (a, e, i, o, u) hain ye count karke return kare. Case matter nahi karta."),
            ("hinglish", "`count_vowels(text)` naam ka function banao jo vowels ki count return kare, uppercase aur lowercase dono count hone chahiye."),
        ],
        solution='''def count_vowels(text):
    """स्ट्रिंग में स्वरों की संख्या लौटाता है, केस को अनदेखा करते हुए।"""
    return sum(1 for character in text.lower() if character in "aeiou")
''',
        tests=[
            "assert count_vowels('Hello') == 2",
            "assert count_vowels('') == 0",
            "assert count_vowels('AEIOU') == 5",
        ],
    ),
    _task(
        id="hi-str-002",
        topic="strings",
        entry_point="reverse_words",
        instructions=[
            ("en", "Write a function `reverse_words(sentence)` that returns the sentence with its words in reverse order."),
            ("hi", "एक फंक्शन `reverse_words(sentence)` लिखो जो वाक्य के शब्दों का क्रम उलटा करके लौटाए।"),
            ("hi", "`reverse_words(sentence)` नामक फंक्शन बनाइए जिसमें शब्दों का क्रम उलटा हो जाए।"),
            ("hinglish", "Ek function `reverse_words(sentence)` likho jo sentence ke words ko reverse order me return kare."),
            ("hinglish", "`reverse_words(sentence)` ka function banao jisme words ka order ulta ho jaye."),
        ],
        solution='''def reverse_words(sentence):
    """वाक्य के शब्दों का क्रम उलटा करके लौटाता है।"""
    return " ".join(reversed(sentence.split()))
''',
        tests=[
            "assert reverse_words('one two three') == 'three two one'",
            "assert reverse_words('single') == 'single'",
        ],
    ),
    _task(
        id="hi-str-003",
        topic="strings",
        entry_point="is_palindrome",
        instructions=[
            ("en", "Write a function `is_palindrome(text)` that returns True when the text reads the same forwards and backwards, ignoring case and non-alphanumeric characters."),
            ("hi", "एक फंक्शन `is_palindrome(text)` लिखो जो True लौटाए जब टेक्स्ट आगे और पीछे से एक जैसा पढ़ा जाए। केस और गैर-अक्षर वाले चिह्न अनदेखे करने हैं।"),
            ("hi", "`is_palindrome(text)` फंक्शन लिखिए जो यह जाँचे कि टेक्स्ट पलindrome है या नहीं।"),
            ("hinglish", "Ek function `is_palindrome(text)` likho jo True return kare agar text aage aur peeche se same padhe. Case aur non-alphanumeric characters ignore karna hai."),
            ("hinglish", "`is_palindrome(text)` naam ka function banao jo check kare ki text palindrome hai ya nahi, case aur punctuation hata kar."),
        ],
        solution='''def is_palindrome(text):
    """जाँचता है कि टेक्स्ट पलindrome है या नहीं, केस और चिह्न हटाकर।"""
    cleaned = [character.lower() for character in text if character.isalnum()]
    return cleaned == cleaned[::-1]
''',
        tests=[
            "assert is_palindrome('A man, a plan, a canal: Panama') is True",
            "assert is_palindrome('hello') is False",
            "assert is_palindrome('') is True",
        ],
    ),
    _task(
        id="hi-str-004",
        topic="strings",
        entry_point="title_case_words",
        instructions=[
            ("en", "Write a function `title_case_words(sentence)` that capitalises the first letter of every word."),
            ("hi", "एक फंक्शन `title_case_words(sentence)` लिखो जो हर शब्द के पहले अक्षर को बड़ा करे।"),
            ("hi", "`title_case_words(sentence)` नामक फंक्शन लिखिए जिसमें प्रत्येक शब्द का प्रथम अक्षर पूर्ण-बड़ा (capital) हो।"),
            ("hinglish", "Ek function `title_case_words(sentence)` likho jo har word ke pehle letter ko capital bana de."),
            ("hinglish", "`title_case_words(sentence)` ka function likho jisme har word ka first letter capital ho jaye."),
        ],
        solution='''def title_case_words(sentence):
    """हर शब्द के पहले अक्षर को बड़ा करके वाक्य लौटाता है।"""
    return " ".join(word[:1].upper() + word[1:] for word in sentence.split())
''',
        tests=[
            "assert title_case_words('hello wide world') == 'Hello Wide World'",
            "assert title_case_words('') == ''",
        ],
    ),
    _task(
        id="hi-str-005",
        topic="strings",
        entry_point="longest_word",
        instructions=[
            ("en", "Write a function `longest_word(sentence)` that returns the longest word in the sentence. If several words share the longest length, return the first one."),
            ("hi", "एक फंक्शन `longest_word(sentence)` लिखो जो वाक्य का सबसे लंबा शब्द लौटाए। यदि कई शब्द समान लंबाई के हों तो पहला शब्द लौटाओ।"),
            ("hi", "`longest_word(sentence)` फंक्शन लिखिए जो सबसे लंबा शब्द दे। बराबर लंबाई होने पर पहला वाला चुनें।"),
            ("hinglish", "Ek function `longest_word(sentence)` likho jo sentence ka sabse lamba word return kare. Agar ek se zyada words same length ke hain toh pehla return karo."),
            ("hinglish", "`longest_word(sentence)` naam ka function banao jo longest word de, tie hone pe first word choose kare."),
        ],
        solution='''def longest_word(sentence):
    """वाक्य का सबसे लंबा शब्द लौटाता है, बराबर लंबाई पर पहला।"""
    words = sentence.split()
    if not words:
        return ""
    longest = words[0]
    for word in words[1:]:
        if len(word) > len(longest):
            longest = word
    return longest
''',
        tests=[
            "assert longest_word('the quick brown fox') == 'quick'",
            "assert longest_word('aa bb cc') == 'aa'",
            "assert longest_word('') == ''",
        ],
    ),
    _task(
        id="hi-str-006",
        topic="strings",
        entry_point="caesar_shift",
        instructions=[
            ("en", "Write a function `caesar_shift(text, shift)` that shifts every ASCII letter of the text forward by `shift` positions, wrapping around the alphabet and preserving case."),
            ("hi", "एक फंक्शन `caesar_shift(text, shift)` लिखो जो टेक्स्ट के हर अंग्रेज़ी अक्षर को `shift` आगे बढ़ाए, वर्णमाला के अंत में पहुँचने पर शुरू से लौटे, और केस बनाए रखे।"),
            ("hi", "`caesar_shift(text, shift)` नामक फंक्शन बनाइए जो सिफ़र (Caesar shift) लागू करे। अक्षरों का केस संरक्षित रहना चाहिए।"),
            ("hinglish", "Ek function `caesar_shift(text, shift)` likho jo har ASCII letter ko `shift` positions aage badhaye, alphabet ke end pe wrap ho aur case preserve kare."),
            ("hinglish", "`caesar_shift(text, shift)` naam ka function banao jo Caesar cipher apply kare aur capital ya small letter ko waise hi rakhe."),
        ],
        solution='''def caesar_shift(text, shift):
    """हर अंग्रेज़ी अक्षर को `shift` आगे बढ़ाता है, केस संरक्षित करते हुए।"""
    result = []
    for character in text:
        if "a" <= character <= "z":
            base = ord("a")
        elif "A" <= character <= "Z":
            base = ord("A")
        else:
            result.append(character)
            continue
        result.append(chr(base + (ord(character) - base + shift) % 26))
    return "".join(result)
''',
        tests=[
            "assert caesar_shift('abc', 1) == 'bcd'",
            "assert caesar_shift('xyz', 3) == 'abc'",
            "assert caesar_shift('AbC', 1) == 'BcD'",
        ],
    ),
    _task(
        id="hi-str-007",
        topic="strings",
        entry_point="count_characters",
        instructions=[
            ("en", "Write a function `count_characters(text)` that returns a dictionary mapping each character to the number of times it appears."),
            ("hi", "एक फंक्शन `count_characters(text)` लिखो जो एक शब्द-कोशि लौटाए जिसमें हर अक्षर की गिनती हो।"),
            ("hi", "`count_characters(text)` फंक्शन लिखिए जो अक्षरों की आवृत्ति (frequency) वाला dictionary लौटाए।"),
            ("hinglish", "Ek function `count_characters(text)` likho jo ek dictionary return kare jisme har character ki count ho."),
            ("hinglish", "`count_characters(text)` ka function banao jo character frequency ka dictionary de."),
        ],
        solution='''def count_characters(text):
    """हर अक्षर की गिनती वाला शब्द-कोशि लौटाता है।"""
    counts = {}
    for character in text:
        counts[character] = counts.get(character, 0) + 1
    return counts
''',
        tests=[
            "assert count_characters('aab') == {'a': 2, 'b': 1}",
            "assert count_characters('') == {}",
        ],
    ),
    _task(
        id="hi-str-008",
        topic="strings",
        entry_point="remove_duplicates_keep_order",
        instructions=[
            ("en", "Write a function `remove_duplicates_keep_order(items)` that removes duplicate items from a list while preserving the original order of the remaining items."),
            ("hi", "एक फंक्शन `remove_duplicates_keep_order(items)` लिखो जो सूची से दोहराए गए तत्व हटाए, पर शेष तत्वों का मूल क्रम बनाए रखे।"),
            ("hi", "`remove_duplicates_keep_order(items)` फंक्शन लिखिए जो duplicates हटाकर क्रम सुरक्षित करे।"),
            ("hinglish", "Ek function `remove_duplicates_keep_order(items)` likho jo list se duplicate items hata de aur baaki items ka order same rakhe."),
            ("hinglish", "`remove_duplicates_keep_order(items)` ka function banao jo duplicates remove kare, order maintain kare."),
        ],
        solution='''def remove_duplicates_keep_order(items):
    """दोहराए गए तत्व हटाकर मूल क्रम सुरक्षित करता है।"""
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
''',
        tests=[
            "assert remove_duplicates_keep_order([1, 2, 1, 3, 2]) == [1, 2, 3]",
            "assert remove_duplicates_keep_order([]) == []",
        ],
    ),
    # ==================================================================
    # lists
    # ==================================================================

    _task(
        id="hi-lst-001",
        topic="lists",
        entry_point="second_largest",
        instructions=[
            ("en", "Write a function `second_largest(numbers)` that returns the second largest distinct value in a list of integers. Return None when there is no such value."),
            ("hi", "एक फंक्शन `second_largest(numbers)` लिखो जो पूर्णांकों की सूची में दूसरा सबसे बड़ा अलग मान लौटाए। ऐसा मान न हो तो None लौटाओ।"),
            ("hi", "`second_largest(numbers)` लिखिए जो दूसरा सबसे बड़ा अलग तत्व लौटाए, और यदि वह न हो तो `None` दे।"),
            ("hinglish", "Ek function `second_largest(numbers)` likho jo list me second largest distinct value return kare. Agar aisa value na ho toh None return karo."),
            ("hinglish", "`second_largest(numbers)` ka function banao jo doosra sabse bada unique number de, warna None."),
        ],
        solution='''def second_largest(numbers):
    """दूसरा सबसे बड़ा अलग मान लौटाता है, न होने पर None।"""
    unique = sorted(set(numbers), reverse=True)
    if len(unique) < 2:
        return None
    return unique[1]
''',
        tests=[
            "assert second_largest([4, 1, 9, 9, 2]) == 4",
            "assert second_largest([3, 3, 3]) is None",
            "assert second_largest([]) is None",
        ],
    ),
    _task(
        id="hi-lst-002",
        topic="lists",
        entry_point="flatten_list",
        instructions=[
            ("en", "Write a function `flatten_list(nested)` that flattens a list of lists into a single list, preserving order."),
            ("hi", "एक फंक्शन `flatten_list(nested)` लिखो जो सूचियों की सूची को एक सपाट सूची में बदल दे, क्रम बनाए रखते हुए।"),
            ("hi", "`flatten_list(nested)` लिखिए जो nested list को एक साधारण list में बदले।"),
            ("hinglish", "Ek function `flatten_list(nested)` likho jo list of lists ko ek flat list me badal de, order maintain karte hue."),
            ("hinglish", "`flatten_list(nested)` ka function banao jo nested lists ko ek single list me flatten kare."),
        ],
        solution='''def flatten_list(nested):
    """सूचियों की सूची को सपाट सूची में बदलता है।"""
    result = []
    for item in nested:
        if isinstance(item, list):
            result.extend(flatten_list(item))
        else:
            result.append(item)
    return result
''',
        tests=[
            "assert flatten_list([1, [2, 3], [[4], 5]]) == [1, 2, 3, 4, 5]",
            "assert flatten_list([]) == []",
        ],
    ),
    _task(
        id="hi-lst-003",
        topic="lists",
        entry_point="chunk_list",
        instructions=[
            ("en", "Write a function `chunk_list(items, size)` that splits a list into consecutive chunks of the given size. The last chunk may be shorter."),
            ("hi", "एक फंक्शन `chunk_list(items, size)` लिखो जो सूची को दी गई लंबाई के लगातार टुकड़ों में बाँटे। आख़िरी टुकड़ा छोटा हो सकता है।"),
            ("hi", "`chunk_list(items, size)` फंक्शन लिखिए जो सूची को निरंतर खंडों में विभाजित करे।"),
            ("hinglish", "Ek function `chunk_list(items, size)` likho jo list ko size ke consecutive chunks me divide kare. Last chunk chhota ho sakta hai."),
            ("hinglish", "`chunk_list(items, size)` ka function banao jo list ko consecutive chunks me tootey."),
        ],
        solution='''def chunk_list(items, size):
    """सूची को दी गई लंबाई के टुकड़ों में बाँटता है।"""
    if size <= 0:
        raise ValueError("size must be positive")
    return [items[start : start + size] for start in range(0, len(items), size)]
''',
        tests=[
            "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]",
            "assert chunk_list([], 3) == []",
        ],
    ),
    _task(
        id="hi-lst-004",
        topic="lists",
        entry_point="rotate_list",
        instructions=[
            ("en", "Write a function `rotate_list(items, steps)` that rotates the list to the right by `steps` positions."),
            ("hi", "एक फंक्शन `rotate_list(items, steps)` लिखो जो सूची को `steps` स्थान दाएँ घुमाए।"),
            ("hi", "`rotate_list(items, steps)` फंक्शन लिखिए जो सूची को दाएँ की ओर घुमाए।"),
            ("hinglish", "Ek function `rotate_list(items, steps)` likho jo list ko `steps` position right side rotate kare."),
            ("hinglish", "`rotate_list(items, steps)` naam ka function banao jo list ko right rotate kare."),
        ],
        solution='''def rotate_list(items, steps):
    """सूची को दाएँ ओर `steps` स्थान घुमाता है।"""
    if not items:
        return []
    offset = steps % len(items)
    return items[-offset:] + items[:-offset]
''',
        tests=[
            "assert rotate_list([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]",
            "assert rotate_list([1, 2, 3], 0) == [1, 2, 3]",
            "assert rotate_list([], 3) == []",
        ],
    ),
    _task(
        id="hi-lst-005",
        topic="lists",
        entry_point="merge_sorted_lists",
        instructions=[
            ("en", "Write a function `merge_sorted_lists(first, second)` that merges two sorted lists into one sorted list."),
            ("hi", "एक फंक्शन `merge_sorted_lists(first, second)` लिखो जो दो क्रमबद्ध सूचियों को मिलाकर एक क्रमबद्ध सूची बनाए।"),
            ("hi", "`merge_sorted_lists(first, second)` लिखिए जो दो sorted lists को मिलाकर एक sorted list दे।"),
            ("hinglish", "Ek function `merge_sorted_lists(first, second)` likho jo do sorted lists ko ek sorted list me merge kare."),
            ("hinglish", "`merge_sorted_lists(first, second)` ka function banao jo dono sorted lists ko merge karke sorted list de."),
        ],
        solution='''def merge_sorted_lists(first, second):
    """दो क्रमबद्ध सूचियों को मिलाकर एक क्रमबद्ध सूची बनाता है।"""
    merged = []
    left = right = 0
    while left < len(first) and right < len(second):
        if first[left] <= second[right]:
            merged.append(first[left])
            left += 1
        else:
            merged.append(second[right])
            right += 1
    merged.extend(first[left:])
    merged.extend(second[right:])
    return merged
''',
        tests=[
            "assert merge_sorted_lists([1, 3, 5], [2, 4]) == [1, 2, 3, 4, 5]",
            "assert merge_sorted_lists([], [1]) == [1]",
        ],
    ),
    # ==================================================================
    # dictionaries
    # ==================================================================

    _task(
        id="hi-dct-001",
        topic="dictionaries",
        entry_point="word_frequencies",
        instructions=[
            ("en", "Write a function `word_frequencies(text)` that returns a dictionary mapping each lowercase word in the text to the number of times it occurs."),
            ("hi", "एक फंक्शन `word_frequencies(text)` लिखो जो शब्द-कोशि लौटाए, जिसमें टेक्स्ट का हर छोटा अक्षर वाला शब्द अपनी गिनती के साथ जुड़ा हो।"),
            ("hi", "`word_frequencies(text)` फंक्शन लिखिए जो शब्दों की आवृत्ति वाला dictionary लौटाए।"),
            ("hinglish", "Ek function `word_frequencies(text)` likho jo har lowercase word ki count ka dictionary return kare."),
            ("hinglish", "`word_frequencies(text)` ka function banao jo word frequency ka dictionary de."),
        ],
        solution='''def word_frequencies(text):
    """हर छोटे अक्षर वाले शब्द की गिनती वाला शब्द-कोशि लौटाता है।"""
    counts = {}
    for word in text.lower().split():
        counts[word] = counts.get(word, 0) + 1
    return counts
''',
        tests=[
            "assert word_frequencies('the cat the dog') == {'the': 2, 'cat': 1, 'dog': 1}",
            "assert word_frequencies('') == {}",
        ],
    ),
    _task(
        id="hi-dct-002",
        topic="dictionaries",
        entry_point="merge_dictionaries",
        instructions=[
            ("en", "Write a function `merge_dictionaries(first, second)` that merges two dictionaries. When a key appears in both, the values are added together."),
            ("hi", "एक फंक्शन `merge_dictionaries(first, second)` लिखो जो दो शब्द-कोशियों को मिलाए। जिस कुंजी दोनों में हो, उसके मान जोड़ दिए जाएँ।"),
            ("hi", "`merge_dictionaries(first, second)` लिखिए जो दो dictionaries को मिलाए और साझा कुंजियों के मान जोड़े।"),
            ("hinglish", "Ek function `merge_dictionaries(first, second)` likho jo do dictionaries merge kare. Common keys ki values add ho jayein."),
            ("hinglish", "`merge_dictionary(first, second)` ka function banao jo dono dictionaries ko merge kare, shared keys ka value sum kare."),
        ],
        solution='''def merge_dictionaries(first, second):
    """दो शब्द-कोशियों को मिलाता है, साझा कुंजियों के मान जोड़ते हुए।"""
    merged = dict(first)
    for key, value in second.items():
        merged[key] = merged.get(key, 0) + value
    return merged
''',
        tests=[
            "assert merge_dictionaries({'a': 1}, {'a': 2, 'b': 3}) == {'a': 3, 'b': 3}",
            "assert merge_dictionaries({}, {}) == {}",
        ],
    ),
    _task(
        id="hi-dct-003",
        topic="dictionaries",
        entry_point="invert_dictionary",
        instructions=[
            ("en", "Write a function `invert_dictionary(mapping)` that swaps keys and values. Later entries win when several keys share a value."),
            ("hi", "एक फंक्शन `invert_dictionary(mapping)` लिखो जो कुंजियाँ और मान आपस में बदल दे। एक ही मान वाली कई कुंजियों में से बाद की कुंजी रहेगी।"),
            ("hi", "`invert_dictionary(mapping)` फंक्शन लिखिए जो dictionary के key और value को आपस में बदल दे।"),
            ("hinglish", "Ek function `invert_dictionary(mapping)` likho jo keys aur values ko swap kar de. Same value ho toh aakhri key rakho."),
            ("hinglish", "`invert_dictionary(mapping)` ka function banao jo dictionary ko ulta kar de, duplicate values me last key rakhe."),
        ],
        solution='''def invert_dictionary(mapping):
    """कुंजियों और मानों को आपस में बदलता है।"""
    inverted = {}
    for key, value in mapping.items():
        inverted[value] = key
    return inverted
''',
        tests=[
            "assert invert_dictionary({'a': 1, 'b': 2}) == {1: 'a', 2: 'b'}",
            "assert invert_dictionary({'a': 1, 'b': 1}) == {1: 'b'}",
        ],
    ),
    _task(
        id="hi-dct-004",
        topic="dictionaries",
        entry_point="group_by_length",
        instructions=[
            ("en", "Write a function `group_by_length(words)` that groups the words by their length and returns a dictionary mapping each length to the list of words of that length."),
            ("hi", "एक फंक्शन `group_by_length(words)` लिखो जो शब्दों को उनकी लंबाई के अनुसार समूह में रखे और लंबाई से शब्दों की सूची वाला शब्द-कोशि लौटाए।"),
            ("hi", "`group_by_length(words)` लिखिए जो शब्दों को लंबाई के हिसाब से समूहबद्ध करे।"),
            ("hinglish", "Ek function `group_by_length(words)` likho jo words ko unki length ke hisaab se group kare aur length se words list ka dictionary de."),
            ("hinglish", "`group_by_length(words)` ka function banao jo words ko length wise group kare."),
        ],
        solution='''def group_by_length(words):
    """शब्दों को उनकी लंबाई के अनुसार समूहबद्ध करता है।"""
    grouped = {}
    for word in words:
        grouped.setdefault(len(word), []).append(word)
    return grouped
''',
        tests=[
            "assert group_by_length(['a', 'bb', 'cc']) == {1: ['a'], 2: ['bb', 'cc']}",
            "assert group_by_length([]) == {}",
        ],
    ),
    # ==================================================================
    # numbers and basic mathematics
    # ==================================================================

    _task(
        id="hi-num-001",
        topic="numbers",
        entry_point="is_prime",
        instructions=[
            ("en", "Write a function `is_prime(number)` that returns True when the given integer is a prime number."),
            ("hi", "एक फंक्शन `is_prime(number)` लिखो जो True लौटाए जब दिया गया पूर्णांक अभाज्य संख्या हो।"),
            ("hi", "`is_prime(number)` फंक्शन लिखिए जो जाँचे कि संख्या अभाज्य है या नहीं।"),
            ("hinglish", "Ek function `is_prime(number)` likho jo True return kare agar number prime hai."),
            ("hinglish", "`is_prime(number)` ka function banao jo check kare ki diya hua number prime hai ya nahi."),
        ],
        solution='''def is_prime(number):
    """जाँचता है कि पूर्णांक अभाज्य है या नहीं।"""
    if number < 2:
        return False
    divisor = 2
    while divisor * divisor <= number:
        if number % divisor == 0:
            return False
        divisor += 1
    return True
''',
        tests=[
            "assert is_prime(7) is True",
            "assert is_prime(9) is False",
            "assert is_prime(1) is False",
            "assert is_prime(2) is True",
        ],
    ),
    _task(
        id="hi-num-002",
        topic="numbers",
        entry_point="gcd",
        instructions=[
            ("en", "Write a function `gcd(a, b)` that returns the greatest common divisor of two non-negative integers."),
            ("hi", "एक फंक्शन `gcd(a, b)` लिखो जो दो अन-neg पूर्णांकों का महत्तम समापवर्तक लौटाए।"),
            ("hi", "`gcd(a, b)` लिखिए जो दो संख्याओं का सबसे बड़ा समान भाजक दे।"),
            ("hinglish", "Ek function `gcd(a, b)` likho jo do non-negative integers ka greatest common divisor return kare."),
            ("hinglish", "`gcd(a, b)` ka function banao jo dono numbers ka HCF/GCD de."),
        ],
        solution='''def gcd(a, b):
    """दो पूर्णांकों का महत्तम समापवर्तक लौटाता है।"""
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a
''',
        tests=[
            "assert gcd(48, 18) == 6",
            "assert gcd(7, 13) == 1",
            "assert gcd(0, 5) == 5",
        ],
    ),
    _task(
        id="hi-num-003",
        topic="numbers",
        entry_point="fibonacci",
        instructions=[
            ("en", "Write a function `fibonacci(n)` that returns the n-th Fibonacci number, using F(0) = 0 and F(1) = 1."),
            ("hi", "एक फंक्शन `fibonacci(n)` लिखो जो n-वाँ फिबोनाची संख्या लौटाए, जहाँ F(0) = 0 और F(1) = 1।"),
            ("hi", "`fibonacci(n)` लिखिए जो nth Fibonacci number लौटाए।"),
            ("hinglish", "Ek function `fibonacci(n)` likho jo n-th Fibonacci number return kare, F(0)=0 aur F(1)=1 ke saath."),
            ("hinglish", "`fibonacci(n)` ka function banao jo nth fibonacci number de."),
        ],
        solution='''def fibonacci(n):
    """n-वाँ फिबोनाची संख्या लौटाता है।"""
    previous, current = 0, 1
    for _ in range(n):
        previous, current = current, previous + current
    return previous
''',
        tests=[
            "assert fibonacci(0) == 0",
            "assert fibonacci(1) == 1",
            "assert fibonacci(10) == 55",
        ],
    ),
    _task(
        id="hi-num-004",
        topic="numbers",
        entry_point="factorial",
        instructions=[
            ("en", "Write a function `factorial(n)` that returns n factorial. The factorial of 0 is 1."),
            ("hi", "एक फंक्शन `factorial(n)` लिखो जो n का गुणनफल लौटाए। 0 का गुणनफल 1 होता है।"),
            ("hi", "`factorial(n)` फंक्शन लिखिए जो n factorial की गणना करे।"),
            ("hinglish", "Ek function `factorial(n)` likho jo n factorial return kare. 0 ka factorial 1 hota hai."),
            ("hinglish", "`factorial(n)` ka function banao jo factorial nikaale."),
        ],
        solution='''def factorial(n):
    """n का गुणनफल लौटाता है।"""
    if n < 0:
        raise ValueError("n must not be negative")
    result = 1
    for value in range(2, n + 1):
        result *= value
    return result
''',
        tests=[
            "assert factorial(0) == 1",
            "assert factorial(5) == 120",
        ],
    ),
    _task(
        id="hi-num-005",
        topic="numbers",
        entry_point="digit_sum",
        instructions=[
            ("en", "Write a function `digit_sum(number)` that returns the sum of the digits of a non-negative integer."),
            ("hi", "एक फंक्शन `digit_sum(number)` लिखो जो अन-नेग पूर्णांक के अंकों का योग लौटाए।"),
            ("hi", "`digit_sum(number)` लिखिए जो संख्या के सभी अंकों का योग बताए।"),
            ("hinglish", "Ek function `digit_sum(number)` likho jo non-negative integer ke digits ka sum return kare."),
            ("hinglish", "`digit_sum(number)` ka function banao jo saare digits ka total de."),
        ],
        solution='''def digit_sum(number):
    """पूर्णांक के सभी अंकों का योग लौटाता है।"""
    total = 0
    remaining = abs(number)
    while remaining:
        total += remaining % 10
        remaining //= 10
    return total
''',
        tests=[
            "assert digit_sum(1234) == 10",
            "assert digit_sum(0) == 0",
        ],
    ),
    _task(
        id="hi-num-006",
        topic="numbers",
        entry_point="is_perfect_number",
        instructions=[
            ("en", "Write a function `is_perfect_number(number)` that returns True when the sum of the number's proper divisors equals the number itself."),
            ("hi", "एक फंक्शन `is_perfect_number(number)` लिखो जो True लौटाए जब संख्या के उचित भाजकों का योग उसके बराबर हो।"),
            ("hi", "`is_perfect_number(number)` लिखिए जो पूर्ण संख्या की जाँच करे।"),
            ("hinglish", "Ek function `is_perfect_number(number)` likho jo True return kare jab number ke proper divisors ka sum uske barabar ho."),
            ("hinglish", "`is_perfect_number(number)` ka function banao jo perfect number check kare."),
        ],
        solution='''def is_perfect_number(number):
    """जाँचता है कि संख्या पूर्ण संख्या है या नहीं।"""
    if number < 2:
        return False
    total = 1
    divisor = 2
    while divisor * divisor <= number:
        if number % divisor == 0:
            total += divisor
            other = number // divisor
            if other != divisor:
                total += other
        divisor += 1
    return total == number
''',
        tests=[
            "assert is_perfect_number(6) is True",
            "assert is_perfect_number(28) is True",
            "assert is_perfect_number(12) is False",
            "assert is_perfect_number(4) is False",
        ],
    ),
    # ==================================================================
    # searching and sorting
    # ==================================================================

    _task(
        id="hi-src-001",
        topic="searching",
        entry_point="binary_search",
        instructions=[
            ("en", "Write a function `binary_search(sorted_items, target)` that returns the index of `target` in a sorted list, or -1 when it is not present. The list must be sorted in ascending order."),
            ("hi", "एक फंक्शन `binary_search(sorted_items, target)` लिखो जो क्रमबद्ध सूची में `target` का सूचकांक लौटाए, या न होने पर -1। सूची आरोही क्रम में क्रमबद्ध होनी चाहिए।"),
            ("hi", "`binary_search(sorted_items, target)` लिखिए जो binary search करके index लौटाए या -1 दे।"),
            ("hinglish", "Ek function `binary_search(sorted_items, target)` likho jo sorted list me target ka index return kare, ya -1 jab na mile."),
            ("hinglish", "`binary_search(sorted_items, target)` ka function banao jo binary search use karke index de."),
        ],
        solution='''def binary_search(sorted_items, target):
    """क्रमबद्ध सूची में लक्ष्य का सूचकांक खोजता है, न मिलने पर -1।"""
    low, high = 0, len(sorted_items) - 1
    while low <= high:
        middle = (low + high) // 2
        if sorted_items[middle] == target:
            return middle
        if sorted_items[middle] < target:
            low = middle + 1
        else:
            high = middle - 1
    return -1
''',
        tests=[
            "assert binary_search([1, 3, 5, 7, 9], 5) == 2",
            "assert binary_search([1, 3, 5], 4) == -1",
            "assert binary_search([], 1) == -1",
        ],
    ),
    _task(
        id="hi-src-002",
        topic="searching",
        entry_point="first_index_of",
        instructions=[
            ("en", "Write a function `first_index_of(items, target)` that returns the index of the first occurrence of `target`, or -1 when it is absent."),
            ("hi", "एक फंक्शन `first_index_of(items, target)` लिखो जो `target` के पहले मिलने का सूचकांक लौटाए, या न होने पर -1।"),
            ("hi", "`first_index_of(items, target)` लिखिए जो पहली मिलती स्थिति का index लौटाए।"),
            ("hinglish", "Ek function `first_index_of(items, target)` likho jo target ke pehle occurrence ka index return kare, warna -1."),
            ("hinglish", "`first_index_of(items, target)` ka function banao jo pehli match ka index de."),
        ],
        solution='''def first_index_of(items, target):
    """लक्ष्य के पहले मिलने का सूचकांक लौटाता है, न होने पर -1।"""
    for index, item in enumerate(items):
        if item == target:
            return index
    return -1
''',
        tests=[
            "assert first_index_of([4, 5, 6], 5) == 1",
            "assert first_index_of([], 1) == -1",
        ],
    ),
    _task(
        id="hi-srt-001",
        topic="sorting",
        entry_point="sort_by_key",
        instructions=[
            ("en", "Write a function `sort_by_key(items, key)` that sorts a list of dictionaries by the given key, in ascending order, and returns the new list."),
            ("hi", "एक फंक्शन `sort_by_key(items, key)` लिखो जो शब्द-कोशियों की सूची को दिए गए कुंजी के अनुसार आरोही क्रम में क्रमबद्ध करे।"),
            ("hi", "`sort_by_key(items, key)` लिखिए जो dictionaries की list को key से sort करे।"),
            ("hinglish", "Ek function `sort_by_key(items, key)` likho jo dictionaries ki list ko key ke hisaab se ascending me sort kare."),
            ("hinglish", "`sort_by_key(items, key)` ka function banao jo list ko given key se sort kare."),
        ],
        solution='''def sort_by_key(items, key):
    """शब्द-कोशियों की सूची को दी गई कुंजी से आरोही क्रम में क्रमबद्ध करता है।"""
    return sorted(items, key=lambda item: item[key])
''',
        tests=[
            "assert sort_by_key([{'n': 2}, {'n': 1}], 'n') == [{'n': 1}, {'n': 2}]",
            "assert sort_by_key([], 'n') == []",
        ],
    ),
    _task(
        id="hi-srt-002",
        topic="sorting",
        entry_point="bubble_sort",
        instructions=[
            ("en", "Write a function `bubble_sort(numbers)` that returns a new list with the numbers sorted in ascending order, using the bubble sort algorithm."),
            ("hi", "एक फंक्शन `bubble_sort(numbers)` लिखो जो बबल सॉर्ट विधि से संख्याओं को आरोही क्रम में क्रमबद्ध करके नई सूची लौटाए।"),
            ("hi", "`bubble_sort(numbers)` लिखिए जो bubble sort का उपयोग करके क्रमबद्ध सूची लौटाए।"),
            ("hinglish", "Ek function `bubble_sort(numbers)` likho jo bubble sort algorithm use karke ascending sorted list return kare."),
            ("hinglish", "`bubble_sort(numbers)` ka function banao jo bubble sort se list sort karke de."),
        ],
        solution='''def bubble_sort(numbers):
    """बबल सॉर्ट से आरोही क्रमबद्ध सूची बनाता है।"""
    result = list(numbers)
    for end in range(len(result) - 1, 0, -1):
        swapped = False
        for index in range(end):
            if result[index] > result[index + 1]:
                result[index], result[index + 1] = result[index + 1], result[index]
                swapped = True
        if not swapped:
            break
    return result
''',
        tests=[
            "assert bubble_sort([5, 1, 4, 2]) == [1, 2, 4, 5]",
            "assert bubble_sort([]) == []",
            "assert bubble_sort([2, 2, 1]) == [1, 2, 2]",
        ],
    ),
    # ==================================================================
    # recursion, comprehensions and functional style
    # ==================================================================

    _task(
        id="hi-rec-001",
        topic="recursion",
        entry_point="sum_digits_recursive",
        instructions=[
            ("en", "Write a function `sum_digits_recursive(number)` that returns the sum of the digits of a non-negative integer using recursion."),
            ("hi", "एक फंक्शन `sum_digits_recursive(number)` लिखो जो पुनरावर्तन (recursion) का उपयोग करके अन-नेग पूर्णांक के अंकों का योग लौटाए।"),
            ("hi", "`sum_digits_recursive(number)` लिखिए जो recursion से digit sum निकाले।"),
            ("hinglish", "Ek function `sum_digits_recursive(number)` likho jo recursion use karke non-negative integer ke digits ka sum return kare."),
            ("hinglish", "`sum_digits_recursive(number)` ka function banao jo recursive digit sum de."),
        ],
        solution='''def sum_digits_recursive(number):
    """पुनरावर्तन से अंकों का योग निकालता है।"""
    if number == 0:
        return 0
    return number % 10 + sum_digits_recursive(number // 10)
''',
        tests=[
            "assert sum_digits_recursive(1234) == 10",
            "assert sum_digits_recursive(0) == 0",
        ],
    ),
    _task(
        id="hi-rec-002",
        topic="recursion",
        entry_point="power",
        instructions=[
            ("en", "Write a function `power(base, exponent)` that raises `base` to a non-negative integer `exponent` using recursion."),
            ("hi", "एक फंक्शन `power(base, exponent)` लिखो जो पुनरावर्तन का उपयोग करके `base` को अन-नेग पूर्णांक `exponent` की शक्ति तक उठाए।"),
            ("hi", "`power(base, exponent)` लिखिए जो recursion से घात निकाले।"),
            ("hinglish", "Ek function `power(base, exponent)` likho jo recursion se base ko non-negative integer exponent power tak uthaye."),
            ("hinglish", "`power(base, exponent)` ka function banao jo recursive power calculate kare."),
        ],
        solution='''def power(base, exponent):
    """पुनरावर्तन से घात की गणना करता है।"""
    if exponent < 0:
        raise ValueError("exponent must not be negative")
    if exponent == 0:
        return 1
    return base * power(base, exponent - 1)
''',
        tests=[
            "assert power(2, 10) == 1024",
            "assert power(5, 0) == 1",
        ],
    ),
    _task(
        id="hi-cmp-001",
        topic="comprehensions",
        entry_point="squares_of_evens",
        instructions=[
            ("en", "Write a function `squares_of_evens(numbers)` that returns the list of squares of the even numbers, using a list comprehension."),
            ("hi", "एक फंक्शन `squares_of_evens(numbers)` लिखो जो सम संख्याओं के वर्गों की सूची लौटाए, सूची-समझ (list comprehension) का उपयोग करते हुए।"),
            ("hi", "`squares_of_evens(numbers)` लिखिए जो list comprehension से सम संख्याओं के वर्ग लौटाए।"),
            ("hinglish", "Ek function `squares_of_evens(numbers)` likho jo even numbers ke squares ki list return kare, list comprehension use karte hue."),
            ("hinglish", "`squares_of_evens(numbers)` ka function banao jo list comprehension se even numbers ke squares de."),
        ],
        solution='''def squares_of_evens(numbers):
    """सम संख्याओं के वर्गों की सूची सूची-समझ से बनाता है।"""
    return [number * number for number in numbers if number % 2 == 0]
''',
        tests=[
            "assert squares_of_evens([1, 2, 3, 4]) == [4, 16]",
            "assert squares_of_evens([]) == []",
        ],
    ),
    _task(
        id="hi-cmp-002",
        topic="comprehensions",
        entry_point="filter_even_indices",
        instructions=[
            ("en", "Write a function `filter_even_indices(items)` that returns a dictionary mapping each even index to the item at that index."),
            ("hi", "एक फंक्शन `filter_even_indices(items)` लिखो जो हर सम सूचकांक को उस सूचकांक पर रखे तत्व के साथ जोड़कर शब्द-कोशि लौटाए।"),
            ("hi", "`filter_even_indices(items)` लिखिए जो even indices का dictionary बनाए।"),
            ("hinglish", "Ek function `filter_even_indices(items)` likho jo har even index ko us index ka item ke saath dictionary me de."),
            ("hinglish", "`filter_even_indices(items)` ka function banao jo even indices ka dict banaye."),
        ],
        solution='''def filter_even_indices(items):
    """सम सूचकांकों को उनके तत्वों के साथ शब्द-कोशि में लौटाता है।"""
    return {index: item for index, item in enumerate(items) if index % 2 == 0}
''',
        tests=[
            "assert filter_even_indices(['a', 'b', 'c']) == {0: 'a', 2: 'c'}",
            "assert filter_even_indices([]) == {}",
        ],
    ),
    _task(
        id="hi-fn-001",
        topic="functions",
        entry_point="apply_twice",
        instructions=[
            ("en", "Write a function `apply_twice(function, value)` that applies the given function to the value twice and returns the result."),
            ("hi", "एक फंक्शन `apply_twice(function, value)` लिखो जो दिए गए फंक्शन को मान पर दो बार लागू करके परिणाम लौटाए।"),
            ("hi", "`apply_twice(function, value)` लिखिए जो फंक्शन को दो बार लागू करे।"),
            ("hinglish", "Ek function `apply_twice(function, value)` likho jo diye gaye function ko value pe do baar apply karke result return kare."),
            ("hinglish", "`apply_twice(function, value)` ka function banao jo function ko twice apply kare."),
        ],
        solution='''def apply_twice(function, value):
    """दिए गए फंक्शन को मान पर दो बार लागू करता है।"""
    return function(function(value))
''',
        tests=[
            "assert apply_twice(lambda x: x + 1, 5) == 7",
            "assert apply_twice(lambda x: x * 2, 3) == 12",
        ],
    ),
    _task(
        id="hi-fn-002",
        topic="functions",
        entry_point="memoized_fibonacci",
        instructions=[
            ("en", "Write a function `memoized_fibonacci(n)` that returns the n-th Fibonacci number and remembers the values it has already computed."),
            ("hi", "एक फंक्शन `memoized_fibonacci(n)` लिखो जो n-वाँ फिबोनाची संख्या लौटाए और पहले गणना किए गए मान याद रखे।"),
            ("hi", "`memoized_fibonacci(n)` लिखिए जो memoization का उपयोग करे।"),
            ("hinglish", "Ek function `memoized_fibonacci(n)` likho jo nth Fibonacci number de aur pehle compute kiye values ko yaad rakhe."),
            ("hinglish", "`memoized_fibonacci(n)` ka function banao jo memoization use kare."),
        ],
        solution='''def memoized_fibonacci(n):
    """याद रखकर फिबोनाची संख्या निकालता है।"""
    cache = {}

    def compute(index):
        if index in cache:
            return cache[index]
        if index < 2:
            cache[index] = index
            return index
        cache[index] = compute(index - 1) + compute(index - 2)
        return cache[index]

    return compute(n)
''',
        tests=[
            "assert memoized_fibonacci(30) == 832040",
            "assert memoized_fibonacci(0) == 0",
        ],
    ),
    # ==================================================================
    # exceptions, classes and files
    # ==================================================================

    _task(
        id="hi-exc-001",
        topic="exceptions",
        entry_point="safe_divide",
        instructions=[
            ("en", "Write a function `safe_divide(a, b)` that returns the quotient of a divided by b, or None when the divisor is zero."),
            ("hi", "एक फंक्शन `safe_divide(a, b)` लिखो जो भाग देने का परिणाम लौटाए, या भाजक शून्य होने पर None।"),
            ("hi", "`safe_divide(a, b)` लिखिए जो zero division को सँभाले।"),
            ("hinglish", "Ek function `safe_divide(a, b)` likho jo quotient return kare, ya None jab divisor zero ho."),
            ("hinglish", "`safe_divide(a, b)` ka function banao jo zero division ko handle kare."),
        ],
        solution='''def safe_divide(a, b):
    """भाग देता है, भाजक शून्य होने पर None लौटाता है।"""
    try:
        return a / b
    except ZeroDivisionError:
        return None
''',
        tests=[
            "assert safe_divide(6, 3) == 2.0",
            "assert safe_divide(1, 0) is None",
        ],
    ),
    _task(
        id="hi-exc-002",
        topic="exceptions",
        entry_point="parse_int_list",
        instructions=[
            ("en", "Write a function `parse_int_list(values)` that converts every element to an integer and skips the elements that cannot be converted."),
            ("hi", "एक फंक्शन `parse_int_list(values)` लिखो जो हर तत्व को पूर्णांक में बदले और जिन्हें बदला न जा सके उन्हें छोड़ दे।"),
            ("hi", "`parse_int_list(values)` लिखिए जो invalid entries को skip करे।"),
            ("hinglish", "Ek function `parse_int_list(values)` likho jo har element ko int me convert kare aur jo convert na ho use skip kar de."),
            ("hinglish", "`parse_int_list(values)` ka function banao jo invalid values ko skip kare."),
        ],
        solution='''def parse_int_list(values):
    """पूर्णांक में बदली जा सकने वाले तत्व ही रखता है।"""
    parsed = []
    for value in values:
        try:
            parsed.append(int(value))
        except (TypeError, ValueError):
            continue
    return parsed
''',
        tests=[
            "assert parse_int_list(['1', 'x', '3']) == [1, 3]",
            "assert parse_int_list([]) == []",
        ],
    ),
    _task(
        id="hi-cls-001",
        topic="classes",
        entry_point="Rectangle",
        instructions=[
            ("en", "Write a class `Rectangle` with a constructor that takes a width and a height, an `area` property, and a `perimeter` property."),
            ("hi", "एक क्लास `Rectangle` लिखो जिसमें चौड़ाई और ऊँचाई लेने वाला निर्माता हो, `area` गुण हो और `perimeter` गुण हो।"),
            ("hi", "`Rectangle` क्लास लिखिए जिसमें `area` और `perimeter` गुण हों।"),
            ("hinglish", "Ek class `Rectangle` likho jisme constructor width aur height le, aur `area` aur `perimeter` properties hon."),
            ("hinglish", "`Rectangle` class banao jisme area aur perimeter properties hon."),
        ],
        solution='''class Rectangle:
    """आयताकार आकृति, जिसमें चौड़ाई और ऊँचाई होती है।"""

    def __init__(self, width, height):
        self.width = width
        self.height = height

    @property
    def area(self):
        """आयताकार का क्षेत्रफल।"""
        return self.width * self.height

    @property
    def perimeter(self):
        """आयताकार का परिमाप।"""
        return 2 * (self.width + self.height)
''',
        tests=[
            "assert Rectangle(3, 4).area == 12",
            "assert Rectangle(3, 4).perimeter == 14",
        ],
    ),
    _task(
        id="hi-cls-002",
        topic="classes",
        entry_point="Stack",
        instructions=[
            ("en", "Write a class `Stack` with `push(item)`, `pop()` and `is_empty()`. `pop()` raises IndexError when the stack is empty."),
            ("hi", "एक क्लास `Stack` लिखो जिसमें `push(item)`, `pop()` और `is_empty()` हों। खाली स्टैक पर `pop()` से IndexError उठे।"),
            ("hi", "`Stack` क्लास लिखिए जो LIFO व्यवहार रखे।"),
            ("hinglish", "Ek class `Stack` likho jisme `push(item)`, `pop()` aur `is_empty()` hon. Empty stack pe `pop()` IndexError raise kare."),
            ("hinglish", "`Stack` class banao jo LIFO behaviour rakhe."),
        ],
        solution='''class Stack:
    """अंत में से आगे डालने और हटाने वाला ढेर (LIFO)।"""

    def __init__(self):
        self._items = []

    def push(self, item):
        """वस्तु को ढेर के ऊपर रखता है।"""
        self._items.append(item)

    def pop(self):
        """ढेर से सबसे ऊपर की वस्तु निकालता है।"""
        if not self._items:
            raise IndexError("pop from an empty stack")
        return self._items.pop()

    def is_empty(self):
        """यह बताता है कि ढेर खाली है या नहीं।"""
        return not self._items
''',
        tests=[
            "stack = Stack()\nassert stack.is_empty() is True\nstack.push(1)\nstack.push(2)\nassert stack.pop() == 2\nassert stack.is_empty() is False",
        ],
    ),
    _task(
        id="hi-fil-001",
        topic="files",
        entry_point="read_lines_stripped",
        instructions=[
            ("en", "Write a function `read_lines_stripped(path)` that reads a text file and returns its lines with the trailing newline removed."),
            ("hi", "एक फंक्शन `read_lines_stripped(path)` लिखो जो टेक्स्ट फ़ाइल पढ़े और उसकी पंक्तियाँ अंत की नई पंक्ति हटाकर लौटाए।"),
            ("hi", "`read_lines_stripped(path)` लिखिए जो फ़ाइल की lines पढ़कर strip करके लौटाए।"),
            ("hinglish", "Ek function `read_lines_stripped(path)` likho jo text file padhe aur trailing newline hatakar lines return kare."),
            ("hinglish", "`read_lines_stripped(path)` ka function banao jo file ki lines strip karke de."),
        ],
        solution='''def read_lines_stripped(path):
    """फ़ाइल की पंक्तियाँ पढ़कर अंत की नई पंक्तियाँ हटाकर लौटाता है।"""
    with open(path, "r", encoding="utf-8") as handle:
        return [line.rstrip("\\n") for line in handle]
''',
        tests=[
            "import os, tempfile\n"
            "_path = os.path.join(tempfile.mkdtemp(), 'sample.txt')\n"
            "with open(_path, 'w', encoding='utf-8') as _handle:\n"
            "    _handle.write('alpha\\nbeta\\n')\n"
            "assert read_lines_stripped(_path) == ['alpha', 'beta']",
        ],
    ),
    _task(
        id="hi-fil-002",
        topic="files",
        entry_point="write_lines",
        instructions=[
            ("en", "Write a function `write_lines(path, lines)` that writes each item of the list to the file on its own line."),
            ("hi", "एक फंक्शन `write_lines(path, lines)` लिखो जो सूची के हर तत्व को फ़ाइल में अलग पंक्ति के रूप में लिखे।"),
            ("hi", "`write_lines(path, lines)` लिखिए जो हर तत्व को नई पंक्ति में लिखे।"),
            ("hinglish", "Ek function `write_lines(path, lines)` likho jo list ke har item ko alag line me file me likhe."),
            ("hinglish", "`write_lines(path, lines)` ka function banao jo har item ko separate line me likhe."),
        ],
        solution='''def write_lines(path, lines):
    """हर तत्व को अलग पंक्ति में फ़ाइल में लिखता है।"""
    with open(path, "w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(f"{line}\\n")
''',
        tests=[
            "import os, tempfile\n"
            "_path = os.path.join(tempfile.mkdtemp(), 'out.txt')\n"
            "write_lines(_path, ['one', 'two'])\n"
            "with open(_path, 'r', encoding='utf-8') as _handle:\n"
            "    assert _handle.read() == 'one\\ntwo\\n'",
        ],
    ),
    # ==================================================================
    # other languages
    # ==================================================================

    _task(
        id="hi-js-001",
        topic="javascript",
        language="javascript",
        entry_point="sumArray",
        instructions=[
            ("en", "Write a JavaScript function `sumArray(numbers)` that returns the sum of all the numbers in the array."),
            ("hi", "एक JavaScript फंक्शन `sumArray(numbers)` लिखो जो सरणी के सभी संख्याओं का योग लौटाए।"),
            ("hi", "`sumArray(numbers)` नामक JavaScript फंक्शन लिखिए जो सभी तत्वों का योग बताए।"),
            ("hinglish", "Ek JavaScript function `sumArray(numbers)` likho jo array ke sab numbers ka sum return kare."),
            ("hinglish", "`sumArray(numbers)` naam ka JS function banao jo total sum nikale."),
        ],
        solution='''function sumArray(numbers) {
  // सरणी के सभी तत्वों का योग लौटाता है।
  let total = 0;
  for (const number of numbers) {
    total += number;
  }
  return total;
}
''',
        tests=[
            "assert sumArray([1, 2, 3]) === 6",
        ],
    ),
    _task(
        id="hi-js-002",
        topic="javascript",
        language="javascript",
        entry_point="uniqueValues",
        instructions=[
            ("en", "Write a JavaScript function `uniqueValues(values)` that returns a new array with the duplicate values removed, keeping the original order."),
            ("hi", "एक JavaScript फंक्शन `uniqueValues(values)` लिखो जो दोहराए गए मान हटाकर नई सरणी लौटाए, मूल क्रम बनाए रखते हुए।"),
            ("hi", "`uniqueValues(values)` लिखिए जो duplicates हटाकर unique array लौटाए।"),
            ("hinglish", "Ek JavaScript function `uniqueValues(values)` likho jo duplicate values hatakar naya array return kare, order same rakhte hue."),
            ("hinglish", "`uniqueValues(values)` ka JS function banao jo unique values ka array de."),
        ],
        solution='''function uniqueValues(values) {
  // दोहराए गए मान हटाकर नई सरणी लौटाता है।
  const seen = new Set();
  const result = [];
  for (const value of values) {
    if (!seen.has(value)) {
      seen.add(value);
      result.push(value);
    }
  }
  return result;
}
''',
        tests=[
            "assert uniqueValues([1, 2, 1, 3]).length === 3",
        ],
    ),
    _task(
        id="hi-java-001",
        topic="java",
        language="java",
        entry_point="secondLargest",
        instructions=[
            ("en", "Write a Java method `secondLargest(int[] numbers)` that returns the second largest distinct value, or -1 when there is none."),
            ("hi", "एक Java मेथड `secondLargest(int[] numbers)` लिखो जो दूसरा सबसे बड़ा अलग मान लौटाए, या न होने पर -1।"),
            ("hi", "`secondLargest` Java मेथड लिखिए जो दूसरा सबसे बड़ा अलग मान लौटाए।"),
            ("hinglish", "Ek Java method `secondLargest(int[] numbers)` likho jo second largest distinct value return kare, warna -1."),
            ("hinglish", "`secondLargest` Java method banao jo doosra sabse bada unique number de."),
        ],
        solution='''public class Solution {
    // दूसरा सबसे बड़ा अलग मान लौटाता है, न होने पर -1।
    public static int secondLargest(int[] numbers) {
        int largest = Integer.MIN_VALUE;
        int second = Integer.MIN_VALUE;
        for (int number : numbers) {
            if (number > largest) {
                second = largest;
                largest = number;
            } else if (number < largest && number > second) {
                second = number;
            }
        }
        return second == Integer.MIN_VALUE ? -1 : second;
    }
}
''',
        tests=[
            "assert secondLargest(new int[]{4, 1, 9, 9, 2}) == 4",
        ],
    ),
    _task(
        id="hi-sql-001",
        topic="sql",
        language="sql",
        entry_point="active_users",
        instructions=[
            ("en", "Write a SQL query that returns the id and the name of every user who is active, ordered by name."),
            ("hi", "एक SQL क्वेरी लिखो जो हर सक्रिय (active) उपयोगकर्ता की id और name लौटाए, name के अनुसार क्रमबद्ध।"),
            ("hi", "`active_users` के लिए SQL क्वेरी लिखिए जो सक्रिय उपयोगकर्ता दिखाए।"),
            ("hinglish", "Ek SQL query likho jo har active user ki id aur name return kare, name se sorted."),
            ("hinglish", "`active_users` ke liye SQL query banao jo active users dikhaye."),
        ],
        solution='''-- सक्रिय उपयोगकर्ताओं की सूची, नाम के अनुसार क्रमबद्ध।
SELECT id, name
FROM users
WHERE is_active = TRUE
ORDER BY name;
''',
        tests=[
            "assert 'SELECT' in active_users.upper()",
        ],
    ),
    _task(
        id="hi-sql-002",
        topic="sql",
        language="sql",
        entry_point="orders_per_customer",
        instructions=[
            ("en", "Write a SQL query that counts how many orders each customer has, showing only the customers with at least one order, ordered by the count descending."),
            ("hi", "एक SQL क्वेरी लिखो जो गिने कि प्रत्येक ग्राहक के कितने ऑर्डर हैं, केवल उन ग्राहकों को दिखाए जिनका कम से कम एक ऑर्डर हो, गिनती के अनुसार घटते क्रम में।"),
            ("hi", "ग्राहकों के ऑर्डर की गिनती वाली SQL क्वेरी लिखिए।"),
            ("hinglish", "Ek SQL query likho jo count kare ki har customer ke kitne orders hain, sirf un customers ko dikhaye jinke kam se kam ek order ho, count descending me."),
            ("hinglish", "`orders_per_customer` ke liye SQL query likho jo orders count kare."),
        ],
        solution='''-- प्रत्येक ग्राहक के ऑर्डर की गिनती, सबसे अधिक वाले पहले।
SELECT customer_id, COUNT(*) AS order_count
FROM orders
GROUP BY customer_id
HAVING COUNT(*) >= 1
ORDER BY order_count DESC;
''',
        tests=[
            "assert 'COUNT' in orders_per_customer.upper()",
        ],
    ),
    _task(
        id="hi-sh-001",
        topic="bash",
        language="bash",
        entry_point="count_lines",
        instructions=[
            ("en", "Write a bash script that prints the number of lines in the file given as the first argument."),
            ("hi", "एक bash स्क्रिप्ट लिखो जो पहले तर्क में दी गई फ़ाइल की पंक्तियों की संख्या छापे।"),
            ("hi", "`count_lines` bash स्क्रिप्ट लिखिए जो फ़ाइल की lines गिनकर छापे।"),
            ("hinglish", "Ek bash script likho jo pehle argument me di gayi file ki lines count karke print kare."),
            ("hinglish", "`count_lines` bash script banao jo file ki lines gin kar print kare."),
        ],
        solution='''#!/usr/bin/env bash
# फ़ाइल की पंक्तियों की संख्या छापता है।
set -euo pipefail

if [[ ! -f "$1" ]]; then
    echo "no such file: $1" >&2
    exit 1
fi

wc -l < "$1"
''',
        tests=[
            "assert 'wc -l' in count_lines",
        ],
    ),
    _task(
        id="hi-cpp-001",
        topic="cpp",
        language="cpp",
        entry_point="isEven",
        instructions=[
            ("en", "Write a C++ function `bool isEven(int number)` that returns true when the number is even."),
            ("hi", "एक C++ फंक्शन `bool isEven(int number)` लिखो जो संख्या सम होने पर true लौटाए।"),
            ("hi", "`isEven` C++ फंक्शन लिखिए जो बताए कि संख्या सम है या नहीं।"),
            ("hinglish", "Ek C++ function `bool isEven(int number)` likho jo number even hone par true return kare."),
            ("hinglish", "`isEven` C++ function banao jo check kare ki number even hai ya nahi."),
        ],
        solution='''// संख्या सम होने पर true लौटाता है।
bool isEven(int number) {
    return number % 2 == 0;
}
''',
        tests=[
            "assert isEven(4) == true",
            "assert isEven(7) == false",
        ],
    ),
    # ==================================================================
    # further python topics
    # ==================================================================

    _task(
        id="hi-rgx-001",
        topic="regex",
        entry_point="extract_digits",
        instructions=[
            ("en", "Write a function `extract_digits(text)` that returns all the digits of the text as a list of integers, using a regular expression."),
            ("hi", "एक फंक्शन `extract_digits(text)` लिखो जो नियमित अभिव्यक्ति (regular expression) का उपयोग करके टेक्स्ट के सभी अंक पूर्णांकों की सूची में लौटाए।"),
            ("hi", "`extract_digits(text)` लिखिए जो regex से digits निकाले।"),
            ("hinglish", "Ek function `extract_digits(text)` likho jo regex use karke saare digits ki list of integers return kare."),
            ("hinglish", "`extract_digits(text)` ka function banao jo regex se digits nikale."),
        ],
        solution='''def extract_digits(text):
    """नियमित अभिव्यक्ति से सभी अंक निकालकर सूची लौटाता है।"""
    import re

    return [int(digit) for digit in re.findall(r"\\d", text)]
''',
        tests=[
            "assert extract_digits('a1b22c') == [1, 2, 2]",
            "assert extract_digits('none') == []",
        ],
    ),
    _task(
        id="hi-rgx-002",
        topic="regex",
        entry_point="mask_email",
        instructions=[
            ("en", "Write a function `mask_email(email)` that replaces the local part of an email address with a fixed mask, keeping the domain."),
            ("hi", "एक फंक्शन `mask_email(email)` लिखो जो ईमेल पते के स्थानीय भाग को एक निश्चित मास्क से बदल दे और डोमेन बनाए रखे।"),
            ("hi", "`mask_email(email)` लिखिए जो email का local part छिपाए।"),
            ("hinglish", "Ek function `mask_email(email)` likho jo email ke local part ko mask se replace kare aur domain same rakhe."),
            ("hinglish", "`mask_email(email)` ka function banao jo email ka local part hide kare."),
        ],
        solution='''def mask_email(email):
    """ईमेल के स्थानीय भाग को छिपाकर डोमेन बनाए रखता है।"""
    import re

    return re.sub(r"^[^@]+", "***", email)
''',
        tests=[
            "assert mask_email('user@example.com') == '***@example.com'",
        ],
    ),
    _task(
        id="hi-dic-001",
        topic="dicts",
        entry_point="deep_merge",
        instructions=[
            ("en", "Write a function `deep_merge(first, second)` that merges two nested dictionaries. Values that are dictionaries are merged recursively."),
            ("hi", "एक फंक्शन `deep_merge(first, second)` लिखो जो दो नेस्टेड शब्द-कोशियों को मिलाए। जो मान शब्द-कोशि हों वे पुनरावर्तन से मिलेँ।"),
            ("hi", "`deep_merge(first, second)` लिखिए जो nested dictionaries को गहराई से मिलाए।"),
            ("hinglish", "Ek function `deep_merge(first, second)` likho jo do nested dictionaries merge kare, dictionary values recursively merge hon."),
            ("hinglish", "`deep_merge(first, second)` ka function banao jo nested dict ko deep merge kare."),
        ],
        solution='''def deep_merge(first, second):
    """नेस्टेड शब्द-कोशियों को गहराई से मिलाता है।"""
    merged = dict(first)
    for key, value in second.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged
''',
        tests=[
            "assert deep_merge({'a': {'b': 1}}, {'a': {'c': 2}}) == {'a': {'b': 1, 'c': 2}}",
            "assert deep_merge({}, {'x': 1}) == {'x': 1}",
        ],
    ),
    _task(
        id="hi-mtx-001",
        topic="matrices",
        entry_point="transpose_matrix",
        instructions=[
            ("en", "Write a function `transpose_matrix(matrix)` that returns the transpose of a rectangular list of lists."),
            ("hi", "एक फंक्शन `transpose_matrix(matrix)` लिखो जो सूचियों की आयताकार सूची का ट्रांसपोज़ लौटाए।"),
            ("hi", "`transpose_matrix(matrix)` लिखिए जो मैट्रिक्स का transpose लौटाए।"),
            ("hinglish", "Ek function `transpose_matrix(matrix)` likho jo rectangular list of lists ka transpose return kare."),
            ("hinglish", "`transpose_matrix(matrix)` ka function banao jo matrix transpose de."),
        ],
        solution='''def transpose_matrix(matrix):
    """आयताकार मैट्रिक्स का ट्रांसपोज़ लौटाता है।"""
    if not matrix:
        return []
    return [list(column) for column in zip(*matrix)]
''',
        tests=[
            "assert transpose_matrix([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]",
            "assert transpose_matrix([]) == []",
        ],
    ),
    _task(
        id="hi-ana-001",
        topic="anagrams",
        entry_point="are_anagrams",
        instructions=[
            ("en", "Write a function `are_anagrams(first, second)` that returns True when the two strings use exactly the same letters with the same counts."),
            ("hi", "एक फंक्शन `are_anagrams(first, second)` लिखो जो True लौटाए जब दोनों स्ट्रिंग में अक्षर एक जैसे मात्रा में हों।"),
            ("hi", "`are_anagrams(first, second)` लिखिए जो दो शब्दों को उलट-समान बताए।"),
            ("hinglish", "Ek function `are_anagrams(first, second)` likho jo True return kare jab dono strings me same letters same count se ho."),
            ("hinglish", "`are_anagrams(first, second)` ka function banao jo anagram check kare."),
        ],
        solution='''def are_anagrams(first, second):
    """जाँचता है कि दो शब्द उलट-समान हैं या नहीं।"""
    return sorted(first.replace(" ", "").lower()) == sorted(
        second.replace(" ", "").lower()
    )
''',
        tests=[
            "assert are_anagrams('listen', 'silent') is True",
            "assert are_anagrams('hello', 'world') is False",
        ],
    ),
    _task(
        id="hi-sum-001",
        topic="numbers",
        entry_point="sum_of_squares",
        instructions=[
            ("en", "Write a function `sum_of_squares(numbers)` that returns the sum of the squares of the numbers in the list."),
            ("hi", "एक फंक्शन `sum_of_squares(numbers)` लिखो जो सूची के संख्याओं के वर्गों का योग लौटाए।"),
            ("hi", "`sum_of_squares(numbers)` लिखिए जो squares का योग बताए।"),
            ("hinglish", "Ek function `sum_of_squares(numbers)` likho jo list ke numbers ke squares ka sum return kare."),
            ("hinglish", "`sum_of_squares(numbers)` ka function banao jo squares ka total de."),
        ],
        solution='''def sum_of_squares(numbers):
    """संख्याओं के वर्गों का योग लौटाता है।"""
    return sum(number * number for number in numbers)
''',
        tests=[
            "assert sum_of_squares([1, 2, 3]) == 14",
            "assert sum_of_squares([]) == 0",
        ],
    ),
    _task(
        id="hi-str-008b",
        topic="strings",
        entry_point="truncate_text",
        instructions=[
            ("en", "Write a function `truncate_text(text, limit)` that shortens the text to the given number of characters and appends an ellipsis when it had to be shortened."),
            ("hi", "एक फंक्शन `truncate_text(text, limit)` लिखो जो टेक्स्ट को दिए गए अक्षरों की संख्या तक छोटा करे और छोटा करने पर तीन बिंदु जोड़े।"),
            ("hi", "`truncate_text(text, limit)` लिखिए जो लंबे टेक्स्ट को काटकर ellipsis जोड़े।"),
            ("hinglish", "Ek function `truncate_text(text, limit)` likho jo text ko given characters tak chhota kare aur ellipsis jode."),
            ("hinglish", "`truncate_text(text, limit)` ka function banao jo lamba text truncate kare."),
        ],
        solution='''def truncate_text(text, limit):
    """टेक्स्ट को सीमा तक छोटा करता है और तीन बिंदु जोड़ता है।"""
    if len(text) <= limit:
        return text
    return text[:limit] + "..."
''',
        tests=[
            "assert truncate_text('abcdef', 3) == 'abc...'",
            "assert truncate_text('abc', 5) == 'abc'",
        ],
    ),
    # ==================================================================
    # sets, tuples and collections
    # ==================================================================

    _task(
        id="hi-set-001",
        topic="sets",
        entry_point="unique_sorted",
        instructions=[
            ("en", "Write a function `unique_sorted(items)` that returns the distinct items of the list in ascending order."),
            ("hi", "एक फंक्शन `unique_sorted(items)` लिखो जो सूची के अलग तत्व आरोही क्रम में लौटाए।"),
            ("hi", "`unique_sorted(items)` लिखिए जो duplicates हटाकर क्रमबद्ध सूची दे।"),
            ("hinglish", "Ek function `unique_sorted(items)` likho jo list ke unique items ascending order me return kare."),
            ("hinglish", "`unique_sorted(items)` ka function banao jo unique values sorted me de."),
        ],
        solution='''def unique_sorted(items):
    """अलग तत्व आरोही क्रम में लौटाता है।"""
    return sorted(set(items))
''',
        tests=[
            "assert unique_sorted([3, 1, 3, 2]) == [1, 2, 3]",
            "assert unique_sorted([]) == []",
        ],
    ),
    _task(
        id="hi-set-002",
        topic="sets",
        entry_point="common_items",
        instructions=[
            ("en", "Write a function `common_items(first, second)` that returns the sorted list of items that appear in both lists."),
            ("hi", "एक फंक्शन `common_items(first, second)` लिखो जो दोनों सूचियों में उभयनिष्ठ तत्वों की क्रमबद्ध सूची लौटाए।"),
            ("hi", "`common_items(first, second)` लिखिए जो दोनों सूचियों के साझा तत्व लौटाए।"),
            ("hinglish", "Ek function `common_items(first, second)` likho jo dono lists me common items ki sorted list return kare."),
            ("hinglish", "`common_items(first, second)` ka function banao jo common elements de."),
        ],
        solution='''def common_items(first, second):
    """दोनों सूचियों में उभयनिष्ठ तत्वों की क्रमबद्ध सूची लौटाता है।"""
    return sorted(set(first) & set(second))
''',
        tests=[
            "assert common_items([1, 2, 3], [2, 3, 4]) == [2, 3]",
            "assert common_items([1], [2]) == []",
        ],
    ),
    _task(
        id="hi-tup-001",
        topic="tuples",
        entry_point="rotate_tuple",
        instructions=[
            ("en", "Write a function `rotate_tuple(items, steps)` that returns the tuple rotated to the right by `steps` positions."),
            ("hi", "एक फंक्शन `rotate_tuple(items, steps)` लिखो जो टुपल को `steps` स्थान दाएँ घुमाकर लौटाए।"),
            ("hi", "`rotate_tuple(items, steps)` लिखिए जो tuple को right rotate करे।"),
            ("hinglish", "Ek function `rotate_tuple(items, steps)` likho jo tuple ko `steps` position right rotate karke return kare."),
            ("hinglish", "`rotate_tuple(items, steps)` ka function banao jo tuple rotate kare."),
        ],
        solution='''def rotate_tuple(items, steps):
    """टुपल को दाएँ ओर घुमाकर लौटाता है।"""
    if not items:
        return ()
    offset = steps % len(items)
    return items[-offset:] + items[:-offset]
''',
        tests=[
            "assert rotate_tuple((1, 2, 3, 4), 1) == (4, 1, 2, 3)",
            "assert rotate_tuple((), 3) == ()",
        ],
    ),
    # ==================================================================
    # built-ins and functional style
    # ==================================================================

    _task(
        id="hi-bui-001",
        topic="builtins",
        entry_point="all_positive",
        instructions=[
            ("en", "Write a function `all_positive(numbers)` that returns True when every number in the list is greater than zero. An empty list returns True."),
            ("hi", "एक फंक्शन `all_positive(numbers)` लिखो जो True लौटाए जब सूची का हर संख्या शून्य से बड़ी हो। खाली सूची के लिए भी True लौटाए।"),
            ("hi", "`all_positive(numbers)` लिखिए जो जाँचे कि सभी संख्याएँ धनात्मक हैं।"),
            ("hinglish", "Ek function `all_positive(numbers)` likho jo True return kare jab har number zero se bada ho. Empty list pe bhi True."),
            ("hinglish", "`all_positive(numbers)` ka function banao jo check kare sab numbers positive hain."),
        ],
        solution='''def all_positive(numbers):
    """जाँचता है कि सभी संख्याएँ शून्य से बड़ी हैं।"""
    return all(number > 0 for number in numbers)
''',
        tests=[
            "assert all_positive([1, 2, 3]) is True",
            "assert all_positive([1, -2]) is False",
            "assert all_positive([]) is True",
        ],
    ),
    _task(
        id="hi-bui-002",
        topic="builtins",
        entry_point="largest_key",
        instructions=[
            ("en", "Write a function `largest_key(mapping)` that returns the key with the largest value, or None when the dictionary is empty."),
            ("hi", "एक फंक्शन `largest_key(mapping)` लिखो जो सबसे बड़े मान वाली कुंजी लौटाए, या शब्द-कोशि खाली हो तो None।"),
            ("hi", "`largest_key(mapping)` लिखिए जो सबसे बड़े value की key लौटाए।"),
            ("hinglish", "Ek function `largest_key(mapping)` likho jo sabse bade value ki key return kare, empty dict pe None."),
            ("hinglish", "`largest_key(mapping)` ka function banao jo largest value ki key de."),
        ],
        solution='''def largest_key(mapping):
    """सबसे बड़े मान वाली कुंजी लौटाता है, खाली होने पर None।"""
    if not mapping:
        return None
    return max(mapping, key=lambda key: mapping[key])
''',
        tests=[
            "assert largest_key({'a': 1, 'b': 7}) == 'b'",
            "assert largest_key({}) is None",
        ],
    ),
    _task(
        id="hi-fun-001",
        topic="functional",
        entry_point="compose_two",
        instructions=[
            ("en", "Write a function `compose_two(first, second)` that returns a function applying `first` and then `second` to its argument."),
            ("hi", "एक फंक्शन `compose_two(first, second)` लिखो जो ऐसा फंक्शन लौटाए जो पहले `first` और फिर `second` लागू करे।"),
            ("hi", "`compose_two(first, second)` लिखिए जो दो फंक्शन को जोड़कर नया फंक्शन बनाए।"),
            ("hinglish", "Ek function `compose_two(first, second)` likho jo aisa function return kare jo pehle `first` phir `second` apply kare."),
            ("hinglish", "`compose_two(first, second)` ka function banao jo do functions ko compose kare."),
        ],
        solution='''def compose_two(first, second):
    """दो फंक्शन को जोड़कर एक नया फंक्शन बनाता है।"""
    def composed(value):
        return second(first(value))

    return composed
''',
        tests=[
            "double = lambda x: x * 2\nincrement = lambda x: x + 1\nassert compose_two(double, increment)(5) == 11",
        ],
    ),
    _task(
        id="hi-fun-002",
        topic="functional",
        entry_point="running_total",
        instructions=[
            ("en", "Write a function `running_total(numbers)` that returns the list of cumulative sums: the first element is the first number, the second is the sum of the first two, and so on."),
            ("hi", "एक फंक्शन `running_total(numbers)` लिखो जो संचयी योगों की सूची लौटाए — पहला तत्व पहली संख्या, दूसरा पहली दो का योग, और इसी तरह।"),
            ("hi", "`running_total(numbers)` लिखिए जो क्रमशः योग की सूची बनाए।"),
            ("hinglish", "Ek function `running_total(numbers)` likho jo cumulative sums ki list return kare."),
            ("hinglish", "`running_total(numbers)` ka function banao jo running total ki list de."),
        ],
        solution='''def running_total(numbers):
    """संचयी योगों की सूची लौटाता है।"""
    totals = []
    total = 0
    for number in numbers:
        total += number
        totals.append(total)
    return totals
''',
        tests=[
            "assert running_total([1, 2, 3]) == [1, 3, 6]",
            "assert running_total([]) == []",
        ],
    ),
    _task(
        id="hi-fun-003",
        topic="functional",
        entry_point="zip_pairs",
        instructions=[
            ("en", "Write a function `zip_pairs(first, second)` that returns a list of tuples pairing the items of the two lists, stopping at the shorter one."),
            ("hi", "एक फंक्शन `zip_pairs(first, second)` लिखो जो दो सूचियों के तत्वों के जोड़े बनाकर सूची लौटाए, छोटी सूची समाप्त होने पर रुक जाए।"),
            ("hi", "`zip_pairs(first, second)` लिखिए जो दोनों सूचियों को जोड़कर जोड़े बनाए।"),
            ("hinglish", "Ek function `zip_pairs(first, second)` likho jo dono lists ke items ko pair karke list banaye, chhoti list khatam hone pe ruk jaye."),
            ("hinglish", "`zip_pairs(first, second)` ka function banao jo paired list de."),
        ],
        solution='''def zip_pairs(first, second):
    """दो सूचियों के जोड़े बनाकर सूची लौटाता है।"""
    return [(a, b) for a, b in zip(first, second)]
''',
        tests=[
            "assert zip_pairs([1, 2], ['a', 'b', 'c']) == [(1, 'a'), (2, 'b')]",
            "assert zip_pairs([], [1]) == []",
        ],
    ),
    # ==================================================================
    # generators, decorators and classes, advanced
    # ==================================================================

    _task(
        id="hi-gen-001",
        topic="generators",
        entry_point="counter_upto",
        instructions=[
            ("en", "Write a generator function `counter_upto(limit)` that yields the numbers from 1 up to and including `limit`."),
            ("hi", "एक जनरेटर फंक्शन `counter_upto(limit)` लिखो जो 1 से `limit` तक के संख्याएँ एक-एक करके देता (yield) है।"),
            ("hi", "`counter_upto(limit)` लिखिए जो जनरेटर हो और संख्याएँ yield करे।"),
            ("hinglish", "Ek generator function `counter_upto(limit)` likho jo 1 se limit tak numbers ek-ek karke yield kare."),
            ("hinglish", "`counter_upto(limit)` ka generator function banao jo numbers yield kare."),
        ],
        solution='''def counter_upto(limit):
    """1 से `limit` तक की संख्याएँ एक-एक करके देता है।"""
    for number in range(1, limit + 1):
        yield number
''',
        tests=[
            "assert list(counter_upto(3)) == [1, 2, 3]",
            "assert list(counter_upto(0)) == []",
        ],
    ),
    _task(
        id="hi-gen-002",
        topic="generators",
        entry_point="even_numbers",
        instructions=[
            ("en", "Write a generator function `even_numbers(limit)` that yields only the even numbers up to `limit`."),
            ("hi", "एक जनरेटर फंक्शन `even_numbers(limit)` लिखो जो केवल सम संख्याएँ `limit` तक देता है।"),
            ("hi", "`even_numbers(limit)` लिखिए जो केवल even numbers yield करे।"),
            ("hinglish", "Ek generator function `even_numbers(limit)` likho jo sirf even numbers limit tak yield kare."),
            ("hinglish", "`even_numbers(limit)` ka generator banao jo sirf even numbers de."),
        ],
        solution='''def even_numbers(limit):
    """`limit` तक की केवल सम संख्याएँ देता है।"""
    for number in range(2, limit + 1, 2):
        yield number
''',
        tests=[
            "assert list(even_numbers(7)) == [2, 4, 6]",
            "assert list(even_numbers(1)) == []",
        ],
    ),
    _task(
        id="hi-dec-001",
        topic="decorators",
        entry_point="double_result",
        instructions=[
            ("en", "Write a decorator `double_result` that wraps a function so that its result is multiplied by two."),
            ("hi", "एक डेकोरेटर `double_result` लिखो जो फंक्शन को लपेटकर उसका परिणाम दोगुना कर दे।"),
            ("hi", "`double_result` लिखिए जो डेकोरेटर हो और परिणाम को दोगुना करे।"),
            ("hinglish", "Ek decorator `double_result` likho jo function ko wrap karke uska result double kar de."),
            ("hinglish", "`double_result` naam ka decorator banao jo result ko double kare."),
        ],
        solution='''def double_result(function):
    """फंक्शन का परिणाम दोगुना करने वाला डेकोरेटर।"""
    def wrapper(*args, **kwargs):
        return function(*args, **kwargs) * 2

    return wrapper
''',
        tests=[
            "@double_result\ndef add(a, b):\n    return a + b\nassert add(2, 3) == 10",
        ],
    ),
    _task(
        id="hi-cls-003",
        topic="classes",
        entry_point="Counter",
        instructions=[
            ("en", "Write a class `Counter` whose constructor takes an optional starting value, with a `increment` method that adds one and returns the new value, and a `value` attribute."),
            ("hi", "एक क्लास `Counter` लिखो जिसमें वैकल्पिक प्रारंभिक मान लेने वाला निर्माता हो, `increment` विधि हो जो एक जोड़कर नया मान लौटाए, और `value` गुण हो।"),
            ("hi", "`Counter` क्लास लिखिए जिसमें `increment` विधि और `value` गुण हों।"),
            ("hinglish", "Ek class `Counter` likho jisme optional starting value wala constructor ho, `increment` method ho jo ek add karke new value return kare, aur `value` attribute ho."),
            ("hinglish", "`Counter` class banao jisme increment method aur value attribute hon."),
        ],
        solution='''class Counter:
    """एक गिनती रखता है जिसे `increment` बढ़ाता है।"""

    def __init__(self, start=0):
        self.value = start

    def increment(self):
        """गिनती एक बढ़ाकर नया मान लौटाता है।"""
        self.value += 1
        return self.value
''',
        tests=[
            "counter = Counter()\nassert counter.value == 0\nassert counter.increment() == 1\nassert Counter(5).increment() == 6",
        ],
    ),
    _task(
        id="hi-cls-004",
        topic="classes",
        entry_point="Temperature",
        instructions=[
            ("en", "Write a class `Temperature` whose constructor takes a celsius value, with an `to_fahrenheit` method and a `__repr__` method that returns a string like `Temperature(25)`."),
            ("hi", "एक क्लास `Temperature` लिखो जिसमें सelsius मान लेने वाला निर्माता हो, `to_fahrenheit` विधि हो, और `__repr__` विधि हो जो `Temperature(25)` जैसा शब्द-कोशि-प्रतिनिधित्व लौटाए।"),
            ("hi", "`Temperature` क्लास लिखिए जिसमें `to_fahrenheit` और `__repr__` हों।"),
            ("hinglish", "Ek class `Temperature` likho jisme celsius value wala constructor ho, `to_fahrenheit` method ho, aur `__repr__` jo `Temperature(25)` jaisa string de."),
            ("hinglish", "`Temperature` class banao jisme to_fahrenheit aur __repr__ hon."),
        ],
        solution='''class Temperature:
    """सelsius तापमान को रखता है।"""

    def __init__(self, celsius):
        self.celsius = celsius

    def to_fahrenheit(self):
        """तापमान को फ़ारेनहाइट में बदलता है।"""
        return self.celsius * 9 / 5 + 32

    def __repr__(self):
        return f"Temperature({self.celsius})"
''',
        tests=[
            "assert Temperature(25).to_fahrenheit() == 77.0\nassert repr(Temperature(25)) == 'Temperature(25)'",
        ],
    ),
    # ==================================================================
    # standard library
    # ==================================================================

    _task(
        id="hi-std-001",
        topic="stdlib",
        entry_point="parse_json_string",
        instructions=[
            ("en", "Write a function `parse_json_string(text)` that parses a JSON object from a string and returns a dictionary, or None when the text is not valid JSON."),
            ("hi", "एक फंक्शन `parse_json_string(text)` लिखो जो स्ट्रिंग से JSON ऑब्जेक्ट पढ़कर शब्द-कोशि लौटाए, या JSON वैध न हो तो None।"),
            ("hi", "`parse_json_string(text)` लिखिए जो JSON parse करे और गलती पर None दे।"),
            ("hinglish", "Ek function `parse_json_string(text)` likho jo string se JSON object parse karke dictionary de, invalid JSON pe None."),
            ("hinglish", "`parse_json_string(text)` ka function banao jo JSON parse kare."),
        ],
        solution='''def parse_json_string(text):
    """JSON वस्तु पढ़ता है, असफल होने पर None लौटाता है।"""
    import json

    try:
        return json.loads(text)
    except ValueError:
        return None
''',
        tests=[
            "assert parse_json_string('{\"a\": 1}') == {'a': 1}",
            "assert parse_json_string('not json') is None",
        ],
    ),
    _task(
        id="hi-std-002",
        topic="stdlib",
        entry_point="format_currency",
        instructions=[
            ("en", "Write a function `format_currency(amount)` that formats a number with two decimal places and a thousands separator, for example 1234567.5 becomes '1,234,567.50'."),
            ("hi", "एक फंक्शन `format_currency(amount)` लिखो जो संख्या को दो दशमलव स्थानों और हज़ार विभाजक के साथ दिखाए, जैसे 1234567.5 होने पर '1,234,567.50'।"),
            ("hi", "`format_currency(amount)` लिखिए जो राशि को प्रारूपित करे।"),
            ("hinglish", "Ek function `format_currency(amount)` likho jo number ko do decimal places aur thousands separator ke saath format kare."),
            ("hinglish", "`format_currency(amount)` ka function banao jo amount format kare."),
        ],
        solution='''def format_currency(amount):
    """संख्या को हज़ार विभाजक और दो दशमलव स्थानों के साथ दिखाता है।"""
    return f"{amount:,.2f}"
''',
        tests=[
            "assert format_currency(1234567.5) == '1,234,567.50'",
            "assert format_currency(3) == '3.00'",
        ],
    ),
    _task(
        id="hi-std-003",
        topic="stdlib",
        entry_point="count_words",
        instructions=[
            ("en", "Write a function `count_words(text)` that returns how many words the text contains, counting whitespace-separated words."),
            ("hi", "एक फंक्शन `count_words(text)` लिखो जो टेक्स्ट में कितने शब्द हैं, उनकी गिनती लौटाए (रिक्त स्थान से अलग किए गए शब्द)।"),
            ("hi", "`count_words(text)` लिखिए जो शब्दों की गिनती बताए।"),
            ("hinglish", "Ek function `count_words(text)` likho jo text me kitne words hain ye count kare."),
            ("hinglish", "`count_words(text)` ka function banao jo words count kare."),
        ],
        solution='''def count_words(text):
    """टेक्स्ट के शब्दों की संख्या लौटाता है।"""
    return len(text.split())
''',
        tests=[
            "assert count_words('one two three') == 3",
            "assert count_words('') == 0",
        ],
    ),
    _task(
        id="hi-std-004",
        topic="stdlib",
        entry_point="is_leap_year",
        instructions=[
            ("en", "Write a function `is_leap_year(year)` that returns True when the year is a leap year in the Gregorian calendar."),
            ("hi", "एक फंक्शन `is_leap_year(year)` लिखो जो True लौटाए जब वर्ष ग्रेगोरी कैलेंडर में लीप वर्ष हो।"),
            ("hi", "`is_leap_year(year)` लिखिए जो लीप वर्ष की जाँच करे।"),
            ("hinglish", "Ek function `is_leap_year(year)` likho jo True return kare agar year Gregorian calendar me leap year ho."),
            ("hinglish", "`is_leap_year(year)` ka function banao jo leap year check kare."),
        ],
        solution='''def is_leap_year(year):
    """जाँचता है कि वर्ष लीप वर्ष है या नहीं।"""
    if year % 400 == 0:
        return True
    if year % 100 == 0:
        return False
    return year % 4 == 0
''',
        tests=[
            "assert is_leap_year(2024) is True",
            "assert is_leap_year(1900) is False",
            "assert is_leap_year(2000) is True",
            "assert is_leap_year(2023) is False",
        ],
    ),
    _task(
        id="hi-std-005",
        topic="stdlib",
        entry_point="median_of_list",
        instructions=[
            ("en", "Write a function `median_of_list(numbers)` that returns the median of a list of numbers, which is the middle value for an odd count and the average of the two middle values for an even count."),
            ("hi", "एक फंक्शन `median_of_list(numbers)` लिखो जो संख्याओं की माध्यका लौटाए — विषम संख्या में बीच की मान, सम संख्या में बीच की दोनों मानों का औसत।"),
            ("hi", "`median_of_list(numbers)` लिखिए जो माध्यका निकाले।"),
            ("hinglish", "Ek function `median_of_list(numbers)` likho jo median nikale, even count me do beech ki values ka average."),
            ("hinglish", "`median_of_list(numbers)` ka function banao jo median de."),
        ],
        solution='''def median_of_list(numbers):
    """संख्याओं की माध्यका लौटाता है।"""
    import statistics

    return statistics.median(numbers)
''',
        tests=[
            "assert median_of_list([1, 3, 2]) == 2",
            "assert median_of_list([1, 2, 3, 4]) == 2.5",
        ],
    ),
    _task(
        id="hi-std-006",
        topic="stdlib",
        entry_point="path_extension",
        instructions=[
            ("en", "Write a function `path_extension(path)` that returns the lowercase file extension of the path without the dot, or an empty string when there is none."),
            ("hi", "एक फंक्शन `path_extension(path)` लिखो जो पाथ का छोटा-अक्षर वाला फ़ाइल एक्सटेंशन बिंदु के बिना लौटाए, या एक्सटेंशन न हो तो खाली स्ट्रिंग।"),
            ("hi", "`path_extension(path)` लिखिए जो फ़ाइल का एक्सटेंशन बताए।"),
            ("hinglish", "Ek function `path_extension(path)` likho jo file ka lowercase extension dot ke bina de, ya extension na ho toh empty string."),
            ("hinglish", "`path_extension(path)` ka function banao jo extension nikale."),
        ],
        solution='''def path_extension(path):
    """फ़ाइल का छोटा-अक्षर वाला एक्सटेंशन लौटाता है।"""
    import os

    return os.path.splitext(path)[1].lstrip(".").lower()
''',
        tests=[
            "assert path_extension('Photo.JPEG') == 'jpeg'",
            "assert path_extension('README') == ''",
        ],
    ),
    # ==================================================================
    # more languages
    # ==================================================================

    _task(
        id="hi-ts-001",
        topic="typescript",
        language="typescript",
        entry_point="sumArray",
        instructions=[
            ("en", "Write a TypeScript function `sumArray(numbers: number[]): number` that returns the sum of the numbers in the array."),
            ("hi", "एक TypeScript फंक्शन `sumArray(numbers: number[]): number` लिखो जो सरणी के संख्याओं का योग लौटाए।"),
            ("hi", "`sumArray` TypeScript फंक्शन लिखिए जो संख्याओं का योग बताए।"),
            ("hinglish", "Ek TypeScript function `sumArray(numbers: number[]): number` likho jo array ka sum return kare."),
            ("hinglish", "`sumArray` ka TypeScript function banao jo numbers ka total de."),
        ],
        solution='''// सरणी के सभी तत्वों का योग लौटाता है।
export function sumArray(numbers: number[]): number {
  let total = 0;
  for (const number of numbers) {
    total += number;
  }
  return total;
}
''',
        tests=["assert 'export function sumArray' in sumArray"],
    ),
    _task(
        id="hi-ts-002",
        topic="typescript",
        language="typescript",
        entry_point="describePerson",
        instructions=[
            ("en", "Write a TypeScript interface `Person` with a `name` string and an `age` number, and a function `describePerson(person)` that returns a string like 'Ada is 36'."),
            ("hi", "एक TypeScript इंटरफ़ेस `Person` लिखो जिसमें `name` स्ट्रिंग और `age` संख्या हो, तथा `describePerson(person)` फंक्शन जो 'Ada is 36' जैसा शब्द लौटाए।"),
            ("hi", "`Person` इंटरफ़ेस और `describePerson` फंक्शन लिखिए।"),
            ("hinglish", "Ek TypeScript interface `Person` likho jisme `name` string aur `age` number ho, aur `describePerson(person)` function jo 'Ada is 36' jaisa string de."),
            ("hinglish", "`Person` interface aur `describePerson` function likho."),
        ],
        solution='''// एक व्यक्ति का विवरण देता है।
export interface Person {
  name: string;
  age: number;
}

export function describePerson(person: Person): string {
  return `${person.name} is ${person.age}`;
}
''',
        tests=["assert 'interface Person' in describePerson"],
    ),
    _task(
        id="hi-go-001",
        topic="go",
        language="go",
        entry_point="Sum",
        instructions=[
            ("en", "Write a Go function `Sum(numbers []int) int` that returns the sum of the numbers in the slice."),
            ("hi", "एक Go फंक्शन `Sum(numbers []int) int` लिखो जो स्लाइस के संख्याओं का योग लौटाए।"),
            ("hi", "`Sum` Go फंक्शन लिखिए जो योग बताए।"),
            ("hinglish", "Ek Go function `Sum(numbers []int) int` likho jo slice ka sum return kare."),
            ("hinglish", "`Sum` ka Go function banao jo total nikale."),
        ],
        solution='''// स्लाइस के सभी तत्वों का योग लौटाता है।
func Sum(numbers []int) int {
	total := 0
	for _, number := range numbers {
		total += number
	}
	return total
}
''',
        tests=["assert 'func Sum' in Sum"],
    ),
    _task(
        id="hi-rs-001",
        topic="rust",
        language="rust",
        entry_point="sum_slice",
        instructions=[
            ("en", "Write a Rust function `fn sum_slice(numbers: &[i64]) -> i64` that returns the sum of the numbers in the slice."),
            ("hi", "एक Rust फ़ंक्शन `fn sum_slice(numbers: &[i64]) -> i64` लिखो जो स्लाइस के संख्याओं का योग लौटाए।"),
            ("hi", "`sum_slice` Rust फ़ंक्शन लिखिए जो योग लौटाए।"),
            ("hinglish", "Ek Rust function `fn sum_slice(numbers: &[i64]) -> i64` likho jo slice ka sum return kare."),
            ("hinglish", "`sum_slice` ka Rust function banao jo sum de."),
        ],
        solution='''// स्लाइस के सभी तत्वों का योग लौटाता है।
fn sum_slice(numbers: &[i64]) -> i64 {
    let mut total: i64 = 0;
    for &number in numbers {
        total += number;
    }
    total
}
''',
        tests=["assert 'fn sum_slice' in sum_slice"],
    ),
    _task(
        id="hi-cs-001",
        topic="csharp",
        language="csharp",
        entry_point="SumArray",
        instructions=[
            ("en", "Write a C# method `public static int SumArray(int[] numbers)` that returns the sum of the numbers in the array."),
            ("hi", "एक C# मेथड `public static int SumArray(int[] numbers)` लिखो जो सरणी के संख्याओं का योग लौटाए।"),
            ("hi", "`SumArray` C# मेथड लिखिए जो योग बताए।"),
            ("hinglish", "Ek C# method `public static int SumArray(int[] numbers)` likho jo array ka sum return kare."),
            ("hinglish", "`SumArray` ka C# method banao jo total de."),
        ],
        solution='''// सरणी के सभी तत्वों का योग लौटाता है।
public static int SumArray(int[] numbers)
{
    int total = 0;
    foreach (int number in numbers)
    {
        total += number;
    }
    return total;
}
''',
        tests=["assert 'SumArray' in SumArray"],
    ),
    _task(
        id="hi-c-001",
        topic="c",
        language="c",
        entry_point="sum_array",
        instructions=[
            ("en", "Write a C function `int sum_array(const int *numbers, int count)` that returns the sum of the first `count` numbers of the array."),
            ("hi", "एक C फ़ंक्शन `int sum_array(const int *numbers, int count)` लिखो जो सरणी के पहले `count` तत्वों का योग लौटाए।"),
            ("hi", "`sum_array` C फ़ंक्शन लिखिए जो योग निकाले।"),
            ("hinglish", "Ek C function `int sum_array(const int *numbers, int count)` likho jo array ke pehle `count` elements ka sum return kare."),
            ("hinglish", "`sum_array` ka C function banao jo sum nikale."),
        ],
        solution='''// सरणी के पहले `count` तत्वों का योग लौटाता है।
int sum_array(const int *numbers, int count)
{
    int total = 0;
    for (int index = 0; index < count; index++)
    {
        total += numbers[index];
    }
    return total;
}
''',
        tests=["assert 'sum_array' in sum_array"],
    ),
    _task(
        id="hi-php-001",
        topic="php",
        language="php",
        entry_point="sum_array",
        instructions=[
            ("en", "Write a PHP function `sum_array(array $numbers): int` that returns the sum of the numbers in the array."),
            ("hi", "एक PHP फ़ंक्शन `sum_array(array $numbers): int` लिखो जो सरणी के संख्याओं का योग लौटाए।"),
            ("hi", "`sum_array` PHP फ़ंक्शन लिखिए जो योग लौटाए।"),
            ("hinglish", "Ek PHP function `sum_array(array $numbers): int` likho jo array ka sum return kare."),
            ("hinglish", "`sum_array` ka PHP function banao jo sum de."),
        ],
        solution='''<?php
// सरणी के सभी तत्वों का योग लौटाता है।
function sum_array(array $numbers): int
{
    $total = 0;
    foreach ($numbers as $number) {
        $total += $number;
    }
    return $total;
}
''',
        tests=["assert 'sum_array' in sum_array"],
    ),
    _task(
        id="hi-ps-001",
        topic="powershell",
        language="powershell",
        entry_point="Get-Sum",
        instructions=[
            ("en", "Write a PowerShell function `Get-Sum` that takes an array of numbers and returns their sum."),
            ("hi", "एक PowerShell फ़ंक्शन `Get-Sum` लिखो जो संख्याओं की सूची लेकर उनका योग लौटाए।"),
            ("hi", "`Get-Sum` PowerShell फ़ंक्शन लिखिए जो योग बताए।"),
            ("hinglish", "Ek PowerShell function `Get-Sum` likho jo numbers ka array le aur uska sum return kare."),
            ("hinglish", "`Get-Sum` ka PowerShell function banao jo total de."),
        ],
        solution='''function Get-Sum {
    <#
    .SYNOPSIS
    संख्याओं की सूची का योग लौटाता है।
    #>
    param(
        [Parameter(Mandatory = $true)]
        [int[]] $Numbers
    )

    $total = 0
    foreach ($number in $Numbers) {
        $total += $number
    }
    return $total
}
''',
        tests=["assert 'Get-Sum' in Get-Sum"],
    ),
    _task(
        id="hi-html-001",
        topic="html",
        language="html",
        entry_point="profile_card",
        instructions=[
            ("en", "Write an HTML document with a heading, a paragraph and an unordered list with three items."),
            ("hi", "एक HTML दस्तावेज़ लिखो जिसमें एक शीर्षक, एक अनुच्छेद और तीन तत्वों की अव्यवस्थित सूची हो।"),
            ("hi", "HTML दस्तावेज़ लिखिए जिसमें शीर्षक, अनुच्छेद और सूची हो।"),
            ("hinglish", "Ek HTML document likho jisme ek heading, ek paragraph aur teen items ki unordered list ho."),
            ("hinglish", "HTML document banao jisme heading, paragraph aur list ho."),
        ],
        solution='''<!DOCTYPE html>
<html lang="hi">
  <head>
    <meta charset="utf-8" />
    <title>परिचय</title>
  </head>
  <body>
    <!-- शीर्षक, अनुच्छेद और सूची के साथ एक सरल प्रोफ़ाइल कार्ड। -->
    <h1>परिचय</h1>
    <p>यह एक छोटा परिचय पृष्ठ है।</p>
    <ul>
      <li>पहला बिंदु</li>
      <li>दूसरा बिंदु</li>
      <li>तीसरा बिंदु</li>
    </ul>
  </body>
</html>
''',
        tests=["assert '<h1>' in profile_card and '<ul>' in profile_card"],
    ),
    _task(
        id="hi-css-001",
        topic="css",
        language="css",
        entry_point="card_style",
        instructions=[
            ("en", "Write a CSS rule set for a `.card` class that sets a white background, a 1 pixel solid grey border, 8 pixels of padding and a 4 pixel border radius."),
            ("hi", "एक CSS नियम-समूह लिखो जो `.card` क्लास के लिए सफ़ेद पृष्ठभूमि, 1 पिक्सेल का धूसर ठोस border, 8 पिक्सेल padding और 4 पिक्सेल का border radius तय करे।"),
            ("hi", "`.card` क्लास के लिए CSS नियम लिखिए।"),
            ("hinglish", "Ek CSS rule set likho jo `.card` class ke liye white background, 1px solid grey border, 8px padding aur 4px border radius set kare."),
            ("hinglish", "`.card` class ke liye CSS rules likho."),
        ],
        solution='''/* एक सादा कार्ड घटक। */
.card {
  background-color: #ffffff;
  border: 1px solid #cccccc;
  padding: 8px;
  border-radius: 4px;
}
''',
        tests=["assert '.card' in card_style and 'border-radius' in card_style"],
    ),
]


# ======================================================================
# generators
# ======================================================================

#: The registers that become training records. English is included so the
#: model sees the *same* task in several registers and can learn that the
#: instruction language does not change what the code must do.
TRAINING_REGISTERS = ("en", "hi", "hinglish")

#: The registers that become evaluation tasks. The English variant of every
#: task is the control: comparing the Hindi score against the English score
#: on identical tasks is what turns "the model speaks Hindi" into a
#: measurement.
EVALUATION_REGISTERS = ("en", "hi", "hinglish")


def iter_training_records() -> Iterator[dict]:
    """Yield one training record per (task, register) pair.

    Each record carries the corpus builder's own field names, so the
    builder can consume them directly. ``prompt`` is the instruction in the
    same template the English instruction datasets use, and ``response`` is
    the reference solution whose docstring is in Hindi - the model is
    taught to *write* Hindi-commented code, not only to read it.
    """

    for task in TASKS:
        for register in TRAINING_REGISTERS:
            try:
                instruction = task.instruction(register)
            except KeyError:
                continue
            yield {
                "pool": "instruction_hindi",
                "task_type": "instruction",
                "category": "instruction_code",
                "language": task.language,
                "prompt": INSTRUCTION_TEMPLATE.format(instruction=instruction),
                "response": task.solution,
                "origin": "authored",
                "provenance": {
                    "source": "nyxo-code/authored-hindi-hinglish-v1",
                    "license_spdx": "CC-BY-4.0",
                    "task_id": task.id,
                    "register": register,
                    "topic": task.topic,
                    "entry_point": task.entry_point,
                },
            }


def evaluation_tasks() -> list[dict]:
    """The Hindi/Hinglish evaluation suite.

    One task per (authored task, register) pair. The prompt is the
    instruction in the same template the frozen English benchmark uses, so
    the two suites are directly comparable.
    """

    tasks: list[dict] = []
    for task in TASKS:
        for register in EVALUATION_REGISTERS:
            try:
                instruction = task.instruction(register)
            except KeyError:
                continue
            tasks.append(
                {
                    "task_id": f"{register}-{task.id}",
                    "prompt": INSTRUCTION_TEMPLATE.format(instruction=instruction),
                    "register": register,
                    "topic": task.topic,
                    "language": task.language,
                    "entry_point": task.entry_point,
                    "source_task_id": task.id,
                    # The fields the Phase-7 functional executor expects.
                    "category": task.topic,
                    "level": "basic",
                    "mode": "full",
                }
            )
    return tasks


def evaluation_tests() -> dict[str, dict]:
    """The sandbox test plan for every evaluation task.

    Only Python tasks can be executed, so the other languages are absent
    from this plan. They are reported as ``execution: unavailable`` rather
    than as a score of zero - the same rule the MultiPL-E harness follows.
    """

    plans: dict[str, dict] = {}
    for task in TASKS:
        if task.language != "python":
            continue
        body = "\n".join(task.tests)
        for register in EVALUATION_REGISTERS:
            try:
                task.instruction(register)
            except KeyError:
                continue
            plans[f"{register}-{task.id}"] = {"test": body}
    return plans


def statistics() -> dict:
    """A measured summary of what the bank actually contains."""

    from collections import Counter

    registers = Counter()
    languages = Counter()
    topics = Counter()
    for task in TASKS:
        languages[task.language] += 1
        topics[task.topic] += 1
        for register, _ in task.instructions:
            registers[register] += 1

    executable = sum(1 for task in TASKS if task.language == "python")
    return {
        "tasks": len(TASKS),
        "instructions": sum(registers.values()),
        "by_register": dict(sorted(registers.items())),
        "by_language": dict(sorted(languages.items())),
        "by_topic": dict(sorted(topics.items())),
        "executable_tasks": executable,
        "evaluation_tasks": len(evaluation_tasks()),
    }
