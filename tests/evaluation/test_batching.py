"""Tests for the evaluation harness's batch planning.

The key/value-cached generator groups the rows of a batch by prompt length.
Batched in file order, that grouping produced **singletons** - 35 of the 37
cache groups on the frozen suite - so the cached path ran eight times as
many sequential decode steps as the uncached one, each doing one eighth of
the work. It measured 3.4x to 4.3x *slower* than the uncached path.

The fix is to order the tasks by prompt length before cutting them into
batches. These tests pin that behaviour, and pin that the order does not
change which tasks are in which batch beyond the ordering itself.
"""

from __future__ import annotations

from src.evaluation.batching import batch_plan
from src.model.modern.generation import _group_by_prompt_length


def _lengths(*values: int) -> list[list[int]]:
    return [list(range(length)) for length in values]


def test_every_task_appears_exactly_once():
    tokenised = _lengths(5, 12, 3, 40, 7, 7, 22, 9)
    batches = batch_plan(tokenised, batch_size=3)
    flat = [index for batch in batches for index in batch]
    assert sorted(flat) == list(range(len(tokenised)))


def test_batches_hold_at_most_the_batch_size():
    tokenised = _lengths(5, 12, 3, 40, 7, 7, 22, 9, 1, 2)
    batches = batch_plan(tokenised, batch_size=4)
    assert all(len(batch) <= 4 for batch in batches)
    assert sum(len(batch) for batch in batches) == len(tokenised)


def test_length_order_puts_equal_lengths_together():
    tokenised = _lengths(5, 30, 5, 30, 5)
    batches = batch_plan(tokenised, batch_size=3, sort_by_length=True)
    # The two groups are the 5s and the 30s.
    assert sorted(len(batch) for batch in batches) == [2, 3]
    for batch in batches:
        lengths = {len(tokenised[index]) for index in batch}
        assert len(lengths) == 1


def test_file_order_leaves_the_rows_scattered():
    """The old behaviour, pinned so the fix cannot silently regress."""

    tokenised = _lengths(5, 30, 5, 30, 5, 30, 5, 30)
    batches = batch_plan(tokenised, batch_size=4, sort_by_length=False)
    scattered = 0
    for batch in batches:
        lengths = {len(tokenised[index]) for index in batch}
        if len(lengths) > 1:
            scattered += 1
    assert scattered == len(batches)


def test_length_ordering_makes_the_cache_groups_large():
    """The measurement that motivated the fix.

    On the frozen suite the file order left 35 of 37 cache groups as
    singletons. Length bucketing must merge the prompts that share a
    length, even though the prompts have many distinct lengths and the
    buckets that contain only one prompt cannot be merged.
    """

    # Two prompts share a length, the rest are distinct - the shape of the
    # real suites, where 39 prompts have 26 distinct lengths. The two
    # equal lengths sit in *different* file-order batches, which is what
    # happens on the real suites.
    tokenised = _lengths(7, 33, 21, 45, 12, 29, 33, 17)
    counts = {}
    for sort in (False, True):
        groups = []
        group_lengths = []
        for batch in batch_plan(tokenised, batch_size=4, sort_by_length=sort):
            # The group indices are positions *within the batch*, so the
            # lengths have to be the batch's own.
            batch_lengths = [len(tokenised[index]) + 1 for index in batch]
            found = _group_by_prompt_length(batch_lengths)
            groups.extend(found)
            group_lengths.extend(
                [batch_lengths[position] for position in group] for group in found
            )
        singletons = sum(1 for group in group_lengths if len(group) == 1)
        counts[sort] = (len(groups), singletons)
        # Every group that holds more than one row must hold rows of equal
        # length, in both policies.
        for group in group_lengths:
            if len(group) > 1:
                assert len(set(group)) == 1

    assert counts[False][1] == counts[False][0] == 8, "file order gives singletons"
    assert counts[True][0] == 7, "the two equal lengths share one group"
    assert counts[True][1] == 6, "only the unshared lengths stay singletons"


def test_bucket_by_length_never_mixes_lengths_in_one_batch():
    tokenised = _lengths(5, 5, 5, 9, 9, 12, 12, 12, 12)
    for batch in batch_plan(tokenised, batch_size=4, sort_by_length=True):
        lengths = {len(tokenised[index]) for index in batch}
        assert len(lengths) == 1


def test_batch_size_must_be_positive():
    try:
        batch_plan(_lengths(1, 2, 3), batch_size=0)
    except ValueError:
        return
    raise AssertionError("a batch size of zero must be rejected")


def test_an_empty_suite_produces_no_batches():
    assert batch_plan([], batch_size=8) == []
