"""How the evaluation harness groups tasks into batches.

The key/value-cached generator groups the rows of a batch by prompt length,
so that each group needs no padding in its cache and the single-token query
can attend to the whole cache without a mask. That grouping only pays off
if the rows of a batch have *equal* lengths.

Batched in file order they do not. Measured on the real suites:

| suite | cache groups | groups of size 1 | effective rows per group |
|---|---|---|---|
| frozen 39 | 37 | **35 (94.6 %)** | **1.05** |
| held-out 322 | 296 | **274 (92.6 %)** | **1.09** |

The uncached path always gets a batch of 8. The cached path was therefore
running 8x more sequential decode steps, each doing one eighth of the work
- which is why it measured 3.4x to 4.3x *slower* than the uncached path
rather than faster.

Ordering the tasks by prompt length puts rows of equal length together, so
a batch becomes one large group instead of eight singletons.

**The order does not change what a row decodes to.** The rows of a batch
are independent: the uncached generator right-pads to the longest prompt of
the batch, and with causal attention a row's real tokens never see the
padding, so the padding only affects the repetition penalty's token set.
The length-ordered batches are nearly homogeneous, so fewer rows carry a
padding token in that set.
"""

from __future__ import annotations

from collections.abc import Sequence


def batch_plan(
    tokenised: Sequence[Sequence[int]],
    batch_size: int,
    sort_by_length: bool = True,
) -> list[list[int]]:
    """Group the tasks into batches of row indices.

    With ``sort_by_length`` the tasks are ordered by prompt length and then
    cut into batches **within each run of equal length**, so that the rows
    of a batch share a length exactly. The cached generator's grouping
    needs equal lengths: a batch of eight different lengths still splits
    into eight singleton cache groups, which is what made the cached path
    slower than the uncached one.

    The returned batches contain **indices into ``tokenised``**, so the
    caller can restore the original task order.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    order = list(range(len(tokenised)))
    if not sort_by_length:
        return [
            order[start : start + batch_size] for start in range(0, len(order), batch_size)
        ]
    order.sort(key=lambda index: (len(tokenised[index]), index))
    batches: list[list[int]] = []
    run: list[int] = []
    run_length: int | None = None
    for index in order:
        length = len(tokenised[index])
        if run_length is None or length == run_length:
            run.append(index)
            run_length = length
        else:
            batches.extend(
                run[start : start + batch_size] for start in range(0, len(run), batch_size)
            )
            run = [index]
            run_length = length
    if run:
        batches.extend(
            run[start : start + batch_size] for start in range(0, len(run), batch_size)
        )
    return batches
