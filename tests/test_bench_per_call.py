"""The held-out comparison's bookkeeping, offline."""

import numpy as np
import pandas as pd

from bench.per_call import f1, per_record


def test_per_record_counts_add_up_to_the_f1_of_the_links():
    truth = pd.DataFrame({"left_id": ["a", "b", "c"], "right_id": [1, 2, 3]})
    links = pd.DataFrame({"left_id": ["a", "b", "b"], "right_id": [1, 2, 9]})
    counts = per_record(links, truth, ["a", "b", "c", "d"])
    np.testing.assert_array_equal(counts, [[1, 0, 1], [1, 1, 1], [0, 0, 1], [0, 0, 0]])
    assert f1(counts.sum(0)) == 2 * 2 / (3 + 3)
