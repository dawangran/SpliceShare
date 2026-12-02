import numpy as np

from isoform_study.order_control import junction_permutation, shuffle_junctions


def test_shuffle_preserves_features_endpoints_and_short_paths():
    # First path has no junctions, the second has one, and the last has ten.
    offsets = np.array([0, 2, 5, 17])
    kinds = np.array([0, 2, 0, 1, 2, 0, *([1] * 10), 2])
    names = ["tx1", "tx2", "tx3"]
    original = np.arange(len(kinds) * 4, dtype=np.float32).reshape(-1, 4)
    transformed = original.copy()
    movable, changed = shuffle_junctions(transformed, kinds, offsets, names)
    np.testing.assert_array_equal(movable, [False, False, True])
    np.testing.assert_array_equal(changed, [False, False, True])
    np.testing.assert_array_equal(transformed[:6], original[:6])
    np.testing.assert_array_equal(transformed[-1], original[-1])
    order = junction_permutation("tx3", 10)
    np.testing.assert_array_equal(sorted(order), np.arange(10))
    np.testing.assert_array_equal(transformed[6:-1], original[6 + order])

    # A different candidate panel containing this same path yields the same order.
    isolated = original[5:].copy()
    shuffle_junctions(isolated, kinds[5:], np.array([0, 12]), ["tx3"])
    np.testing.assert_array_equal(isolated, transformed[5:])
