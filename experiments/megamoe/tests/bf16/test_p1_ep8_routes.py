"""Regression for the 1T comparison's two routing distributions (CPU only)."""

import hashlib

import numpy as np

from p1_ep8_routes import make_routes


def test_p1_ep8_frozen_inputs():
    even, skew = make_routes()
    for ids in (even, skew):
        assert ids.shape == (8, 4096, 8)
        assert ids.dtype == np.int32
        assert np.all(np.diff(np.sort(ids, axis=2), axis=2) > 0)
    np.testing.assert_array_equal(np.bincount(even.ravel()), np.full(64, 4096))
    homes = np.bincount(skew.ravel()).reshape(8, 8)
    np.testing.assert_array_equal(homes[0], [32768] + [5477] * 7)
    np.testing.assert_array_equal(homes.sum(axis=1), [71107] + [27291] * 7)
    assert (
        hashlib.sha256(skew.tobytes()).hexdigest() == "2ab31f453255578390a1ae0ab77f4fc2706f2686260e05c9c19b1ab28473cbe4"
    )
