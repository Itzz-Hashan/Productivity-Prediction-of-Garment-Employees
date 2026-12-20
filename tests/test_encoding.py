"""Tests for the decoder: eligible lines only, valid order sequence, overtime on 0.5 steps."""

"""Tests for the decoder (guide Section 19)."""
import numpy as np
import pandas as pd

from src.encoding import eligible_lines, decode, encode

rng = np.random.default_rng(1)
lines = pd.DataFrame({"skill_level": [3, 3, 3, 2, 1, 2, 1, 1, 2, 2, 1, 3]})
orders = pd.DataFrame({"complexity": rng.choice([1, 2, 3], 40)})
eligible = eligible_lines(orders, lines)


def test_decode_valid_1000_random():
    for _ in range(1000):
        p = decode(rng.random(92), eligible, 2.0, 0.5)
        # every order goes to a line with enough skill
        assert all(lines.skill_level[p.assign[j]] >= orders.complexity[j] for j in range(40))
        # priority is a valid permutation 0..39
        assert sorted(p.priority) == list(range(40))
        # overtime in [0, 2] on 0.5 steps
        assert set(p.ot_hours) <= {0.0, 0.5, 1.0, 1.5, 2.0}


def test_encode_decode_roundtrip():
    for _ in range(100):
        p = decode(rng.random(92), eligible, 2.0, 0.5)
        q = decode(encode(p, eligible, 2.0), eligible, 2.0, 0.5)
        assert (q.assign == p.assign).all()
        assert (q.priority == p.priority).all()
        assert (q.ot_hours == p.ot_hours).all()
