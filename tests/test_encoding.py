# tests for encoding.py
import numpy as np
import pandas as pd

from src.encoding import eligible_lines, decode, encode

rng = np.random.default_rng(1)
lines = pd.DataFrame({"skill_level": [3, 3, 3, 2, 1, 2, 1, 1, 2, 2, 1, 3]})
orders = pd.DataFrame({"complexity": rng.choice([1, 2, 3], 40)})
eligible = eligible_lines(orders, lines)


# make 1000 random chromosomes, every plan must follow the rules
def test_decode_valid_1000_random():
    for _ in range(1000):
        p = decode(rng.random(92), eligible, 2.0, 0.5)
        # the line has enough skill
        assert all(lines.skill_level[p.assign[j]] >= orders.complexity[j] for j in range(40))
        # every order has one place in the sequence
        assert sorted(p.priority) == list(range(40))
        # overtime is 0, 0.5, 1, 1.5 or 2 hours
        assert set(p.ot_hours) <= {0.0, 0.5, 1.0, 1.5, 2.0}


# encode and then decode must give the same plan
def test_encode_decode_roundtrip():
    for _ in range(100):
        p = decode(rng.random(92), eligible, 2.0, 0.5)
        q = decode(encode(p, eligible, 2.0), eligible, 2.0, 0.5)
        assert (q.assign == p.assign).all()
        assert (q.priority == p.priority).all()
        assert (q.ot_hours == p.ot_hours).all()
