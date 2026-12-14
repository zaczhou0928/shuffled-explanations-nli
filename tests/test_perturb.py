"""Unit tests for the explanation perturbations (run: python -m pytest tests)."""
import collections
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import perturb as P  # noqa: E402

TEXTS = [
    "The man is playing a guitar, so he is making music.",
    "A dog is an animal, and running in a field means it is outside.",
    "The woman is not necessarily going to work.",
    "The boy is jumping on a skateboard, not skating down the sidewalk.",
    "Two women that are embracing are not necessarily hugging goodbye after lunch today.",
]


def bag(t):
    return collections.Counter(t.split())


def test_shuffles_preserve_bag_of_words_and_change_order():
    for seed in range(20):
        rng = random.Random(seed)
        for t in TEXTS:
            for fn in (P.full_shuffle, P.local_shuffle, P.chunk_shuffle):
                out = fn(t, rng)
                assert bag(out) == bag(t), fn.__name__
                assert out != t, fn.__name__


def test_local_shuffle_keeps_words_inside_their_window():
    for seed in range(20):
        rng = random.Random(seed)
        for t in TEXTS:
            ws, out = t.split(), P.local_shuffle(t, rng).split()
            for i in range(0, len(ws), P.WINDOW):
                assert sorted(ws[i:i + P.WINDOW]) == sorted(out[i:i + P.WINDOW])


def test_chunk_shuffle_keeps_chunks_intact():
    for seed in range(20):
        rng = random.Random(seed)
        for t in TEXTS:
            ws = t.split()
            chunks = [" ".join(ws[i:i + P.WINDOW]) for i in range(0, len(ws), P.WINDOW)]
            out = P.chunk_shuffle(t, rng)
            # every original chunk still appears contiguously
            for ch in chunks:
                assert ch in out
            assert len(out.split()) == len(ws)


def test_content_and_function_partition_the_words():
    for t in TEXTS:
        c, f = P.content_only(t).split(), P.function_only(t).split()
        assert len(c) + len(f) == len(t.split())
        assert all(not P.is_function(w) for w in c)
        assert all(P.is_function(w) for w in f)


def test_content_function_examples():
    t = "The woman is not necessarily going to work."
    assert P.content_only(t) == "woman necessarily going work"
    assert P.function_only(t) == "The is not to"
    assert P.is_function("isn't") and P.is_function("doesn't,")
    assert not P.is_function("man's") and P.is_function("it's")


def test_mismatch_same_label_other_premise_close_length():
    rng = random.Random(0)
    n = 300
    labels = [i % 3 for i in range(n)]
    premises = [f"premise {i // 3}" for i in range(n)]
    expl = [" ".join(f"w{i}_{k}" for k in range(6 + (i * 7) % 20)) for i in range(n)]
    out = P.mismatch(expl, labels, premises, random.Random(1))
    src = {e: i for i, e in enumerate(expl)}
    diffs = []
    for i, o in enumerate(out):
        j = src[o]
        assert j != i and labels[j] == labels[i] and premises[j] != premises[i]
        diffs.append(abs(len(o.split()) - len(expl[i].split())))
    assert sum(diffs) / len(diffs) < 1.5
    # each explanation is used exactly once (a permutation within the label)
    assert len(set(out)) == n
    del rng


def test_build_targets_is_deterministic_and_seed_dependent():
    labels = [0, 1, 2] * 4
    premises = [f"p{i}" for i in range(12)]
    expl = [TEXTS[i % len(TEXTS)] + f" extra{i} words{i} here{i}" for i in range(12)]
    for cond in P.CONDITIONS:
        a = P.build_targets(cond, expl, labels, premises, seed=0)
        b = P.build_targets(cond, expl, labels, premises, seed=0)
        assert a == b
    assert P.build_targets("A", expl, labels, premises, 0) == [None] * 12
    assert P.build_targets("B", expl, labels, premises, 0) == expl
    assert (P.build_targets("C", expl, labels, premises, 0)
            != P.build_targets("C", expl, labels, premises, 1))
