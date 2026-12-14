"""Explanation perturbations used as training targets.

All functions operate on whitespace-separated words, so every shuffle
variant keeps exactly the same multiset of words as the original
explanation. Each takes a `random.Random` so results are reproducible.

Variants
--------
full_shuffle   (C)        all words permuted
local_shuffle  (C-local)  words permuted inside consecutive windows of k words;
                          every word stays within k-1 positions of where it was
chunk_shuffle  (C-chunk)  consecutive k-word chunks are reordered, the words
                          inside each chunk keep their order
content_only   (E)        function words removed, content words kept in order
function_only  (F)        content words removed, function words kept in order
mismatch       (D)        explanation borrowed from another training example
                          with the same label and (nearly) the same length
"""
from __future__ import annotations

import random
import string
from typing import Sequence

WINDOW = 3

# Closed-class (function) words. Negation is included: it is a closed-class
# item, and E vs. F then cleanly separates open-class from closed-class words.
FUNCTION_WORDS = frozenset("""
a an the this that these those some any no every each all both either neither
another other such much many more most few less several enough own same
i me my mine myself you your yours yourself he him his himself she her hers
herself it its itself we us our ours ourselves they them their theirs
themselves one ones someone something anyone anything everyone everything
nobody nothing who whom whose which what whatever where when why how there here
of in on at by for with without about against between among into onto through
during before after above below over under to from up down out off near around
behind beside besides across along toward towards upon within inside outside
as than like per via
and or but nor so yet if because although though while whereas unless until
since whether then thus therefore hence also too only just even still
is am are was were be been being do does did doing done have has had having
can could may might must shall should will would cannot
not no never n't nt
it's that's there's he's she's they're we're you're i'm what's who's let's
""".split())

_PUNCT = string.punctuation + "“”‘’—–…"


def words(text: str) -> list[str]:
    return text.split()


def core(word: str) -> str:
    """Lower-cased word with surrounding punctuation and possessive removed."""
    w = word.lower().replace("’", "'").strip(_PUNCT.replace("'", "") + "'")
    if w.endswith("'s") and w not in FUNCTION_WORDS:
        w = w[:-2]
    return w


def is_function(word: str) -> bool:
    c = core(word)
    if c == "":  # pure punctuation
        return True
    return c in FUNCTION_WORDS or c.endswith("n't")


def _non_identity_perm(n: int, rng: random.Random) -> list[int]:
    """Random permutation of range(n) that is not the identity (if n >= 2)."""
    idx = list(range(n))
    if n < 2:
        return idx
    for _ in range(100):
        rng.shuffle(idx)
        if idx != list(range(n)):
            return idx
    return idx[1:] + idx[:1]


def _shuffle_changed(items: Sequence[str], rng: random.Random) -> list[str]:
    """Shuffle so that the resulting *string sequence* differs when possible."""
    items = list(items)
    if len(set(items)) < 2:
        return items
    for _ in range(100):
        perm = _non_identity_perm(len(items), rng)
        out = [items[i] for i in perm]
        if out != items:
            return out
    return items[1:] + items[:1]


def full_shuffle(text: str, rng: random.Random) -> str:
    return " ".join(_shuffle_changed(words(text), rng))


def _chunks(ws: list[str], k: int) -> list[list[str]]:
    return [ws[i:i + k] for i in range(0, len(ws), k)]


def local_shuffle(text: str, rng: random.Random, k: int = WINDOW) -> str:
    out: list[str] = []
    for ch in _chunks(words(text), k):
        out.extend(_shuffle_changed(ch, rng))
    return " ".join(out)


def chunk_shuffle(text: str, rng: random.Random, k: int = WINDOW) -> str:
    chunks = _chunks(words(text), k)
    if len(chunks) < 2:
        return " ".join(words(text))
    original = [w for ch in chunks for w in ch]
    for _ in range(100):
        perm = _non_identity_perm(len(chunks), rng)
        out = [w for i in perm for w in chunks[i]]
        if out != original:
            return " ".join(out)
    return " ".join(w for ch in chunks[1:] + chunks[:1] for w in ch)


def content_only(text: str) -> str:
    return " ".join(core(w) if core(w) else w for w in words(text) if not is_function(w))


def function_only(text: str) -> str:
    return " ".join(w for w in words(text) if is_function(w))


def mismatch(explanations: Sequence[str], labels: Sequence[int],
             premises: Sequence[str], rng: random.Random) -> list[str]:
    """Give every example the explanation of a different example that has the
    same label, a different premise, and the closest available length."""
    n = len(explanations)
    out: list[str | None] = [None] * n
    for lab in sorted(set(labels)):
        idx = [i for i in range(n) if labels[i] == lab]
        rng.shuffle(idx)  # random tie-breaking among equal lengths
        idx.sort(key=lambda i: len(words(explanations[i])))
        m = len(idx)
        for pos, i in enumerate(idx):
            for step in range(1, m):
                j = idx[(pos + step) % m]
                if premises[j] != premises[i] and explanations[j] != explanations[i]:
                    out[i] = explanations[j]
                    break
            else:
                raise ValueError("no valid mismatch partner")
    return out  # type: ignore[return-value]


CONDITIONS = ["A", "B", "C", "Clocal", "Cchunk", "D", "E", "F"]


def build_targets(cond: str, explanations: Sequence[str], labels: Sequence[int],
                  premises: Sequence[str], seed: int) -> list[str | None]:
    """Explanation text to train on for each example (None = answer only)."""
    rng = random.Random(1000 * seed + CONDITIONS.index(cond))
    if cond == "A":
        return [None] * len(explanations)
    if cond == "B":
        return list(explanations)
    if cond == "C":
        return [full_shuffle(e, rng) for e in explanations]
    if cond == "Clocal":
        return [local_shuffle(e, rng) for e in explanations]
    if cond == "Cchunk":
        return [chunk_shuffle(e, rng) for e in explanations]
    if cond == "D":
        return mismatch(explanations, labels, premises, rng)
    if cond == "E":
        return [content_only(e) for e in explanations]
    if cond == "F":
        return [function_only(e) for e in explanations]
    raise ValueError(cond)


def shuffle_sentence(text: str, rng: random.Random) -> str:
    """Used for the test-time input-order probe."""
    return full_shuffle(text, rng)
