"""Exact bounded Hamming-radius retrieval, with explicit historical legacy mode.

For radius k < bit width, k+1 disjoint nonempty bit blocks partition every bit.
At most k differing bits cannot touch all blocks: a true neighbor must share at
least one block. Unioning those inverted-index postings then verifying the full
XOR distance therefore has no false negatives within the declared hash radius.

This proves completeness for hashes, not medical-image or lesion identity.
"""

from __future__ import annotations

from collections import defaultdict


def hamming_distance(left: int, right: int) -> int:
    value = left ^ right
    # Python 3.9 remains supported by the package; int.bit_count arrived in 3.10.
    return value.bit_count() if hasattr(value, "bit_count") else bin(value).count("1")


def _validated(values, bits):
    values = tuple(values)
    if any(type(value) is not int or not 0 <= value < (1 << bits) for value in values):
        raise ValueError(
            "Hashes must be unsigned integers within the declared bit width"
        )
    return values


def iter_hamming_matches(left, right, radius, *, bits=64, mode="complete_radius"):
    """Yield (left index, right index, distance), right-major and stable by index.

    Duplicate hash values remain separate input records. Candidate indices found
    through several blocks are deduplicated before full-distance verification.
    Index size is O(n*(k+1)); worst-case candidate comparisons remain quadratic.
    Radius equal to bit width uses an explicit complete scan, since no nonempty
    k+1 block partition is possible and every pair is necessarily in range.
    """
    if type(bits) is not int or not 1 <= bits <= 64:
        raise ValueError("Supported hash width is 1 through 64 bits")
    if type(radius) is not int or not 0 <= radius <= bits:
        raise ValueError("Radius must be an integer between zero and hash width")
    if mode not in ("complete_radius", "legacy_prefix"):
        raise ValueError("Unknown hash-search mode")
    if mode == "legacy_prefix" and bits != 64:
        raise ValueError("Historical prefix behavior is defined for 64-bit hashes")
    left, right = _validated(left, bits), _validated(right, bits)
    if mode == "legacy_prefix":
        buckets = defaultdict(list)
        for index, value in enumerate(left):
            buckets[value >> 48].append(index)
        for j, value in enumerate(right):
            for i in buckets.get(value >> 48, ()):
                distance = hamming_distance(left[i], value)
                if 0 < distance <= radius:
                    yield i, j, distance
        return
    if radius == bits:
        for j, value in enumerate(right):
            for i, candidate in enumerate(left):
                yield i, j, hamming_distance(candidate, value)
        return
    base, extra = divmod(bits, radius + 1)
    blocks, shift = [], 0
    for index in range(radius + 1):
        width = base + (index < extra)
        blocks.append((shift, (1 << width) - 1))
        shift += width
    postings = defaultdict(list)
    for i, value in enumerate(left):
        for block, (shift, mask) in enumerate(blocks):
            postings[(block, (value >> shift) & mask)].append(i)
    for j, value in enumerate(right):
        candidates = set()
        for block, (shift, mask) in enumerate(blocks):
            candidates.update(postings.get((block, (value >> shift) & mask), ()))
        for i in sorted(candidates):
            distance = hamming_distance(left[i], value)
            if distance <= radius:
                yield i, j, distance
