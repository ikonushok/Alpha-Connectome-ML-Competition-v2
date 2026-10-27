"""Canonical feature and target names in numeric component order."""

FEATURE_NAMES = tuple(
    f"i{instrument}_{group}{index}"
    for instrument in range(2)
    for group, count in (("p", 22), ("v", 22), ("dp", 4), ("dv", 4))
    for index in range(count)
) + tuple(f"a{index}" for index in range(8))

TARGET_NAMES = ("t0", "t1")

