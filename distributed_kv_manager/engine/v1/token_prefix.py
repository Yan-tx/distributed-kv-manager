"""Exact comparisons for a prefix of two ordinary token ID lists."""

def same_prefix(a, b, count):
    if count < 0 or min(len(a), len(b)) < count:
        return False
    if count == len(a) == len(b):
        return a == b
    if count >= 4096:
        from .token_scan import prefix
        equal = prefix(a, b, count)
        if equal is not None:
            return equal
    # A changed question often differs on the last full page. Rule it out
    # before touching the large shared body, but always compare every ID
    # before returning a hit. Limit temporary reference arrays to 32 KiB.
    end = count
    while end:
        start = max(0, end - 4096)
        if a[start:end] != b[start:end]:
            return False
        end = start
    return True
