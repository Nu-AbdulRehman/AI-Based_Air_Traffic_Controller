"""Keyed random numbers: the same key always gives the same number, whatever the
controller did before (13 section 2 rule 4: same luck for every controller)."""
import zlib


def u(*key):
    """Uniform number in [0, 1) from a key."""
    return zlib.crc32("|".join(str(k) for k in key).encode()) / 4294967296.0


def u2(*key):
    """A second, independent-looking number for the same key."""
    return u("b", *key)
