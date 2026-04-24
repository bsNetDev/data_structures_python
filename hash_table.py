from __future__ import annotations

import enum
import hashlib
import math
import pickle
import struct
from typing import Any, Generic, Hashable, Iterator, Optional, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")

_DELETED = object()


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    limit = int(math.isqrt(n)) + 1
    for d in range(3, limit, 2):
        if n % d == 0:
            return False
    return True


def _next_prime(at_least: int) -> int:
    n = max(7, at_least | 1)
    while not _is_prime(n):
        n += 2
    return n


def _stable_key_bytes(key: Hashable) -> bytes:
    """Deterministic bytes for Bloom/CMS (pickle may be unsafe on untrusted keys)."""
    if isinstance(key, bytes):
        return key
    if isinstance(key, str):
        return key.encode("utf-8")
    if isinstance(key, (int, float, bool)) or key is None:
        return repr(key).encode("ascii")
    return pickle.dumps(key, protocol=4)


class ProbeKind(enum.Enum):
    LINEAR = enum.auto()
    QUADRATIC = enum.auto()
    DOUBLE = enum.auto()


class OpenAddressingHashTable(Generic[K, V]):
    """
    Dynamic key–value map with open addressing. Table size is prime so quadratic
    probing reaches every slot before repeating.
    """

    __slots__ = ("_cap", "_probe", "_n", "_slots")

    _LOAD_MAX = 0.65

    def __init__(self, probe: ProbeKind, initial_capacity: int = 17) -> None:
        self._probe = probe
        self._cap = _next_prime(max(7, initial_capacity))
        self._n = 0
        self._slots: list[Any] = [None] * self._cap

    def __len__(self) -> int:
        return self._n

    def _h0(self, key: K) -> int:
        return abs(hash(key)) % self._cap

    def _h2_step(self, key: K) -> int:
        h = abs(hash((key, 0x9E3779B97F4A7C15))) % (self._cap - 1)
        return h + 1

    def _probe_index(self, key: K, i: int) -> int:
        h0 = self._h0(key)
        if self._probe is ProbeKind.LINEAR:
            return (h0 + i) % self._cap
        if self._probe is ProbeKind.QUADRATIC:
            return (h0 + i * i) % self._cap
        step = self._h2_step(key)
        return (h0 + i * step) % self._cap

    def _probe_sequence(self, key: K) -> Iterator[int]:
        for i in range(self._cap):
            yield self._probe_index(key, i)

    def _maybe_grow(self) -> None:
        if self._n / self._cap < self._LOAD_MAX:
            return
        old = self._slots
        self._cap = _next_prime(self._cap * 2 + 1)
        self._slots = [None] * self._cap
        self._n = 0
        for slot in old:
            if isinstance(slot, tuple):
                k, v = slot
                self._unchecked_set(k, v)

    def _compact(self) -> None:
        items = [slot for slot in self._slots if isinstance(slot, tuple)]
        self._slots = [None] * self._cap
        self._n = 0
        for k, v in items:
            self._unchecked_set(k, v)

    def _unchecked_set(self, key: K, value: V, *, allow_compact: bool = True) -> None:
        first_del: Optional[int] = None
        for idx in self._probe_sequence(key):
            slot = self._slots[idx]
            if slot is None:
                ins = first_del if first_del is not None else idx
                prev = self._slots[ins]
                self._slots[ins] = (key, value)
                if prev is _DELETED or prev is None:
                    self._n += 1
                return
            if slot is _DELETED:
                if first_del is None:
                    first_del = idx
                continue
            if slot[0] == key:
                self._slots[idx] = (key, value)
                return
        if allow_compact:
            self._compact()
            self._unchecked_set(key, value, allow_compact=False)
            return
        raise RuntimeError("hash table cannot insert")

    def get(self, key: K, default: Optional[V] = None) -> Optional[V]:
        try:
            return self[key]
        except KeyError:
            return default

    def __getitem__(self, key: K) -> V:
        for idx in self._probe_sequence(key):
            slot = self._slots[idx]
            if slot is None:
                raise KeyError(key)
            if slot is _DELETED:
                continue
            if slot[0] == key:
                return slot[1]
        raise KeyError(key)

    def __setitem__(self, key: K, value: V) -> None:
        self._maybe_grow()
        self._unchecked_set(key, value)

    def __delitem__(self, key: K) -> None:
        for idx in self._probe_sequence(key):
            slot = self._slots[idx]
            if slot is None:
                raise KeyError(key)
            if slot is _DELETED:
                continue
            if slot[0] == key:
                self._slots[idx] = _DELETED
                self._n -= 1
                return
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, Hashable):
            return False
        for idx in self._probe_sequence(key):  # type: ignore[arg-type]
            slot = self._slots[idx]
            if slot is None:
                return False
            if slot is _DELETED:
                continue
            if slot[0] == key:
                return True
        return False

    def __iter__(self) -> Iterator[K]:
        for slot in self._slots:
            if isinstance(slot, tuple):
                yield slot[0]

    def items(self) -> Iterator[tuple[K, V]]:
        for slot in self._slots:
            if isinstance(slot, tuple):
                yield slot

    def clear(self) -> None:
        self._slots = [None] * self._cap
        self._n = 0


class LinearProbingHashTable(OpenAddressingHashTable[K, V]):
    def __init__(self, initial_capacity: int = 17) -> None:
        super().__init__(ProbeKind.LINEAR, initial_capacity)


class QuadraticProbingHashTable(OpenAddressingHashTable[K, V]):
    def __init__(self, initial_capacity: int = 17) -> None:
        super().__init__(ProbeKind.QUADRATIC, initial_capacity)


class DoubleHashingHashTable(OpenAddressingHashTable[K, V]):
    def __init__(self, initial_capacity: int = 17) -> None:
        super().__init__(ProbeKind.DOUBLE, initial_capacity)


class ChainingHashTable(Generic[K, V]):
    """Separate chaining: each bucket is a small list of (key, value) pairs."""

    __slots__ = ("_buckets", "_n", "_cap")

    _LOAD_MAX = 2.5

    def __init__(self, initial_buckets: int = 16) -> None:
        self._cap = max(8, initial_buckets)
        self._n = 0
        self._buckets: list[list[tuple[K, V]]] = [[] for _ in range(self._cap)]

    def __len__(self) -> int:
        return self._n

    def _idx(self, key: K) -> int:
        return abs(hash(key)) % self._cap

    def _maybe_grow(self) -> None:
        if self._n / self._cap < self._LOAD_MAX:
            return
        old = self._buckets
        self._cap *= 2
        self._buckets = [[] for _ in range(self._cap)]
        self._n = 0
        for bucket in old:
            for k, v in bucket:
                self[k] = v

    def get(self, key: K, default: Optional[V] = None) -> Optional[V]:
        for k, v in self._buckets[self._idx(key)]:
            if k == key:
                return v
        return default

    def __getitem__(self, key: K) -> V:
        for k, v in self._buckets[self._idx(key)]:
            if k == key:
                return v
        raise KeyError(key)

    def __setitem__(self, key: K, value: V) -> None:
        self._maybe_grow()
        b = self._buckets[self._idx(key)]
        for i, (k, _) in enumerate(b):
            if k == key:
                b[i] = (key, value)
                return
        b.append((key, value))
        self._n += 1

    def __delitem__(self, key: K) -> None:
        b = self._buckets[self._idx(key)]
        for i, (k, _) in enumerate(b):
            if k == key:
                del b[i]
                self._n -= 1
                return
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, Hashable):
            return False
        for k, _ in self._buckets[self._idx(key)]:  # type: ignore[arg-type]
            if k == key:
                return True
        return False

    def __iter__(self) -> Iterator[K]:
        for bucket in self._buckets:
            for k, _ in bucket:
                yield k

    def items(self) -> Iterator[tuple[K, V]]:
        for bucket in self._buckets:
            for kv in bucket:
                yield kv

    def clear(self) -> None:
        self._buckets = [[] for _ in range(self._cap)]
        self._n = 0


class BloomFilter:
    """
    Approximate set membership: false negatives never occur for inserted items;
    false positives are possible. Uses double-hashing on SHA-512 to derive k bit indices.
    """

    __slots__ = ("_m", "_k", "_bits")

    def __init__(self, num_bits: int, num_hashes: int) -> None:
        if num_bits < 8:
            raise ValueError("num_bits must be at least 8")
        if num_hashes < 1:
            raise ValueError("num_hashes must be at least 1")
        self._m = num_bits
        self._k = num_hashes
        nbytes = (num_bits + 7) // 8
        self._bits = bytearray(nbytes)

    @classmethod
    def for_capacity(
        cls,
        expected_items: int,
        false_positive_rate: float,
    ) -> BloomFilter:
        if expected_items < 1:
            raise ValueError("expected_items must be positive")
        if not 0 < false_positive_rate < 1:
            raise ValueError("false_positive_rate must be in (0, 1)")
        ln2 = math.log(2)
        m = int(
            -expected_items * math.log(false_positive_rate) / (ln2**2)
        ) + 1
        m = max(8, m)
        k = max(1, int(round(m / expected_items * ln2)))
        k = min(k, 32)
        return cls(m, k)

    def _indices(self, data: bytes) -> Iterator[int]:
        digest = hashlib.sha512(data).digest()
        h1 = int.from_bytes(digest[:8], "big")
        h2 = int.from_bytes(digest[8:16], "big") | 1
        for i in range(self._k):
            yield (h1 + i * h2) % self._m

    def _set_bit(self, i: int) -> None:
        self._bits[i >> 3] |= 1 << (i & 7)

    def _get_bit(self, i: int) -> bool:
        return bool(self._bits[i >> 3] & (1 << (i & 7)))

    def add(self, key: Hashable) -> None:
        data = _stable_key_bytes(key)
        for i in self._indices(data):
            self._set_bit(i)

    def possibly_contains(self, key: Hashable) -> bool:
        data = _stable_key_bytes(key)
        return all(self._get_bit(i) for i in self._indices(data))

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, Hashable):
            return False
        return self.possibly_contains(key)

    def clear(self) -> None:
        self._bits[:] = b"\x00" * len(self._bits)


class CountMinSketch:
    """
    Probabilistic frequency summaries: `estimate` is never smaller than the true
    total weight added for that key (upper bound; overestimate on collisions).
    """

    __slots__ = ("_w", "_d", "_rows")

    def __init__(self, width: int, depth: int) -> None:
        if width < 2:
            raise ValueError("width must be at least 2")
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self._w = width
        self._d = depth
        self._rows = [[0] * width for _ in range(depth)]

    @classmethod
    def for_error(cls, epsilon: float, delta: float) -> CountMinSketch:
        if not 0 < epsilon < 1 or not 0 < delta < 1:
            raise ValueError("epsilon and delta must be in (0, 1)")
        w = int(math.ceil(math.e / epsilon))
        d = int(math.ceil(math.log(1 / delta)))
        return cls(max(2, w), max(1, d))

    def _indices(self, data: bytes) -> list[int]:
        out: list[int] = []
        for row in range(self._d):
            h = hashlib.blake2b(
                data,
                digest_size=8,
                person=struct.pack("<H", row),
            ).digest()
            out.append(int.from_bytes(h, "big") % self._w)
        return out

    def update(self, key: Hashable, delta: int = 1) -> None:
        if delta < 0:
            raise ValueError("delta must be non-negative")
        if delta == 0:
            return
        data = _stable_key_bytes(key)
        for row, col in enumerate(self._indices(data)):
            self._rows[row][col] += delta

    def estimate(self, key: Hashable) -> int:
        data = _stable_key_bytes(key)
        cols = self._indices(data)
        return min(self._rows[row][cols[row]] for row in range(self._d))

    def clear(self) -> None:
        for row in self._rows:
            for i in range(self._w):
                row[i] = 0
