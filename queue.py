from __future__ import annotations

from collections import deque
from typing import Generic, Iterable, Iterator, TypeVar

T = TypeVar("T")


class Queue(Generic[T]):
    """FIFO queue: O(1) enqueue, dequeue, and peek using a deque."""

    __slots__ = ("_items",)

    def __init__(self, iterable: Iterable[T] | None = None) -> None:
        self._items: deque[T] = deque(iterable or ())

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)

    def __iter__(self) -> Iterator[T]:
        yield from self._items

    def enqueue(self, item: T) -> None:
        self._items.append(item)

    def dequeue(self) -> T:
        if not self._items:
            raise IndexError("dequeue from empty queue")
        return self._items.popleft()

    def peek(self) -> T:
        if not self._items:
            raise IndexError("peek from empty queue")
        return self._items[0]

    def clear(self) -> None:
        self._items.clear()
