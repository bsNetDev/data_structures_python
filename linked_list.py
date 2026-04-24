from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Generic, Iterator, Optional, TypeVar

T = TypeVar("T")


# --- Singly linked list -----------------------------------------------------


@dataclass
class SinglyNode(Generic[T]):
    value: T
    next: Optional["SinglyNode[T]"] = None


class SinglyLinkedList(Generic[T]):
    """Singly linked list: O(1) prepend/append (with tail), O(n) search and arbitrary insert/delete."""

    def __init__(self) -> None:
        self._head: Optional[SinglyNode[T]] = None
        self._tail: Optional[SinglyNode[T]] = None
        self._size: int = 0

    @property
    def head(self) -> Optional[SinglyNode[T]]:
        return self._head

    @property
    def tail(self) -> Optional[SinglyNode[T]]:
        return self._tail

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[T]:
        seen: set[int] = set()
        cur = self._head
        while cur is not None:
            aid = id(cur)
            if aid in seen:
                break
            seen.add(aid)
            yield cur.value
            cur = cur.next

    def to_values(self) -> list[T]:
        return list(iter(self))

    def _unlink_all(self) -> None:
        self._head = self._tail = None
        self._size = 0

    def clear(self) -> None:
        self._unlink_all()

    def append(self, value: T) -> SinglyNode[T]:
        node = SinglyNode(value)
        if self._tail is None:
            self._head = self._tail = node
        else:
            self._tail.next = node
            self._tail = node
        self._size += 1
        return node

    def prepend(self, value: T) -> SinglyNode[T]:
        node = SinglyNode(value, self._head)
        self._head = node
        if self._tail is None:
            self._tail = node
        self._size += 1
        return node

    def get_at(self, index: int) -> T:
        """0-based index access. O(n)."""
        if index < 0:
            index += self._size
        if index < 0 or index >= self._size:
            raise IndexError("list index out of range")
        cur = self._head
        for _ in range(index):
            assert cur is not None
            cur = cur.next
        assert cur is not None
        return cur.value

    def get_node_at(self, index: int) -> SinglyNode[T]:
        if index < 0:
            index += self._size
        if index < 0 or index >= self._size:
            raise IndexError("list index out of range")
        cur = self._head
        for _ in range(index):
            assert cur is not None
            cur = cur.next
        assert cur is not None
        return cur

    def find(self, value: T, key: Optional[Callable[[T], Any]] = None) -> Optional[SinglyNode[T]]:
        """First node whose value matches (or key(cur.value) == key(value) if key given). O(n)."""
        fk = key or (lambda x: x)
        target = fk(value)
        cur = self._head
        while cur is not None:
            if fk(cur.value) == target:
                return cur
            cur = cur.next
        return None

    def contains(self, value: T, key: Optional[Callable[[T], Any]] = None) -> bool:
        return self.find(value, key) is not None

    def insert_at(self, index: int, value: T) -> SinglyNode[T]:
        """Insert before index; index == len() appends. O(n)."""
        if index < 0:
            index += self._size + 1
        if index < 0 or index > self._size:
            raise IndexError("insert index out of range")
        if index == 0:
            return self.prepend(value)
        if index == self._size:
            return self.append(value)
        prev = self.get_node_at(index - 1)
        node = SinglyNode(value, prev.next)
        prev.next = node
        self._size += 1
        return node

    def delete_at(self, index: int) -> T:
        if index < 0:
            index += self._size
        if index < 0 or index >= self._size:
            raise IndexError("list index out of range")
        if index == 0:
            assert self._head is not None
            val = self._head.value
            self._head = self._head.next
            if self._head is None:
                self._tail = None
            self._size -= 1
            return val
        prev = self.get_node_at(index - 1)
        assert prev.next is not None
        victim = prev.next
        val = victim.value
        prev.next = victim.next
        if victim is self._tail:
            self._tail = prev
        self._size -= 1
        return val

    def delete_value(self, value: T, key: Optional[Callable[[T], Any]] = None) -> bool:
        """Remove first matching node. O(n)."""
        fk = key or (lambda x: x)
        target = fk(value)
        if self._head is None:
            return False
        if fk(self._head.value) == target:
            self.delete_at(0)
            return True
        prev = self._head
        while prev.next is not None:
            if fk(prev.next.value) == target:
                if prev.next is self._tail:
                    self._tail = prev
                prev.next = prev.next.next
                self._size -= 1
                return True
            prev = prev.next
        return False

    # --- Tortoise and hare ------------------------------------------------

    def has_cycle(self) -> bool:
        """Floyd: O(n) time, O(1) space."""
        slow = fast = self._head
        while fast is not None and fast.next is not None:
            assert slow is not None
            slow = slow.next
            fast = fast.next.next
            if slow is fast:
                return True
        return False

    def cycle_start(self) -> Optional[SinglyNode[T]]:
        """If a cycle exists, return the node where the cycle begins; else None."""
        slow = fast = self._head
        while fast is not None and fast.next is not None:
            assert slow is not None
            slow = slow.next
            fast = fast.next.next
            if slow is fast:
                break
        else:
            return None
        p1 = self._head
        p2 = slow
        while p1 is not p2:
            assert p1 is not None and p2 is not None
            p1 = p1.next
            p2 = p2.next
        return p1

    def find_middle_node(self) -> Optional[SinglyNode[T]]:
        """Tortoise/hare middle; if two middles exist, returns the second (upper). O(n)."""
        if self._head is None:
            return None
        slow = fast = self._head
        while fast is not None and fast.next is not None:
            assert slow is not None
            slow = slow.next
            fast = fast.next.next
        return slow

    # --- Duplicate values (explicit list; no cycle required) --------------

    def duplicate_values(self) -> list[T]:
        """Values that appear more than once, each listed once (order of second occurrence)."""
        seen: list[T] = []
        out: list[T] = []
        already: list[T] = []
        for v in self:
            if any(v is x or v == x for x in seen):
                if not any(v is x or v == x for x in already):
                    already.append(v)
                    out.append(v)
            else:
                seen.append(v)
        return out

    def remove_duplicates_keep_first(self) -> None:
        """Stable: first occurrence kept. O(n²) worst case; uses equality only."""
        seen: list[T] = []
        prev: Optional[SinglyNode[T]] = None
        cur = self._head
        while cur is not None:
            if any(cur.value is x or cur.value == x for x in seen):
                assert prev is not None
                prev.next = cur.next
                if cur is self._tail:
                    self._tail = prev
                self._size -= 1
                cur = prev.next
            else:
                seen.append(cur.value)
                prev = cur
                cur = cur.next

    @staticmethod
    def find_duplicate_number_floyd(nums: list[int]) -> int:
        """
        Classic 'find the duplicate number' (LeetCode 287): nums has n+1 ints in [0, n],
        exactly one duplicate. Interprets indices as next pointers; tortoise/hare on that graph.
        """
        n = len(nums) - 1
        if len(nums) < 2:
            raise ValueError("need at least two elements")
        for x in nums:
            if not isinstance(x, int) or x < 0 or x > n:
                raise ValueError("values must be integers in [0, n] where n = len(nums)-1")
        slow = fast = 0
        while True:
            slow = nums[slow]
            fast = nums[nums[fast]]
            if slow == fast:
                break
        slow = 0
        while slow != fast:
            slow = nums[slow]
            fast = nums[fast]
        return slow


# --- Doubly linked list -----------------------------------------------------


@dataclass
class DoublyNode(Generic[T]):
    value: T
    prev: Optional["DoublyNode[T]"] = None
    next: Optional["DoublyNode[T]"] = None


class DoublyLinkedList(Generic[T]):
    """Sentinel head/tail; O(1) append/remove at ends, O(n) arbitrary index."""

    def __init__(self) -> None:
        self._nil = DoublyNode(value=None)  # type: ignore[arg-type]
        self._nil.prev = self._nil.next = self._nil
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[T]:
        cur = self._nil.next
        while cur is not self._nil:
            yield cur.value
            cur = cur.next

    def to_values(self) -> list[T]:
        return list(iter(self))

    def clear(self) -> None:
        self._nil.prev = self._nil.next = self._nil
        self._size = 0

    @property
    def head_node(self) -> Optional[DoublyNode[T]]:
        n = self._nil.next
        return None if n is self._nil else n

    @property
    def tail_node(self) -> Optional[DoublyNode[T]]:
        n = self._nil.prev
        return None if n is self._nil else n

    def _insert_after(self, anchor: DoublyNode[T], value: T) -> DoublyNode[T]:
        node = DoublyNode(value=value, prev=anchor, next=anchor.next)
        assert anchor.next is not None
        anchor.next.prev = node
        anchor.next = node
        self._size += 1
        return node

    def _remove_node(self, node: DoublyNode[T]) -> None:
        assert node.prev is not None and node.next is not None
        node.prev.next = node.next
        node.next.prev = node.prev
        self._size -= 1

    def append(self, value: T) -> DoublyNode[T]:
        return self._insert_after(self._nil.prev, value)

    def prepend(self, value: T) -> DoublyNode[T]:
        return self._insert_after(self._nil, value)

    def get_at(self, index: int) -> T:
        return self.get_node_at(index).value

    def get_node_at(self, index: int) -> DoublyNode[T]:
        if index < 0:
            index += self._size
        if index < 0 or index >= self._size:
            raise IndexError("list index out of range")
        if index < self._size // 2:
            cur = self._nil.next
            assert cur is not self._nil
            for _ in range(index):
                cur = cur.next  # type: ignore[assignment]
                assert cur is not self._nil
            return cur
        cur = self._nil.prev
        assert cur is not self._nil
        for _ in range(self._size - 1 - index):
            cur = cur.prev  # type: ignore[assignment]
            assert cur is not self._nil
        return cur

    def find(self, value: T, key: Optional[Callable[[T], Any]] = None) -> Optional[DoublyNode[T]]:
        fk = key or (lambda x: x)
        target = fk(value)
        cur = self._nil.next
        while cur is not self._nil:
            if fk(cur.value) == target:
                return cur
            cur = cur.next
        return None

    def contains(self, value: T, key: Optional[Callable[[T], Any]] = None) -> bool:
        return self.find(value, key) is not None

    def insert_at(self, index: int, value: T) -> DoublyNode[T]:
        if index < 0:
            index += self._size + 1
        if index < 0 or index > self._size:
            raise IndexError("insert index out of range")
        if index == 0:
            return self.prepend(value)
        if index == self._size:
            return self.append(value)
        nxt = self.get_node_at(index)
        return self._insert_after(nxt.prev, value)  # type: ignore[arg-type]

    def delete_at(self, index: int) -> T:
        node = self.get_node_at(index)
        val = node.value
        self._remove_node(node)
        return val

    def delete_value(self, value: T, key: Optional[Callable[[T], Any]] = None) -> bool:
        node = self.find(value, key)
        if node is None:
            return False
        self._remove_node(node)
        return True

    def move_to_front(self, node: DoublyNode[T]) -> None:
        """Move an existing list node to the front without allocating. O(1)."""
        if node.prev is self._nil:
            return
        assert node.prev is not None and node.next is not None
        p, n = node.prev, node.next
        p.next = n
        n.prev = p
        nxt = self._nil.next
        assert nxt is not None
        node.prev = self._nil
        node.next = nxt
        self._nil.next = node
        nxt.prev = node


class LRUCache(Generic[T]):
    """
    O(1) get/put: hash map + doubly linked list (most recent near sentinel head).
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._cap = capacity
        self._map: dict[Any, DoublyNode[tuple[Any, T]]] = {}
        self._nil = DoublyNode(value=(None, None))  # type: ignore[arg-type]
        self._nil.prev = self._nil.next = self._nil

    def __len__(self) -> int:
        return len(self._map)

    def _insert_head(self, node: DoublyNode[tuple[Any, T]]) -> None:
        nxt = self._nil.next
        assert nxt is not None
        node.prev = self._nil
        node.next = nxt
        self._nil.next = node
        nxt.prev = node

    def _remove(self, node: DoublyNode[tuple[Any, T]]) -> None:
        assert node.prev is not None and node.next is not None
        node.prev.next = node.next
        node.next.prev = node.prev

    def _move_to_head(self, node: DoublyNode[tuple[Any, T]]) -> None:
        self._remove(node)
        self._insert_head(node)

    def get(self, key: Any) -> Optional[T]:
        if key not in self._map:
            return None
        node = self._map[key]
        self._move_to_head(node)
        return node.value[1]

    def put(self, key: Any, value: T) -> None:
        if key in self._map:
            node = self._map[key]
            node.value = (key, value)
            self._move_to_head(node)
            return
        if len(self._map) >= self._cap:
            lru = self._nil.prev
            assert lru is not self._nil and lru is not None
            old_key = lru.value[0]
            self._remove(lru)
            del self._map[old_key]
        node = DoublyNode(value=(key, value))
        self._insert_head(node)
        self._map[key] = node

    def __contains__(self, key: Any) -> bool:
        return key in self._map
