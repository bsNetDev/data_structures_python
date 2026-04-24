# Data structures (Python)

Small reference implementations of common data structures and algorithms.

## Contents

| Module | Description |
|--------|-------------|
| `linked_list.py` | Singly and doubly linked lists, tortoise–hare (cycle detection, middle), duplicate handling, `LRUCache` |
| `stack.py` | Stack (`deque`) |
| `queue.py` | FIFO queue (`deque`) |
| `hash_table.py` | Open addressing (linear / quadratic / double hashing), chaining hash table, Bloom filter, count–min sketch |
| `directed_graph.py` | Weighted directed graph, Dijkstra, A*, Bellman–Ford, Floyd–Warshall, BFS/DFS, topological sort |

## Requirements

Python 3.10+ (uses `|` union types and `match` is not required).

No third-party dependencies.

## Usage

Import from the project root (or add the directory to `PYTHONPATH`):

```python
from stack import Stack
from queue import Queue
from linked_list import SinglyLinkedList, LRUCache
from hash_table import LinearProbingHashTable, BloomFilter
from directed_graph import DirectedGraph
```

## Notes

- **Hash tables**: Dijkstra/A* assume non-negative edge weights; Bellman–Ford reports negative cycles via `NegativeCycleError`. Bloom filters and count–min sketches use `_stable_key_bytes`; arbitrary objects use `pickle`—only for trusted data.
- **Graphs**: `DirectedCycleError` is raised when `topological_sort` sees a cycle. `depth_first_postorder` uses recursion; very deep graphs may need a larger stack limit or an iterative variant.

## License

No license is specified; treat as personal / educational unless you add one.
