from array import array
import heapq
from dataclasses import dataclass, field
from typing import Optional

@dataclass(order=True)
class HuffmanNode:
    freq: int
    symbol: Optional[str] = field(compare=False, default=None)
    left: Optional["HuffmanNode"] = field(compare=False, default=None)
    right: Optional["HuffmanNode"] = field(compare=False, default=None)

class HuffmanTree:
    def __init__(self, frequencies: dict[str, int]) -> None:
        heap = [HuffmanNode(freq=f, symbol=s) for s, f in frequencies.items()]
        heapq.heapify(heap)
        while len(heap) > 1:
            lo = heapq.heappop(heap)
            hi = heapq.heappop(heap)
            heapq.heappush(heap, HuffmanNode(freq=lo.freq + hi.freq, left=lo, right=hi))
        root = heap[0]

        self.codes: dict[str, str] = {}
        self.path_nodes = array("q")
        self.path_bits = bytearray()
        self.path_offsets: dict[str, tuple[int, int]] = {}
        self.node_count = 0

        def build_paths(
            node: HuffmanNode,
            code: list[str],
            path_nodes: list[int],
            path_bits: bytearray,
        ) -> None:
            if node.left is None and node.right is None:
                if node.symbol is not None:
                    self.codes[node.symbol] = "".join(code) or "0"
                    path_start = len(self.path_nodes)
                    self.path_offsets[node.symbol] = (
                        path_start,
                        len(path_nodes),
                    )
                    self.path_nodes.extend(path_nodes)
                    self.path_bits.extend(path_bits)
                return

            node_index = self.node_count
            self.node_count += 1
            if node.left is not None:
                path_nodes.append(node_index)
                path_bits.append(0)
                code.append("0")
                build_paths(node.left, code, path_nodes, path_bits)
                code.pop()
                path_bits.pop()
                path_nodes.pop()
            if node.right is not None:
                path_nodes.append(node_index)
                path_bits.append(1)
                code.append("1")
                build_paths(node.right, code, path_nodes, path_bits)
                code.pop()
                path_bits.pop()
                path_nodes.pop()

        build_paths(root, [], [], bytearray())
