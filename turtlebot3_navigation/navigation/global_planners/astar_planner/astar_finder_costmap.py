import numpy as np
import heapq
from typing import List, Tuple, Optional
from dataclasses import dataclass, field


F_QUANTUM = 1e-6
COST_WEIGHT = 2.0


@dataclass(order=True)
class GridNode:
    f: float
    y: int = field(compare=False)
    x: int = field(compare=False)
    g: float = field(compare=False)
    h: float = field(compare=False)
    tie: float = 0.0
    parent: Optional["GridNode"] = field(compare=False, default=None)

    def __post_init__(self):
        self.f = round(self.f / F_QUANTUM) * F_QUANTUM


def heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy)


def astar_finder_coastmap(
    matrix: np.ndarray,
    start_coords: Tuple[int, int],
    end_coords: Tuple[int, int],
    cost_threshold: float = 50.0
) -> Tuple[List[GridNode], bool, Optional[List[GridNode]]]:

    start_node = GridNode(0.0, start_coords[0], start_coords[1], 0.0, 0.0, 0.0, None)

    sy, sx = start_coords
    ey, ex = end_coords

    def tie_break(y: int, x: int) -> float:
        return abs((x - ex) * (sy - ey) - (sx - ex) * (y - ey))

    open_set = []
    heapq.heappush(open_set, start_node)

    closed_set = set()
    g_score = {start_coords: 0.0}

    last_explored_node = start_node
    first_explored_node = start_node

    directions = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1)
    ]

    while open_set:
        current = heapq.heappop(open_set)
        current_pos = (current.y, current.x)

        last_explored_node = current

        if current_pos in closed_set:
            continue

        if current_pos == end_coords:
            path = []
            while current:
                path.append(current)
                current = current.parent
            return path[::-1], True, None

        closed_set.add(current_pos)

        for dy, dx in directions:
            ny, nx = current.y + dy, current.x + dx

            if not (0 <= ny < matrix.shape[0] and 0 <= nx < matrix.shape[1]):
                continue

            neighbor_cost = matrix[ny, nx]
            if neighbor_cost >= cost_threshold:
                continue

            if dy != 0 and dx != 0:
                adj1_cost = matrix[current.y, nx]
                adj2_cost = matrix[ny, current.x]
                if adj1_cost >= cost_threshold or adj2_cost >= cost_threshold:
                    continue

            neighbor_pos = (ny, nx)

            if neighbor_pos in closed_set:
                continue

            step_cost = np.sqrt(2) if (dy != 0 and dx != 0) else 1.0

            tentative_g = current.g + step_cost * (1.0 + COST_WEIGHT * neighbor_cost / 100.0)

            if neighbor_pos not in g_score or tentative_g < g_score[neighbor_pos]:
                g_score[neighbor_pos] = tentative_g
                h = heuristic(neighbor_pos, end_coords)
                f = tentative_g + h

                neighbor = GridNode(f, ny, nx, tentative_g, h, tie_break(ny, nx), current)
                heapq.heappush(open_set, neighbor)

    attempted_path = []
    current = last_explored_node
    while current:
        attempted_path.append(current)
        current = current.parent

    return attempted_path[::-1], False, [first_explored_node, last_explored_node]
