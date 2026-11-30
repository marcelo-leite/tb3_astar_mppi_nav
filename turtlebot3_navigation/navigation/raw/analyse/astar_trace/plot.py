import sys
import heapq
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import cells_extent, plt_style

import turtlebot3_navigation.navigation.global_planners.astar_planner.astar_finder_costmap as afc
from turtlebot3_navigation.navigation.core.map import Map
from turtlebot3_navigation.navigation.core.pose2d import Pose2D

plt.rcParams.update(plt_style)

OUT = Path(__file__).parent

W, H = 7, 7
RESOLUTION = 1.0                 # 1 unidade = 1 celula
ORIGIN = Pose2D(0.0, 0.0, 0.0)
FREE, OBSTACLE = 0.0, 100.0
COST_THRESHOLD = 50.0

START = (1, 5)                   # (x, y)
GOAL = (5, 3)
OBSTACLES = [(3, 5), (2, 4), (3, 4)]

LABEL_FS = 5.5
LABEL_FONT = 'Nimbus Roman'
N_COLS = 3

COLOR_OPEN = '#e4e4e4'
COLOR_CLOSED = '#a9a9a9'
OBST_COLOR = '#1c2124'
PATH_COLOR = 'royalblue'
CURRENT_COLOR = 'crimson'

grid = np.full((H, W), FREE)
for ox, oy in OBSTACLES:
    grid[oy, ox] = OBSTACLE

world = Map(grid, RESOLUTION, ORIGIN)


class HeapRecorder:
    def __init__(self):
        self.events = []

    def heappush(self, heap, node):
        self.events.append(('push', node))
        heapq.heappush(heap, node)

    def heappop(self, heap):
        node = heapq.heappop(heap)
        self.events.append(('pop', node))
        return node


def run_astar():
    rec = HeapRecorder()
    original, afc.heapq = afc.heapq, rec
    try:
        path, found, _ = afc.astar_finder_coastmap(
            matrix=grid,
            start_coords=(START[1], START[0]),
            end_coords=(GOAL[1], GOAL[0]),
            cost_threshold=COST_THRESHOLD,
        )
    finally:
        afc.heapq = original
    return path, rec.events


def build_steps(events):
    goal_yx = (GOAL[1], GOAL[0])
    known, closed, steps = {}, set(), []
    current = None

    def snapshot():
        steps.append({'current': current, 'known': dict(known), 'closed': set(closed)})

    for kind, node in events:
        pos = (node.y, node.x)
        if kind == 'push':
            known[pos] = node
            continue
        if pos in closed:
            continue
        if current is not None:
            snapshot()
        current = node
        if pos == goal_yx:
            break
        closed.add(pos)
    snapshot()
    return steps


def vertex(x, y):
    p = world.get_real_coordinate(Pose2D(x, y))
    return p.x, p.y


def fmt(v):
    s = f'{v:.1f}'.replace('.', ',')
    return s[:-2] if s.endswith(',0') else s


def draw(ax, step, path=None):
    rgb = np.ones((H, W, 3))
    for (y, x) in step['known']:
        rgb[y, x] = mcolors.to_rgb(COLOR_OPEN)
    for (y, x) in step['closed']:
        rgb[y, x] = mcolors.to_rgb(COLOR_CLOSED)
    rgb[grid >= COST_THRESHOLD] = mcolors.to_rgb(OBST_COLOR)

    ext = cells_extent(H, W, RESOLUTION, (ORIGIN.x, ORIGIN.y))
    ax.imshow(rgb, origin='lower', extent=ext, interpolation='nearest', zorder=0)

    for k in range(W + 1):
        ax.axvline(ORIGIN.x + k * RESOLUTION, color='0.55', linewidth=0.4, zorder=1)
    for k in range(H + 1):
        ax.axhline(ORIGIN.y + k * RESOLUTION, color='0.55', linewidth=0.4, zorder=1)

    vx, vy = zip(*[vertex(x, y) for y in range(H) for x in range(W)])
    ax.scatter(vx, vy, s=2, color='0.6', zorder=2, linewidths=0)

    if path is not None:
        px, py = zip(*[vertex(n.x, n.y) for n in path])
        ax.plot(px, py, '-', color=PATH_COLOR, linewidth=2.4, zorder=3,
                solid_capstyle='round')

    for (y, x), node in step['known'].items():
        cx, cy = vertex(x, y)
        if node.parent is not None:
            ax.annotate('', xy=vertex(node.parent.x, node.parent.y), xytext=(cx, cy),
                        arrowprops=dict(arrowstyle='-|>', color='black', linewidth=0.6,
                                        mutation_scale=5, shrinkA=1.5, shrinkB=1.5),
                        zorder=4)
        ax.scatter(cx, cy, s=7, color='black', zorder=5, linewidths=0)

        if node.parent is None:
            label = fmt(node.g)
        else:
            label = f'{fmt(node.g)}+{fmt(node.h)}\n={fmt(node.f)}'
        ax.text(cx + 0.55 * RESOLUTION, cy + 0.6 * RESOLUTION, label,
                ha='center', va='center', fontsize=LABEL_FS, fontfamily=[LABEL_FONT, 'serif'],
                linespacing=0.95, zorder=6,
                bbox=dict(boxstyle='square,pad=0.08', facecolor='white',
                          edgecolor='none'))

    cur = step['current']
    ccx, ccy = vertex(cur.x, cur.y)
    ax.scatter(ccx, ccy, s=70, facecolors='none', edgecolors=CURRENT_COLOR,
               linewidths=1.1, zorder=7)

    sx, sy = vertex(*START)
    gx, gy = vertex(*GOAL)
    ax.scatter(sx, sy, marker='s', s=22, color='black', zorder=8)
    ax.scatter(gx, gy, marker='x', s=40, color='darkorange', linewidths=1.8, zorder=8)

    pad = 0.15 * RESOLUTION
    ax.set_xlim(ORIGIN.x - pad, ORIGIN.x + W * RESOLUTION + pad)
    ax.set_ylim(ORIGIN.y - pad, ORIGIN.y + H * RESOLUTION + pad)
    ax.set_aspect('equal')
    ax.set_xticks([ORIGIN.x + k * RESOLUTION for k in range(W + 1)])
    ax.set_yticks([ORIGIN.y + k * RESOLUTION for k in range(H + 1)])
    ax.tick_params(labelsize=6, length=2, pad=1)
    for spine in ax.spines.values():
        spine.set_visible(False)


path, events = run_astar()
steps = build_steps(events)

n = len(steps)
n_rows = int(np.ceil(n / N_COLS))
fig, axes = plt.subplots(n_rows, N_COLS, figsize=(6.3, 2.15 * n_rows + 0.5))
axes = np.atleast_2d(axes)

for i, ax in enumerate(axes.flat):
    if i >= n:
        ax.axis('off')
        continue
    last = i == n - 1
    draw(ax, steps[i], path if last else None)
    ax.set_title(f'({chr(ord("a") + i)})', fontsize=8, pad=2)
    r, c = divmod(i, N_COLS)
    bottom = r == n_rows - 1 or i + N_COLS >= n
    ax.tick_params(labelbottom=bottom, bottom=bottom, labelleft=c == 0, left=c == 0)

handles = [
    Patch(facecolor=OBST_COLOR, edgecolor='none', label='Obstáculo'),
    Patch(facecolor=COLOR_OPEN, edgecolor='0.55', linewidth=0.5,
          label=r'Conjunto aberto $\mathcal{A}$'),
    Patch(facecolor=COLOR_CLOSED, edgecolor='0.55', linewidth=0.5,
          label=r'Conjunto fechado $\mathcal{F}$'),
    Line2D([], [], linestyle='none', marker='o', markersize=7, markerfacecolor='none',
           markeredgecolor=CURRENT_COLOR, markeredgewidth=1.1, label='Nó atual'),
    Line2D([], [], color='black', linewidth=0.6, marker='>', markersize=3,
           label='Ligação ao nó pai'),
    Line2D([], [], color=PATH_COLOR, linewidth=2.4, label='Caminho A*'),
    Line2D([], [], linestyle='none', marker='s', color='black', markersize=5,
           label='Início'),
    Line2D([], [], linestyle='none', marker='x', color='darkorange', markersize=6,
           markeredgewidth=1.8, label='Objetivo'),
]
fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=7, frameon=False,
           bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.4)

cost = path[-1].g
print(f'Expansoes: {n - 1} | caminho: {[(p.x, p.y) for p in path]} | custo g = {cost:.3f}')

out_file = OUT / 'astar_vertices'
plt.savefig(out_file.with_suffix('.png'), bbox_inches='tight', dpi=200)
plt.savefig(out_file.with_suffix('.eps'), bbox_inches='tight')

print(f'Saved: {out_file}.png / .eps')
plt.show()
