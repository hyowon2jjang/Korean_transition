import os
import re
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import networkx as nx
import numpy as np

# 1. 한글 폰트 설정
def get_korean_font_name():
    font_paths = [
        "C:/Windows/Fonts/malgun.ttf",
        "/mnt/c/Windows/Fonts/malgun.ttf",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    ]
    for path in font_paths:
        if os.path.exists(path):
            fm.fontManager.addfont(path)
            font_name = fm.FontProperties(fname=path).get_name()
            plt.rcParams['font.family'] = font_name
            plt.rcParams['axes.unicode_minus'] = False
            return font_name
    raise FileNotFoundError("한글 TTF 폰트를 찾을 수 없습니다.")

FONT_NAME = get_korean_font_name()


SAMPLE_CORPUS = """
데이터 과학과 수학적 모델링은 현대 사회의 복잡한 문제를 해결하는 핵심 도구입니다.
자연어 처리에서 음절 단위의 전이 확률을 계산하면 언어의 구조적 패턴과 수렴 현상을 발견할 수 있습니다.
한국어는 교착어이기 때문에 어간 뒤에 다양한 조사와 어미가 결합합니다.
예를 들어 합니다, 됩니다, 있습니다, 없습니다 같은 종결어미는 매우 높은 전이 확률을 보입니다.
또한 우리는 데이터를 분석하고 시각화하며 새로운 인사이트를 도출합니다.
수학적 그래프 이론에서 모든 노드가 단 하나의 진출 간선을 가지면 반드시 순환 루프로 수렴합니다.
이러한 현상은 마르코프 연쇄와 정보이론의 엔트로피 개념과도 깊이 연결되어 있습니다.
실제 말뭉치 데이터가 커질수록 자주 쓰이는 음절과 그 뒤를 잇는 후속 글자의 확률 분포가 명확해집니다.
프로그래밍을 통해 텍스트를 전처리하고 조건부 확률 행렬을 구축해 봅시다.
"""

HANGUL_RUN = re.compile(r'[가-힣]+')
TEXT_EXTENSIONS = {'.txt', '.text', '.md', '.csv', '.tsv', '.json', '.jsonl'}


def iter_corpus_lines(paths):
    """
    파일/폴더 경로 목록에서 텍스트를 한 줄씩 흘려보낸다(스트리밍).
    파일 전체를 메모리에 올리지 않으므로 수 GB 말뭉치도 처리할 수 있다.
    """
    for path in paths:
        if os.path.isdir(path):
            files = sorted(
                os.path.join(root, name)
                for root, _, names in os.walk(path)
                for name in names
                if os.path.splitext(name)[1].lower() in TEXT_EXTENSIONS
            )
        else:
            files = [path]
        for file_path in files:
            with open(file_path, encoding='utf-8', errors='ignore') as f:
                yield from f


def extract_syllable_transitions(lines, progress_every=1_000_000):
    """
    lines: 문자열 하나 또는 줄 단위 이터러블.
    한글 음절이 연속된 구간 안에서만 바이그램을 센다(공백·문장부호·숫자·영문에서 끊김).
    """
    if isinstance(lines, str):
        lines = lines.splitlines()

    bigram_counts = Counter()
    syllable_counts = Counter()

    for line_no, line in enumerate(lines, 1):
        for run in HANGUL_RUN.findall(line):
            syllable_counts.update(run)
            if len(run) > 1:
                bigram_counts.update(zip(run, run[1:]))
        if progress_every and line_no % progress_every == 0:
            print(f"  {line_no:,}줄 처리 / 음절 {sum(syllable_counts.values()):,}개", flush=True)

    grouped = defaultdict(dict)
    for (curr_s, next_s), count in bigram_counts.items():
        grouped[curr_s][next_s] = count

    trans_probs = {}
    for curr_s, next_counter in grouped.items():
        total = sum(next_counter.values())
        trans_probs[curr_s] = {
            next_s: count / total for next_s, count in next_counter.items()
        }
    return syllable_counts, trans_probs


def enforce_min_distance(pos, min_dist, fixed=(), edges=(), max_iter=300):
    """min_dist보다 가까운 노드 쌍을 서로 밀어내 최소 간격을 보장한다."""
    nodes = list(pos)
    edges = list(edges)
    edge_clearance = min_dist * 0.45
    fixed = set(fixed)
    rng = np.random.default_rng(42)
    for _ in range(max_iter):
        moved = False
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                delta = pos[a] - pos[b]
                dist = float(np.hypot(*delta))
                if dist >= min_dist:
                    continue
                if a in fixed and b in fixed:
                    continue
                if dist < 1e-9:
                    ang = rng.uniform(0, 2 * np.pi)
                    delta, dist = np.array([np.cos(ang), np.sin(ang)]), 1.0
                push = delta / dist * (min_dist - dist) * 1.02
                if a in fixed:
                    pos[b] = pos[b] - push
                elif b in fixed:
                    pos[a] = pos[a] + push
                else:
                    pos[a] = pos[a] + push / 2
                    pos[b] = pos[b] - push / 2
                moved = True

        # 간선이 다른 글자 위를 지나가지 않도록, 간선에 너무 가까운 노드를 옆으로 밀어낸다
        for u, v in edges:
            if u == v:
                continue
            seg = pos[v] - pos[u]
            seg_len2 = float(seg @ seg)
            if seg_len2 < 1e-12:
                continue
            for w in nodes:
                if w == u or w == v or w in fixed:
                    continue
                t = float((pos[w] - pos[u]) @ seg) / seg_len2
                if not 0.0 < t < 1.0:
                    continue
                delta = pos[w] - (pos[u] + t * seg)
                dist = float(np.hypot(*delta))
                if dist >= edge_clearance:
                    continue
                if dist < 1e-9:
                    delta, dist = np.array([-seg[1], seg[0]]) / np.sqrt(seg_len2), 1.0
                pos[w] = pos[w] + delta / dist * (edge_clearance - dist) * 1.02
                moved = True

        if not moved:
            break

    # 간선 피하기와 간격 벌리기가 서로 밀고 당기다 끝났을 수 있으므로,
    # 마지막에는 글자 사이 최소 간격만 다시 확실히 맞춘다
    if edges:
        return enforce_min_distance(pos, min_dist, fixed=fixed, edges=(), max_iter=max_iter)
    return pos


def tree_stats(roots, children):
    """각 노드 아래에 달린 끝 가지 수(leaves)와 그 아래로 내려가는 단계 수(height)."""
    order = []
    stack = list(roots)
    while stack:
        n = stack.pop()
        order.append(n)
        stack.extend(children.get(n, ()))
    leaves, height = {}, {}
    for n in reversed(order):
        kids = children.get(n, ())
        leaves[n] = sum(leaves[k] for k in kids) if kids else 1
        height[n] = 1 + max(height[k] for k in kids) if kids else 0
    return leaves, height


def layout_spacing(min_dist):
    """(한 단계 바깥으로 나갈 때의 거리, 같은 원 위에서 이웃한 글자 사이의 호 길이)"""
    return min_dist * 1.05, min_dist * 1.0


def ring_geometry(roots, children, leaves, inward, min_dist):
    """고리 위 글자마다의 자리 비중과 고리 반지름. 안쪽으로 보낸 가지는 바깥 자리를 차지하지 않는다."""
    _, slot = layout_spacing(min_dist)
    weight = {}
    for r in roots:
        inner = set(inward.get(r, ()))
        outer_leaves = sum(leaves[k] for k in children.get(r, ()) if k not in inner)
        # 고리 위의 글자는 크게 그려지므로 가지 하나보다 자리를 조금 더 준다
        weight[r] = max(outer_leaves, 1) + 0.6
    total = sum(weight.values())
    ring = max(slot * total / (2 * np.pi), slot * 1.6 / (2 * np.sin(np.pi / len(roots))))
    return weight, total, ring


def level_counts(node, children):
    """node를 1단계로 볼 때, 그 가지의 단계별 글자 수 {단계: 개수}."""
    counts = {}
    frontier, depth = [node], 1
    while frontier:
        counts[depth] = len(frontier)
        frontier = [k for n in frontier for k in children.get(n, ())]
        depth += 1
    return counts


def choose_inward(roots, children, min_dist):
    """
    고리 안쪽 빈 공간으로 보낼 가지를 고른다.
    긴 가지부터 하나씩 안쪽으로 옮겨 보고, 전체 그림이 더 커지지 않으면 받아들인다.
    안쪽 글자들은 고리와 중심이 같은 작은 원들 위에 놓이므로, 원마다 글자가 다 들어갈
    만큼 고리가 커야 한다. 반환값: ({고리 글자: [안쪽 가지들]}, 고리 반지름)
    """
    step, slot = layout_spacing(min_dist)
    leaves, height = tree_stats(roots, children)
    inward = {r: [] for r in roots}

    def measure():
        _, _, ring = ring_geometry(roots, children, leaves, inward, min_dist)
        per_level = Counter()
        for r in roots:
            for k in inward[r]:
                per_level.update(level_counts(k, children))
        for depth, count in per_level.items():
            ring = max(ring, depth * step + max(count * slot * 1.1 / (2 * np.pi), 0.6 * step))
        outer_depth = max((height[k] + 1 for r in roots for k in children.get(r, ())
                           if k not in inward[r]), default=0)
        return ring + outer_depth * step, ring

    extent, ring = measure()
    candidates = sorted(((r, k) for r in roots for k in children.get(r, ())),
                        key=lambda rk: (-height[rk[1]], -leaves[rk[1]]))
    for r, k in candidates:
        inward[r].append(k)
        trial_extent, trial_ring = measure()
        if trial_extent <= extent + 1e-9:
            extent, ring = trial_extent, trial_ring
        else:
            inward[r].remove(k)
    return inward, ring


def spread_on_circle(angles, min_gap):
    """원 위에 순서대로 놓인 각도들을, 순서는 지키면서 이웃끼리 min_gap 이상 벌어지게 조정."""
    angles = list(angles)
    n = len(angles)
    if n < 2:
        return angles
    for _ in range(500):
        moved = False
        for i in range(n):
            j = (i + 1) % n
            gap = angles[j] - angles[i] + (2 * np.pi if j == 0 else 0.0)
            if gap < min_gap - 1e-9:
                shift = (min_gap - gap) / 2
                angles[i] -= shift
                angles[j] += shift
                moved = True
        if not moved:
            break
    return angles


def radial_tree_layout(roots, children, min_dist, inward=None, ring=None):
    """
    마인드맵식 방사형 배치.
    roots가 하나면 그 글자를 한가운데에 두고, 여러 개(루프)면 순서대로 가운데 고리에 둔다.
    바깥 가지는 자기 몫의 부채꼴 안에서만 뻗으므로 가지끼리 서로 엇갈리지 않는다.
    inward = {고리 글자: [고리 안쪽으로 뻗을 자식들]} 을 주면 그 가지는 고리 안쪽에 그린다.
    반환값: (좌표 dict, 이 덩어리의 반지름)
    """
    step, slot = layout_spacing(min_dist)
    inward = inward or {}
    leaves, _ = tree_stats(roots, children)
    pos = {}
    root_angle = {}

    # pending 항목: (노드, 부채꼴 시작각, 끝각, 깊이, 배치할 자식들)
    if len(roots) == 1:
        root = roots[0]
        pos[root] = np.array([0.0, 0.0])
        first_radius = max(step, slot * leaves[root] / (2 * np.pi))
        radius_of = lambda depth: first_radius + (depth - 1) * step
        pending = [(root, 0.0, 2 * np.pi, 0, list(children.get(root, ())))]
    else:
        weight, total, needed = ring_geometry(roots, children, leaves, inward, min_dist)
        ring = max(ring or 0.0, needed)
        radius_of = lambda depth: ring + depth * step
        pending = []
        angle = np.pi / 2
        for r in roots:
            width = 2 * np.pi * weight[r] / total
            root_angle[r] = angle + width / 2
            pos[r] = ring * np.array([np.cos(root_angle[r]), np.sin(root_angle[r])])
            inner = set(inward.get(r, ()))
            pending.append((r, angle, angle + width, 0,
                            [k for k in children.get(r, ()) if k not in inner]))
            angle += width

    # 바깥쪽 가지
    while pending:
        node, a0, a1, depth, kids = pending.pop()
        if not kids:
            continue
        span = sum(leaves[k] for k in kids)
        r = radius_of(depth + 1)
        # 가지가 부모 방향에서 너무 넓게 벌어지지 않게 한다
        # (긴 외줄 끝에서 갈라질 때 가지가 반대편까지 날아가는 것을 막는다)
        if depth > 0 or len(roots) > 1:
            limit = span * slot * 2.0 / r
            if a1 - a0 > limit:
                mid = (a0 + a1) / 2
                a0, a1 = mid - limit / 2, mid + limit / 2
        angle = a0
        for k in kids:
            width = (a1 - a0) * leaves[k] / span
            mid = angle + width / 2
            pos[k] = r * np.array([np.cos(mid), np.sin(mid)])
            pending.append((k, angle, angle + width, depth + 1, list(children.get(k, ()))))
            angle += width

    # 안쪽 가지: 단계마다 고리 안의 작은 원 위에, 부모와 같은 방향 근처에 놓는다
    current = [(r, root_angle[r], list(inward.get(r, ()))) for r in roots] if len(roots) > 1 else []
    depth = 1
    while True:
        radius = (ring or 0.0) - depth * step
        placed = []
        for node, parent_angle, kids in current:
            gap = slot / max(radius, 1e-6)
            for i, k in enumerate(kids):
                placed.append((k, parent_angle + (i - (len(kids) - 1) / 2) * gap))
        if not placed:
            break
        angles = spread_on_circle([a for _, a in placed], slot / max(radius, 1e-6))
        current = []
        for (k, _), a in zip(placed, angles):
            pos[k] = radius * np.array([np.cos(a), np.sin(a)])
            current.append((k, a, list(children.get(k, ()))))
        depth += 1

    pos = enforce_min_distance(pos, min_dist, fixed=roots)
    radius = max(float(np.hypot(*p)) for p in pos.values()) + min_dist / 2
    return pos, radius


def pack_components(layouts, gap):
    """
    서로 연결되지 않은 덩어리들을 겹치지 않게 놓는다.
    가장 큰 덩어리를 왼쪽에 두고, 나머지는 그 오른쪽에 위에서 아래로 쌓는다.
    (한 줄이 큰 덩어리 높이를 넘으면 다음 줄로 넘어간다)
    """
    def bounds(sub_pos):
        pts = np.array(list(sub_pos.values()))
        return pts.min(axis=0), pts.max(axis=0)

    layouts = sorted(layouts, key=lambda item: -item[1])
    pos = dict(layouts[0][0])
    (_, main_bottom), (main_right, main_top) = bounds(pos)

    column_left = main_right + gap * 2
    column_width = 0.0
    y = main_top
    for sub_pos, _ in layouts[1:]:
        low, high = bounds(sub_pos)
        width, height = high - low
        if y - height < main_bottom and column_width > 0:
            column_left += column_width + gap * 2
            column_width = 0.0
            y = main_top
        shift = np.array([column_left - low[0], y - high[1]])
        for n, p in sub_pos.items():
            pos[n] = p + shift
        y -= height + gap * 2
        column_width = max(column_width, width)
    return pos


def mindmap_layout_functional(G, min_dist, rank):
    """
    버전 1용: 모든 글자가 나가는 화살표를 하나만 갖는 그래프.
    덩어리마다 수렴 루프를 가운데 고리에 두고, 그 루프로 흘러드는 글자들을
    고리 바깥과 (자리가 되면) 고리 안쪽으로 펼친다.
    """
    layouts = []
    for comp in nx.weakly_connected_components(G):
        sub = G.subgraph(comp)
        cycles = sorted(nx.simple_cycles(sub), key=lambda c: (-len(c), min(rank(n) for n in c)))
        if cycles:
            roots = list(cycles[0])
            # 그림에서 화살표가 시계 반대 방향으로 돌도록, 가장 흔한 글자부터 시작
            start = min(range(len(roots)), key=lambda i: rank(roots[i]))
            roots = roots[start:] + roots[:start]
        else:
            roots = sorted((n for n in comp if sub.out_degree(n) == 0), key=rank)[:1] \
                or sorted(comp, key=rank)[:1]
        root_set = set(roots)

        children = {}
        seen = set(roots)
        queue = list(roots)
        while queue:
            node = queue.pop(0)
            kids = sorted((p for p in sub.predecessors(node) if p not in seen and p not in root_set),
                          key=rank)
            seen.update(kids)
            children[node] = kids
            queue.extend(kids)
        inward, ring = choose_inward(roots, children, min_dist) if len(roots) > 1 else (None, None)
        layouts.append(radial_tree_layout(roots, children, min_dist, inward, ring))
    return pack_components(layouts, gap=min_dist)


def edge_curve(p, q, rad, samples=11):
    """matplotlib의 arc3 화살표가 실제로 지나가는 곡선 위의 점들 (양 끝 글자 근처는 제외)."""
    d = q - p
    ctrl = (p + q) / 2 + rad * np.array([d[1], -d[0]])
    t = np.linspace(0.1, 0.9, samples)[:, None]
    return (1 - t) ** 2 * p + 2 * (1 - t) * t * ctrl + t ** 2 * q


def _cross2(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def curves_cross(a, b):
    """두 곡선(점열)이 서로 교차하는지."""
    if (a.max(axis=0) < b.min(axis=0)).any() or (b.max(axis=0) < a.min(axis=0)).any():
        return False
    p1, p2 = a[:-1, None], a[1:, None]
    q1, q2 = b[None, :-1], b[None, 1:]
    d1, d2 = _cross2(p2 - p1, q1 - p1), _cross2(p2 - p1, q2 - p1)
    d3, d4 = _cross2(q2 - q1, p1 - q1), _cross2(q2 - q1, p2 - q1)
    return bool(np.any((d1 * d2 < 0) & (d3 * d4 < 0)))


def clutter_cost(pos, edge_rads, clearance):
    """
    그림이 얼마나 겹쳐 보이는지 점수로 센다 (낮을수록 좋음).
    화살표끼리 교차 1점, 화살표가 다른 글자 위나 바로 옆을 지나가면 2점.
    """
    nodes = list(pos)
    points = np.array([pos[n] for n in nodes])
    index = {n: i for i, n in enumerate(nodes)}
    curves = [(u, v, edge_curve(pos[u], pos[v], rad)) for (u, v), rad in edge_rads.items()]

    cost = 0
    for i, (u1, v1, c1) in enumerate(curves):
        for u2, v2, c2 in curves[i + 1:]:
            if u1 in (u2, v2) or v1 in (u2, v2):
                continue
            if curves_cross(c1, c2):
                cost += 1
        dist = np.sqrt(((points[:, None, :] - c1[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        dist[index[u1]] = dist[index[v1]] = np.inf
        cost += 2 * int((dist < clearance).sum())
    return cost


def default_edge_rads(sub, pos, tree_edges, root):
    """가지에 해당하는 연결은 곧게, 서로 마주 보는 한 쌍은 살짝, 나머지는 바깥쪽으로 휘게."""
    rads = {}
    for u, v in sub.edges():
        if u == v:
            continue
        if sub.has_edge(v, u):
            rads[(u, v)] = 0.22
        elif (u, v) in tree_edges:
            rads[(u, v)] = 0.0
        else:
            dx, dy = pos[v] - pos[u]
            outward = (pos[u] + pos[v]) / 2 - pos[root]
            rads[(u, v)] = 0.35 if (dy * outward[0] - dx * outward[1]) >= 0 else -0.35
    return rads


def untangled_hub_layout(sub, root, min_dist, rank):
    """
    root를 한가운데에 둔 마인드맵 배치를 만든 뒤, 겹침 점수가 줄어드는 방향으로
    가지 순서와 곡선 방향을 바꿔 본다.
    반환값: (좌표 dict, 반지름, {간선: 휘는 정도}, 겹침 점수)
    """
    clearance = min_dist * 0.45

    def strength(a, b):
        return max(sub[a][b]['weight'] if sub.has_edge(a, b) else 0.0,
                   sub[b][a]['weight'] if sub.has_edge(b, a) else 0.0)

    children, tree_edges = {}, set()
    seen, queue = {root}, [root]
    while queue:
        node = queue.pop(0)
        neighbors = (set(sub.predecessors(node)) | set(sub.successors(node))) - seen
        kids = sorted(neighbors, key=lambda k: (-strength(node, k), rank(k)))
        seen.update(kids)
        children[node] = kids
        queue.extend(kids)
        for k in kids:
            tree_edges.update([(node, k), (k, node)])

    def evaluate():
        pos, radius = radial_tree_layout([root], children, min_dist)
        rads = default_edge_rads(sub, pos, tree_edges, root)
        return clutter_cost(pos, rads, clearance), pos, radius, rads

    best, pos, radius, rads = evaluate()

    # 1) 가지 순서 바꾸기: 한 부모 아래 두 가지의 자리를 맞바꿔 겹침이 줄면 채택
    for _ in range(3):
        if best == 0:
            break
        improved = False
        for kids in children.values():
            for i in range(len(kids)):
                for j in range(i + 1, len(kids)):
                    kids[i], kids[j] = kids[j], kids[i]
                    trial = evaluate()
                    if trial[0] < best:
                        best, pos, radius, rads = trial
                        improved = True
                    else:
                        kids[i], kids[j] = kids[j], kids[i]
        if not improved:
            break

    # 2) 가지가 아닌 연결의 곡선 방향·정도 고르기
    for edge in [e for e in rads if e not in tree_edges and not sub.has_edge(e[1], e[0])]:
        if best == 0:
            break
        for rad in (0.35, -0.35, 0.2, -0.2, 0.5, -0.5):
            if rad == rads[edge]:
                continue
            previous = rads[edge]
            rads[edge] = rad
            trial = clutter_cost(pos, rads, clearance)
            if trial < best:
                best = trial
            else:
                rads[edge] = previous
    return pos, radius, rads, best


def mindmap_layout_hub(G, min_dist, rank):
    """
    버전 2용: 덩어리마다 화살표를 많이 받는 글자를 한가운데에 두고,
    확률이 높은 연결부터 가지로 삼아 바깥으로 펼친다. 가지에 못 든 연결은 곡선 화살표로만 그린다.
    가운데 글자는 화살표를 많이 받는 상위 몇 개 중에서 겹침이 가장 적게 나오는 것을 고른다.
    반환값: (좌표 dict, {간선: 휘는 정도})
    """
    layouts = []
    edge_rads = {}
    for comp in nx.weakly_connected_components(G):
        sub = G.subgraph(comp)
        candidates = sorted(comp, key=lambda n: (-sub.in_degree(n), rank(n)))[:3]
        best = None
        for root in candidates:
            result = untangled_hub_layout(sub, root, min_dist, rank)
            if best is None or result[3] < best[3]:
                best = result
            if best[3] == 0:
                break
        pos, radius, rads, _ = best
        layouts.append((pos, radius))
        edge_rads.update(rads)
    return pack_components(layouts, gap=min_dist), edge_rads


ASPECT = 16 / 9


def rotate_to_fit(pos, aspect=ASPECT):
    """
    배치 전체를 돌려서 가로:세로 = aspect 화면에 가장 크게 들어가는 각도를 고른다.
    회전은 글자 사이 간격과 화살표 모양을 바꾸지 않으므로 겹침이 새로 생기지 않는다.
    """
    nodes = list(pos)
    pts = np.array([pos[n] for n in nodes])
    pts = pts - pts.mean(axis=0)
    best = None
    for deg in range(0, 180, 3):
        t = np.radians(deg)
        rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        q = pts @ rot.T
        w, h = q.max(axis=0) - q.min(axis=0)
        need = max(w, h * aspect)          # 16:9 화면에 넣으려면 필요한 가로 길이
        if best is None or need < best[0] - 1e-9:
            best = (need, q)
    return {n: best[1][i] for i, n in enumerate(nodes)}


def _relax_into_box(P, edges, rest, fixed_mask, lo, hi, min_dist, iters=500):
    """
    글자들을 상자(lo~hi) 안으로 끌어들이면서
    화살표 길이는 원래대로, 글자 사이와 글자-화살표 사이 간격은 유지하도록 조금씩 움직인다.
    상자 밖으로 삐져나온 긴 가지는 벽을 따라 구부러지며 안으로 접힌다.
    """
    P = P.copy()
    free = ~fixed_mask
    eu, ev = edges[:, 0], edges[:, 1]
    n = len(P)
    clearance = min_dist * 0.5
    for _ in range(iters):
        move = np.zeros_like(P)

        # 화살표 길이 유지 (용수철)
        d = P[ev] - P[eu]
        length = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
        corr = ((length - rest) / length)[:, None] * d * 0.5
        np.add.at(move, eu, corr)
        np.add.at(move, ev, -corr)

        # 글자끼리 최소 간격
        diff = P[:, None, :] - P[None, :, :]
        dist = np.hypot(diff[..., 0], diff[..., 1]) + np.eye(n) * 1e9
        push = np.clip(min_dist * 1.05 - dist, 0, None) / np.maximum(dist, 1e-9)
        move += (diff * push[..., None]).sum(axis=1) * 0.5

        # 글자가 남의 화살표 위에 놓이지 않게
        A, B = P[eu], P[ev]
        AB = B - A
        t = np.clip(((P[:, None, :] - A[None]) * AB[None]).sum(-1)
                    / np.maximum((AB * AB).sum(-1), 1e-12)[None], 0, 1)
        closest = A[None] + t[..., None] * AB[None]
        away = P[:, None, :] - closest
        gap = np.hypot(away[..., 0], away[..., 1])
        own = (np.arange(n)[:, None] == eu[None]) | (np.arange(n)[:, None] == ev[None])
        strength = np.where(own, 0.0, np.clip(clearance - gap, 0, None) / np.maximum(gap, 1e-9))
        move += (away * strength[..., None]).sum(axis=1) * 0.5

        P[free] += move[free]
        P[free] = np.clip(P[free], lo, hi)
    return P


def squash_to_aspect(pos, edge_rads, min_dist, fixed=(), aspect=None):
    """
    일직선으로 길게 뻗은 가지를 구부려서, 그림이 가로:세로 = aspect 화면을 더 꽉 채우게 한다.
    목표 상자를 조금씩 줄여 가며 다시 배치해 보고, 글자 간격이 유지되고
    겹침(화살표 교차·글자 위를 지나는 화살표)이 원래보다 늘지 않는 가장 작은 상자를 고른다.
    """
    aspect = aspect or ASPECT
    nodes = list(pos)
    index = {n: i for i, n in enumerate(nodes)}
    P0 = np.array([pos[n] for n in nodes], dtype=float)
    edge_list = [(u, v) for (u, v) in edge_rads if u != v]
    if not edge_list:
        return pos
    edges = np.array([(index[u], index[v]) for u, v in edge_list])
    rest = np.hypot(*(P0[edges[:, 1]] - P0[edges[:, 0]]).T)
    fixed_mask = np.array([n in set(fixed) for n in nodes])
    clearance = min_dist * 0.45
    base_cost = clutter_cost(pos, edge_rads, clearance)

    def need(P):
        w, h = P.max(axis=0) - P.min(axis=0)
        return max(w, h * aspect)

    best_P, best_need = P0, need(P0)
    for factor in (0.94, 0.88, 0.82, 0.77, 0.72, 0.68, 0.64, 0.6):
        W = need(P0) * factor
        H = W / aspect
        # 상자 위치: 고정 글자(루프)가 다 들어가는 범위 안에서, 지금 그림의 가운데에 가장 가깝게
        mid = (best_P.min(axis=0) + best_P.max(axis=0)) / 2
        half = np.array([W, H]) / 2
        if fixed_mask.any():
            f_lo, f_hi = best_P[fixed_mask].min(axis=0), best_P[fixed_mask].max(axis=0)
            if ((f_hi - f_lo) > 2 * half - min_dist).any():
                break
            mid = np.clip(mid, f_hi - half + min_dist / 2, f_lo + half - min_dist / 2)
        lo, hi = mid - half + min_dist / 2, mid + half - min_dist / 2

        P = _relax_into_box(best_P, edges, rest, fixed_mask, lo, hi, min_dist)
        trial = {n: P[i] for i, n in enumerate(nodes)}
        trial = enforce_min_distance(trial, min_dist, fixed=fixed)
        P = np.array([trial[n] for n in nodes])
        if need(P) > W * 1.03:
            continue
        if clutter_cost(trial, edge_rads, clearance) > base_cost:
            continue
        best_P, best_need = P, need(P)
    return {n: best_P[i] for i, n in enumerate(nodes)}


def _component_points(pos, nodes, edge_rads):
    """덩어리 하나가 그림에서 차지하는 점들: 글자 위치 + 화살표 곡선 위의 점들."""
    pts = [np.asarray(pos[n], dtype=float) for n in nodes]
    node_set = set(nodes)
    for (u, v), rad in edge_rads.items():
        if u in node_set and u != v:
            pts.extend(edge_curve(np.asarray(pos[u], float), np.asarray(pos[v], float), rad, samples=9))
    return np.array(pts)


def repack_into_gaps(G, pos, edge_rads, min_dist, aspect=None):
    """
    서로 연결되지 않은 덩어리들을 16:9 화면에 빈틈을 채우듯 다시 놓는다.
    가장 큰 덩어리는 화면에 가장 크게 들어가는 각도로 돌리고,
    나머지는 (90도 단위로 돌려 보며) 이미 놓인 글자·화살표와 부딪히지 않으면서
    전체 그림이 가장 작게 유지되는 빈자리에 하나씩 끼워 넣는다.
    """
    aspect = aspect or ASPECT
    comps = sorted((list(c) for c in nx.weakly_connected_components(G)), key=len, reverse=True)
    main = rotate_to_fit({n: pos[n] for n in comps[0]}, aspect)
    if len(comps) == 1:
        return main

    placed = dict(main)
    occupied = _component_points(placed, comps[0], edge_rads)
    clearance = min_dist * 1.2

    def need(points):
        w, h = points.max(axis=0) - points.min(axis=0)
        return max(w, h * aspect)

    for comp in comps[1:]:
        base = np.array([pos[n] for n in comp], dtype=float)
        base -= base.mean(axis=0)
        best = None
        for quarter in range(4):
            t = quarter * np.pi / 2
            rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            local = {n: base[i] @ rot.T for i, n in enumerate(comp)}
            shape = _component_points(local, comp, edge_rads)
            lo, hi = occupied.min(axis=0), occupied.max(axis=0)
            s_lo, s_hi = shape.min(axis=0), shape.max(axis=0)
            step = min_dist * 0.5
            xs = np.arange(lo[0] - s_hi[0] - clearance, hi[0] - s_lo[0] + clearance + step, step)
            ys = np.arange(lo[1] - s_hi[1] - clearance, hi[1] - s_lo[1] + clearance + step, step)
            for x in xs:
                for y in ys:
                    shift = np.array([x, y])
                    moved = shape + shift
                    union_need = need(np.vstack([occupied, moved]))
                    if best is not None and union_need > best[0] + 1e-9:
                        continue
                    d = np.sqrt(((moved[:, None, :] - occupied[None, :, :]) ** 2).sum(-1)).min()
                    if d < clearance:
                        continue
                    centre_dist = float(np.hypot(*(moved.mean(axis=0) - occupied.mean(axis=0))))
                    key = (union_need, centre_dist)
                    if best is None or key < best[:2]:
                        best = (union_need, centre_dist, local, shift, moved)
        _, _, local, shift, moved = best
        for n in comp:
            placed[n] = local[n] + shift
        occupied = np.vstack([occupied, moved])
    return placed


def make_figure(pos, min_dist, aspect=ASPECT):
    """
    16:9 그림을 만들고 배치 전체가 그 안에 꽉 차게 들어가도록 축 범위를 맞춘다.
    글자 크기는 고정이므로, 글자 사이 최소 간격이 약 0.6인치보다 좁아질 만큼 배치가 크면
    (가로세로 비율은 그대로 둔 채) 그림 자체를 키운다.
    반환값: (fig, ax, 저장용 dpi)
    """
    pts = np.array(list(pos.values()))
    pad = min_dist * 0.6
    low, high = pts.min(axis=0) - pad, pts.max(axis=0) + pad
    center = (low + high) / 2
    dx, dy = high - low

    ax_w, ax_h = 0.97, 0.91               # 그림 안에서 축이 차지하는 비율 (위쪽은 제목 자리)
    inch_per_unit = 0.6 / min_dist
    width = max(16.0, dx * inch_per_unit / ax_w, dy * inch_per_unit / ax_h * aspect)
    height = width / aspect

    fig = plt.figure(figsize=(width, height), facecolor='#FAF8F5')
    ax = fig.add_axes([(1 - ax_w) / 2, 0.015, ax_w, ax_h])
    ax.set_facecolor('#FAF8F5')
    scale = min(ax_w * width / dx, ax_h * height / dy)     # 인치 / 데이터 단위
    half_w, half_h = ax_w * width / scale / 2, ax_h * height / scale / 2
    ax.set_xlim(center[0] - half_w, center[0] + half_w)
    ax.set_ylim(center[1] - half_h, center[1] + half_h)
    ax.set_aspect('equal')
    dpi = int(min(300, 5200 / width))
    return fig, ax, dpi


LABEL_BBOX = dict(boxstyle='round,pad=0.15', facecolor='#FAF8F5', edgecolor='none', alpha=0.85)


def draw_edge_with_label(G, pos, u, v, prob, ax, node_size, rad, font_color, **edge_style):
    """
    간선 하나와 그 확률 라벨을 그린다. 라벨은 휘어진 화살표 곡선 위에 정확히 놓인다.
    자기 자신으로 가는 전이(같은 음절 반복)는 큰 고리 대신 글자 아래 '반복 n%'로 표기한다.
    """
    label = f"{prob * 100:.0f}%"
    if u == v:
        x, y = pos[u]
        ax.annotate(
            f"반복 {label}", (x, y), xytext=(0, -20), textcoords='offset points',
            fontfamily=FONT_NAME, fontsize=8.5, color=font_color,
            ha='center', va='top', zorder=6, bbox=LABEL_BBOX
        )
        return

    style = f'arc3,rad={rad}'
    nx.draw_networkx_edges(
        G, pos, edgelist=[(u, v)], arrowstyle='-|>', node_size=node_size,
        connectionstyle=style, ax=ax, **edge_style
    )
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels={(u, v): label}, connectionstyle=style, node_size=node_size,
        font_family=FONT_NAME, font_size=8.5, font_color=font_color,
        bbox=LABEL_BBOX, ax=ax
    )


# ==============================================================================
# 버전 1: 깔끔한 원본 스타일 최대 확률 수렴 그래프
# ==============================================================================
def build_clean_v1_argmax(syllable_counts, trans_probs, top_n=28, min_dist=0.28, show=True):
    # 빈도순 리스트로 순회해야 실행할 때마다 같은 그림이 나온다 (set은 순서가 매번 바뀜)
    target_syllables = [s for s, _ in syllable_counts.most_common(top_n)]

    G = nx.DiGraph()
    for curr_s in target_syllables:
        if curr_s not in trans_probs:
            continue
        best_next, max_prob = max(trans_probs[curr_s].items(), key=lambda x: (x[1], x[0]))
        G.add_edge(curr_s, best_next, weight=max_prob)

    # 상위 음절 밖으로 나간 경로도 루프에 닿을 때까지 끝까지 따라간다.
    # (여기서 멈추면 경로가 중간에 끊겨 실제 수렴 루프가 그림에 나타나지 않는다)
    for node in [n for n in G.nodes() if G.out_degree(n) == 0]:
        cur = node
        while G.out_degree(cur) == 0 and cur in trans_probs:
            best_next, max_prob = max(trans_probs[cur].items(), key=lambda x: (x[1], x[0]))
            G.add_edge(cur, best_next, weight=max_prob)
            cur = best_next

    # 자기 자신으로 가는 루프(Self-loop)가 있다면 시각화 가독성을 위해 표시
    cycles = list(nx.simple_cycles(G))
    cycle_nodes = {node for cycle in cycles for node in cycle}

    # 가장 큰 루프를 중앙 허브로 지정
    rank = lambda n: (-syllable_counts[n], n)
    pos = mindmap_layout_functional(G, min_dist, rank)
    main_cycle = max(cycles, key=len) if cycles else []
    edge_rads = {}
    for u, v in G.edges():
        is_cycle_edge = (u in cycle_nodes and v in cycle_nodes)
        # 루프는 고리 모양으로 살짝 휘게, 바깥 가지는 곧게
        edge_rads[(u, v)] = 0.25 if G.has_edge(v, u) else (0.08 if is_cycle_edge else 0.0)
    pos = repack_into_gaps(G, pos, edge_rads, min_dist)
    pos = squash_to_aspect(pos, edge_rads, min_dist, fixed=main_cycle)

    fig, ax, dpi = make_figure(pos, min_dist)

    # 원형 도형 대신 투명 노드(텍스트만 깔끔하게 띄우기 위함)
    nx.draw_networkx_nodes(G, pos, node_size=520, node_color='#FAF8F5', alpha=0.0, ax=ax)

    # 화살표 그리기 (노드 텍스트와 겹치지 않도록 margin 설정)
    for u, v, d in G.edges(data=True):
        is_cycle_edge = (u in cycle_nodes and v in cycle_nodes)
        edge_color = '#2E6F40' if is_cycle_edge else '#8C8881'
        rad = edge_rads[(u, v)]

        draw_edge_with_label(
            G, pos, u, v, d['weight'], ax, node_size=520, rad=rad, font_color='#555555',
            edge_color=edge_color,
            width=2.2 if is_cycle_edge else 1.4,
            arrowsize=12,
        )

    # 글자 텍스트 직접 렌더링 (수렴 루프 글자는 크고 녹색으로 강조)
    for node, (x, y) in pos.items():
        is_hub = node in cycle_nodes
        ax.text(
            x, y, node,
            fontfamily=FONT_NAME,
            fontsize=24 if is_hub else 15,
            fontweight='bold' if is_hub else 'normal',
            color='#2E6F40' if is_hub else '#222222',
            ha='center', va='center', zorder=5
        )

    ax.set_title("한글 음절 최대 확률 전이 경로 (녹색 = 최종 수렴 루프)",
                 fontfamily=FONT_NAME, fontsize=17, fontweight='bold', color='#1A1A1A', pad=12)
    ax.axis('off')
    plt.savefig('hangul_clean_v1.png', dpi=dpi, facecolor='#FAF8F5')
    if show:
        plt.show()
    plt.close(fig)


# ==============================================================================
# 버전 2: 깔끔한 원본 스타일 확률 비례 화살표 두께 그래프
# ==============================================================================
def build_clean_v2_weighted(syllable_counts, trans_probs, top_n=22, min_prob=0.20,
                            min_dist=0.28, show=True):
    target_list = [s for s, _ in syllable_counts.most_common(top_n)]
    target_syllables = set(target_list)

    G = nx.DiGraph()
    for curr_s in target_list:
        if curr_s not in trans_probs:
            continue
        for next_s, prob in sorted(trans_probs[curr_s].items(), key=lambda x: (-x[1], x[0])):
            # 상위 노드 간 연결만 남겨 복잡도 대폭 감소
            if next_s in target_syllables and prob >= min_prob:
                G.add_edge(curr_s, next_s, weight=prob)

    # 연결이 아예 없는 고립 노드 제거
    G.remove_nodes_from(list(nx.isolates(G)))

    # 진입 차수(In-degree)가 가장 높은 상위 2개 글자를 중앙 허브로 배치
    top_hubs = {n for n, _ in sorted(G.in_degree(), key=lambda x: x[1], reverse=True)[:2]}
    rank = lambda n: (-syllable_counts[n], n)
    pos, edge_rads = mindmap_layout_hub(G, min_dist, rank)
    pos = repack_into_gaps(G, pos, edge_rads, min_dist)
    pos = squash_to_aspect(pos, edge_rads, min_dist)

    fig, ax, dpi = make_figure(pos, min_dist)

    nx.draw_networkx_nodes(G, pos, node_size=560, node_color='#FAF8F5', alpha=0.0, ax=ax)

    # 확률에 비례해 화살표 두께와 진하기 개별 적용
    for u, v, d in G.edges(data=True):
        prob = d['weight']
        width = 0.8 + (prob ** 1.3) * 5.5
        alpha = min(0.35 + prob * 0.65, 0.95)
        # 가지에 해당하는 연결은 곧게, 가지를 가로지르는 연결은 휘게 그려 구분
        rad = edge_rads.get((u, v), 0.0)

        draw_edge_with_label(
            G, pos, u, v, prob, ax, node_size=560, rad=rad, font_color='#444444',
            edge_color='#4A4843',
            width=width,
            alpha=alpha,
            arrowsize=11 + prob * 7,
        )

    max_cnt = max(syllable_counts.values())
    for node, (x, y) in pos.items():
        ratio = syllable_counts[node] / max_cnt
        fsize = 13 + ratio * 13
        is_hub = node in top_hubs
        ax.text(
            x, y, node,
            fontfamily=FONT_NAME,
            fontsize=fsize,
            fontweight='bold' if is_hub else 'normal',
            color='#1F4E78' if is_hub else '#222222',
            ha='center', va='center', zorder=5
        )

    ax.set_title(f"한글 음절 전이 확률 네트워크 (화살표 두께 = 전이 확률, P ≥ {int(min_prob*100)}%)",
                 fontfamily=FONT_NAME, fontsize=17, fontweight='bold', color='#1A1A1A', pad=12)
    ax.axis('off')
    plt.savefig('hangul_clean_v2.png', dpi=dpi, facecolor='#FAF8F5')
    if show:
        plt.show()
    plt.close(fig)


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="한글 음절 전이 확률 그래프")
    parser.add_argument('paths', nargs='*',
                        help="말뭉치 파일 또는 폴더 (여러 개 가능). 생략하면 test.txt, 없으면 내장 샘플")
    parser.add_argument('--top-n-v1', type=int, default=28, help="버전 1에 표시할 최빈 음절 수")
    parser.add_argument('--top-n-v2', type=int, default=22, help="버전 2에 표시할 최빈 음절 수")
    parser.add_argument('--min-prob', type=float, default=0.20, help="버전 2 간선 최소 전이 확률")
    parser.add_argument('--min-dist', type=float, default=0.28,
                        help="노드 사이 최소 간격 (전체 반지름 1 기준, 키울수록 넓게 퍼짐)")
    parser.add_argument('--no-show', action='store_true', help="창을 띄우지 않고 PNG만 저장")
    parser.add_argument('--cache', metavar='파일',
                        help="집계 결과 저장 파일. 있으면 말뭉치를 다시 읽지 않고 불러오고, 없으면 집계 후 저장")
    return parser.parse_args()


def load_or_count(args):
    import pickle
    if args.cache and os.path.exists(args.cache):
        print(f"집계 캐시 불러옴: {args.cache}")
        with open(args.cache, 'rb') as f:
            return pickle.load(f)

    default_corpus = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test.txt')
    if args.paths:
        source = iter_corpus_lines(args.paths)
        print(f"말뭉치: {', '.join(args.paths)}")
    elif os.path.exists(default_corpus):
        source = iter_corpus_lines([default_corpus])
        print(f"말뭉치: {default_corpus}")
    else:
        source = SAMPLE_CORPUS
        print("말뭉치: 내장 샘플")

    result = extract_syllable_transitions(source)
    if args.cache:
        with open(args.cache, 'wb') as f:
            pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"집계 캐시 저장: {args.cache}")
    return result


if __name__ == '__main__':
    args = parse_args()
    s_counts, t_probs = load_or_count(args)
    print(f"음절 {sum(s_counts.values()):,}개 / 서로 다른 음절 {len(s_counts):,}종")

    show = not args.no_show
    build_clean_v1_argmax(s_counts, t_probs, top_n=args.top_n_v1,
                          min_dist=args.min_dist, show=show)
    build_clean_v2_weighted(s_counts, t_probs, top_n=args.top_n_v2, min_prob=args.min_prob,
                            min_dist=args.min_dist, show=show)