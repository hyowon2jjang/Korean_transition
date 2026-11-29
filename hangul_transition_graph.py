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
                if w == u or w == v:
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
    return pos


def compute_clean_layout(G, center_nodes, min_dist=0.28):
    """
    핵심 루프 노드를 중앙에 고정하고, 나머지 노드를 넓게 펼친 뒤
    노드 간 최소 거리(min_dist)를 확보하는 커스텀 레이아웃
    """
    pos = {}
    center_nodes = [n for n in G.nodes() if n in center_nodes]
    other_nodes = [n for n in G.nodes() if n not in center_nodes]

    # 중앙 루프 배치 (루프가 커져도 이웃 노드 간격이 min_dist 이상이 되도록 반지름 조정)
    if len(center_nodes) == 1:
        pos[center_nodes[0]] = np.array([0.0, 0.0])
    elif len(center_nodes) > 1:
        m = len(center_nodes)
        radius = max(0.22, 1.15 * min_dist / (2 * np.sin(np.pi / m)))
        angles = np.linspace(0, 2 * np.pi, m, endpoint=False)
        for node, ang in zip(center_nodes, angles):
            pos[node] = np.array([radius * np.cos(ang), radius * np.sin(ang)])

    # 외곽 노드 초기 원형 배치
    if other_nodes:
        angles = np.linspace(0, 2 * np.pi, len(other_nodes), endpoint=False)
        for node, ang in zip(other_nodes, angles):
            pos[node] = np.array([1.1 * np.cos(ang), 1.1 * np.sin(ang)])

    # 고정된 중앙 노드를 기준으로 힘 기반 미세 조정 후 최소 간격 강제
    fixed = center_nodes or None
    pos = nx.spring_layout(
        G, pos=pos, fixed=fixed, k=2.6 / np.sqrt(max(len(G.nodes()), 1)),
        iterations=200, seed=42
    )
    # spring_layout 결과의 크기는 그래프마다 제각각이므로 반지름 1로 정규화한 뒤
    # 최소 간격을 적용한다 (min_dist가 항상 전체 폭 대비 같은 비율을 뜻하도록)
    extent = max((float(np.hypot(*p)) for p in pos.values()), default=1.0) or 1.0
    pos = {n: np.asarray(p, dtype=float) / extent for n, p in pos.items()}
    return enforce_min_distance(pos, min_dist, edges=G.edges())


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
        best_next, max_prob = max(trans_probs[curr_s].items(), key=lambda x: x[1])
        G.add_edge(curr_s, best_next, weight=max_prob)

    # 자기 자신으로 가는 루프(Self-loop)가 있다면 시각화 가독성을 위해 표시
    cycles = list(nx.simple_cycles(G))
    cycle_nodes = {node for cycle in cycles for node in cycle}

    # 가장 큰 루프를 중앙 허브로 지정
    main_cycle = max(cycles, key=len) if cycles else set()
    pos = compute_clean_layout(G, set(main_cycle), min_dist=min_dist)

    fig, ax = plt.subplots(figsize=(14, 11), facecolor='#FAF8F5')
    ax.set_facecolor('#FAF8F5')

    # 원형 도형 대신 투명 노드(텍스트만 깔끔하게 띄우기 위함)
    nx.draw_networkx_nodes(G, pos, node_size=1100, node_color='#FAF8F5', alpha=0.0, ax=ax)

    # 화살표 그리기 (노드 텍스트와 겹치지 않도록 margin 설정)
    for u, v, d in G.edges(data=True):
        is_cycle_edge = (u in cycle_nodes and v in cycle_nodes)
        edge_color = '#2E6F40' if is_cycle_edge else '#8C8881'
        rad = 0.25 if G.has_edge(v, u) else 0.08

        draw_edge_with_label(
            G, pos, u, v, d['weight'], ax, node_size=1100, rad=rad, font_color='#555555',
            edge_color=edge_color,
            width=2.2 if is_cycle_edge else 1.4,
            arrowsize=16,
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
                 fontfamily=FONT_NAME, fontsize=17, fontweight='bold', color='#1A1A1A', pad=20)
    ax.margins(0.15)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig('hangul_clean_v1.png', dpi=300, facecolor='#FAF8F5')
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
    pos = compute_clean_layout(G, top_hubs, min_dist=min_dist)

    fig, ax = plt.subplots(figsize=(14, 11), facecolor='#FAF8F5')
    ax.set_facecolor('#FAF8F5')

    nx.draw_networkx_nodes(G, pos, node_size=1200, node_color='#FAF8F5', alpha=0.0, ax=ax)

    # 확률에 비례해 화살표 두께와 진하기 개별 적용
    for u, v, d in G.edges(data=True):
        prob = d['weight']
        width = 0.8 + (prob ** 1.3) * 5.5
        alpha = min(0.35 + prob * 0.65, 0.95)
        rad = 0.22 if G.has_edge(v, u) else 0.08

        draw_edge_with_label(
            G, pos, u, v, prob, ax, node_size=1200, rad=rad, font_color='#444444',
            edge_color='#4A4843',
            width=width,
            alpha=alpha,
            arrowsize=14 + prob * 8,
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
                 fontfamily=FONT_NAME, fontsize=17, fontweight='bold', color='#1A1A1A', pad=20)
    ax.margins(0.15)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig('hangul_clean_v2.png', dpi=300, facecolor='#FAF8F5')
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
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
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

    s_counts, t_probs = extract_syllable_transitions(source)
    print(f"음절 {sum(s_counts.values()):,}개 / 서로 다른 음절 {len(s_counts):,}종")

    show = not args.no_show
    build_clean_v1_argmax(s_counts, t_probs, top_n=args.top_n_v1,
                          min_dist=args.min_dist, show=show)
    build_clean_v2_weighted(s_counts, t_probs, top_n=args.top_n_v2, min_prob=args.min_prob,
                            min_dist=args.min_dist, show=show)