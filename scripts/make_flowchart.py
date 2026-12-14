"""보고서용 전체 분석 순서도를 그린다 (matplotlib만 사용).

표준 순서도 기호: 타원 = 시작/끝, 평행사변형 = 데이터 입력, 사각형 = 처리, 마름모 = 판단, 작은 원 = 연결자(A).

사용법:
    python3 scripts/make_flowchart.py
결과: outputs/figures/순서도.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Ellipse, Circle
import baseline_model as b

OUT = b.ROOT / "outputs/figures"
FILL = {"data": "#DCE9F5", "proc": "#FFFFFF", "dec": "#FFF2CC", "end": "#E2EFDA", "con": "#FFFFFF"}
NEW = "#FCE4D6"
W = 4.2                                  # 상자 너비
HH = {"proc": 0.32, "data": 0.32, "dec": 0.55, "end": 0.24, "con": 0.2}   # 반높이


def draw(ax, x, y, kind, text, new=False):
    fc = NEW if new else FILL[kind]
    h = HH[kind]
    if kind == "end":
        ax.add_patch(Ellipse((x, y), 1.8, 2 * h, fc=fc, ec="k", lw=1.1))
    elif kind == "con":
        ax.add_patch(Circle((x, y), h, fc=fc, ec="k", lw=1.1))
    elif kind == "data":
        d = 0.18
        ax.add_patch(Polygon([(x - W / 2 + d, y + h), (x + W / 2 + d, y + h), (x + W / 2 - d, y - h), (x - W / 2 - d, y - h)],
                             fc=fc, ec="k", lw=1.1))
    elif kind == "dec":
        ax.add_patch(Polygon([(x, y + h), (x + W / 2, y), (x, y - h), (x - W / 2, y)], fc=fc, ec="k", lw=1.1))
    else:
        ax.add_patch(FancyBboxPatch((x - W / 2, y - h), W, 2 * h, boxstyle="round,pad=0.0,rounding_size=0.08", fc=fc, ec="k", lw=1.1))
    ax.text(x, y, text, ha="center", va="center", fontsize=8.4, linespacing=1.3)


def line(ax, pts, arrow=True, color="k"):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys, color=color, lw=1.1)
    if arrow:
        ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", lw=1.1, color=color, shrinkA=0, shrinkB=0))


def column(ax, x, y0, nodes, gap=0.42):
    """노드를 위에서 아래로 쌓고 화살표로 잇는다. 각 노드의 y 좌표를 돌려준다."""
    ys, y = [], y0
    for i, (kind, text, new, label) in enumerate(nodes):
        if i:
            y -= HH[nodes[i - 1][0]] + gap + HH[kind]
            line(ax, [(x, ys[-1] - HH[nodes[i - 1][0]]), (x, y + HH[kind])])
            if label:
                ax.text(x + 0.1, y + HH[kind] + gap / 2, label, fontsize=7.8, color="#C00000", va="center")
        draw(ax, x, y, kind, text, new)
        ys.append(y)
    return ys


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b.set_korean_font()
    fig, ax = plt.subplots(figsize=(11, 11.5))
    ax.set_xlim(-0.6, 11.2); ax.set_ylim(0.3, 12.6); ax.axis("off")
    L, R = 2.9, 8.4
    ax.text(L, 12.35, "① 인원 예측", ha="center", fontsize=11.5, weight="bold")
    ax.text(R, 12.35, "② 사후 검증과 통신 모델", ha="center", fontsize=11.5, weight="bold")
    left = [("end", "시작", False, None),
            ("data", "공공데이터 수집\n생활인구 · 문화행사 · 집계구 경계 · 시간별 날씨", False, None),
            ("proc", "여의동 68개 집계구 추출 → 5개 구역 + 여의동 전체\n구역 × 1시간 표 만들기 (33,864행)", False, None),
            ("proc", "평소 표본: 토·일·공휴일 중 행사일 제외\n달력(시각·요일·공휴일·계절) + 날씨 결합", False, None),
            ("dec", "평소 모델 6가지 비교\n시계열 교차검증 MAPE가\n가장 작은 모델은?", False, None),
            ("proc", "그래디언트 부스팅 채택\n(6구역 평균 MAPE 14.2%)", False, "선택"),
            ("proc", "과거 축제 4회: 축제 증가분 = 실제 - 평소\n비 온 해(2018)로 날씨 보정 계수", False, None),
            ("proc", "예측 인원 = 평소 + 증가분 × 보정 계수\n(맑은 날 / 오전 비 후 갬)", False, None),
            ("dec", "4회를 하나씩 빼고 검증\n피크 오차 ±10% 이내,\n피크 시각 일치?", False, None),
            ("con", "A", False, "예")]
    ly = column(ax, L, 11.85, left)
    # 되돌아가는 고리: 모델 비교 중 특정 구간 오차 → 행사 누락 발견 → 표본 다시 만들기
    xl = L - W / 2 - 0.35
    line(ax, [(L - W / 2, ly[4]), (xl, ly[4]), (xl, ly[3]), (L - W / 2, ly[3])], color="#C00000")
    ax.text(xl - 0.08, (ly[3] + ly[4]) / 2, "한 구간만 오차가 튐\n→ 집회·행사 7건\n달력에 추가", fontsize=7.4,
            color="#C00000", ha="right", va="center")
    line(ax, [(L - W / 2, ly[8]), (xl, ly[8]), (xl, ly[6]), (L - W / 2, ly[6])], color="#C00000")
    ax.text(xl - 0.08, (ly[6] + ly[8]) / 2, "아니오\n→ 증가분 틀\n다시 점검", fontsize=7.4, color="#C00000", ha="right", va="center")

    right = [("con", "A", False, None),
             ("proc", "2026-09-05 예측 (행사 전, 평년 날씨)", False, None),
             ("data", "새 자료(250m 격자 기반 행정동 생활인구)\n6~7월 겹치는 기간으로 두 자료 환산", True, None),
             ("dec", "예측이 실제와\n맞는가?", True, None),
             ("proc", "오차 원인 분석: 불꽃쇼 시작 19:20 → 20:00\n증가분 1시간 늦춘 시나리오 추가", True, "아니오 (시각 어긋남)"),
             ("proc", "통신 모델: 맡을 인원 =\n증가분 × 점유율 × 동시접속률 × (1-흡수율)", True, None),
             ("proc", "N = min(접속 수, 하향, 상향 한계)\n필요 대수 = max(올림(인원÷N), 올림(면적÷πr²))", True, None),
             ("proc", "구역별 하루 가동 계획 (3가지 시나리오)", True, None),
             ("proc", "민감도 · 차량 부족 시 배분 · 주파수 전략 비교", True, None),
             ("end", "끝", False, None)]
    ry = column(ax, R, 11.85, right)
    ax.add_patch(FancyBboxPatch((8.9 - 1.25, 0.42), 2.5, 0.34, boxstyle="round,pad=0.02", fc=NEW, ec="none"))
    ax.text(8.9, 0.59, "주황: 사후 검증 · 통신 모델 단계", fontsize=8, ha="center", va="center")
    fig.savefig(OUT / "순서도.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    print("저장:", OUT / "순서도.png")


if __name__ == "__main__":
    main()
