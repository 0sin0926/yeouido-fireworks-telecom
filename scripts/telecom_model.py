"""예측 인원표를 '이동기지국 필요 대수와 하루 가동 계획'으로 바꾼다.

    맡을 인원  = 축제 증가분 × 통신사 점유율 × 동시접속률 × (1 − 기존 증설 흡수율)
    필요 대수  = max( ⌈맡을 인원 ÷ N⌉ , ⌈육지 면적 ÷ (π r²)⌉ )      (가동하는 시간대에만)

- 평소 인원은 기존 기지국이 맡는다고 보고, 축제 때문에 늘어난 사람(증가분)만 이동기지국 몫으로 본다.
- N(차량 1대가 받을 수 있는 동시 사용자 수)은 통신사 내부 자료라 공개되지 않는다. 그래서 장비 구성과
  1인당 사용량 가정으로 '접속 수 / 내려받기 처리량 / 올리기 처리량' 세 한계를 계산하고 가장 작은 값을 N으로 쓴다.
- 차량 1대가 덮는 반경 r 안에 들어가지 않는 땅이 있으면 사람이 적어도 차량이 더 필요하다 → 면적 기준.
- 가동 조건: 예측 인원이 평소의 2배 이상인 시간대. 기존 망은 평소 수준을 기준으로 깔려 있으므로,
  평소만큼 사람이 더 오기 전까지는 기존 망이 감당한다고 가정했다.

모든 값은 가정값이다. 그래서 결과 하나보다 '가정이 바뀌면 대수가 얼마나 흔들리는가'(민감도)를 함께 본다.

먼저 scripts/predict_fireworks.py 2026-09-05 를 돌려 둬야 한다 (예측표를 읽어 쓴다).

사용법:
    python3 scripts/telecom_model.py              # 2026-09-05 예측표 기준
    python3 scripts/telecom_model.py 2026-09-05
결과: outputs/telecom/
"""
import json, math, sys
from dataclasses import dataclass, replace, asdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from sklearn.cluster import KMeans
import baseline_model as b

OUT = b.ROOT / "outputs/telecom"
PRED_DIR = b.ROOT / "outputs/predict"
GEO = b.ROOT / "data/processed/yeouido_jipgyegu.geojson"
WATER = b.ROOT / "data/processed/yeouido_water_20m.json"
ZONES5 = ["공원 동쪽", "진입부", "서여의도", "동남쪽 끝", "업무지구"]
ZONE_CODE = {"공원 동쪽": "1119054030001", "진입부": "1119054030101", "서여의도": "1119054010001",
             "동남쪽 끝": "1119054060003", "업무지구": "1119054030002"}
LAT0 = 37.53
MPL, MPLAT = 111320 * math.cos(math.radians(LAT0)), 110574      # 경도·위도 1도의 길이(m)


# ─────────────────────────── 1. 가정값 ───────────────────────────
@dataclass
class Params:
    # 차량 장비 구성 (3섹터 차량, LTE 20MHz 2개 + 5G 100MHz 1개)
    sectors: int = 3            # 섹터 수 (안테나 방향 3개)
    lte: int = 2                # LTE 20MHz 캐리어 수
    nr: int = 1                 # 5G 100MHz 캐리어 수
    rrc: int = 600              # 셀 하나가 동시에 붙잡을 수 있는 접속 수
    nr_dl: float = 0.74         # 5G 시분할에서 내려받기에 쓰는 시간 비율
    overhead: float = 0.2       # 제어 신호 등으로 쓰이는 몫
    se_lte_dl: float = 1.7      # 주파수 효율 (bit/s/Hz). 혼잡한 야외 기준으로 낮게 잡음
    se_nr_dl: float = 3.0
    se_lte_ul: float = 1.0
    se_nr_ul: float = 1.5
    # 사용자 행동
    active: float = 0.2         # 접속한 사람 중 그 순간 실제로 데이터를 주고받는 비율
    dl_mbps: float = 1.0        # 활성 사용자 1명의 내려받기 (SNS 보기)
    ul_mbps: float = 0.5        # 활성 사용자 1명의 올리기 (사진·영상 업로드, 불꽃축제는 올리기가 많음)
    # 수요 환산
    share: float = 0.4          # 한 통신사의 가입자 점유율 (차량은 자기 회사 가입자만 받음)
    conc: float = 0.6           # 그 시각 휴대폰을 실제로 망에 붙여 쓰는 비율 (동시접속률)
    absorb: float = 0.5         # 기존 기지국 증설·주변 기지국이 흡수하는 비율
    r: float = 300.0            # 차량 1대의 커버 반경 (m)
    use_area: bool = True       # 면적 기준 최소 대수 반영 여부
    on_ratio: float = 2.0       # 가동 조건: 예측 ≥ 평소 × on_ratio


def capacity(p: Params):
    """차량 1대의 수용 인원 N과 병목(어느 한계가 가장 작은지)을 돌려준다."""
    eff = (1 - p.overhead) * p.sectors
    dl = (p.lte * 20 * p.se_lte_dl + p.nr * 100 * p.nr_dl * p.se_nr_dl) * eff          # Mbps
    ul = (p.lte * 20 * p.se_lte_ul + p.nr * 100 * (1 - p.nr_dl) * p.se_nr_ul) * eff
    cells = p.sectors * (p.lte + p.nr)
    lim = {"접속 수": p.rrc * cells, "내려받기 처리량": dl / p.dl_mbps / p.active,
           "올리기 처리량": ul / p.ul_mbps / p.active}
    bott = min(lim, key=lim.get)
    return {"N": int(lim[bott]), "병목": bott, "하향 Mbps": dl, "상향 Mbps": ul, "셀 수": cells, **{f"한계_{k}": v for k, v in lim.items()}}


# ─────────────────────────── 2. 구역의 땅 ───────────────────────────
def land_cells():
    """구역마다 한강(물)을 뺀 땅 격자(20m 간격) 좌표(m)를 돌려준다."""
    g = json.load(open(GEO, encoding="utf-8"))
    w = json.load(open(WATER))
    poly = {z: next(f for f in g["features"] if f["properties"]["code"] == c)["geometry"]["coordinates"][0]
            for z, c in ZONE_CODE.items()}
    lon = w["lon0"] + (np.arange(w["nx"]) + 0.5) * w["dlon"]
    lat = w["lat0"] + (np.arange(w["ny"]) + 0.5) * w["dlat"]
    LON, LAT = np.meshgrid(lon, lat)
    water = np.array([[c == "1" for c in row] for row in w["rows"]])
    pts = np.c_[LON.ravel(), LAT.ravel()]
    cell_area = (w["dlon"] * MPL) * (w["dlat"] * MPLAT)
    out = {}
    for z in ZONES5:
        inside = MPath(poly[z]).contains_points(pts).reshape(LON.shape) & ~water
        xy = np.c_[(LON[inside] - w["lon0"]) * MPL, (LAT[inside] - w["lat0"]) * MPLAT]
        out[z] = {"xy": xy, "area_km2": inside.sum() * cell_area / 1e6, "poly": poly[z]}
    return out, w


# ─────────────────────────── 3. 필요 대수 ───────────────────────────
def load_prediction(date="2026-09-05"):
    p = pd.read_csv(PRED_DIR / f"불꽃축제_예측_{date}.csv")
    return p[p["구역"].isin(ZONES5)]


def shifted(pred, hours=1):
    """'불꽃쇼 시작이 늦어진 경우' 시나리오: 맑은 날의 증가분을 hours만큼 늦춘다 (2026 사후 검증에서 나온 교훈)."""
    c = pred[pred["시나리오"] == "맑은 날"].copy()
    c["증가분"] = c.groupby("구역")["증가분"].shift(hours).fillna(c["증가분"])
    c["예측"] = c["평소"] + c["증가분"]
    c["시나리오"] = f"시작 {hours}시간 늦음"
    return c


def plan(pred, p: Params, land):
    """구역 × 시각 필요 대수 표."""
    C = capacity(p)
    cov = math.pi * p.r ** 2 / 1e6
    rows = []
    for (sc, z), g in pred.groupby(["시나리오", "구역"], sort=False):
        for _, r in g.iterrows():
            on = r["예측"] >= p.on_ratio * r["평소"]
            dem = max(r["증가분"], 0) * p.share * p.conc * (1 - p.absorb)
            n_cap = math.ceil(dem / C["N"]) if on else 0
            n_area = math.ceil(land[z]["area_km2"] / cov) if (on and p.use_area) else 0
            rows.append({"시나리오": sc, "구역": z, "시각": int(r["시각"]), "예측": r["예측"], "평소": r["평소"],
                         "증가분": r["증가분"], "가동": on, "맡을 인원": round(dem), "용량 기준": n_cap, "면적 기준": n_area,
                         "필요 대수": max(n_cap, n_area)})
    return pd.DataFrame(rows), C


def schedule(t):
    """구역별 가동 시작·종료 시각과 최대 대수. 투입 대수 = 구역별 최대의 합 (차량은 한 번 세우면 그 구역에 둔다)."""
    out = []
    for (sc, z), g in t.groupby(["시나리오", "구역"], sort=False):
        on = g[g["필요 대수"] > 0]
        out.append({"시나리오": sc, "구역": z, "가동 시작": int(on["시각"].min()) if len(on) else None,
                    "가동 종료": int(on["시각"].max()) + 1 if len(on) else None,
                    "최대 대수": int(g["필요 대수"].max()), "최대 시각": int(g.loc[g["필요 대수"].idxmax(), "시각"]),
                    "최대 맡을 인원": int(g["맡을 인원"].max())})
    return pd.DataFrame(out)


# ─────────────────────────── 4. 민감도 ───────────────────────────
SENS = [("share", "통신사 점유율", 0.3, 0.5), ("conc", "동시접속률", 0.4, 0.8), ("absorb", "기존 증설 흡수율", 0.3, 0.7),
        ("active", "활성 비율", 0.1, 0.3), ("ul_mbps", "1인 올리기 Mbps", 0.25, 1.0), ("r", "커버 반경 m", 200, 500)]


def total_fleet(pred, p, land, sc="맑은 날"):
    t, _ = plan(pred[pred["시나리오"] == sc], p, land)
    return int(t.groupby("구역")["필요 대수"].max().sum())


def sensitivity(pred, p, land):
    base = total_fleet(pred, p, land)
    rows = []
    for k, name, lo, hi in SENS:
        rows.append({"가정": name, "기본값": getattr(p, k), "낮게": lo, "높게": hi,
                     "낮게일 때 대수": total_fleet(pred, replace(p, **{k: lo}), land),
                     "높게일 때 대수": total_fleet(pred, replace(p, **{k: hi}), land), "기본 대수": base})
    return pd.DataFrame(rows)


# ─────────────────────────── 5. 차량이 모자랄 때 ───────────────────────────
def allocate(demand, area_min, N, K, how="greedy"):
    """K대를 구역에 나눈다. demand: 구역별 맡을 인원, area_min: 면적 기준 최소 대수.
    greedy  : 1대씩, 지금 가장 많은 인원을 더 받을 수 있는 구역에 (예측 증가분 기반)
    normal  : 평소 인원 비율대로 (축제 예측 없이 '원래 사람 많은 곳'에 주는 방식)
    area    : 면적 비율대로 (빈틈없이 덮는 데 집중하는 방식)"""
    zs = list(demand)
    if how == "greedy":
        n = dict.fromkeys(zs, 0)
        for _ in range(K):
            gain = {z: min(N, max(demand[z] - n[z] * N, 0)) for z in zs}
            best = max(gain, key=gain.get)
            n[best] += 1
        return n
    w = how                                              # 비율 사전이 직접 들어온 경우
    raw = {z: K * w[z] / sum(w.values()) for z in zs}
    n = {z: int(raw[z]) for z in zs}
    for z in sorted(zs, key=lambda z: raw[z] - n[z], reverse=True)[:K - sum(n.values())]:
        n[z] += 1
    return n


def served(demand, n, N):
    return sum(min(demand[z], n[z] * N) for z in demand)


def fleet_limit(t, C, land, normal_w, hour=19, sc="맑은 날"):
    g = t[(t["시나리오"] == sc) & (t["시각"] == hour)].set_index("구역")
    demand = g["맡을 인원"].to_dict()
    area_w = {z: land[z]["area_km2"] for z in ZONES5}
    rows, picks = [], {}
    for K in range(0, int(g["필요 대수"].sum()) + 3):
        r = {"보유 대수": K}
        for name, how in [("예측 기반(그리디)", "greedy"), ("평소 인원 비례", normal_w), ("면적 비례", area_w)]:
            n = allocate(demand, None, C["N"], K, how)
            r[name] = round(served(demand, n, C["N"]) / sum(demand.values()) * 100, 1)
            if name.startswith("예측"):
                picks[K] = n
        rows.append(r)
    return pd.DataFrame(rows), picks


# ─────────────────────────── 6. 주파수 전략 (겹치는 곳) ───────────────────────────
def place(land, counts, seed=0):
    """구역마다 대수만큼 차량 위치를 정한다: 땅 격자를 대수만큼의 묶음으로 나눈 중심(K-평균). 참고 위치."""
    V = []
    for z in ZONES5:
        k = counts.get(z, 0)
        if k <= 0:
            continue
        xy = land[z]["xy"]
        km = KMeans(n_clusters=min(k, len(xy)), n_init=5, random_state=seed).fit(xy)
        V += [(z, *c) for c in km.cluster_centers_]
    return pd.DataFrame(V, columns=["구역", "x", "y"])


def color(V, r):
    """서로 2r 안에 있는(겹칠 수 있는) 차량끼리 다른 색(주파수 묶음 f1·f2·f3)을 주는 탐욕 색칠."""
    xy = V[["x", "y"]].values
    col = [-1] * len(V)
    order = np.argsort([-((np.linalg.norm(xy - xy[i], axis=1) < 2 * r).sum()) for i in range(len(V))])
    for i in order:
        used = {col[j] for j in range(len(V)) if col[j] >= 0 and np.linalg.norm(xy[i] - xy[j]) < 2 * r}
        col[i] = next(c for c in range(3) if c not in used) if len(used) < 3 else int(np.argmin(
            [sum(1 for j in range(len(V)) if col[j] == c and np.linalg.norm(xy[i] - xy[j]) < 2 * r) for c in range(3)]))
    return np.array(col)


def frequency(V, land, t, r, hour=19, sc="맑은 날", alpha=0.3):
    """수신 세기 ∝ (거리/r)^-3, 잡음 = 반경 r에서의 세기(가장자리 신호대잡음비 0dB). 하향, 전방향 안테나로 단순화.
    전략별로 사람 1명이 받는 평균 주파수 효율(bit/s/Hz, 섀넌 식 log2(1+SINR), 상한 6)을 비교한다.
      같은 주파수   : 모든 차량이 전 대역을 씀. 겹치는 곳은 옆 차량 신호가 그대로 간섭
      3분할(하드)   : 겹치는 차량끼리 대역을 3등분해 하나씩만 씀. 간섭은 줄지만 차량당 대역이 1/3
      소프트 분할   : 자기 묶음은 최대 출력, 나머지 두 묶음은 alpha배 출력으로 전 대역을 씀"""
    g = t[(t["시나리오"] == sc) & (t["시각"] == hour)].set_index("구역")
    xy_all, w_all, zone_all = [], [], []
    for z in ZONES5:
        xy = land[z]["xy"]
        xy_all.append(xy); w_all.append(np.full(len(xy), g.loc[z, "맡을 인원"] / len(xy))); zone_all += [z] * len(xy)
    P = np.vstack(xy_all); W = np.concatenate(w_all)
    vxy = V[["x", "y"]].values
    d = np.maximum(np.linalg.norm(P[:, None, :] - vxy[None, :, :], axis=2), 10.0)
    S = (d / r) ** -3                                       # 잡음 = 1
    srv = S.argmax(axis=1)
    col = color(V, r)
    cap = lambda s: np.minimum(np.log2(1 + s), 6.0)
    idx = np.arange(len(P))
    res = {}
    # 같은 주파수
    sig = S[idx, srv]; I = S.sum(axis=1) - sig
    res["같은 주파수"] = cap(sig / (1 + I))
    # 3분할: 자기 색 대역(1/3)만 씀, 간섭은 같은 색 차량만
    same = col[None, :] == col[srv][:, None]
    I3 = (S * same).sum(axis=1) - sig
    res["3분할(하드)"] = cap(sig / (1 + I3)) / 3
    # 소프트: 3개 묶음 각각에서 서버 출력(자기 색이면 1, 아니면 alpha), 간섭도 각 차량의 그 묶음 출력
    eff = np.zeros(len(P))
    for c in range(3):
        pw = np.where(col == c, 1.0, alpha)                 # 각 차량이 묶음 c에 쓰는 출력
        Sc = S * pw[None, :]
        s_c = Sc[idx, srv]; I_c = Sc.sum(axis=1) - s_c
        eff += cap(s_c / (1 + I_c)) / 3
    res["소프트 분할"] = eff
    # 겹치는 곳: 두 번째로 센 차량도 반경 안(S≥1)인 격자
    second = np.sort(S, axis=1)[:, -2] if S.shape[1] > 1 else np.zeros(len(P))
    ov = second >= 1
    def wq(v, q):                                           # 인원 가중 하위 q 분위수 (가장자리 사용자)
        o = np.argsort(v); cw = np.cumsum(W[o]) / W.sum()
        return v[o][np.searchsorted(cw, q)]
    rows = []
    for k, v in res.items():
        rows.append({"전략": k, "전체 평균 효율": round(np.average(v, weights=W), 2),
                     "겹치는 곳 평균 효율": round(np.average(v[ov], weights=W[ov]), 2) if ov.any() else None,
                     "하위 10% 효율": round(wq(v, 0.10), 2),
                     "겹치는 곳 인원 비율(%)": round(W[ov].sum() / W.sum() * 100, 1)})
    return pd.DataFrame(rows), col, P, ov


# ─────────────────────────── 7. 그림 ───────────────────────────
def plot_heat(t, path):
    sc_list = list(t["시나리오"].unique())
    fig, axes = plt.subplots(len(sc_list), 1, figsize=(13, 2.3 * len(sc_list) + 0.6), sharex=True)
    for ax, sc in zip(np.atleast_1d(axes), sc_list):
        m = t[t["시나리오"] == sc].pivot(index="구역", columns="시각", values="필요 대수").reindex(ZONES5)
        ax.imshow(m.values, aspect="auto", cmap="Oranges", vmin=0, vmax=max(1, t["필요 대수"].max()))
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.values[i, j]
                if v:
                    ax.text(j, i, int(v), ha="center", va="center", fontsize=8)
        ax.set_yticks(range(len(ZONES5)), ZONES5); ax.set_title(f"{sc} — 구역별 시각별 필요 대수 (합계 최대 {int(m.sum().max())}대)", fontsize=10)
    np.atleast_1d(axes)[-1].set_xticks(range(24)); np.atleast_1d(axes)[-1].set_xlabel("시각")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_sens(s, path):
    s = s.assign(폭=(s["높게일 때 대수"] - s["낮게일 때 대수"]).abs()).sort_values("폭")
    base = s["기본 대수"].iloc[0]
    fig, ax = plt.subplots(figsize=(8, 4))
    y = range(len(s))
    for i, (_, r) in enumerate(s.iterrows()):
        lo, hi = r["낮게일 때 대수"], r["높게일 때 대수"]
        ax.barh(i, lo - base, left=base, color="#4C78A8"); ax.barh(i, hi - base, left=base, color="#F58518")
        ax.text(min(lo, hi) - 0.3, i, f"{r['낮게'] if lo < hi else r['높게']}", ha="right", va="center", fontsize=8)
        ax.text(max(lo, hi) + 0.3, i, f"{r['높게'] if lo < hi else r['낮게']}", ha="left", va="center", fontsize=8)
    ax.axvline(base, color="k", lw=1)
    ax.set_yticks(list(y), [f"{g} (기본 {v})" for g, v in zip(s["가정"], s["기본값"])])
    ax.set_xlabel("하루 투입 대수 (구역별 최대의 합)"); ax.set_title(f"가정 하나씩 바꿀 때 투입 대수 (기본 {base}대)\n파랑=낮게, 주황=높게")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_fleet(f, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for c, st in zip(["예측 기반(그리디)", "평소 인원 비례", "면적 비례"], ["-o", "--s", ":^"]):
        ax.plot(f["보유 대수"], f[c], st, ms=4, label=c)
    ax.set_xlabel("보유 차량 대수"); ax.set_ylabel("맡을 인원 중 수용 비율(%)"); ax.set_ylim(0, 105)
    ax.set_title("차량이 모자랄 때 배분 방식별 수용 비율 (맑은 날 19시)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_map(land, V, col, r, freq, path):
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.5, 1]})
    w = json.load(open(WATER))
    cm = ["#E45756", "#4C78A8", "#54A24B"]
    for i, z in enumerate(ZONES5):
        pg = np.array(land[z]["poly"]); x = (pg[:, 0] - w["lon0"]) * MPL; y = (pg[:, 1] - w["lat0"]) * MPLAT
        ax[0].plot(x, y, color="gray", lw=1); ax[0].text(x.mean(), y.mean(), z, fontsize=9, color="dimgray", ha="center")
        ax[0].scatter(land[z]["xy"][:, 0], land[z]["xy"][:, 1], s=0.3, color="#ddd")
    for (_, v), c in zip(V.iterrows(), col):
        ax[0].add_patch(plt.Circle((v.x, v.y), r, color=cm[c], alpha=0.15))
        ax[0].plot(v.x, v.y, "^", color=cm[c], ms=7)
    ax[0].set_aspect("equal"); ax[0].set_title(f"차량 참고 위치와 주파수 묶음 (색: f1·f2·f3, 반경 {int(r)}m)")
    ax[0].set_xlabel("동쪽 방향 거리(m)"); ax[0].set_ylabel("북쪽 방향 거리(m)")
    x = np.arange(len(freq)); wd = 0.27
    for k, (c, lab) in enumerate([("전체 평균 효율", "전체 평균"), ("겹치는 곳 평균 효율", "겹치는 곳 평균"), ("하위 10% 효율", "하위 10% (가장자리)")]):
        ax[1].bar(x + (k - 1) * wd, freq[c], wd, label=lab)
        for i, v in enumerate(freq[c]):
            ax[1].text(i + (k - 1) * wd, v + 0.03, f"{v:.2f}", ha="center", fontsize=7)
    ax[1].set_xticks(x, freq["전략"]); ax[1].set_ylabel("사람 1명 평균 주파수 효율 (bit/s/Hz)")
    ax[1].set_title("주파수 전략 비교 (맑은 날 19시, 단순 모델)"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ─────────────────────────── 실행 ───────────────────────────
def main():
    date = sys.argv[1] if len(sys.argv) > 1 else "2026-09-05"
    OUT.mkdir(parents=True, exist_ok=True)
    b.set_korean_font()
    pd.set_option("display.width", 250)
    p = Params()
    land, _ = land_cells()
    pred = load_prediction(date)
    pred = pd.concat([pred, shifted(pred)], ignore_index=True)

    C = capacity(p)
    cap_tbl = pd.DataFrame([{"항목": k, "값": round(v, 1) if isinstance(v, float) else v} for k, v in C.items()])
    cap_tbl.to_csv(OUT / "차량_수용인원_N.csv", index=False, encoding="utf-8-sig")
    print(f"차량 1대 수용 인원 N = {C['N']}명 (병목: {C['병목']}) / 한계: " +
          ", ".join(f"{k[3:]} {v:.0f}" for k, v in C.items() if k.startswith("한계_")))
    area = pd.DataFrame([{"구역": z, "육지 면적(km²)": round(land[z]["area_km2"], 3),
                          "면적 기준 최소 대수": math.ceil(land[z]["area_km2"] / (math.pi * p.r ** 2 / 1e6))} for z in ZONES5])
    area.to_csv(OUT / "구역_육지면적.csv", index=False, encoding="utf-8-sig")
    print(area.to_string(index=False))

    t, _ = plan(pred, p, land)
    t.to_csv(OUT / f"필요대수_시간별_{date}.csv", index=False, encoding="utf-8-sig")
    s = schedule(t)
    s.to_csv(OUT / f"가동계획_{date}.csv", index=False, encoding="utf-8-sig")
    print("\n가동 계획"); print(s.to_string(index=False))
    tot = t.groupby(["시나리오", "시각"])["필요 대수"].sum().unstack(0)
    print("\n시각별 필요 대수 합 (5구역)"); print(tot.loc[14:23].to_string())
    print("\n투입 대수(구역별 최대의 합):", s.groupby("시나리오", sort=False)["최대 대수"].sum().to_dict())
    plot_heat(t, OUT / "필요대수_히트맵.png")

    sens = sensitivity(pred, p, land)
    sens.to_csv(OUT / "민감도.csv", index=False, encoding="utf-8-sig")
    print("\n민감도"); print(sens.to_string(index=False))
    plot_sens(sens, OUT / "민감도.png")

    normal_w = t[(t["시나리오"] == "맑은 날") & (t["시각"] == 19)].set_index("구역")["평소"].to_dict()
    f, picks = fleet_limit(t, C, land, normal_w)
    f.to_csv(OUT / "차량부족시_배분비교.csv", index=False, encoding="utf-8-sig")
    print("\n차량이 모자랄 때 (맑은 날 19시, 수용 비율 %)"); print(f.to_string(index=False))
    print("예측 기반 배분 예:", {k: picks[k] for k in (5, 10)})
    plot_fleet(f, OUT / "차량부족시_배분비교.png")

    counts = t[(t["시나리오"] == "맑은 날") & (t["시각"] == 19)].set_index("구역")["필요 대수"].to_dict()
    V = place(land, counts)
    freq, col, P, ov = frequency(V, land, t, p.r)
    freq.to_csv(OUT / "주파수전략_비교.csv", index=False, encoding="utf-8-sig")
    V.assign(주파수묶음=[f"f{c + 1}" for c in col]).round(1).to_csv(OUT / "차량_참고위치.csv", index=False, encoding="utf-8-sig")
    print("\n주파수 전략 (맑은 날 19시)"); print(freq.to_string(index=False))
    plot_map(land, V, col, p.r, freq, OUT / "차량위치_주파수전략.png")
    json.dump(asdict(p), open(OUT / "사용한_가정값.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
