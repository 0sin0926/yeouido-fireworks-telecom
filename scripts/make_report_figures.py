"""보고서에 넣을 보조 그림을 만든다: 구역 지도, 핵심 코드 화면, 실행 결과 화면.

사용법:
    python3 scripts/make_report_figures.py
결과: outputs/figures/
"""
import inspect, json, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import baseline_model as b
import predict_fireworks as pf
import telecom_model as tm
import validate_2026 as v

OUT = b.ROOT / "outputs/figures"
MONO = ["Menlo", "AppleGothic", "NanumGothic", "DejaVu Sans Mono"]      # 영문은 고정폭, 한글은 대체 글꼴


def zone_map():
    land, w = tm.land_cells()
    g = json.load(open(tm.GEO, encoding="utf-8"))
    water = np.array([[c == "1" for c in row] for row in w["rows"]])
    ext = [0, w["nx"] * w["dlon"] * tm.MPL, 0, w["ny"] * w["dlat"] * tm.MPLAT]
    fig, ax = plt.subplots(figsize=(8, 6.2))
    ax.imshow(water, origin="lower", extent=ext, cmap=matplotlib.colors.ListedColormap(["white", "#CFE3F3"]))
    xy = lambda ring: ((np.array(ring)[:, 0] - w["lon0"]) * tm.MPL, (np.array(ring)[:, 1] - w["lat0"]) * tm.MPLAT)
    for f in g["features"]:
        x, y = xy(f["geometry"]["coordinates"][0]); ax.plot(x, y, color="#BBBBBB", lw=0.5)
    colors = dict(zip(tm.ZONES5, ["#E45756", "#F58518", "#54A24B", "#B279A2", "#4C78A8"]))
    for z in tm.ZONES5:
        x, y = xy(land[z]["poly"])
        ax.fill(x, y, color=colors[z], alpha=0.35); ax.plot(x, y, color=colors[z], lw=1.5)
        cx, cy = land[z]["xy"].mean(axis=0)                       # 라벨은 땅 격자의 중심에
        ax.text(cx, cy, f"{z}\n육지 {land[z]['area_km2']:.2f}km²", ha="center", va="center", fontsize=9, weight="bold",
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.5))
    ax.text(3600, 3200, "한강", color="#4C78A8", fontsize=11)
    ax.set_xlim(1000, 5000); ax.set_ylim(0, 3600); ax.set_aspect("equal")
    ax.set_xlabel("동쪽 방향 거리(m)"); ax.set_ylabel("북쪽 방향 거리(m)")
    ax.set_title("분석 구역: 여의동 68개 집계구(회색 선) 중 인파가 몰리는 5개 구역")
    fig.tight_layout(); fig.savefig(OUT / "구역지도.png", dpi=160); plt.close(fig)


def code_image(src, path, title, width=96):
    lines = src.rstrip("\n").split("\n")
    h = 0.24 * len(lines) + 0.7
    fig = plt.figure(figsize=(10.5, h)); fig.patch.set_facecolor("#1E1E1E")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, h); ax.axis("off")
    ax.text(0.015, h - 0.3, title, color="#9CDCFE", fontsize=9.5, family=MONO, va="center")
    for i, ln in enumerate(lines):
        y = h - 0.65 - i * 0.24
        code, _, com = ln.partition("#") if "#" in ln and not ln.strip().startswith(("\"", "'")) else (ln, "", "")
        ax.text(0.015, y, f"{i + 1:>3}", color="#6E7681", fontsize=8.3, family=MONO, va="center")
        ax.text(0.055, y, code, color="#D4D4D4", fontsize=8.3, family=MONO, va="center")
        if com:
            ax.text(0.055 + 0.00735 * len(code.expandtabs()), y, "#" + com, color="#6A9955", fontsize=8.3, family=MONO, va="center")
    fig.savefig(path, dpi=170, facecolor=fig.get_facecolor()); plt.close(fig)


def term_image(text, path, title):
    """터미널 화면처럼 그린다. 한글(전각)은 2칸, 영문·숫자는 1칸 격자에 놓아 표 열이 맞게 한다."""
    import unicodedata
    lines = text.rstrip("\n").split("\n")
    width = lambda s: sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    cols = max(width(s) for s in lines) + 3
    fs = min(8.5, 10.5 * 72 / (cols * 0.6))                 # 고정폭 글자 1칸 = 글자 크기의 0.6배
    h = 0.22 * len(lines) + 0.6
    fig = plt.figure(figsize=(10.5, h)); fig.patch.set_facecolor("#0C0C0C")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10.5 * 72 / (0.6 * fs)); ax.set_ylim(0, h); ax.axis("off")
    ax.text(1, h - 0.28, title, color="#4EC9B0", fontsize=9, family=MONO, va="center")
    for i, ln in enumerate(lines):
        x, y = 1.0, h - 0.6 - i * 0.22
        for ch in ln:
            w = 2 if unicodedata.east_asian_width(ch) in "WF" else 1
            if ch != " ":
                ax.text(x + w / 2, y, ch, color="#E5E5E5", fontsize=fs, family=MONO, va="center", ha="center")
            x += w
    fig.savefig(path, dpi=170, facecolor=fig.get_facecolor()); plt.close(fig)


def run(script):
    """pandas가 한글 폭을 2칸으로 계산하게 한 뒤 스크립트를 실행하고 출력을 받는다."""
    code = ("import sys, runpy, pandas as pd; pd.set_option('display.unicode.east_asian_width', True); "
            f"sys.path.insert(0, 'scripts'); sys.argv = ['{script}']; runpy.run_path('{script}', run_name='__main__')")
    r = subprocess.run([sys.executable, "-c", code], cwd=b.ROOT, capture_output=True, text=True)
    return r.stdout


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b.set_korean_font()
    zone_map()
    code_image(inspect.getsource(pf.train_models), OUT / "코드1_평소모델학습.png", "predict_fireworks.py — 구역별 평소 인원 모델 학습")
    code_image(inspect.getsource(pf.predict), OUT / "코드2_예측식.png", "predict_fireworks.py — 예측 인원 = 평소 + 증가분 × 보정 계수")
    code_image(inspect.getsource(tm.capacity) + "\n" + inspect.getsource(tm.plan), OUT / "코드3_통신모델.png",
               "telecom_model.py — 차량 1대 수용 인원 N과 구역 × 시각 필요 대수")
    code_image(inspect.getsource(v.calibration), OUT / "코드4_환산비율.png", "validate_2026.py — 새 자료와 기존 자료의 시각별 환산 비율")
    out = run("scripts/telecom_model.py").split("\n")
    term_image("\n".join(out[:15]), OUT / "실행1_통신모델.png", "$ python3 scripts/telecom_model.py   (앞부분)")
    out = run("scripts/validate_2026.py").split("\n")
    term_image("\n".join(out[:5]), OUT / "실행2_사후검증.png", "$ python3 scripts/validate_2026.py   (앞부분)")
    print("저장:", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
