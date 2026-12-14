"""2026-09-05 불꽃축제를 실제 값으로 사후 검증한다.

문제: 예측에 쓴 집계구 단위 생활인구는 2026년 7월에 생산이 끝났다. 2026년 9월의 실제 인원은
      250m 격자 기반의 '행정동 단위 생활인구'(OA-23016)에만 있고, 이 자료는 여의동 전체 값만 준다.
해결:
  1. 두 자료가 모두 있는 2026년 6~7월의 행사 없는 주말·공휴일로 '시각별 환산 비율(새 자료 ÷ 기존 자료)'을 구한다.
  2. 9월의 새 자료 값을 이 비율로 나눠 기존 자료 기준으로 바꾼다.
  3. (a) 행사 전에 만든 예측(평년 날씨), (b) 당일 실제 날씨를 넣은 예측, (c) (b)에 불꽃쇼 시작이 늦어진 것(19:20 → 20:00)을
     반영해 증가분을 1시간 늦춘 예측을 실제와 비교한다. (c)는 결과를 보고 나서 세운 가설이므로 '사후 분석'으로만 쓴다.
  4. 같은 달의 행사 없는 주말로 평소 모델도 따로 확인한다.

먼저 scripts/fetch_adm250.py 202606 202607 202609 와 scripts/predict_fireworks.py 2026-09-05 를 돌려 둬야 한다.

사용법:
    python3 scripts/validate_2026.py
결과: outputs/validate_2026/
"""
import csv, json, urllib.parse, urllib.request
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import baseline_model as b
import predict_fireworks as pf

OUT = b.ROOT / "outputs/validate_2026"
NEW = b.ROOT / "data/processed/yeouido_adm250_2026.csv"
W_SEP = b.ROOT / "data/processed/weather_2026-09.csv"
FEST = pd.Timestamp("2026-09-05")
EVE = list(range(15, 23))                     # 오차율을 볼 시간대 (15~22시)
# 2026년 9월의 공휴일(추석 9/24~26)과 축제 전야제(9/4), 축제 다음 날은 평소 확인에서 뺀다
SEP_EXCLUDE = pd.to_datetime(["2026-09-04", "2026-09-05", "2026-09-06", "2026-09-24", "2026-09-25",
                              "2026-09-26", "2026-09-27"])


def fetch_sep_weather():
    if W_SEP.exists():
        return
    q = urllib.parse.urlencode({"latitude": 37.5265, "longitude": 126.9340, "start_date": "2026-09-01",
                                "end_date": "2026-09-30", "hourly": ",".join(pf.WVARS), "timezone": "Asia/Seoul"})
    with urllib.request.urlopen(f"https://archive-api.open-meteo.com/v1/archive?{q}", timeout=120) as r:
        h = json.load(r)["hourly"]
    with open(W_SEP, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["time"] + pf.WVARS); w.writerows(zip(h["time"], *(h[v] for v in pf.WVARS)))


def load_new():
    n = pd.read_csv(NEW, dtype={"date": str})
    n["time"] = pd.to_datetime(n["date"]) + pd.to_timedelta(n["hour"], "h")
    return n.set_index("time")["pop"]


def calibration(new):
    """6~7월 행사 없는 주말·공휴일에서 시각별 환산 비율 = 새 자료 ÷ 기존 자료 (중앙값)."""
    d = b.load()
    day = b.flag_events(d)
    ok = day.index[~day.event & ~day.incomplete & (day.daytype > 0)]
    old = d.loc[d.date.isin(ok) & (d.index >= "2026-06-01"), "여의동 전체"]
    m = pd.concat([old.rename("기존"), new.rename("새 자료")], axis=1, join="inner")
    m["비율"] = m["새 자료"] / m["기존"]
    m["시각"] = m.index.hour
    ratio = m.groupby("시각")["비율"].median()
    return ratio, m


def predict_with(weather_df, shift=0):
    """당일 날씨로 여의동 전체 예측. shift=1이면 증가분 곡선을 1시간 늦춘다."""
    models = pf.train_models()
    tmpl, _ = pf.templates()
    x = pf.features(FEST, weather_df.reset_index(drop=True))
    base = np.expm1(models["여의동 전체"].predict(x))
    inc = tmpl["여의동 전체"].values
    if shift:
        inc = np.r_[inc[:1].repeat(shift), inc[:-shift]]
    return pd.Series(base, range(24)), pd.Series(base + inc, range(24)), models


def score(pred, act):
    return {"피크 예측": int(pred.max()), "피크 시각(예측)": int(pred.idxmax()),
            "피크 실제": int(act.max()), "피크 시각(실제)": int(act.idxmax()),
            "피크 오차(%)": round((pred.max() - act.max()) / act.max() * 100, 1),
            "15~22시 평균 오차율(%)": round(((pred - act).abs() / act).loc[EVE].mean() * 100, 1)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b.set_korean_font()
    fetch_sep_weather()
    new = load_new()
    ratio, m = calibration(new)
    ratio.round(3).to_frame("환산 비율(새÷기존)").to_csv(OUT / "환산비율_시각별.csv", encoding="utf-8-sig")
    print(f"보정용 시간 수: {len(m)} (6~7월 행사 없는 주말·공휴일), 두 자료 상관계수 {m['기존'].corr(m['새 자료']):.3f}")

    # 실제 값 (기존 자료 기준으로 환산)
    act_new = new[new.index.normalize() == FEST].set_axis(range(24))
    act = act_new / ratio.values

    # (a) 행사 전 예측: predict_fireworks.py 가 평년 날씨로 만든 결과
    prior = pd.read_csv(pf.OUT / "불꽃축제_예측_2026-09-05.csv")
    prior = prior[(prior["시나리오"] == "맑은 날") & (prior["구역"] == "여의동 전체")].set_index("시각")["예측"]
    # (b) 당일 실제 날씨, (c) + 시작 시각 반영
    wsep = pd.read_csv(W_SEP, index_col=0, parse_dates=True)
    wday = wsep.loc[str(FEST.date()), pf.WVARS]
    base_b, pred_b, models = predict_with(wday)
    _, pred_c = predict_with(wday, shift=1)[:2]

    res = pd.DataFrame([{"예측": "(a) 행사 전 예측 · 평년 날씨", **score(prior, act)},
                        {"예측": "(b) 당일 실제 날씨", **score(pred_b, act)},
                        {"예측": "(c) (b) + 시작 시각 1시간 늦춤 [사후]", **score(pred_c, act)}])
    res.to_csv(OUT / "축제일_검증.csv", index=False, encoding="utf-8-sig")
    hourly = pd.DataFrame({"실제(새 자료)": act_new.round(0), "실제(기존 기준 환산)": act.round(0),
                           "(a) 행사 전": prior, "(b) 실제 날씨": pred_b.round(0), "(c) 시작 늦춤": pred_c.round(0),
                           "평소 모델": base_b.round(0)})
    hourly.index.name = "시각"
    hourly.to_csv(OUT / "축제일_시간별.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(res.to_string(index=False))
    print(hourly.loc[12:23].astype(int).to_string())

    # 같은 달 행사 없는 주말: 평소 모델이 바뀐 자료에서도 맞는가
    rows = []
    for day in pd.date_range("2026-09-01", "2026-09-30"):
        if day.dayofweek < 5 or day in SEP_EXCLUDE:
            continue
        a = new[new.index.normalize() == day]
        if len(a) < 24:
            continue
        a = a.set_axis(range(24)) / ratio.values
        x = pf.features(day, wsep.loc[str(day.date()), pf.WVARS].reset_index(drop=True))
        p = pd.Series(np.expm1(models["여의동 전체"].predict(x)), range(24))
        rows.append({"날짜": day.strftime("%Y-%m-%d"), "요일": "월화수목금토일"[day.dayofweek],
                     "하루 평균 오차율(%)": round(((p - a).abs() / a).mean() * 100, 1),
                     "실제 하루 최대": int(a.max()), "예측 하루 최대": int(p.max())})
    norm = pd.DataFrame(rows)
    norm.to_csv(OUT / "9월_평소주말_검증.csv", index=False, encoding="utf-8-sig")
    print("\n9월 행사 없는 주말 (평소 모델)"); print(norm.to_string(index=False))

    # 그림
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    h = hourly.index
    ax[0].fill_between(h, 0, hourly["평소 모델"], color="lightgray", label="평소 모델")
    ax[0].plot(h, hourly["실제(기존 기준 환산)"], "k-o", ms=4, label="실제 (환산)")
    ax[0].plot(h, hourly["(a) 행사 전"], "--", label="(a) 행사 전 예측")
    ax[0].plot(h, hourly["(b) 실제 날씨"], "-", label="(b) 실제 날씨")
    ax[0].plot(h, hourly["(c) 시작 늦춤"], ":", lw=2, label="(c) 시작 1시간 늦춤 [사후]")
    ax[0].axvline(20, color="red", lw=0.8); ax[0].text(20.1, ax[0].get_ylim()[1] * 0.95, "2026 불꽃쇼 20:00", color="red", fontsize=9)
    ax[0].set_title("2026-09-05 여의동 전체: 예측 vs 실제"); ax[0].set_xlabel("시각"); ax[0].set_ylabel("인원(명)")
    ax[0].set_xticks(range(0, 24, 2)); ax[0].legend(fontsize=8)
    ax[1].plot(ratio.index, ratio.values, "-o", ms=4)
    ax[1].axhline(1, color="gray", lw=0.8)
    ax[1].set_title("두 자료의 시각별 환산 비율 (2026년 6~7월 주말·공휴일)"); ax[1].set_xlabel("시각"); ax[1].set_ylabel("새 자료 ÷ 기존 자료")
    ax[1].set_xticks(range(0, 24, 2))
    fig.tight_layout(); fig.savefig(OUT / "2026_사후검증.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
