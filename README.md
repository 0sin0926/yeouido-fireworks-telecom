# 불꽃축제 인파 예측과 이동기지국 배치 계획

서울세계불꽃축제 날 여의도의 **구역별·1시간 단위 인원**을 공공데이터로 예측하고, 그 예측을 **이동기지국 필요 대수와 하루 가동 계획**으로 바꾸는 프로젝트입니다. 2026년 9월 5일 실제 축제 자료로 사전 예측을 사후 검증했습니다.

> 2026-2 「컴퓨팅사고와 데이터분석기초」 기말 프로젝트 (A유형) · 컴퓨터공학과 김영신

## 바로 따라 하기

- Colab: `notebook/불꽃축제_이동기지국_따라하기.ipynb`를 열면 첫 칸이 저장소 복제와 한글 글꼴 설치를 해 줍니다.
- 로컬:

```bash
git clone https://github.com/0sin0926/yeouido-fireworks-telecom.git
cd yeouido-fireworks-telecom
pip install -r requirements.txt
```

## 핵심 아이디어

```
예측 인원 = 평소 인원 + 축제 증가분 × 보정 계수
필요 대수 = max( 올림(맡을 인원 ÷ N), 올림(육지 면적 ÷ πr²) )
```

- **평소 인원**: 행사 없는 토·일·공휴일(2023.01~2026.07)로 학습한 구역별 그래디언트 부스팅 모델. 6가지 방법을 시계열 교차검증으로 비교했습니다(6구역 평균 MAPE 14.2%).
- **축제 증가분**: 2022~2025년 4회의 (실제 − 평소) 평균. 비 보정 계수는 2018년(오전 비)과 2017·2019년(맑음)의 비율입니다.
- **N(차량 1대 수용 인원)**: 접속 수, 내려받기, 올리기 한계 중 가장 작은 값입니다. 모든 통신 가정값은 `outputs/telecom/사용한_가정값.json`에 있고, 민감도 분석을 함께 냅니다.

## 실행 순서 (`scripts/`)

| 순서 | 명령 | 결과 |
|---|---|---|
| 0 (선택) | `fetch_yeouido_pop.py 202301 202607` → `build_panel.py`, `fetch_weather.py 2023-01-01 2026-07-31`, `build_event_calendar.py` | `data/processed/` (저장소에 포함) |
| 1 | `baseline_model.py` | `outputs/baseline/` |
| 2 | `model_compare.py` (약 25분) | `outputs/model_compare/` |
| 3 | `fireworks_increment.py` | `outputs/fireworks/` |
| 4 | `predict_fireworks.py 2026-09-05`, `predict_fireworks.py --backtest` | `outputs/predict/` |
| 5 | `fetch_adm250.py 202606 202607 202609` → `validate_2026.py` | `outputs/validate_2026/` |
| 6 | `telecom_model.py` | `outputs/telecom/` |
| 그림 | `make_flowchart.py`, `make_report_figures.py`, `capture_notebook.py`(노트북 실행 결과 화면 캡처) | `outputs/figures/` |

## 데이터 출처

| 데이터 | 출처 | 라이선스 |
|---|---|---|
| 집계구 단위 서울 생활인구(내국인) | [서울 열린데이터광장 OA-14979](https://data.seoul.go.kr/dataList/OA-14979/F/1/datasetView.do) | 공공누리 |
| [내국인] 행정동별 서울 생활인구(250m) | [서울 열린데이터광장 OA-23016](https://data.seoul.go.kr/dataList/OA-23016/F/1/datasetView.do) | 공공누리 |
| 서울시 문화행사 정보 | [서울 열린데이터광장 OA-15486](https://data.seoul.go.kr/dataList/OA-15486/S/1/datasetView.do) | 공공누리 |
| 통계지역경계(집계구, 2016) | [서울 생활인구 자료실](https://data.seoul.go.kr/dataVisual/seoul/seoulLivingArchive.do) | 공공누리 |
| 시간별 날씨 (ERA5 재분석) | [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) | CC BY 4.0 |

원본 생활인구 ZIP(월 0.5~1.2GB)과 2026년 행정동 ZIP은 용량 때문에 저장소에 넣지 않았습니다. 여의동만 추출한 가공 파일이 `data/processed/`에 있습니다.

## 한계

- 증가분 근거가 최근 4회뿐이고, 비 보정은 2018년 한 번의 사례입니다.
- 2026년 검증은 새 자료가 행정동 합계만 제공해 여의동 전체만 비교했습니다. 사전 예측의 피크 인원 오차는 +15.8%였고, 불꽃쇼 시작 시각(2026년 20:00)이 입력에 없어 피크 시각이 일렀습니다.
- 통신 모델의 장비 사양·사용자 행동은 모두 가정값입니다.
