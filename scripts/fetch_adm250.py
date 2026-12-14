"""행정동 단위 서울 생활인구(250m 격자 기반, OA-23016) 월별 ZIP을 받아 여의동 행만 뽑는다.

집계구 단위 생활인구(OA-14979)는 2026년 7월에 생산이 끝나고 250m 격자 기반 자료로 바뀌었다.
2026년 9월 5일 불꽃축제의 실제 인원을 확인하려면 이 새 자료가 필요하다.
두 자료가 함께 있는 2026년 6~7월은 두 자료의 차이를 맞추는(보정) 데 쓴다.

사용법:
    python3 scripts/fetch_adm250.py 202606 202607 202609
결과: data/processed/yeouido_adm250_2026.csv  (date, hour, code, pop)
"""
import csv, io, subprocess, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/grid250"
OUT = ROOT / "data/processed/yeouido_adm250_2026.csv"
ADM_CD = "11560540"   # 여의동 행정동코드
PAGE = "https://data.seoul.go.kr/dataList/OA-23016/F/1/datasetView.do"
DOWNLOAD = "https://datafile.seoul.go.kr/bigfile/iot/inf/nio_download.do?&useCache=false"


def download(ym):
    dest = RAW / f"250_ADMDONG_{ym}.zip"
    if dest.exists():
        return dest
    cmd = ["curl", "-sL", "--fail", "--retry", "3", "-A", "Mozilla/5.0", "-e", PAGE, "-X", "POST", DOWNLOAD,
           "-d", f"infId=OA-23016&seqNo=&seq={ym}&infSeq=1", "-o", str(dest)]
    if subprocess.run(cmd).returncode != 0 or not zipfile.is_zipfile(dest):
        dest.unlink(missing_ok=True)
        raise SystemExit(f"{ym} 다운로드 실패")
    return dest


def extract(zip_path):
    """ZIP 안의 CSV에서 여의동 행만 고른다. 달마다 구분자가 쉼표(,) 또는 세미콜론(;)으로 달라서 줄마다 판단한다."""
    rows = []
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            for line in io.TextIOWrapper(z.open(name), encoding="cp949"):
                if ADM_CD not in line:
                    continue
                delim = ";" if line.count(";") > line.count(",") else ","
                r = next(csv.reader([line], delimiter=delim))
                rows.append((r[0], int(r[1]), r[2].strip(), float(r[3])))
    return rows


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for ym in sys.argv[1:]:
        got = extract(download(ym))
        print(f"{ym}: 여의동 {len(got)}행")
        rows += got
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "hour", "code", "pop"])
        w.writerows(rows)
    print(f"저장: {OUT.relative_to(ROOT)} ({len(rows)}행)")


if __name__ == "__main__":
    main()
