"""따라 하기 노트북을 실제로 실행하고, 일부 칸의 결과 화면을 캡처한다 (보고서 그림용).

1. jupyter nbconvert --execute 로 노트북 전체를 처음부터 실행한다
2. 캡처할 칸만 골라 HTML로 바꾼다
3. Chrome(화면 없이 실행)으로 그 HTML 페이지를 그려 PNG로 저장하고, 바깥 여백을 자른다

사용법 (Chrome과 jupyter 필요):
    python3 scripts/capture_notebook.py
결과: outputs/figures/캡처1_노트북_통신모델.png, 캡처2_노트북_사후검증.png
"""
import copy, json, subprocess, tempfile
from pathlib import Path
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebook/불꽃축제_이동기지국_따라하기.ipynb"
OUT = ROOT / "outputs/figures"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SHOTS = [  # (파일 이름, 캡처할 칸 번호, 위에서부터 남길 높이(px, None이면 전부))
    ("캡처1_노트북_통신모델.png", range(19, 23), 2035),     # 5. 통신 모델 (시각별 합계 표 앞까지)
    ("캡처2_노트북_사후검증.png", range(16, 19), None),     # 4. 2026년 실제 값으로 검증
]


def main():
    tmp = Path(tempfile.mkdtemp())
    run = tmp / "executed.ipynb"
    subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--ExecutePreprocessor.timeout=900",
                    "--output", str(run), str(NB)], check=True)
    nb = json.loads(run.read_text(encoding="utf-8"))
    for name, cells, keep in SHOTS:
        sub = copy.deepcopy(nb); sub["cells"] = [nb["cells"][i] for i in cells]
        part = tmp / f"{name}.ipynb"; part.write_text(json.dumps(sub, ensure_ascii=False), encoding="utf-8")
        subprocess.run(["jupyter", "nbconvert", "--to", "html", str(part)], check=True)
        png = tmp / name
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                        "--window-size=1100,2600", f"--screenshot={png}", part.with_suffix(".html").as_uri()],
                       check=True, capture_output=True)
        im = Image.open(png).convert("RGB")
        box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
        im = im.crop((max(box[0] - 30, 0), max(box[1] - 30, 0), min(box[2] + 30, im.width), min(box[3] + 30, im.height)))
        if keep:
            im = im.crop((0, 0, im.width, min(keep, im.height)))
        im.save(OUT / name)
        print("저장:", OUT / name, im.size)


if __name__ == "__main__":
    main()
