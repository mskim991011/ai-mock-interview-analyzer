# AI모델 — 실행 코드 & 추론 엔진

보드(Jetson Orin Nano)에서 실제로 동작하는 **실행 파일과 모델 엔진**이 들어 있는 폴더입니다.

## 파일 설명

| 파일 | 설명 |
|---|---|
| `Interview_AI.py` | **메인 실행 파일.** 웹캠 영상을 받아 MediaPipe(시선·미소·고개·긴장도)와 YOLO(표정)를 동시에 분석하고, `S`/`E`/`Q` 키로 세션을 제어합니다. 면접 종료 시 `report.html`을 생성해 내장 HTTP 서버로 브라우저에 자동 표시합니다. |
| `face_emotion_best.engine` | YOLO11n 표정 분류 모델을 **TensorRT(FP16)로 변환한 추론 엔진.** 편안·중립·긴장 3종을 분류합니다. |

## 실행

```bash
source <venv>/bin/activate
pip install ultralytics mediapipe opencv-python flask pillow
python3 Interview_AI.py
```

조작: `S` 시작 · `E` 종료(→리포트) · `Q` 끝내기

> ⚠️ `Interview_AI.py`는 같은 폴더의 **`best.engine`** 이름을 찾습니다. `face_emotion_best.engine`을 `best.engine`으로 두거나 코드 경로를 맞춰주세요.
> ⚠️ TensorRT 엔진은 **빌드한 보드/환경에 종속**됩니다. 다른 보드에서는 `../모델학습`의 ONNX로 다시 변환해야 합니다.

## 주요 파라미터 (`Interview_AI.py` 상단)

| 상수 | 의미 |
|---|---|
| `SMILE_TH` | 미소 판정 임계값 |
| `EMO_CONF` | 표정 감지 최소 신뢰도 |
| `NERV_BIAS` | 긴장 편향 — 표정 모델의 긴장 인식 약점을 보완하는 필터 |
| `TENSION_GAIN` | 실시간 긴장도 민감도 |
