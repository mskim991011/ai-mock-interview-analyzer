# 모델학습 — YOLO11 표정 모델 학습

표정 분류 모델을 학습시킨 **Colab 노트북**이 들어 있는 폴더입니다.

## 파일 설명

| 파일 | 설명 |
|---|---|
| `face_emotion(colab).ipynb` | 데이터 가공부터 모델 학습, ONNX 변환까지 전 과정을 담은 학습 노트북 |

## 학습 과정 요약

1. **데이터 준비** — 6,123장 얼굴 감정 데이터셋(ZIP) 압축 해제
2. **클래스 재매핑** — 원본 **11개 클래스 → 면접용 3개**로 통폐합
   - `Relaxed`(여유) · `Neutral`(중립) · `Nervous`(긴장)
   - 라벨 txt 일괄 변환 + `data.yaml` 재구성 (`nc=3`)
3. **모델 학습** — YOLO11n (Detection)
   - `epochs=150`, `imgsz=640`, `batch=32`, `optimizer=AdamW`
4. **결과 확인** — Loss 수렴·mAP 곡선, 혼동행렬
5. **배포용 변환** — `best.pt` → ONNX (`opset=18`, `simplify=True`)
   - 이후 보드에서 TensorRT 엔진(FP16)으로 변환 → [`../AI모델`](../AI모델)

## 환경

- Google Colab (무상 GPU)
- Ultralytics YOLO11

> 데이터셋 출처: face-emotion-detection (Roboflow Universe) — ZIP을 직접 받아 가공했습니다.
