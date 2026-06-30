# AI 모의면접 분석 시스템

> 웹캠 영상만으로 면접 태도(표정·시선·긴장)를 **실시간 분석**하고, 면접이 끝나면 **피드백 리포트를 웹페이지로 자동 생성**하는 온디바이스 AI 시스템
>
> KCCI On Device AI 1기 · 4팀

본 프로젝트는 NVIDIA Jetson Orin Nano 보드에서 단독으로 동작합니다. 직접 학습시킨 YOLO 표정 모델과 MediaPipe 행동 분석을 결합해, 응시자의 비언어 신호를 수치화하고 코칭 코멘트가 담긴 리포트를 제공합니다.

<br/>

## 데모

| 실시간 분석 화면 | 자동 생성 리포트 |
|---|---|
| ![camera](assets/demo_camera.png) | ![report](assets/demo_report.png) |

> 카메라 패널에 긴장도·표정·시선·미소·눈 깜빡임이 실시간 표시되고, `E` 키로 종료하면 분석 리포트가 브라우저에 자동으로 뜹니다. (사진은 개인정보 보호를 위해 모자이크 처리)

<br/>

## 주요 기능

- **실시간 시선 추적** — 정면/좌/우/아래 응시 판정, 카메라 응시 비율 측정
- **미소·표정 감지** — 입꼬리 비율 기반 미소 판정
- **실시간 긴장도** — 시선·고개·깜빡임 행동 신호를 종합한 EMA 지표
- **표정 분류** — YOLO 모델로 편안 / 중립 / 긴장 3종 분류 (보조)
- **세션 단위 측정** — `S`(시작) ~ `E`(종료) 구간만 분석해 잡음 차단
- **자동 웹 리포트** — 종합 점수·그래프·코칭 코멘트를 HTTP 서버로 자동 표시

<br/>

## 하드웨어 / 개발 환경

| 구분 | 사양 |
|---|---|
| 보드 | NVIDIA Jetson Orin Nano (JetPack 6.2) |
| 카메라 | Logitech C270 USB 웹캠 (640×480) |
| 추론 | TensorRT (FP16) · MediaPipe Face Mesh |
| 언어/라이브러리 | Python · OpenCV · Ultralytics · Flask(http.server) · Pillow |

<br/>

## 시스템 구조

```
카메라 입력 ─▶ 실시간 분석 ─▶ 세션 누적 ─▶ 리포트 생성
(C270)        MediaPipe(행동)   시작~끝       HTTP 서버
              + YOLO(표정)      지표 집계      브라우저 자동 표시
```

- **MediaPipe (주력)** — 얼굴 468개 랜드마크 → 시선·미소·깜빡임·고개·긴장도 계산
- **YOLO (보조)** — 표정 3분류. 같은 프레임을 두 모델이 동시 처리

<br/>

## 모델 학습

- **데이터** — 6,123장 라벨링 이미지 (얼굴 감정 데이터셋)
- **클래스 재매핑** — 원본 11개 클래스를 면접용 **3개(Relaxed·Neutral·Nervous)** 로 직접 통폐합
- **모델** — YOLO11n (Detection)
- **학습 설정** — epochs 150 · imgsz 640 · batch 32 · optimizer AdamW
- **배포** — `best.pt` → ONNX(opset 18) → 보드에서 TensorRT 엔진(FP16) 변환

학습 노트북: [`모델학습/face_emotion(colab).ipynb`](모델학습)

<br/>

## 실행 방법

```bash
# 보드(Jetson)에서
source <venv>/bin/activate
pip install ultralytics mediapipe opencv-python flask pillow

# best.engine 을 Interview_AI.py 와 같은 폴더에 둔 뒤
python3 Interview_AI.py
```

조작: `S` 면접 시작 · `E` 종료(→리포트) · `Q` 끝내기

> ⚠️ `face_emotion_best.engine` 파일은 **Interview_AI.py 와 같은 폴더에 `best.engine` 이름으로** 두어야 자동 로드됩니다. TensorRT 엔진은 빌드한 보드/환경에 종속되므로, 다른 보드에서는 동봉된 `.onnx` 로 다시 변환해야 합니다.

<br/>

## 프로젝트 구조

```
Project/
├── AI모델/
│   ├── Interview_AI.py            # 메인 실행 파일 (실시간 분석 + 리포트)
│   └── face_emotion_best.engine   # TensorRT 엔진 (보드 종속)
├── 모델학습/
│   └── face_emotion(colab).ipynb  # 학습 노트북 (데이터 가공 + YOLO11 학습)
├── assets/                        # README 데모 이미지
└── Final_Presentation.pdf         # 발표 자료
```

<br/>

## 한계 및 향후 과제

- **표정 모델의 긴장 인식 한계** (재현율 38%) → 긴장 판단의 주력을 행동 신호에 두고 표정은 보조로 활용해 보완. 근본 개선은 긴장 데이터 보강 후 재학습.
- **점수·가중치가 휴리스틱** → 라벨링 데이터 기반 가중치 학습·보정이 향후 과제.
- **검증 환경 제약** → 다양한 얼굴·조명 환경에서의 강건성 검증 필요.
- **확장 방향** — 음성(피치·발화 속도·STT) 멀티모달 융합, 전신 자세·제스처 인식.

<br/>

## 팀 — KCCI On Device AI 1기 4팀

오로성 · 안정현 · 김민수 · 윤정원 · 곽은찬
