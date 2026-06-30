"""
모의면접 분석 (네이티브 GUI 버전)
- 카메라 창에서 실시간 분석
- [s] 면접 시작   [e] 면접 끝(=리포트를 웹페이지로)   [q] 종료
- 끝 누르면 그 구간 데이터를 분석해 report.html 을 만들고 브라우저로 자동 표시

실행:
    source /home/aidl/work/venv/bin/activate
    python3 interview.py
( YOLO 표정 모델은 학습 후 메인 루프 sample 부분에 추가하면 됨 )
"""
import os, time, json, socket, threading, functools, shutil, subprocess, webbrowser
import http.server
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageDraw, ImageFont

BASE = os.path.dirname(os.path.abspath(__file__))
REPORT_PATH = os.path.join(BASE, "report.html")
PORT = 8000
SMILE_TH = 0.55   # 미소 판정 임계값 (작을수록 미소로 잘 판정) — 패널 수치 보고 조정
EMO_CONF = 0.25   # 표정 감지 최소 신뢰도 (낮출수록 긴장이 더 자주 잡힘)
NERV_BIAS = 0.20  # 긴장(Nervous) 편향: 이 신뢰도 이상이면 중립보다 우선 채택

mp_face = mp.solutions.face_mesh

# ---- YOLO 표정 모델 (편안/중립/긴장). 엔진 없으면 표정만 건너뛰고 나머지는 정상 동작 ----
EMO_NAMES = {0: "Relaxed", 1: "Neutral", 2: "Nervous"}
emo_model = None
try:
    from ultralytics import YOLO
    _eng = os.path.join(BASE, "best.engine")
    if os.path.exists(_eng):
        emo_model = YOLO(_eng, task="detect")
        print("표정 모델 로드 완료:", _eng)
    else:
        print("best.engine 없음 → 표정 분석 건너뜀 (시선/미소만 동작)")
except Exception as e:
    print("YOLO 로드 실패 → 표정 분석 건너뜀:", e)

def get_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80)); ip = s.getsockname()[0]
    except Exception:
        ip = "localhost"
    finally:
        s.close()
    return ip

def start_server():
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=BASE)
    httpd = http.server.ThreadingHTTPServer(("0.0.0.0", PORT), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

def dist(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))

def _runs(flags):
    return sum(1 for i in range(1, len(flags)) if flags[i] and not flags[i - 1])

# ---- 한글 텍스트 그리기 (OpenCV 기본 글꼴은 한글 불가 → PIL 사용) ----
_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
]
_FONT_PATH = next((p for p in _FONT_CANDIDATES if os.path.exists(p)), None)
if _FONT_PATH is None:
    print("한글 폰트 없음 → 'sudo apt install -y fonts-nanum' 설치 권장 (없으면 한글 깨짐)")
_font_cache = {}
def _font(size):
    if size not in _font_cache:
        try:
            _font_cache[size] = ImageFont.truetype(_FONT_PATH, size) if _FONT_PATH else ImageFont.load_default()
        except Exception:
            _font_cache[size] = ImageFont.load_default()
    return _font_cache[size]

def draw_texts(bgr, items):
    # items: (text, x, y, size, (r,g,b)) 목록을 한 번에 그림
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for text, x, y, size, color in items:
        d.text((x, y), text, font=_font(size), fill=color)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

# ---------------------------------------------------------------- 리포트 계산
def build_report(samples):
    N = len(samples)
    if N < 10:
        return None
    t0, t1 = samples[0]["t"], samples[-1]["t"]
    dur = max(t1 - t0, 1e-6)
    mm, ss = divmod(int(dur), 60)

    center = sum(1 for s in samples if s["gaze_h"] == "center") / N
    down   = sum(1 for s in samples if s["gaze_down"]) / N

    emo_vals = [s.get("emotion") for s in samples if s.get("emotion")]
    if emo_vals:
        ne = len(emo_vals)
        relaxed_pct = round(sum(v == "Relaxed" for v in emo_vals) / ne * 100)
        neutral_pct = round(sum(v == "Neutral" for v in emo_vals) / ne * 100)
        nervous_pct = round(sum(v == "Nervous" for v in emo_vals) / ne * 100)
    else:
        relaxed_pct = neutral_pct = nervous_pct = None
    smiles = _runs([s["smile"] > SMILE_TH for s in samples])
    blinks = _runs([s["ear"] < 0.18 for s in samples])
    blink_rate = blinks / (dur / 60)

    moves = [dist(samples[i]["nose"], samples[i - 1]["nose"]) / samples[i]["face_w"]
             for i in range(1, N)]
    avg_move = float(np.mean(moves)) if moves else 0.0
    stability = max(0.0, min(1.0, 1 - avg_move * 12))

    gaze_score = round(center * 100)
    stab_score = round(stability * 100)
    down_pct   = round(down * 100)

    behav = (1 - center) * 0.45 + min(avg_move * 16, 1) * 0.25 \
            + min(max(blink_rate - 16, 0) / 18, 1) * 0.15 + down * 0.15
    if emo_vals:
        tension_pct = round(min(0.85 * behav + 0.15 * (nervous_pct / 100), 1) * 100)
    else:
        tension_pct = round(min(behav, 1) * 100)
    tension_label = "낮음" if tension_pct < 33 else "보통" if tension_pct < 66 else "높음"
    overall = round(0.4 * gaze_score + 0.3 * stab_score + 0.3 * (100 - tension_pct))

    B = 8
    seg = [[] for _ in range(B)]
    for s in samples:
        idx = min(B - 1, int((s["t"] - t0) / dur * B))
        inst = 0.6 * (0 if s["gaze_h"] == "center" else 1) + 0.4 * (1 if s["gaze_down"] else 0)
        seg[idx].append(inst)
    tseries = [round(float(np.mean(b)) * 100) if b else 0 for b in seg]

    comments = []
    if gaze_score < 60:
        comments.append("시선이 자주 흩어졌어요. 카메라 렌즈를 의식하며 응시해보세요.")
    elif gaze_score >= 80:
        comments.append("시선 처리가 안정적이었어요. 좋은 인상 요소입니다.")
    if tension_pct >= 66:
        comments.append("전반적으로 긴장도가 높았어요. 답변 전 심호흡 한 번을 권합니다.")
    elif tension_pct < 33:
        comments.append("전반적으로 차분하고 안정적인 태도였어요.")
    if smiles == 0:
        comments.append("표정이 다소 굳어 있었어요. 자연스러운 미소를 의식해보세요.")
    elif smiles >= 3:
        comments.append("자연스러운 미소가 좋은 인상을 줬어요.")
    if stab_score < 60:
        comments.append("고개 움직임이 많았어요. 자세를 안정적으로 유지해보세요.")
    if not comments:
        comments.append("전반적으로 무난한 면접 태도였어요.")

    warnings = []
    down_runs = _runs([s["gaze_down"] for s in samples])
    if down_pct > 15 and down_runs > 0:
        warnings.append({"text": f"화면 아래쪽을 자주 봤어요 — 자료를 참고하는 인상을 줄 수 있어요 ({down_runs}회)", "time": ""})
    still = 0
    for i in range(1, N):
        if moves[i - 1] < 0.012:
            still += 1
            if still * (dur / N) >= 5:
                at = samples[i]["t"] - t0
                warnings.append({"text": "시선이 한곳에 오래 고정됐어요",
                                 "time": f"{int(at//60)}분 {int(at%60)}초경"})
                still = 0
        else:
            still = 0

    cards = [
        {"key": "긴장도",    "value": tension_label,  "note": f"{tension_pct}점",   "color": "warning"},
        {"key": "시선 처리", "value": f"{gaze_score}%", "note": "카메라 응시 비율", "color": "danger" if gaze_score < 60 else "success"},
        {"key": "미소",      "value": f"{smiles}회",  "note": "자연스러움" if smiles else "표정 굳음", "color": "success" if smiles else "warning"},
    ]
    bars = [
        {"label": "시선 유지율", "pct": gaze_score,  "color": "warning" if gaze_score < 60 else "success"},
        {"label": "고개 안정성", "pct": stab_score,  "color": "success" if stab_score >= 70 else "warning"},
        {"label": "아래쪽 시선", "pct": down_pct,    "color": "danger"},
        {"label": "긴장 신호",   "pct": tension_pct, "color": "danger" if tension_pct >= 50 else "accent"},
    ]
    if emo_vals:
        EMO_KO = {"Relaxed": "편안", "Neutral": "중립", "Nervous": "긴장"}
        dom = max((("Relaxed", relaxed_pct), ("Neutral", neutral_pct), ("Nervous", nervous_pct)),
                  key=lambda x: x[1])[0]
        cards.append({"key": "표정", "value": EMO_KO[dom],
                      "note": f"편안{relaxed_pct}/중립{neutral_pct}/긴장{nervous_pct}",
                      "color": "success" if dom == "Relaxed" else "warning" if dom == "Neutral" else "danger"})
        bars += [
            {"label": "표정·편안", "pct": relaxed_pct, "color": "success"},
            {"label": "표정·긴장", "pct": nervous_pct, "color": "danger"},
        ]
        if nervous_pct >= 40:
            comments.append("표정에서도 긴장 신호가 자주 보였어요. 어깨 힘을 빼고 편안한 표정을 연습해보세요.")
        elif relaxed_pct >= 50:
            comments.append("표정이 전반적으로 편안해 보였어요. 좋은 인상입니다.")

    return {
        "date": time.strftime("%Y.%m.%d"),
        "duration": f"{mm}분 {ss}초",
        "totalScore": overall,
        "cards": cards,
        "tension": tseries,
        "bars": bars,
        "comments": comments,
        "warnings": warnings,
    }

def show_report(report):
    html = REPORT_TEMPLATE.replace("__DATA__", json.dumps(report, ensure_ascii=False))
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    local_url = f"http://localhost:{PORT}/report.html"
    lan_url = f"http://{get_ip()}:{PORT}/report.html"
    print("\n리포트 완성 →", lan_url)

    # 1) VS Code Remote-SSH 등 시스템 핸들러: localhost 주소를 윈도우 브라우저로 자동 오픈
    try:
        if webbrowser.open(local_url):
            return
    except Exception:
        pass
    # 2) 백업: 보드 chromium 직접 실행 (X11)
    for name in ("chromium-browser", "chromium", "firefox", "google-chrome"):
        exe = shutil.which(name)
        if exe:
            subprocess.Popen([exe, "--new-window", local_url],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
    print("자동 열기 실패. 윈도우 크롬에서 직접 여세요:", lan_url)

# ---------------------------------------------------------------- 메인 (카메라 GUI)
def main():
    face = mp_face.FaceMesh(refine_landmarks=True, max_num_faces=1,
                            min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    start_server()
    print(f"리포트 서버 준비됨 → http://{get_ip()}:{PORT}/report.html (면접 끝나면 열림)")

    recording = False
    samples = []
    rec_start = 0.0
    PANEL_W = 340
    frame_idx = 0
    cur_emotion = None
    tension_ema = 0.0
    prev_nose = None

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        frame_idx += 1
        if emo_model is not None and frame_idx % 3 == 0:
            try:
                er = emo_model(frame, verbose=False, conf=EMO_CONF, imgsz=640)[0]
                if len(er.boxes):
                    confs = [float(c) for c in er.boxes.conf]
                    clss = [int(c) for c in er.boxes.cls]
                    chosen = clss[int(np.argmax(confs))]          # 기본: 최고 신뢰도
                    nerv = [confs[i] for i, c in enumerate(clss) if c == 2]
                    if nerv and max(nerv) >= NERV_BIAS:           # 긴장 편향
                        chosen = 2
                    cur_emotion = EMO_NAMES.get(chosen)
            except Exception:
                pass

        res = face.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        m = {"Gaze": "-", "Smile": "-", "Blink/EAR": "-", "SmileV": 0.0,
             "Emotion": (cur_emotion if cur_emotion else "-")}
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            pt = lambda i: (lm[i].x * w, lm[i].y * h)

            ear_R = dist(pt(159), pt(145)) / max(dist(pt(33), pt(133)), 1e-6)
            ear_L = dist(pt(386), pt(374)) / max(dist(pt(362), pt(263)), 1e-6)
            ear = (ear_R + ear_L) / 2
            smile = dist(pt(61), pt(291)) / max(dist(pt(33), pt(263)), 1e-6)
            r_ratio = (pt(468)[0] - pt(33)[0]) / max(pt(133)[0] - pt(33)[0], 1e-6)
            l_ratio = (pt(473)[0] - pt(362)[0]) / max(pt(263)[0] - pt(362)[0], 1e-6)
            gh = (r_ratio + l_ratio) / 2
            gaze_h = "left" if gh < 0.38 else "right" if gh > 0.62 else "center"
            gv = (pt(468)[1] - pt(159)[1]) / max(pt(145)[1] - pt(159)[1], 1e-6)
            gaze_down = gv > 0.62

            # 실시간 긴장도(행동 기반): 시선 이탈 + 아래 + 고개 움직임
            _nose = pt(1)
            _fw = max(dist(pt(33), pt(263)), 1e-6)
            _move = (dist(_nose, prev_nose) / _fw) if prev_nose is not None else 0.0
            prev_nose = _nose
            TENSION_GAIN = 1.5
            _inst = 0.55 * (0 if gaze_h == "center" else 1) + 0.25 * (1 if gaze_down else 0) + 0.35 * min(_move * 20, 1)
            tension_ema = 0.85 * tension_ema + 0.15 * min(_inst * TENSION_GAIN, 1.0)

            if recording:
                samples.append(dict(t=time.time(), ear=ear, smile=smile, gaze_h=gaze_h,
                                    gaze_down=gaze_down, nose=pt(1),
                                    face_w=max(dist(pt(33), pt(263)), 1e-6),
                                    emotion=cur_emotion))

            m["Gaze"] = "down" if gaze_down else gaze_h
            m["Smile"] = "smile" if smile > SMILE_TH else "neutral"
            m["SmileV"] = smile
            m["Blink/EAR"] = f"{ear:.2f}"
            for idx in (33, 133, 159, 145, 362, 263, 386, 374, 61, 291, 468, 473):
                cv2.circle(frame, (int(pt(idx)[0]), int(pt(idx)[1])), 2, (0, 255, 0), -1)

        # ---- 오른쪽 패널 (한글, PIL로 그림) ----
        canvas = np.zeros((h, w + PANEL_W, 3), dtype=np.uint8)
        canvas[:, :w] = frame
        canvas[:, w:] = (30, 30, 36)
        px = w + 10
        x0 = w + 22

        # 상태 배경 박스 + 구분선 (numpy 위에 먼저)
        if recording:
            cv2.rectangle(canvas, (px, 14), (w + PANEL_W - 10, 58), (45, 30, 60), -1)
        else:
            cv2.rectangle(canvas, (px, 14), (w + PANEL_W - 10, 58), (40, 45, 40), -1)
        cv2.line(canvas, (px, 108), (w + PANEL_W - 10, 108), (75, 75, 90), 1)
        cv2.line(canvas, (px, h - 118), (w + PANEL_W - 10, h - 118), (75, 75, 90), 1)

        # 값 → 한글 변환
        emo_ko = {"Relaxed": "편안", "Neutral": "중립", "Nervous": "긴장",
                  "-": "측정 중"}.get(m["Emotion"], "측정 중")
        emo_col = {"편안": (120, 230, 120), "중립": (235, 235, 235),
                   "긴장": (255, 95, 95)}.get(emo_ko, (165, 165, 165))
        gaze_ko = {"center": "정면 응시", "left": "왼쪽", "right": "오른쪽",
                   "down": "아래 (주의)", "-": "—"}.get(m["Gaze"], m["Gaze"])
        gaze_col = (120, 230, 120) if m["Gaze"] == "center" else \
                   (165, 165, 165) if m["Gaze"] == "-" else (255, 170, 80)
        if m["Smile"] == "smile":
            smile_ko = f"미소 :)  ({m['SmileV']:.2f})"
        elif m["Smile"] == "neutral":
            smile_ko = f"무표정  ({m['SmileV']:.2f})"
        else:
            smile_ko = "—"
        smile_col = (120, 230, 120) if m["Smile"] == "smile" else (205, 205, 205)

        texts = [("모의면접 분석", x0, 74, 20, (150, 180, 255))]
        if recording:
            elapsed = int(time.time() - rec_start)
            texts.append((f"● 녹화 중   {elapsed//60:02d}:{elapsed%60:02d}", x0, 22, 25, (255, 95, 95)))
        else:
            texts.append(("● 대기 중", x0, 22, 25, (110, 220, 255)))

        _tp = int(min(tension_ema, 1) * 100)
        _tl = "낮음" if _tp < 33 else "보통" if _tp < 66 else "높음"
        _tc = (120, 230, 120) if _tp < 33 else (255, 200, 90) if _tp < 66 else (255, 90, 90)
        rows = [("긴장도", f"{_tl}  {_tp}", _tc),
                ("표정", emo_ko, emo_col), ("시선", gaze_ko, gaze_col),
                ("미소", smile_ko, smile_col), ("눈 깜빡임", m["Blink/EAR"], (220, 220, 220))]
        y = 120
        for label, value, col in rows:
            texts.append((label, x0, y, 18, (150, 150, 165)))
            texts.append((str(value), x0 + 92, y - 3, 24, col))
            y += 50

        texts += [
            ("[ S ]  면접 시작",       x0, h - 106, 19, (130, 235, 130)),
            ("[ E ]  종료 → 리포트",   x0, h - 72,  19, (130, 205, 255)),
            ("[ Q ]  끝내기",          x0, h - 38,  19, (205, 205, 205)),
        ]
        canvas = draw_texts(canvas, texts)

        cv2.imshow("Mock Interview", canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s') and not recording:
            recording = True
            samples = []
            rec_start = time.time()
            print("면접 시작")
        elif key == ord('e') and recording:
            recording = False
            print("면접 종료 → 분석 중...")
            rep = build_report(samples)
            if rep:
                show_report(rep)
            else:
                print("데이터가 부족해요. 더 길게 진행하세요.")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ---------------------------------------------------------------- 리포트 HTML 템플릿
REPORT_TEMPLATE = r"""<!DOCTYPE html><html lang=ko><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>모의면접 분석 리포트</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
 :root{--bg:#f5f6f8;--card:#fff;--line:#e6e8eb;--text:#1c1d1f;--muted:#6b7280;--hint:#9aa0a6;
   --accent:#3b6fe0;--success:#1f9d57;--warning:#d98a00;--danger:#d23f3f;
   --accent-bg:#eef3fe;--success-bg:#e8f6ee;--warning-bg:#fdf3e0;--danger-bg:#fdeceb}
 *{box-sizing:border-box;margin:0;padding:0}
 body{font-family:'Apple SD Gothic Neo','Malgun Gothic',system-ui,sans-serif;background:var(--bg);color:var(--text);line-height:1.6;padding:32px 16px}
 .wrap{max-width:780px;margin:0 auto}
 .head{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;margin-bottom:24px}
 .title{font-size:22px;font-weight:600}.sub{color:var(--hint);font-size:13px;margin-top:4px}
 .score{text-align:center;background:var(--success-bg);border:1px solid #cde9d8;border-radius:14px;padding:10px 20px;min-width:108px}
 .score .lbl{font-size:11px;color:var(--success)}.score .num{font-size:30px;font-weight:700;color:var(--success);line-height:1.1}
 .cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:20px}
 .card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px}
 .card .k{color:var(--muted);font-size:13px}.card .v{font-size:22px;font-weight:600;margin-top:6px}.card .n{font-size:12px;margin-top:3px}
 .panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px;margin-bottom:20px}
 .panel h2{font-size:15px;font-weight:600;margin-bottom:12px}
 .bar-row{margin-bottom:14px}.bar-top{display:flex;justify-content:space-between;font-size:13px;margin-bottom:5px}.bar-top .pct{color:var(--muted)}
 .track{background:var(--bg);border-radius:6px;height:9px;overflow:hidden}.fill{height:9px;border-radius:6px}
 .warn{background:var(--warning-bg);border:1px solid #f0dca8;border-radius:14px;padding:16px 18px;margin-bottom:20px}
 .warn h2{font-size:15px;font-weight:600;color:var(--warning);margin-bottom:10px}
 .warn-item{display:flex;gap:10px;font-size:14px;margin-bottom:8px}.warn-mark{color:var(--warning);font-weight:700}
 .warn-time{color:var(--hint);font-size:12px;margin-left:4px}.ok-msg{font-size:14px;color:var(--success)}
 .tips{background:var(--accent-bg);border:1px solid #d6e2fb;border-radius:14px;padding:16px 18px}
 .tips h2{font-size:15px;font-weight:600;color:var(--accent);margin-bottom:10px}.tips ul{padding-left:18px}.tips li{font-size:14px;margin-bottom:6px}
 .note{text-align:center;color:var(--hint);font-size:11px;margin-top:14px}
</style></head><body><div class=wrap>
 <div class=head>
   <div><div class=title>모의면접 분석 리포트</div><div class=sub id=sub></div></div>
   <div class=score><div class=lbl>종합 점수</div><div class=num id=total>--</div></div>
 </div>
 <div class=cards id=cards></div>
 <div class=panel><h2>긴장도 추이 · 시간 경과</h2><canvas id=chart height=110></canvas></div>
 <div class=panel><h2>항목별 분석</h2><div id=bars></div></div>
 <div class=warn><h2>시선 주의 신호</h2><div id=warns></div></div>
 <div class=tips><h2>코칭 코멘트</h2><ul id=comments></ul></div>
 <div class=note>※ 관찰된 표정·행동 신호 기반 참고 자료이며, 평가가 아닌 연습 보조용입니다. (표정 분석은 추후 추가 예정)</div>
<script>
 const data = __DATA__;
 const C={accent:'#3b6fe0',success:'#1f9d57',warning:'#d98a00',danger:'#d23f3f'};
 sub.textContent = data.date + ' · 면접 시간 ' + data.duration;
 total.textContent = data.totalScore;
 cards.innerHTML = data.cards.map(function(c){
   return '<div class=card><div class=k>'+c.key+'</div><div class=v>'+c.value+
          '</div><div class=n style="color:'+C[c.color]+'">'+c.note+'</div></div>';
 }).join('');
 bars.innerHTML = data.bars.map(function(b){
   return '<div class=bar-row><div class=bar-top><span>'+b.label+'</span><span class=pct>'+b.pct+
          '%</span></div><div class=track><div class=fill style="width:'+b.pct+'%;background:'+C[b.color]+'"></div></div></div>';
 }).join('');
 comments.innerHTML = data.comments.map(function(t){ return '<li>'+t+'</li>'; }).join('');

 warns.innerHTML = (data.warnings && data.warnings.length)
   ? data.warnings.map(function(w){
       var tm = w.time ? '<span class=warn-time>'+w.time+'</span>' : '';
       return '<div class=warn-item><span class=warn-mark>!</span><span>'+w.text+tm+'</span></div>';
     }).join('')
   : '<div class=ok-msg>시선 관련 특이사항이 없었어요. 안정적인 시선 처리였습니다.</div>';
 var labels = data.tension.map(function(_,i){
   return i===0 ? '시작' : (i===data.tension.length-1 ? '종료' : '');
 });
 var cfg = {type:'line',
   data:{labels:labels, datasets:[{data:data.tension, borderColor:C.accent,
     backgroundColor:'rgba(59,111,224,.08)', fill:true, tension:.35, pointRadius:3, borderWidth:3}]},
   options:{plugins:{legend:{display:false}},
     scales:{y:{min:0,max:100,ticks:{stepSize:25}}, x:{grid:{display:false}}}}};
 new Chart(chart, cfg);
</script></div></body></html>"""

if __name__ == "__main__":
    main()
