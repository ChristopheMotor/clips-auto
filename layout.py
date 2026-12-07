"""Mise en page TikTok façon clipping : facecam en haut, jeu en bas, sous-titres entre les deux.
Détection auto de la facecam (OpenCV). Repli : caméra plein écran centrée, ou fond flouté si pas de visage."""
import subprocess, json
import numpy as np
import cv2

W, H = 1080, 1920
CAM_H = 720                       # hauteur du bandeau facecam
GAME_H = H - CAM_H                # hauteur du bloc jeu
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def probe(src):
    d = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height:format=duration", "-of", "json", str(src)],
                                  capture_output=True, text=True, check=True).stdout)
    s = d["streams"][0]
    return s["width"], s["height"], float(d["format"]["duration"])


def find_face(src):
    """Boîte du visage la plus stable sur ~10 images : (x, y, w, h) en pixels source, ou None."""
    vw, vh, dur = probe(src)
    casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    boxes = []
    for t in np.linspace(1, max(1.5, dur - 1), 10):
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(src), "-frames:v", "1",
                              "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
        if len(raw) != vw * vh:
            continue
        img = np.frombuffer(raw, np.uint8).reshape(vh, vw)
        f = casc.detectMultiScale(img, 1.15, 6, minSize=(vh // 20, vh // 20))
        if len(f):
            boxes.append(max(f, key=lambda b: b[2] * b[3]))
    if len(boxes) < 3:
        return None
    b = np.median(np.array(boxes), axis=0).astype(int)
    # garder seulement les détections proches de la médiane (la facecam ne bouge pas)
    ok = [x for x in boxes if abs(x[0] - b[0]) < b[2] and abs(x[1] - b[1]) < b[3]]
    if len(ok) < 3:
        return None
    return tuple(int(v) for v in np.median(np.array(ok), axis=0))


def even(v):
    return int(v) // 2 * 2


def build(src, ass, hook, channel):
    """Renvoie le filter_complex ffmpeg qui sort [v]."""
    vw, vh, _ = probe(src)
    face = find_face(src)
    top = (f"drawtext=fontfile={FONT}:text='{hook}':fontcolor=white:fontsize=60:borderw=6:bordercolor=black:"
           f"x=(w-text_w)/2:y=110:enable='lt(t,4)',"
           f"drawtext=fontfile={FONT}:text='@{channel}':fontcolor=white@0.85:fontsize=38:borderw=4:bordercolor=black:"
           f"x=(w-text_w)/2:y=185")
    if face is None:  # pas de facecam : vidéo centrée sur fond flouté
        return ("[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=25:5[bg];"
                "[0:v]scale=1080:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2,"
                f"{top},ass={ass}[v]"), "flou"
    fx, fy, fw, fh = face
    if fw > vw * 0.16:  # visage énorme : stream en mode caméra plein écran -> recadrage vertical sur le visage
        cw = even(vh * W / H)
        cx = even(min(max(fx + fw / 2 - cw / 2, 0), vw - cw))
        return f"[0:v]crop={cw}:{vh}:{cx}:0,scale={W}:{H},{top},ass={ass}[v]", "camera"
    # facecam : zone autour du visage au format du bandeau (1080x720 = 3:2)
    ch = min(vh, fh * 3.2)
    cw = ch * W / CAM_H
    if cw > vw * 0.45:
        cw = vw * 0.45; ch = cw * CAM_H / W
    cx = min(max(fx + fw / 2 - cw / 2, 0), vw - cw)
    cy = min(max(fy + fh * 0.45 - ch / 2, 0), vh - ch)
    cam = f"crop={even(cw)}:{even(ch)}:{even(cx)}:{even(cy)},scale={W}:{CAM_H}"
    # jeu : recadrage central au format du bloc du bas
    gw = even(vh * W / GAME_H)
    game = f"crop={gw}:{vh}:{even((vw - gw) / 2)}:0,scale={W}:{GAME_H}"
    return (f"[0:v]split[a][b];[a]{cam}[cam];[b]{game}[game];[cam][game]vstack,"
            f"drawbox=x=0:y={CAM_H - 3}:w={W}:h=6:color=black@0.9:t=fill,"
            f"{top},ass={ass}[v]"), "facecam"
