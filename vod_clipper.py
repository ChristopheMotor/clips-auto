"""VOD Twitch -> détection des moments forts (pics de son + réactions dans la transcription) -> TikToks."""
import json, os, re, sys, subprocess, pathlib, datetime
import numpy as np
import clipper  # réutilise transcribe / make_ass / caption / telegram

ROOT = pathlib.Path(__file__).parent
STATE = ROOT / "state" / "vods.json"
OUT = ROOT / "out"
N_CLIPS = int(os.environ.get("N_CLIPS", "3"))
CLIP_LEN = 45          # secondes par TikTok
PRE = 25               # secondes gardées avant le pic (le contexte qui mène au moment)
MIN_GAP = 240          # écart mini entre deux moments
REACT = re.compile(r"\b(ah+h|ha(ha)+|mdr|ptdr|putain|wesh|quoi+|non+ non|oh+|wow|incroyable|j'?y crois pas|c'?est pas possible|t'?es fou|chef|gg|ouais+)\b", re.I)


def sh(*a, **kw):
    return subprocess.run(a, check=True, capture_output=True, text=True, **kw).stdout


def latest_vod(done):
    for ch in clipper.streamers():
        try:
            d = json.loads(sh("yt-dlp", "--flat-playlist", "-J", "--playlist-end", "3",
                              f"https://www.twitch.tv/{ch}/videos?filter=archives&sort=time", timeout=120))
        except Exception:
            continue
        for e in d.get("entries") or []:
            vid = e["url"].rstrip("/").split("/")[-1]
            if vid in done or (e.get("duration") or 0) < 1800:
                continue
            try:  # VOD réservée aux abonnés / bloquée -> suivante
                sh("yt-dlp", "-F", e["url"], timeout=60)
            except subprocess.CalledProcessError:
                print(f"[skip] {ch} {vid} inaccessible", file=sys.stderr)
                continue
            return {"channel": ch, "id": vid, "url": e["url"], "title": e.get("title") or ""}
    return None


def loudness(audio_path):
    """Volume (dB) seconde par seconde."""
    raw = subprocess.run(["ffmpeg", "-i", str(audio_path), "-f", "s16le", "-ac", "1", "-ar", "8000", "-"],
                         check=True, capture_output=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    n = len(x) // 8000
    rms = np.sqrt((x[: n * 8000].reshape(n, 8000) ** 2).mean(1) + 1e-9)
    return 20 * np.log10(rms)


def candidates(db, k):
    """Pics de volume au-dessus du niveau habituel des 5 minutes autour."""
    n = len(db)
    sm = np.convolve(db, np.ones(4) / 4, mode="same")              # pic tenu ~4 s
    base = np.array([np.median(db[max(0, i - 150): i + 150]) for i in range(0, n, 10)])
    base = np.repeat(base, 10)[:n]
    score = sm - base
    order = np.argsort(score)[::-1]
    picked = []
    for i in order:
        if i < 60 or i > n - 30:
            continue
        if all(abs(i - j) > MIN_GAP for j in picked):
            picked.append(int(i))
        if len(picked) == k:
            break
    return picked


def react_score(words):
    txt = " ".join(w["w"] for w in words)
    return len(REACT.findall(txt)) + 0.02 * len(words)   # réactions + un peu de densité de parole


def cut(vod, start, path):
    sh("yt-dlp", "-f", "best[height<=1080]/best", "--download-sections", f"*{start}-{start + CLIP_LEN}",
       "--force-keyframes-at-cuts", "-o", str(path), vod["url"], timeout=600)


def hook_from(words):
    """Phrase d'accroche : la réaction la plus marquante du moment."""
    txt = " ".join(w["w"] for w in words)
    sents = [s.strip() for s in re.split(r"[.!?…]", txt) if 3 <= len(s.strip()) <= 40]
    sents.sort(key=lambda s: len(REACT.findall(s)), reverse=True)
    return (sents[0] if sents else "Le moment de la VOD").upper()


def render(vod, start, i):
    wd = OUT / f"vod{i}"; wd.mkdir(parents=True, exist_ok=True)
    src = wd / "src.mp4"
    cut(vod, start, src)
    words = clipper.transcribe(src)
    ass = wd / "subs.ass"; clipper.make_ass(words, ass)
    hook = clipper.esc(hook_from(words)[:38])
    out = OUT / f"{vod['channel']}_{vod['id']}_{start}.mp4"
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    vf = ("[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=25:5[bg];"
          "[0:v]scale=1080:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2,"
          f"drawtext=fontfile={font}:text='{hook}':fontcolor=white:fontsize=64:borderw=6:bordercolor=black:x=(w-text_w)/2:y=260:enable='lt(t,4)',"
          f"drawtext=fontfile={font}:text='@{vod['channel']}':fontcolor=white@0.8:fontsize=42:borderw=4:bordercolor=black:x=(w-text_w)/2:y=350:enable='lt(t,4)',"
          f"ass={ass}[v]")
    sh("ffmpeg", "-y", "-i", str(src), "-filter_complex", vf, "-map", "[v]", "-map", "0:a?", "-c:v", "libx264",
       "-preset", "veryfast", "-crf", "21", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out), timeout=900)
    return out, hook_from(words)


def main():
    OUT.mkdir(exist_ok=True)
    done = json.loads(STATE.read_text()) if STATE.exists() else {}
    vod = latest_vod(done)
    if not vod:
        sys.exit("Aucune VOD accessible.")
    print("VOD:", vod)
    audio = OUT / "audio.m4a"
    sh("yt-dlp", "-f", "audio_only/bestaudio", "--concurrent-fragments", "16", "-o", str(audio), vod["url"], timeout=2400)
    db = loudness(audio)
    cands = candidates(db, N_CLIPS * 3)
    # départage : on écoute chaque candidat (60 s) et on garde ceux avec le plus de réactions
    scored = []
    for t in cands:
        seg = OUT / f"cand_{t}.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(t - 40), "-t", "60", "-i", str(audio), str(seg)], check=True)
        scored.append((react_score(clipper.transcribe(seg)), t))
    scored.sort(reverse=True)
    print("candidats:", scored)
    for i, (s, t) in enumerate(scored[:N_CLIPS]):
        start = max(0, t - PRE)
        try:
            v, hook = render(vod, start, i)
            cap = f"{hook.capitalize()} 😂\n\n🎥 twitch.tv/{vod['channel']}\n#{vod['channel']} #twitchfr #stream #pourtoi #fyp"
            (OUT / (v.stem + ".txt")).write_text(cap, encoding="utf-8")
            clipper.telegram(v, cap)
        except Exception as e:
            print(f"[erreur] {t}: {e} {getattr(e, 'stderr', '')[-800:]}", file=sys.stderr)
    done[vod["id"]] = {"channel": vod["channel"], "date": datetime.date.today().isoformat()}
    STATE.parent.mkdir(exist_ok=True); STATE.write_text(json.dumps(done, indent=1))


if __name__ == "__main__":
    main()
