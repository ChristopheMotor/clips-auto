"""Clipping automatique : clips Twitch FR qui buzzent -> TikTok verticaux sous-titrés -> Telegram."""
import json, os, re, subprocess, sys, pathlib, datetime

ROOT = pathlib.Path(__file__).parent
STATE = ROOT / "state" / "posted.json"
OUT = ROOT / "out"
N_CLIPS = int(os.environ.get("N_CLIPS", "3"))
MIN_DUR, MAX_DUR = 8, 60


def sh(*args, **kw):
    return subprocess.run(args, check=True, capture_output=True, text=True, **kw).stdout


def streamers():
    return [l.strip() for l in (ROOT / "streamers.txt").read_text().splitlines()
            if l.strip() and not l.startswith("#")]


def list_clips(channel, rng):
    url = f"https://www.twitch.tv/{channel}/clips?filter=clips&range={rng}"
    try:
        data = json.loads(sh("yt-dlp", "--flat-playlist", "-J", "--playlist-end", "10", url, timeout=120))
    except Exception as e:
        print(f"[skip] {channel}: {e}", file=sys.stderr)
        return []
    out = []
    for e in data.get("entries") or []:
        d = e.get("duration") or 0
        if MIN_DUR <= d <= MAX_DUR:
            out.append({"channel": channel, "title": e.get("title") or "", "views": e.get("view_count") or 0,
                        "duration": d, "url": e["url"], "id": e["url"].rstrip("/").split("/")[-1]})
    return out


def pick(posted):
    clips = []
    for ch in streamers():
        clips += list_clips(ch, "24hr")
    if len(clips) < N_CLIPS * 2:  # journée calme : on élargit à 7 jours
        for ch in streamers():
            clips += list_clips(ch, "7d")
    seen, ranked = set(), []
    for c in sorted(clips, key=lambda c: c["views"], reverse=True):
        if c["id"] in posted or c["id"] in seen:
            continue
        seen.add(c["id"])
        ranked.append(c)
    # max 1 clip par streamer pour varier le compte
    chosen, chans = [], set()
    for c in ranked:
        if c["channel"] not in chans:
            chosen.append(c); chans.add(c["channel"])
        if len(chosen) == N_CLIPS:
            break
    return chosen


def ts(t):
    h, r = divmod(t, 3600); m, s = divmod(r, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def make_ass(words, path):
    head = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,DejaVu Sans,78,&H00FFFFFF,&H0000FFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,6,2,2,60,60,1060,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    # groupes de 3 mots, mot courant en jaune
    for i in range(0, len(words), 3):
        grp = words[i:i + 3]
        nxt = words[i + 3]["start"] if i + 3 < len(words) else grp[-1]["end"] + 0.5
        for j, w in enumerate(grp):
            # le texte reste à l'écran jusqu'au groupe suivant (max 1,5 s de blanc)
            end = grp[j + 1]["start"] if j + 1 < len(grp) else min(nxt, w["end"] + 1.5)
            txt = " ".join(("{\\c&H00FFFF&}" + x["w"].upper() + "{\\c&HFFFFFF&}") if k == j else x["w"].upper()
                           for k, x in enumerate(grp))
            lines.append(f"Dialogue: 0,{ts(w['start'])},{ts(end)},Sub,,0,0,0,,{{\\fad(0,0)}}{txt}")
    path.write_text(head + "\n".join(lines), encoding="utf-8")


def transcribe(video):
    import numpy as np
    from faster_whisper import WhisperModel
    # audio décodé par ffmpeg (évite les soucis de version PyAV)
    raw = subprocess.run(["ffmpeg", "-i", str(video), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
                         check=True, capture_output=True).stdout
    audio = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    model = WhisperModel("small", device="cpu", compute_type="int8")
    segs, _ = model.transcribe(audio, language="fr", word_timestamps=True, vad_filter=False,
                              condition_on_previous_text=False)
    words = []
    for s in segs:
        for w in s.words or []:
            t = w.word.strip()
            if t:
                words.append({"w": t, "start": w.start, "end": w.end})
    return words


def esc(s):
    return s.replace("\\", "").replace(":", "\\:").replace("'", "’").replace("%", "\\%")


def render(clip, workdir):
    src = workdir / "src.mp4"
    sh("yt-dlp", "-f", "best[height<=1080]", "-o", str(src), clip["url"], timeout=300)
    words = transcribe(src)
    ass = workdir / "subs.ass"
    make_ass(words, ass)
    hook = esc(clip["title"][:40])
    out = OUT / f"{clip['channel']}_{clip['id'][:20]}.mp4"
    # fond flouté plein écran + vidéo centrée en largeur + titre en haut + sous-titres
    vf = ("[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=25:5[bg];"
          "[0:v]scale=1080:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2,"
          f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{hook}':"
          "fontcolor=white:fontsize=64:borderw=6:bordercolor=black:x=(w-text_w)/2:y=260,"
          f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='@{clip['channel']}':"
          "fontcolor=white@0.8:fontsize=42:borderw=4:bordercolor=black:x=(w-text_w)/2:y=350,"
          f"ass={ass}[v]")
    sh("ffmpeg", "-y", "-i", str(src), "-filter_complex", vf, "-map", "[v]", "-map", "0:a?",
       "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-c:a", "aac", "-b:a", "160k",
       "-movflags", "+faststart", str(out), timeout=900)
    return out


def caption(clip):
    tags = f"#{clip['channel']} #twitchfr #clip #stream #pourtoi #fyp"
    return f"{clip['title']} 😂\n\n🎥 twitch.tv/{clip['channel']}\n{tags}"


def telegram(video, text):
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (tok and chat):
        print("[info] pas de Telegram configuré, clip dispo en artefact GitHub")
        return
    sh("curl", "-sf", "-F", f"chat_id={chat}", "-F", f"video=@{video}", "-F", "supports_streaming=true",
       "--form-string", f"caption={text[:1000]}", f"https://api.telegram.org/bot{tok}/sendVideo", timeout=300)


def main():
    OUT.mkdir(exist_ok=True)
    posted = json.loads(STATE.read_text()) if STATE.exists() else {}
    chosen = pick(posted)
    print(f"{len(chosen)} clips choisis:", [(c['channel'], c['views'], c['title']) for c in chosen])
    for i, c in enumerate(chosen):
        wd = OUT / f"work{i}"; wd.mkdir(exist_ok=True)
        try:
            v = render(c, wd)
            cap = caption(c)
            (OUT / (v.stem + ".txt")).write_text(cap, encoding="utf-8")
            telegram(v, cap)
            posted[c["id"]] = {"channel": c["channel"], "date": datetime.date.today().isoformat()}
        except Exception as e:
            print(f"[erreur] {c['url']}: {e}", file=sys.stderr)
            if hasattr(e, "stderr"):
                print(e.stderr[-1500:], file=sys.stderr)
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(posted, indent=1))


if __name__ == "__main__":
    main()
