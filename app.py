"""
Compression Studio  -  un seul fichier source (backend + interface web)

Lancer :   python app.py
Ouvrir :   http://127.0.0.1:8000   (s'ouvre automatiquement)

Techniques
  Texte : Zstandard, Zlib, Lzip (LZMA)
  Image : AVIF, DjVu (algorithme maison, sans bibliothèque), VP8 (WebP)  -> SSIM, MSE, PSNR
  Audio : WMA, DTS, E-AC-3                -> MSE, MAE, PSNR
"""
import io
import lzma
import os
import re
import shutil
import subprocess
import struct
import tempfile
import threading
import time
import uuid
import wave
import webbrowser
import zlib
from collections import OrderedDict

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image, ImageOps, features

try:  # plugin AVIF pour les anciennes versions de Pillow (inoffensif sinon)
    import pillow_avif  # noqa: F401
except ImportError:
    pass

try:
    import zstandard
except ImportError:
    zstandard = None

from skimage.metrics import structural_similarity

app = FastAPI(title="Compression Studio")

# Mémoire des derniers résultats (pour le bouton « Enregistrer .bin » et les aperçus)
STORE: "OrderedDict[str, dict]" = OrderedDict()
STORE_MAX = 20


def store_put(binary: bytes, tech: str, preview: bytes, preview_type: str) -> str:
    rid = uuid.uuid4().hex[:12]
    STORE[rid] = {"bin": binary, "tech": tech, "preview": preview, "ptype": preview_type}
    while len(STORE) > STORE_MAX:
        STORE.popitem(last=False)
    return rid


# ----------------------------------------------------------------------------
# Détection des outils externes
# ----------------------------------------------------------------------------
_ENCODER_CACHE: dict = {}


def ffmpeg_for(encoder: str):
    """Retourne un ffmpeg capable d'utiliser l'encodeur demandé (système, sinon imageio-ffmpeg)."""
    if encoder in _ENCODER_CACHE:
        return _ENCODER_CACHE[encoder]
    exes = []
    system = shutil.which("ffmpeg")
    if system:
        exes.append(system)
    try:
        import imageio_ffmpeg

        exes.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    result = None
    for exe in exes:
        try:
            out = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20).stdout
            if re.search(r"\s" + re.escape(encoder) + r"\s", out):
                result = exe
                break
        except Exception:
            continue
    _ENCODER_CACHE[encoder] = result
    return result


def avif_ok() -> bool:
    try:
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), "white").save(buf, "AVIF")
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------------
# TEXTE : Zstandard, Zlib, Lzip (algorithme LZMA)
# ----------------------------------------------------------------------------
# Niveau maximal n de chaque technique = nombre de réglages réellement différents.
# n = 1 : compression légère  ->  n = max : compression maximale.
LEVELS = {
    "zstd": 22,   # Zstandard : niveaux 1 à 22
    "zlib": 9,    # Zlib : niveaux 1 à 9
    "lzip": 10,   # Lzip / LZMA : préréglages 0 à 9
    "avif": 63,   # AVIF : 64 pas de quantification (0 à 63)
    "djvu": 60,   # DjVu : 60 réglages (fond réduit ÷8 -> ÷2, seuil de détails 40 -> 4)
    "vp8": 91,    # VP8 (WebP) : qualité de 95 à 5
    "wma": 9,     # WMA : 9 débits qui donnent des fichiers différents
    "dts": 7,     # DTS : 7 débits possibles (320 à 1024 kb/s)
    "eac3": 19,   # E-AC-3 : 19 débits possibles (32 à 640 kb/s)
}


def clamp_n(n: int, tech: str) -> int:
    return max(1, min(LEVELS[tech], int(n)))


def text_codec(tech: str, data: bytes, n: int):
    n = clamp_n(n, tech) if tech in LEVELS else 1
    if tech == "zstd":
        if zstandard is None:
            raise HTTPException(400, "Module 'zstandard' manquant : pip install zstandard")
        level = n  # 1..22
        t0 = time.perf_counter()
        comp = zstandard.ZstdCompressor(level=level).compress(data)
        dt = time.perf_counter() - t0
        back = zstandard.ZstdDecompressor().decompress(comp)
    elif tech == "zlib":
        level = n  # 1..9
        t0 = time.perf_counter()
        comp = zlib.compress(data, level)
        dt = time.perf_counter() - t0
        back = zlib.decompress(comp)
    elif tech == "lzip":
        # Lzip utilise l'algorithme LZMA ; ici : flux LZMA (format .lzma) via la bibliothèque standard.
        level = n - 1  # préréglage 0..9
        t0 = time.perf_counter()
        comp = lzma.compress(data, format=lzma.FORMAT_ALONE, preset=level)
        dt = time.perf_counter() - t0
        back = lzma.decompress(comp, format=lzma.FORMAT_ALONE)
    else:
        raise HTTPException(400, "Technique texte inconnue")
    return comp, back, dt, level


@app.post("/api/text")
def api_text(technique: str = Form(...), level: int = Form(5), text: str = Form("")):
    data = text.encode("utf-8")
    if not data:
        raise HTTPException(400, "Entrez un texte ou ouvrez un fichier texte.")
    comp, back, dt, used = text_codec(technique, data, level)
    hexdump = " ".join(f"{b:02x}" for b in comp[:192]) + (" …" if len(comp) > 192 else "")
    rid = store_put(comp, technique, b"", "")
    return {
        "id": rid,
        "before": len(data),
        "after": len(comp),
        "time_ms": dt * 1000,
        "metrics": {"Intégrité": "Identique" if back == data else "Différent"},
        "hex": hexdump,
        "restored": back.decode("utf-8", "replace")[:4000],
        "info": f"Niveau interne utilisé : {used} (n = {clamp_n(level, technique)} sur {LEVELS[technique]})",
    }


# ----------------------------------------------------------------------------
# IMAGE : AVIF, DjVu, VP8 (WebP)
# ----------------------------------------------------------------------------
def image_metrics(ref: Image.Image, dec: Image.Image) -> dict:
    a = np.asarray(ref.convert("RGB"), dtype=np.float64)
    if dec.size != ref.size:
        dec = dec.resize(ref.size)
    b = np.asarray(dec.convert("RGB"), dtype=np.float64)
    mse = float(np.mean((a - b) ** 2))
    psnr = None if mse == 0 else float(10 * np.log10(255.0**2 / mse))
    side = min(a.shape[0], a.shape[1])
    win = 7 if side >= 7 else (side if side % 2 == 1 else side - 1)
    ssim = float(structural_similarity(a, b, channel_axis=2, data_range=255, win_size=max(win, 3)))
    return {"SSIM": ssim, "MSE": mse, "PSNR": psnr}


# ---------------------------------------------------------------------------
# DjVu : algorithme maison, sans DjVuLibre ni bibliothèque d'image.
# Idée de DjVu (séparation en couches) :
#   1) FOND      : image réduite (÷s), niveaux quantifiés  -> très peu d'octets
#   2) MASQUE    : carte binaire des pixels où le fond ne suffit pas (texte, contours)
#   3) DÉTAILS   : écart (original - fond) mémorisé seulement aux pixels du masque
# Les trois couches sont ensuite tassées avec LZMA (module standard de Python).
# Ce n'est PAS le vrai format .djvu : le fichier produit est un format maison.
# ---------------------------------------------------------------------------
MDJ_MAGIC = b"MDJ1"


def djvu_params(n: int):
    """Niveau n (1..60) -> (s = réduction du fond, T = seuil du masque, qb = pas du fond, qr = pas des détails)."""
    t = (clamp_n(n, "djvu") - 1) / (LEVELS["djvu"] - 1)  # 0 -> 1
    s = int(round(8 - 6 * t))        # 8 -> 2
    T = int(round(40 - 36 * t))      # 40 -> 4
    qb = int(round(24 - 22 * t))     # 24 -> 2
    qr = max(2, T // 2)
    return s, T, qb, qr


def _resize_bilinear(a: np.ndarray, H: int, W: int, s: int) -> np.ndarray:
    """Agrandit le fond (h, w, c) en (H, W, c) par interpolation bilinéaire (numpy seulement)."""
    h, w = a.shape[:2]
    ys = (np.arange(H) + 0.5) / s - 0.5
    xs = (np.arange(W) + 0.5) / s - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    wy = np.clip(ys - np.floor(ys), 0, 1).astype(np.float32)[:, None, None]
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    wx = np.clip(xs - np.floor(xs), 0, 1).astype(np.float32)[None, :, None]
    rows = a[y0] * (1 - wy) + a[y1] * wy
    return rows[:, x0] * (1 - wx) + rows[:, x1] * wx


def mdj_encode(img: Image.Image, n: int, gray: bool) -> bytes:
    s, T, qb, qr = djvu_params(n)
    arr = np.asarray(img.convert("L") if gray else img.convert("RGB"), dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    H, W, c = arr.shape
    # 1) FOND : moyenne par blocs s x s, puis quantification (pas qb)
    ph, pw = (-H) % s, (-W) % s
    pad = np.pad(arr, ((0, ph), (0, pw), (0, 0)), mode="edge")
    low = pad.reshape((H + ph) // s, s, (W + pw) // s, s, c).mean(axis=(1, 3))
    lq = np.clip(np.round(low / qb), 0, 255).astype(np.uint8)
    # codage différentiel horizontal : les zones lisses deviennent des zéros, très compressibles
    delta = np.diff(lq, axis=1, prepend=np.zeros((lq.shape[0], 1, c), dtype=np.uint8))
    # 2) MASQUE : pixels où le fond reconstruit s'écarte de l'original de plus de T
    bg = _resize_bilinear(lq.astype(np.float32) * qb, H, W, s)
    resid = arr - bg
    mask = np.abs(resid).max(axis=2) > T
    # 3) DÉTAILS : écart quantifié (pas qr) aux seuls pixels du masque
    det = np.clip(np.round(resid[mask] / qr), -127, 127).astype(np.int8)
    payload = delta.tobytes() + np.packbits(mask).tobytes() + det.tobytes()
    header = struct.pack("<4sIIBBBB", MDJ_MAGIC, W, H, c, s, qb, qr)
    return header + lzma.compress(payload, format=lzma.FORMAT_ALONE, preset=9)


def mdj_decode(data: bytes) -> Image.Image:
    magic, W, H, c, s, qb, qr = struct.unpack("<4sIIBBBB", data[:16])
    if magic != MDJ_MAGIC:
        raise HTTPException(500, "Fichier DjVu invalide")
    payload = lzma.decompress(data[16:], format=lzma.FORMAT_ALONE)
    lh, lw = -(-H // s), -(-W // s)
    n_low, n_mask = lh * lw * c, -(-(H * W) // 8)
    delta = np.frombuffer(payload[:n_low], dtype=np.uint8).reshape(lh, lw, c)
    lq = np.cumsum(delta, axis=1, dtype=np.uint8)  # inverse du codage différentiel (modulo 256)
    mask = np.unpackbits(np.frombuffer(payload[n_low:n_low + n_mask], dtype=np.uint8))[: H * W].astype(bool).reshape(H, W)
    det = np.frombuffer(payload[n_low + n_mask:], dtype=np.int8).reshape(-1, c).astype(np.float32) * qr
    out = _resize_bilinear(lq.astype(np.float32) * qb, H, W, s)
    out[mask] += det
    out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    if c == 1:
        out = np.repeat(out, 3, axis=2)
    return Image.fromarray(out, "RGB")


def image_codec(tech: str, img: Image.Image, n: int, gray: bool = False):
    if tech not in ("avif", "vp8", "djvu"):
        raise HTTPException(400, "Technique image inconnue")
    n = clamp_n(n, tech)
    if tech == "avif":
        quality = round(5 + (n - 1) * 90 / (LEVELS["avif"] - 1))  # n=1 -> 5, n=max -> 95
    elif tech == "vp8":
        quality = 4 + n  # 5 -> 95
    else:
        quality = 0  # DjVu : réglages calculés par djvu_params(n)
    if tech == "avif":
        if not avif_ok():
            raise HTTPException(400, "AVIF non disponible : pip install -U pillow pillow-avif-plugin")
        buf = io.BytesIO()
        t0 = time.perf_counter()
        img.save(buf, "AVIF", quality=quality, speed=6)
        dt = time.perf_counter() - t0
        comp = buf.getvalue()
        dec = Image.open(io.BytesIO(comp)).convert("RGB")
    elif tech == "vp8":
        # VP8 = codec vidéo dont les images « intra » sont utilisées par WebP (avec perte)
        buf = io.BytesIO()
        t0 = time.perf_counter()
        img.save(buf, "WEBP", quality=quality, method=4)
        dt = time.perf_counter() - t0
        comp = buf.getvalue()
        dec = Image.open(io.BytesIO(comp)).convert("RGB")
    elif tech == "djvu":
        t0 = time.perf_counter()
        comp = mdj_encode(img, n, gray)
        dt = time.perf_counter() - t0
        dec = mdj_decode(comp)
    else:
        raise HTTPException(400, "Technique image inconnue")
    return comp, dec, dt, (("fond réduit ÷%d, seuil de détails %d" % djvu_params(n)[:2]) if tech == "djvu" else f"qualité interne {quality}"), n


@app.post("/api/image")
async def api_image(technique: str = Form(...), level: int = Form(5), gray: str = Form("0"), file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Ajoutez une image.")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception:
        raise HTTPException(400, "Ce fichier n'est pas une image lisible.")
    is_gray = gray == "1"
    if is_gray:  # image de référence en niveaux de gris (les métriques la comparent à la version compressée)
        img = ImageOps.grayscale(img).convert("RGB")
    comp, dec, dt, param, n_used = image_codec(technique, img, level, is_gray)
    metrics = image_metrics(img, dec)
    png = io.BytesIO()
    dec.save(png, "PNG")
    rid = store_put(comp, technique, png.getvalue(), "image/png")
    return {
        "id": rid,
        "before": len(raw),
        "after": len(comp),
        "time_ms": dt * 1000,
        "metrics": metrics,
        "preview": f"/api/preview/{rid}",
        "info": f"Image décodée après compression · {img.width} × {img.height} · {param} (n = {n_used} sur {LEVELS[technique]})" + (" · niveaux de gris" if is_gray else ""),
    }


# ----------------------------------------------------------------------------
# AUDIO : WMA, DTS, E-AC-3  (via FFmpeg)
# ----------------------------------------------------------------------------
# "ladder" : liste des débits (kb/s), du plus élevé au plus faible.
# Niveau n : n = 1 -> débit le plus faible, n = max -> débit le plus élevé (n grand = meilleure qualité)
AUDIO_SPECS = {
    "wma": {"enc": "wmav2", "ext": "wma", "fmt": "asf", "sr": 44100, "extra": [],
            "ladder": [192, 160, 112, 96, 80, 64, 48, 40, 24]},
    "dts": {"enc": "dca", "ext": "dts", "fmt": "dts", "sr": 48000, "extra": ["-strict", "-2"],
            "ladder": [1024, 768, 640, 512, 448, 384, 320]},
    "eac3": {"enc": "eac3", "ext": "eac3", "fmt": "eac3", "sr": 48000, "extra": [],
             "ladder": [640, 576, 512, 448, 384, 320, 256, 224, 192, 160, 128, 112, 96, 80, 64, 56, 48, 40, 32]},
}
for _t, _sp in AUDIO_SPECS.items():
    _sp["min"] = _sp["ladder"][-1]
    assert len(_sp["ladder"]) == LEVELS[_t]


def pick_bitrate(tech: str, n: int, orig_kbps: float) -> int:
    """Débit du niveau n. Si le fichier d'origine est déjà léger, on prend le plus haut débit
    de la liste qui reste sous 80 % du débit d'origine (pour que la taille diminue)."""
    spec = AUDIO_SPECS[tech]
    kbps = spec["ladder"][len(spec["ladder"]) - clamp_n(n, tech)]
    if kbps > orig_kbps * 0.8:
        kbps = max([r for r in spec["ladder"] if r <= orig_kbps * 0.8] or [spec["min"]])
    return kbps


def read_wav(path: str):
    with wave.open(path, "rb") as w:
        ch = w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return data.reshape(-1, ch).astype(np.float64) / 32768.0


def align(ref: np.ndarray, dec: np.ndarray):
    """Compense le retard introduit par l'encodeur (corrélation FFT), puis coupe à la même longueur."""
    n = min(len(ref), len(dec), 48000 * 10)
    if n > 1024:
        a, b = ref[:n].mean(axis=1), dec[:n].mean(axis=1)
        size = 1 << (2 * n - 1).bit_length()
        corr = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)
        lim = 8192
        lags = np.concatenate([np.arange(0, lim + 1), np.arange(-lim, 0)])
        k = int(lags[np.argmax(corr[lags % size])])
        if k < 0:
            dec = dec[-k:]
        elif k > 0:
            ref = ref[k:]
    m = min(len(ref), len(dec))
    return ref[:m], dec[:m]


def audio_metrics(ref: np.ndarray, dec: np.ndarray) -> dict:
    ref, dec = align(ref, dec)
    if len(ref) == 0:
        raise HTTPException(500, "Audio vide après décodage.")
    diff = ref - dec
    mse = float(np.mean(diff**2))
    mae = float(np.mean(np.abs(diff)))
    psnr = None if mse == 0 else float(10 * np.log10(1.0 / mse))  # crête = 1.0 (signal normalisé)
    return {"MSE": mse, "MAE": mae, "PSNR": psnr}


@app.post("/api/audio")
async def api_audio(technique: str = Form(...), level: int = Form(5), file: UploadFile = File(...)):
    spec = AUDIO_SPECS.get(technique)
    if not spec:
        raise HTTPException(400, "Technique audio inconnue")
    ffmpeg = ffmpeg_for(spec["enc"])
    if not ffmpeg:
        raise HTTPException(400, f"FFmpeg avec l'encodeur '{spec['enc']}' introuvable : installez FFmpeg (ffmpeg.org).")
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Ajoutez un fichier audio.")
    suffix = os.path.splitext(file.filename or "")[1] or ".audio"
    sr = spec["sr"]
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in" + suffix)
        enc = os.path.join(tmp, "out." + spec["ext"])
        ref_wav, dec_wav = os.path.join(tmp, "ref.wav"), os.path.join(tmp, "dec.wav")
        with open(src, "wb") as f:
            f.write(raw)

        def run(cmd):
            r = subprocess.run([ffmpeg, "-hide_banner", "-y", *cmd], capture_output=True, text=True)
            if r.returncode != 0:
                raise HTTPException(500, "FFmpeg a échoué : " + r.stderr[-400:])

        run(["-i", src, "-vn", "-ac", "2", "-ar", str(sr), "-c:a", "pcm_s16le", ref_wav])  # référence
        ref = read_wav(ref_wav)
        duration = max(len(ref) / sr, 0.01)
        orig_kbps = len(raw) * 8 / duration / 1000
        kbps = pick_bitrate(technique, level, orig_kbps)
        t0 = time.perf_counter()
        run(["-i", src, "-vn", "-ac", "2", "-ar", str(sr), "-c:a", spec["enc"], "-b:a", f"{kbps}k",
             *spec["extra"], "-f", spec["fmt"], enc])
        dt = time.perf_counter() - t0
        run(["-i", enc, "-ac", "2", "-ar", str(sr), "-c:a", "pcm_s16le", dec_wav])
        with open(enc, "rb") as f:
            comp = f.read()
        with open(dec_wav, "rb") as f:
            wav_bytes = f.read()
        metrics = audio_metrics(ref, read_wav(dec_wav))
    rid = store_put(comp, technique, wav_bytes, "audio/wav")
    info = (f"Audio décodé après compression · n = {clamp_n(level, technique)} sur {LEVELS[technique]} · "
            f"débit utilisé : {kbps} kb/s (original : environ {orig_kbps:.0f} kb/s)")
    if len(comp) >= len(raw):
        info += f" · Attention : débit minimal de ce codec = {spec['min']} kb/s, le fichier d'origine est déjà plus léger."
    return {
        "id": rid,
        "before": len(raw),
        "after": len(comp),
        "time_ms": dt * 1000,
        "metrics": metrics,
        "preview": f"/api/preview/{rid}",
        "info": info,
    }


# ----------------------------------------------------------------------------
# Téléchargement, aperçu, état des outils
# ----------------------------------------------------------------------------
@app.get("/api/preview/{rid}")
def api_preview(rid: str):
    item = STORE.get(rid)
    if not item or not item["preview"]:
        raise HTTPException(404, "Aperçu introuvable")
    return Response(item["preview"], media_type=item["ptype"])


@app.get("/api/download/{rid}.bin")
def api_download(rid: str):
    item = STORE.get(rid)
    if not item:
        raise HTTPException(404, "Résultat introuvable : recommencez la compression.")
    name = f"compresse_{item['tech']}.bin"
    return Response(item["bin"], media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/status")
def api_status():
    status = {
        "zstd": {"ok": zstandard is not None, "note": "pip install zstandard"},
        "zlib": {"ok": True, "note": ""},
        "lzip": {"ok": True, "note": ""},
        "avif": {"ok": avif_ok(), "note": "pip install -U pillow pillow-avif-plugin"},
        "djvu": {"ok": True, "note": ""},
        "vp8": {"ok": bool(features.check("webp")), "note": "Pillow sans WebP"},
        "wma": {"ok": bool(ffmpeg_for("wmav2")), "note": "Installer FFmpeg"},
        "dts": {"ok": bool(ffmpeg_for("dca")), "note": "Installer FFmpeg"},
        "eac3": {"ok": bool(ffmpeg_for("eac3")), "note": "Installer FFmpeg"},
    }
    for k, v in status.items():
        v["max"] = LEVELS[k]
    return status


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


# ----------------------------------------------------------------------------
# INTERFACE WEB (HTML + CSS + JS)
# ----------------------------------------------------------------------------
PAGE = r"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Compression Studio</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Figtree:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{
  --paper:#E6ECEF; --card:#F8FAFB; --sunk:#EDF1F3; --ink:#13222B; --muted:#5A6A74; --line:#C7D2D8;
  --accent:#2640E0; --accent-ink:#fff; --good:#0E7C57; --bad:#B8332F;
  --head:"Bricolage Grotesque","Segoe UI",system-ui,sans-serif;
  --body:"Figtree","Segoe UI",system-ui,sans-serif;
}
@media (prefers-color-scheme:dark){
  :root{--paper:#0F1A20; --card:#17252D; --sunk:#122027; --ink:#E7EEF1; --muted:#93A4AE; --line:#2B3E48;
        --accent:#7C8DFF; --accent-ink:#0B1220; --good:#4CC79A; --bad:#FF8A84;}
}
*{box-sizing:border-box}
html{background:var(--paper)}
body{margin:0;font:400 16px/1.5 var(--body);color:var(--ink);padding:0 20px 56px}
.wrap{max-width:1100px;margin:0 auto}
header{display:flex;flex-wrap:wrap;gap:12px 24px;align-items:flex-end;justify-content:space-between;padding:36px 0 20px}
h1{font:700 clamp(28px,4.5vw,44px)/1.05 var(--head);letter-spacing:-.02em;margin:0}
.sub{color:var(--muted);margin:6px 0 0;max-width:46ch}
.tabs{display:inline-flex;background:var(--sunk);border:1px solid var(--line);border-radius:12px;padding:4px;gap:4px;margin-bottom:20px}
.tabs button{font:600 15px var(--body);border:0;background:transparent;color:var(--muted);padding:9px 22px;border-radius:9px;cursor:pointer}
.tabs button[aria-selected=true]{background:var(--ink);color:var(--paper)}
button:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible,label:focus-within{outline:3px solid var(--accent);outline-offset:2px}
.bench{display:none}.bench.on{display:block}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.frame{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px;display:flex;flex-direction:column;gap:14px;min-width:0}
.frame h2{font:700 18px var(--head);margin:0}
.box{flex:1;min-height:230px;border:1.5px dashed var(--line);border-radius:10px;background:var(--sunk);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;padding:12px;text-align:center;color:var(--muted);overflow:hidden}
.box.solid{border-style:solid;align-items:stretch;justify-content:flex-start;text-align:left}
.box img{max-width:100%;max-height:300px;object-fit:contain;border-radius:6px;align-self:center}
.box audio{width:100%}
.box img.gray{filter:grayscale(1)}
.graybtn{align-self:flex-start}
.box canvas{width:100%;height:72px;display:block}
textarea{width:100%;flex:1;min-height:200px;resize:vertical;border:0;background:transparent;color:var(--ink);font:400 14px/1.5 var(--body);padding:4px}
pre{margin:0;white-space:pre-wrap;word-break:break-all;font:400 12.5px/1.5 ui-monospace,Consolas,monospace;color:var(--ink);max-height:130px;overflow:auto}
.cap{font-size:13px;color:var(--muted)}
.filebtn,.btn{font:600 15px var(--body);border-radius:10px;padding:10px 16px;cursor:pointer;border:1.5px solid var(--ink);background:transparent;color:var(--ink);display:inline-block}
.filebtn input{position:absolute;opacity:0;width:1px;height:1px}
.btn.primary{background:var(--accent);border-color:var(--accent);color:var(--accent-ink)}
.btn:disabled{opacity:.45;cursor:not-allowed}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{font:600 14px var(--body);border:1.5px solid var(--line);background:transparent;color:var(--ink);border-radius:999px;padding:7px 14px;cursor:pointer}
.chip[aria-pressed=true]{background:var(--ink);color:var(--paper);border-color:var(--ink)}
.chip:disabled{opacity:.4;cursor:not-allowed;text-decoration:line-through}
.ctl{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.ctl label{font-weight:600;font-size:14px}
.ctl input[type=range]{flex:1;min-width:120px;accent-color:var(--accent)}
.ctl select{font:500 15px var(--body);padding:7px 10px;border-radius:8px;border:1.5px solid var(--line);background:var(--card);color:var(--ink)}
.val{font-variant-numeric:tabular-nums;min-width:2.5ch;font-weight:600}
.results{margin-top:16px}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.stat,.metric{background:var(--sunk);border:1px solid var(--line);border-radius:10px;padding:12px 14px;min-width:0}
.stat b,.metric b{display:block;font:700 clamp(18px,2.4vw,24px)/1.2 var(--head);font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.stat span,.metric span{font-size:13px;color:var(--muted)}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin-top:10px}
.loader{display:none;flex-direction:column;gap:6px}
.loader.on{display:flex}
.bar{height:12px;border-radius:999px;background:var(--line);overflow:hidden}
.bar i{display:block;height:100%;width:0;border-radius:999px;background:var(--accent);transition:width .25s ease-out}
.loader span,.redhead span{font-variant-numeric:tabular-nums}
.loader span{font-size:13px;color:var(--muted)}
.reduction{margin-top:16px;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px;display:flex;flex-direction:column;gap:10px}
.redhead{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
.redhead b{font:700 18px var(--head)}
.redhead span{font:700 30px var(--head)}
.reduction .bar{height:18px}
.reduction .bar i{background:var(--good);transition:width .9s cubic-bezier(.2,.8,.2,1)}
.scale{display:flex;justify-content:space-between;font-size:12px;color:var(--muted)}
.reduction .foot{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
.err{display:none;background:color-mix(in srgb,var(--bad) 12%,transparent);border:1px solid var(--bad);color:var(--ink);padding:10px 14px;border-radius:10px;margin-top:12px}
.err.on{display:block}
.ok{color:var(--good)}.warn{color:var(--bad)}
.note{font-size:13px;color:var(--muted);margin-top:12px}
#status{font-size:13px;color:var(--muted);display:flex;gap:6px 14px;flex-wrap:wrap}
#status i{font-style:normal}
@media (max-width:820px){.grid{grid-template-columns:1fr}}
@media (prefers-reduced-motion:reduce){.bar i{transition:none}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Compression Studio</h1>
      <p class="sub">Comparez des techniques de compression : tailles avant et après, temps, qualité.</p>
    </div>
    <div id="status" aria-live="polite"></div>
  </header>

  <div class="tabs" role="tablist" aria-label="Type de fichier">
    <button role="tab" data-kind="text" aria-selected="true">Texte</button>
    <button role="tab" data-kind="image" aria-selected="false">Image</button>
    <button role="tab" data-kind="audio" aria-selected="false">Audio</button>
  </div>
  <div id="benches"></div>
</div>

<script>
const LABEL = "Niveau de compression n";
const FALLBACK_MAX = {zstd:22, zlib:9, lzip:10, avif:63, djvu:60, vp8:91, wma:9, dts:7, eac3:19};
const HINT = {djvu:" · algorithme maison : fond basse résolution + masque + détails",dts:" · DTS : 7 débits seulement, 320 kb/s au minimum", wma:" · 9 débits WMA", eac3:" · 19 débits E-AC-3"};
const maxOf = t => (STATUS[t] && STATUS[t].max) || FALLBACK_MAX[t];
const KINDS = {
  text: { techs: [
      {id:"zstd", name:"Zstandard"}, {id:"zlib", name:"Zlib"}, {id:"lzip", name:"Lzip"}],
    metrics: [] },
  image: { techs: [
      {id:"avif", name:"AVIF"}, {id:"djvu", name:"DjVu"}, {id:"vp8", name:"VP8"}],
    metrics: [["SSIM",4,""],["MSE",3,""],["PSNR",2," dB"]] },
  audio: { techs: [
      {id:"wma", name:"WMA"}, {id:"dts", name:"DTS"}, {id:"eac3", name:"E-AC-3"}],
    metrics: [["MSE",0,""],["MAE",0,""],["PSNR",2," dB"]] }
};
const $ = (s, r=document) => r.querySelector(s);
const S = {};            // état par type
let STATUS = {};

const fmtBytes = n => { if (n < 1024) return n + " o"; const u=["Ko","Mo","Go"]; let i=-1; do { n/=1024; i++; } while (n>=1024 && i<2); return n.toFixed(n<10?2:1)+" "+u[i]; };
const fmtTime = ms => ms < 1 ? ms.toFixed(3)+" ms" : ms < 1000 ? ms.toFixed(1)+" ms" : (ms/1000).toFixed(2)+" s";
function fmtMetric(v, digits, unit){
  if (v === null) return "∞" + unit;                       // erreur nulle : valeur infinie
  if (digits === 0) return (v === 0 ? "0" : v.toExponential(3)) + unit;
  return v.toFixed(digits) + unit;
}

function build(kind){
  const cfg = KINDS[kind];
  S[kind] = { tech: cfg.techs[0].id, file: null, id: null };
  let input = "", output = "";
  if (kind === "text") {
    input = `<div class="box solid"><textarea id="${kind}-text" placeholder="Collez ou écrivez le texte à compresser" aria-label="Texte à compresser"></textarea></div>
      <label class="filebtn">Ouvrir un fichier texte<input type="file" id="${kind}-file" accept=".txt,.md,.csv,.json,.log,.xml,.html,text/*"></label>`;
    output = `<div class="box solid" id="${kind}-out"><span class="cap" style="margin:auto">Le texte compressé et restauré apparaîtra ici.</span></div>`;
  } else if (kind === "image") {
    input = `<div class="box" id="${kind}-in"><span>Choisissez une image (PNG, JPG, BMP, WebP…)</span></div>
      <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center">
        <label class="filebtn">Choisir une image<input type="file" id="${kind}-file" accept="image/*"></label>
        <button class="chip graybtn" id="image-gray" aria-pressed="false" title="Compresser l'image en niveaux de gris">Niveaux de gris : non</button></div>`;
    output = `<div class="box" id="${kind}-out"><span>L'image compressée apparaîtra ici.</span></div>`;
  } else {
    input = `<div class="box" id="${kind}-in"><span>Choisissez un fichier audio (WAV, MP3, FLAC, OGG…)</span></div>
      <label class="filebtn">Choisir un audio<input type="file" id="${kind}-file" accept="audio/*"></label>`;
    output = `<div class="box" id="${kind}-out"><span>L'audio compressé apparaîtra ici.</span></div>`;
  }
  const metricTpl = cfg.metrics.map(m => `<div class="metric"><b data-m="${m[0]}">–</b><span>${m[0]}</span></div>`).join("");
  const sec = document.createElement("section");
  sec.className = "bench"; sec.id = "bench-" + kind;
  sec.innerHTML = `
  <div class="grid">
    <div class="frame">
      <h2>Entrée</h2>
      ${input}
      <div class="chips" role="group" aria-label="Technique">${cfg.techs.map(t =>
        `<button class="chip" data-tech="${t.id}" aria-pressed="${t.id===cfg.techs[0].id}">${t.name}</button>`).join("")}</div>
      <div class="ctl" id="${kind}-ctl"></div>
      <button class="btn primary" id="${kind}-go">Compresser</button>
      <div class="loader" id="${kind}-loader" aria-live="polite"><div class="bar"><i id="${kind}-bar"></i></div><span id="${kind}-lp">0 %</span></div>
      <div class="err" id="${kind}-err" role="alert"></div>
    </div>
    <div class="frame">
      <h2>Sortie</h2>
      ${output}
      <div class="cap" id="${kind}-info"></div>
    </div>
  </div>
  <div class="results">
    <div>
      <div class="stats">
        <div class="stat"><b id="${kind}-before">–</b><span>Taille avant</span></div>
        <div class="stat"><b id="${kind}-after">–</b><span>Taille après</span></div>
        <div class="stat"><b id="${kind}-time">–</b><span>Temps de compression</span></div>
      </div>
      <div class="metrics">
        <div class="metric"><b id="${kind}-ratio">–</b><span>Rapport avant / après</span></div>
        ${metricTpl}
        ${kind==="text" ? `<div class="metric"><b data-m="Intégrité">–</b><span>Texte restauré</span></div>` : ""}
      </div>
      ${kind==="audio" ? `<p class="note">Les métriques comparent l'audio décodé au signal d'origine (stéréo 16 bits, retard de l'encodeur compensé).</p>` : ""}
      ${kind==="text" ? `<p class="note">Compression sans perte : le texte restauré doit être identique à l'original. Lzip utilise l'algorithme LZMA.</p>` : ""}
    </div>
  </div>
  <div class="reduction">
    <div class="redhead"><b>Réduction de la taille</b><span id="${kind}-pct">0 %</span></div>
    <div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" id="${kind}-rbar"><i id="${kind}-arc"></i></div>
    <div class="scale"><span>0 %</span><span>50 %</span><span>100 %</span></div>
    <div class="foot"><div class="cap" id="${kind}-gcap">Compressez un fichier pour voir le résultat.</div>
      <button class="btn" id="${kind}-save" disabled>Enregistrer en .bin</button></div>
  </div>`;
  $("#benches").appendChild(sec);
  renderCtl(kind);

  sec.querySelectorAll(".chip").forEach(b => {
    const st = STATUS[b.dataset.tech];
    if (st && !st.ok) { b.disabled = true; b.title = "Indisponible : " + st.note; }
    b.onclick = () => { S[kind].tech = b.dataset.tech;
      sec.querySelectorAll(".chip").forEach(x => x.setAttribute("aria-pressed", x === b)); renderCtl(kind); };
  });
  if (kind === "image") {
    const gb = $("#image-gray");
    gb.onclick = () => {
      S.image.gray = !S.image.gray;
      gb.setAttribute("aria-pressed", S.image.gray); gb.textContent = "Niveaux de gris : " + (S.image.gray ? "oui" : "non");
      const im = $("#image-in img"); if (im) im.classList.toggle("gray", S.image.gray);
    };
  }
  const fi = $(`#${kind}-file`);
  fi.onchange = () => pickFile(kind, fi.files[0]);
  $(`#${kind}-go`).onclick = () => compress(kind);
  $(`#${kind}-save`).onclick = () => { if (S[kind].id) location.href = `/api/download/${S[kind].id}.bin`; };
}

function renderCtl(kind){
  const tech = S[kind].tech, max = maxOf(tech), def = Math.ceil(max / 2), box = $(`#${kind}-ctl`);
  const label = kind === "text" ? LABEL : "Nombre de niveaux n";
  const hint = kind === "image"
    ? `n = 1 : image très dégradée, fichier petit · n = ${max} : image fidèle, fichier plus gros${HINT[tech] || ""}`
    : kind === "audio"
    ? `n = 1 : qualité faible, fichier petit · n = ${max} : meilleure qualité, fichier plus gros${HINT[tech] || ""}`
    : `n = 1 : compression légère · n = ${max} : compression maximale${HINT[tech] || ""}`;
  box.innerHTML = `<label for="${kind}-lvl">${label}</label>
    <input id="${kind}-lvl" type="range" min="1" max="${max}" value="${def}" aria-describedby="${kind}-lvlh">
    <span class="val" id="${kind}-lvlv">n = ${def}</span>
    <span class="cap" id="${kind}-lvlh" style="flex-basis:100%">${hint}</span>`;
  const r = $(`#${kind}-lvl`); r.oninput = () => $(`#${kind}-lvlv`).textContent = "n = " + r.value;
}

function drawWave(canvas, buf){
  const dpr = devicePixelRatio || 1, w = canvas.clientWidth * dpr, h = canvas.clientHeight * dpr;
  canvas.width = w; canvas.height = h;
  const g = canvas.getContext("2d"), d = buf.getChannelData(0), step = Math.max(1, Math.floor(d.length / w));
  g.clearRect(0,0,w,h); g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--accent");
  for (let x = 0; x < w; x++) {
    let mn = 1, mx = -1;
    for (let i = 0; i < step; i += Math.max(1, step >> 4)) { const v = d[x*step+i] || 0; if (v<mn) mn=v; if (v>mx) mx=v; }
    g.fillRect(x, (1+mn)*h/2, 1, Math.max(1, (mx-mn)*h/2));
  }
}
async function waveFrom(canvas, arrayBuf){
  try { const ac = new (window.AudioContext||window.webkitAudioContext)();
        const buf = await ac.decodeAudioData(arrayBuf); drawWave(canvas, buf); ac.close(); } catch(e){}
}

function pickFile(kind, f){
  if (!f) return;
  S[kind].file = f;
  if (kind === "text") {
    const r = new FileReader(); r.onload = () => $(`#${kind}-text`).value = r.result; r.readAsText(f); return;
  }
  const box = $(`#${kind}-in`), url = URL.createObjectURL(f);
  box.classList.add("solid");
  if (kind === "image") box.innerHTML = `<img src="${url}" alt="Image d'origine" class="${S.image.gray ? "gray" : ""}"><span class="cap">${f.name} · ${fmtBytes(f.size)}</span>`;
  else {
    box.innerHTML = `<canvas></canvas><audio controls src="${url}"></audio><span class="cap">${f.name} · ${fmtBytes(f.size)}</span>`;
    f.arrayBuffer().then(ab => waveFrom(box.querySelector("canvas"), ab));
  }
}

function setReduction(kind, pct){
  const v = Math.max(0, Math.min(100, pct));
  $(`#${kind}-arc`).style.width = v + "%";
  $(`#${kind}-rbar`).setAttribute("aria-valuenow", Math.round(v));
  $(`#${kind}-pct`).textContent = (pct < 0 ? pct.toFixed(1) : v.toFixed(v < 10 ? 1 : 0)) + " %";
  $(`#${kind}-gcap`).textContent = pct < 0 ? "Le fichier a grossi : essayez un autre niveau n ou une autre technique." : "Taille économisée par rapport au fichier d'origine.";
}

// Envoi avec barre de chargement : 0-40 % = envoi réel du fichier, puis progression estimée jusqu'à 95 % pendant la compression
function sendWithProgress(url, fd, onProgress){
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    let timer = null, pct = 0;
    const set = p => { pct = p; onProgress(Math.round(p)); };
    xhr.upload.onprogress = e => { if (e.lengthComputable) set(e.loaded / e.total * 40); };
    xhr.upload.onload = () => { set(Math.max(pct, 40)); timer = setInterval(() => set(pct + (95 - pct) * 0.05), 150); };
    xhr.onload = () => {
      clearInterval(timer); set(100);
      let j; try { j = JSON.parse(xhr.responseText); } catch(e) { return reject(new Error("Réponse invalide du serveur")); }
      (xhr.status >= 200 && xhr.status < 300) ? resolve(j) : reject(new Error(j.detail || "Erreur inconnue"));
    };
    xhr.onerror = () => { clearInterval(timer); reject(new Error("Serveur injoignable")); };
    xhr.open("POST", url); xhr.send(fd);
  });
}

async function compress(kind){
  const st = S[kind], err = $(`#${kind}-err`), btn = $(`#${kind}-go`);
  err.classList.remove("on");
  const fd = new FormData();
  fd.append("technique", st.tech);
  fd.append("level", $(`#${kind}-lvl`).value);
  if (kind === "image") fd.append("gray", st.gray ? "1" : "0");
  if (kind === "text") fd.append("text", $(`#${kind}-text`).value);
  else { if (!st.file) { err.textContent = "Choisissez d'abord un fichier."; err.classList.add("on"); return; } fd.append("file", st.file); }
  btn.disabled = true; btn.textContent = "Compression en cours…";
  try {
    const loader = $(`#${kind}-loader`), bar = $(`#${kind}-bar`), lp = $(`#${kind}-lp`);
    bar.style.width = "0%"; lp.textContent = "0 %"; loader.classList.add("on");
    const j = await sendWithProgress("/api/" + kind, fd, p => { bar.style.width = p + "%"; lp.textContent = p + " %"; });
    st.id = j.id;
    $(`#${kind}-before`).textContent = fmtBytes(j.before);
    $(`#${kind}-after`).textContent = fmtBytes(j.after);
    $(`#${kind}-time`).textContent = fmtTime(j.time_ms);
    $(`#${kind}-ratio`).textContent = "× " + (j.before / Math.max(1, j.after)).toFixed(2);
    setReduction(kind, (1 - j.after / j.before) * 100);
    $(`#${kind}-info`).textContent = j.info || "";
    const sec = $("#bench-" + kind);
    for (const [name, digits, unit] of KINDS[kind].metrics) sec.querySelector(`[data-m="${name}"]`).textContent = fmtMetric(j.metrics[name], digits, unit);
    if (kind === "text") {
      const m = sec.querySelector('[data-m="Intégrité"]'); m.textContent = j.metrics["Intégrité"];
      m.className = j.metrics["Intégrité"] === "Identique" ? "ok" : "warn";
      const out = $(`#${kind}-out`);
      out.innerHTML = `<span class="cap">Octets compressés (hexadécimal)</span><pre></pre><span class="cap">Texte restauré</span><pre></pre>`;
      const pres = out.querySelectorAll("pre"); pres[0].textContent = j.hex; pres[1].textContent = j.restored;
    } else {
      const out = $(`#${kind}-out`); out.classList.add("solid");
      if (kind === "image") { out.innerHTML = `<img alt="Image compressée">`; out.querySelector("img").src = j.preview + "?t=" + Date.now() }
      else {
        out.innerHTML = `<canvas></canvas><audio controls></audio>`;
        out.querySelector("audio").src = j.preview;
        fetch(j.preview).then(r => r.arrayBuffer()).then(ab => waveFrom(out.querySelector("canvas"), ab));
      }
    }
    $(`#${kind}-save`).disabled = false;
  } catch (e) { err.textContent = e.message; err.classList.add("on"); }
  finally { btn.disabled = false; btn.textContent = "Compresser"; setTimeout(() => $(`#${kind}-loader`).classList.remove("on"), 700); }
}

function show(kind){
  document.querySelectorAll(".tabs button").forEach(b => b.setAttribute("aria-selected", b.dataset.kind === kind));
  document.querySelectorAll(".bench").forEach(s => s.classList.toggle("on", s.id === "bench-" + kind));
}

(async function init(){
  try { STATUS = await (await fetch("/api/status")).json(); } catch(e){}
  const names = {zstd:"Zstandard",zlib:"Zlib",lzip:"Lzip",avif:"AVIF",djvu:"DjVu",vp8:"VP8",wma:"WMA",dts:"DTS",eac3:"E-AC-3"};
  $("#status").innerHTML = Object.keys(names).map(k => STATUS[k] ? `<i class="${STATUS[k].ok?"ok":"warn"}">${STATUS[k].ok?"✓":"✗"} ${names[k]}</i>` : "").join("");
  Object.keys(KINDS).forEach(build);
  document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => show(b.dataset.kind));
  show("text");
})();
</script>
</body>
</html>
"""


def _open_browser():
    time.sleep(1.2)
    webbrowser.open("http://127.0.0.1:8000")


if __name__ == "__main__":
    threading.Thread(target=_open_browser, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)