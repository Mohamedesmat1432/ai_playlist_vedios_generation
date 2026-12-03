"""Hybrid TTS Router: Edge-TTS (Online Neural Dual-Voice) + Piper/Kokoro (Offline) + Disk Cache."""

import asyncio
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import threading
import wave

import edge_tts

from config import BASE_DIR, TTS_CACHE_DIR, get_logger

_LOGGER = get_logger("audio.tts_router")

try:
  from piper import PiperVoice
  HAS_PIPER_PY = True
except ImportError:
  HAS_PIPER_PY = False
  PiperVoice = None  # type: ignore

try:
  from kokoro_onnx import Kokoro
  HAS_KOKORO = True
except ImportError:
  HAS_KOKORO = False
  Kokoro = None  # type: ignore

TTS_ENGINES = {
    "edge (سريع وعالي الجودة للعامية والفصحى + ثنائي اللغة)": "edge",
    "piper (أوفلاين فائق السرعة عند توفر نموذج .onnx)": "piper",
    "kokoro (أوفلاين طبيعي جداً للإنجليزية + بديل للعربية)": "kokoro",
}

DEFAULT_UNIFIED_VOICE = "ar-SA-ZariyahNeural"

UNIFIED_VOICE_OPTIONS = {
    "🇸🇦 زارية — عربي + إنجليزي (ar-SA-ZariyahNeural)": "ar-SA-ZariyahNeural",
    "🇸🇦 حامد — عربي + إنجليزي (ar-SA-HamedNeural)": "ar-SA-HamedNeural",
    "🇪🇬 سلمى — مصري + إنجليزي (ar-EG-SalmaNeural)": "ar-EG-SalmaNeural",
    "🇪🇬 شاكر — مصري + إنجليزي (ar-EG-ShakirNeural)": "ar-EG-ShakirNeural",
    "🇦🇪 فاطمة — إماراتي + إنجليزي (ar-AE-FatimaNeural)": "ar-AE-FatimaNeural",
    "🇦🇪 حمدان — إماراتي + إنجليزي (ar-AE-HamdanNeural)": "ar-AE-HamdanNeural",
    "🇯🇴 سناء — أردني + إنجليزي (ar-JO-SanaNeural)": "ar-JO-SanaNeural",
    "🇯🇴 تيم — أردني + إنجليزي (ar-JO-TaimNeural)": "ar-JO-TaimNeural",
    "🇺🇸 Aria — إنجليزي (en-US-AriaNeural)": "en-US-AriaNeural",
    "🇺🇸 Guy — إنجليزي (en-US-GuyNeural)": "en-US-GuyNeural",
    "🇬🇧 Sonia — إنجليزي (en-GB-SoniaNeural)": "en-GB-SoniaNeural",
    "🇬🇧 Ryan — إنجليزي (en-GB-RyanNeural)": "en-GB-RyanNeural",
}

_AR_RE = re.compile(r"[\u0600-\u06FF]")
_EN_TTS_CHUNK_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9]*(?:[ \t,'\-+&.:]+[A-Za-z0-9]+)*)"
)


def _has_ar(text: str) -> bool:
  return bool(_AR_RE.search(text or ""))


def prepare_tts_text(text: str) -> str:
  """Clean markdown, code punctuation, and joined Arabic-English prefixes for TTS."""
  if not text:
    return ""
  cleaned = text
  cleaned = re.sub(r"[`*_#]+", " ", cleaned)
  cleaned = cleaned.replace("->", " ").replace("=>", " ").replace("::", " ")
  cleaned = re.sub(r"[$@]+(?=[A-Za-z_])", "", cleaned)
  cleaned = cleaned.replace("_", " ")
  cleaned = re.sub(r"([A-Za-z]{2,})\s*/\s*([A-Za-z]{2,})", r"\1 and \2", cleaned)
  cleaned = re.sub(r"([A-Za-z0-9]):([A-Za-z0-9])", r"\1 \2", cleaned)
  cleaned = re.sub(r"(?<!\w)'|'(?!\w)|[{}[\]<>|()\"“”]+", " ", cleaned)
  cleaned = re.sub(r"\u0640+(?=[A-Za-z])", " ", cleaned)
  cleaned = re.sub(r"([\u0600-\u06FF])([A-Za-z])", r"\1 \2", cleaned)
  cleaned = re.sub(r"([A-Za-z])([\u0600-\u06FF])", r"\1 \2", cleaned)
  cleaned = re.sub(r"\s+", " ", cleaned).strip()
  return cleaned or text.strip()


def _split_bilingual_tts_segments(
    tts_text, ar_voice, en_voice=None, dual_voice=True, max_segments=24
):
  """Split mixed AR+EN narration into native AR and EN voice segments."""
  if not tts_text:
    return []
  en_voice = en_voice or ar_voice
  has_ar = _has_ar(tts_text)
  if not has_ar:
    return [(en_voice, tts_text)]
  if not dual_voice or ar_voice == en_voice or not re.search(r"[A-Za-z]{2,}", tts_text):
    return [(ar_voice, tts_text)]

  raw_parts = _EN_TTS_CHUNK_RE.split(tts_text)
  merged = []
  for part in raw_parts:
    txt = part.strip()
    if not txt:
      continue
    if not re.search(r"[A-Za-z\u0600-\u06FF]", txt):
      if merged:
        merged[-1] = (merged[-1][0], f"{merged[-1][1]}{txt}")
      continue
    is_en_chunk = bool(re.search(r"[A-Za-z]{2,}", txt)) and not _has_ar(txt)
    v = en_voice if is_en_chunk else ar_voice
    if merged and merged[-1][0] == v:
      merged[-1] = (v, f"{merged[-1][1]} {txt}")
    else:
      merged.append((v, txt))

  if len(merged) > max_segments:
    _LOGGER.debug(
        "Bilingual segment count (%d) exceeded limit (%d); using single Arabic voice.",
        len(merged),
        max_segments,
    )
    return [(ar_voice, tts_text)]
  return merged or [(ar_voice, tts_text)]


def _find_piper_model(is_ar: bool):
  env_key = "PIPER_MODEL_AR" if is_ar else "PIPER_MODEL_EN"
  if os.environ.get(env_key) and os.path.exists(os.environ[env_key]):
    return os.environ[env_key]
  models_dir = os.path.join(BASE_DIR, "models", "piper")
  if os.path.isdir(models_dir):
    prefix = "ar_" if is_ar else "en_"
    for fname in sorted(os.listdir(models_dir)):
      if fname.endswith(".onnx") and fname.startswith(prefix):
        return os.path.join(models_dir, fname)
  return None


def _find_kokoro_paths():
  m_p = os.environ.get("KOKORO_MODEL") or os.path.join(BASE_DIR, "models", "kokoro", "kokoro-v1.0.onnx")
  v_p = os.environ.get("KOKORO_VOICES") or os.path.join(BASE_DIR, "models", "kokoro", "voices-v1.0.bin")
  if os.path.exists(m_p) and os.path.exists(v_p):
    return m_p, v_p
  return None, None


def detect_available_tts_engines():
  """Inspect runtime readiness of Edge, Piper, and Kokoro TTS backends."""
  piper_bin = shutil.which("piper")
  piper_ok = bool((HAS_PIPER_PY or piper_bin) and (_find_piper_model(True) or _find_piper_model(False)))
  km, kv = _find_kokoro_paths()
  kokoro_ok = bool(HAS_KOKORO and km and kv)
  return {"edge": True, "piper": piper_ok, "kokoro": kokoro_ok}


def _synth_piper_sync(text: str, out_mp3: str, is_ar: bool) -> bool:
  model_p = _find_piper_model(is_ar)
  if not model_p:
    return False
  wav_tmp = f"{out_mp3}.piper.wav"
  try:
    if HAS_PIPER_PY:
      voice = PiperVoice.load(model_p)
      with wave.open(wav_tmp, "wb") as wf:
        voice.synthesize(text, wf)
    elif shutil.which("piper"):
      subprocess.run(
          ["piper", "--model", model_p, "--output_file", wav_tmp],
          input=text.encode("utf-8"),
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL,
          check=True,
      )
    else:
      return False
    subprocess.run(
        ["ffmpeg", "-y", "-i", wav_tmp, "-c:a", "libmp3lame", "-q:a", "2", out_mp3],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 500
  except Exception:
    return False
  finally:
    if os.path.exists(wav_tmp):
      os.remove(wav_tmp)


_KOKORO_INSTANCE = None
_KOKORO_LOCK = threading.Lock()


def _synth_kokoro_sync(text: str, out_mp3: str) -> bool:
  global _KOKORO_INSTANCE
  km, kv = _find_kokoro_paths()
  if not (HAS_KOKORO and km and kv):
    return False
  wav_tmp = f"{out_mp3}.kokoro.wav"
  try:
    import numpy as np  # local import to keep startup fast
    with _KOKORO_LOCK:
      if _KOKORO_INSTANCE is None:
        _KOKORO_INSTANCE = Kokoro(km, kv)
      samples, sr = _KOKORO_INSTANCE.create(text, voice="af_heart", speed=1.0, lang="en-us")
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(wav_tmp, "wb") as wf:
      wf.setnchannels(1)
      wf.setsampwidth(2)
      wf.setframerate(int(sr))
      wf.writeframes(pcm.tobytes())
    subprocess.run(
        ["ffmpeg", "-y", "-i", wav_tmp, "-c:a", "libmp3lame", "-q:a", "2", out_mp3],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 500
  except Exception:
    return False
  finally:
    if os.path.exists(wav_tmp):
      os.remove(wav_tmp)


async def _tts_save_single(text, out_path, voice, rate="+0%", retries=3, tts_engine="edge"):
  is_ar_seg = _has_ar(text)
  if tts_engine == "kokoro" and not is_ar_seg:
    loop = asyncio.get_running_loop()
    ok = await loop.run_in_executor(None, _synth_kokoro_sync, text, out_path)
    if ok:
      return
  elif tts_engine == "piper":
    loop = asyncio.get_running_loop()
    ok = await loop.run_in_executor(None, _synth_piper_sync, text, out_path, is_ar_seg)
    if ok:
      return

  last_err = None
  for attempt in range(retries):
    try:
      comm = edge_tts.Communicate(text, voice, rate=rate)
      await comm.save(out_path)
      return
    except Exception as err:
      last_err = err
      if attempt + 1 < retries:
        await asyncio.sleep(0.8 * (attempt + 1))
  raise last_err


def _merge_bilingual_audio_parts(part_paths, out_path):
  """Trim Edge-TTS padding silence per chunk, match volume, and concat seamlessly."""
  cmd = ["ffmpeg", "-y"]
  for p in part_paths:
    cmd += ["-i", p]

  trim_f = (
      "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-45dB,"
      "areverse,silenceremove=start_periods=1:start_duration=0.02:start_threshold=-45dB,areverse,"
      "aformat=sample_rates=44100:channel_layouts=mono"
  )
  fc = []
  n = len(part_paths)
  for i in range(n):
    tail_pad = ",apad=pad_dur=0.035" if i < n - 1 else ""
    fc.append(f"[{i}:a]{trim_f}{tail_pad}[s{i}]")
  concat_inputs = "".join(f"[s{i}]" for i in range(n))
  fc.append(f"{concat_inputs}concat=n={n}:v=0:a=1,dynaudnorm=f=150:g=7[aout]")

  cmd += [
      "-filter_complex",
      ";".join(fc),
      "-map",
      "[aout]",
      "-c:a",
      "libmp3lame",
      "-q:a",
      "2",
      out_path,
  ]
  subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


async def generate_tts(
    text,
    out_path,
    ar_voice,
    en_voice=None,
    rate="+0%",
    retries=3,
    dual_voice=True,
    tts_engine="edge",
):
  """Generate cached bilingual/monolingual narration audio using Edge, Piper, or Kokoro."""
  en_voice = en_voice or ar_voice
  tts_text = prepare_tts_text(text)
  cache_sig = hashlib.md5(
      f"{tts_engine}:{ar_voice}:{en_voice}:{rate}:{dual_voice}:{tts_text}".encode("utf-8")
  ).hexdigest()[:18]
  cached_mp3 = os.path.join(TTS_CACHE_DIR, f"{cache_sig}.mp3")
  if os.path.exists(cached_mp3) and os.path.getsize(cached_mp3) > 800:
    shutil.copy2(cached_mp3, out_path)
    return

  segments = _split_bilingual_tts_segments(tts_text, ar_voice, en_voice, dual_voice=dual_voice)
  if len(segments) <= 1:
    voice = segments[0][0] if segments else (ar_voice if _has_ar(tts_text) else en_voice)
    await _tts_save_single(tts_text, out_path, voice, rate=rate, retries=retries, tts_engine=tts_engine)
  else:
    part_dir = os.path.dirname(out_path) or "."
    base_id = os.path.splitext(os.path.basename(out_path))[0]
    part_paths = [
        os.path.join(part_dir, f"_{base_id}_p{i}.mp3") for i in range(len(segments))
    ]
    try:
      await asyncio.gather(*(
          _tts_save_single(
              seg_txt, part_paths[i], seg_voice, rate=rate, retries=retries, tts_engine=tts_engine
          )
          for i, (seg_voice, seg_txt) in enumerate(segments)
      ))
      loop = asyncio.get_running_loop()
      await loop.run_in_executor(None, _merge_bilingual_audio_parts, part_paths, out_path)
    except Exception:
      fallback_voice = ar_voice if _has_ar(tts_text) else en_voice
      await _tts_save_single(
          tts_text, out_path, fallback_voice, rate=rate, retries=retries, tts_engine=tts_engine
      )
    finally:
      for pp in part_paths:
        if os.path.exists(pp):
          try:
            os.remove(pp)
          except OSError:
            pass

  if os.path.exists(out_path) and os.path.getsize(out_path) > 800:
    tmp_cache = f"{cached_mp3}.{os.getpid()}_{random.randint(1000, 9999)}.tmp"
    try:
      shutil.copy2(out_path, tmp_cache)
      os.replace(tmp_cache, cached_mp3)
    except OSError:
      if os.path.exists(tmp_cache):
        os.remove(tmp_cache)


def get_audio_duration(audio_path: str) -> float:
  """Return exact media duration in seconds via ffprobe."""
  cmd = [
      "ffprobe",
      "-v",
      "error",
      "-show_entries",
      "format=duration",
      "-of",
      "default=noprint_wrappers=1:nokey=1",
      audio_path,
  ]
  res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
  return float(res.stdout.strip())


async def generate_tts_with_timings(
    text,
    out_path,
    ar_voice,
    en_voice=None,
    rate="+0%",
    retries=3,
    dual_voice=True,
    tts_engine="edge",
):
  """Synthesize TTS audio and capture Edge-TTS WordBoundary timings when available."""
  en_voice = en_voice or ar_voice
  tts_text = prepare_tts_text(text)
  words_path = f"{out_path}.words.json"
  if tts_engine == "edge" and not _split_bilingual_tts_segments(tts_text, ar_voice, en_voice, dual_voice=dual_voice)[1:]:
    voice = ar_voice if _has_ar(tts_text) else en_voice
    if hasattr(edge_tts.Communicate, "stream"):
      for attempt in range(retries):
        try:
          comm = edge_tts.Communicate(tts_text, voice, rate=rate)
          boundaries = []
          with open(out_path, "wb") as af:
            async for chunk in comm.stream():
              ctype = chunk.get("type")
              if ctype == "audio":
                af.write(chunk["data"])
              elif ctype == "WordBoundary":
                boundaries.append({
                    "text": chunk.get("text", ""),
                    "offset_sec": round(float(chunk.get("offset", 0)) / 10_000_000.0, 3),
                    "duration_sec": round(float(chunk.get("duration", 0)) / 10_000_000.0, 3),
                })
          if os.path.exists(out_path) and os.path.getsize(out_path) > 500:
            with open(words_path, "w", encoding="utf-8") as wf:
              json.dump(boundaries, wf, ensure_ascii=False)
            return boundaries
        except Exception as err:
          if attempt + 1 < retries:
            await asyncio.sleep(0.6 * (attempt + 1))
          else:
            _LOGGER.debug("WordBoundary stream fallback for %s: %s", out_path, err)

  await generate_tts(
      text, out_path, ar_voice, en_voice, rate=rate, retries=retries, dual_voice=dual_voice, tts_engine=tts_engine
  )
  return []
