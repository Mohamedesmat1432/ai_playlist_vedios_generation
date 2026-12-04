"""Hybrid TTS Router: Edge-TTS (Online Neural Dual-Voice) + Piper/Kokoro (Offline) + Disk Cache."""

import asyncio
import hashlib
import inspect
import json
import os
import random
import re
import shutil
import subprocess
import threading
import wave
import weakref

import edge_tts

from config import BASE_DIR, TTS_CACHE_DIR, get_logger

_LOGGER = get_logger("audio.tts_router")
_EDGE_MAX_CONCURRENCY = max(1, int(os.environ.get("COURSE_EDGE_TTS_CONCURRENCY", "3")))
_LOOP_SEMAPHORES: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()


def _get_edge_semaphore() -> asyncio.Semaphore:
  loop = asyncio.get_running_loop()
  sem = _LOOP_SEMAPHORES.get(loop)
  if sem is None:
    sem = asyncio.Semaphore(_EDGE_MAX_CONCURRENCY)
    _LOOP_SEMAPHORES[loop] = sem
  return sem


def _build_edge_communicate(text: str, voice: str, rate: str):
  """Create edge_tts.Communicate with generous timeouts when supported by installed version."""
  kwargs = {"rate": rate}
  try:
    sig = inspect.signature(edge_tts.Communicate.__init__)
    if "connect_timeout" in sig.parameters:
      kwargs["connect_timeout"] = 15
    if "receive_timeout" in sig.parameters:
      kwargs["receive_timeout"] = 45
  except (TypeError, ValueError):
    pass
  return edge_tts.Communicate(text, voice, **kwargs)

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


def _synth_espeak_sync(text: str, out_mp3: str, is_ar: bool) -> bool:
  """Zero-internet system speech fallback via espeak-ng / espeak if installed."""
  espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
  if not espeak_bin or not text.strip():
    return False
  wav_tmp = f"{out_mp3}.espeak.wav"
  lang = "ar" if is_ar else "en"
  try:
    subprocess.run(
        [espeak_bin, "-v", lang, "-s", "145", "-w", wav_tmp, text],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=30,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", wav_tmp, "-c:a", "libmp3lame", "-q:a", "2", out_mp3],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=30,
    )
    return os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 400
  except Exception:
    return False
  finally:
    if os.path.exists(wav_tmp):
      os.remove(wav_tmp)


def _synth_calibrated_silence_sync(text: str, out_mp3: str) -> bool:
  """Optional calibrated silent MP3 fallback when COURSE_ALLOW_SILENT_TTS_FALLBACK=1."""
  words = max(1, len((text or "").split()))
  dur = max(2.5, round(words / 2.2 + 0.8, 2))
  try:
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=mono:d={dur:.2f}",
            "-c:a", "libmp3lame", "-q:a", "4", out_mp3,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=20,
    )
    return os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 300
  except Exception:
    return False


def _split_long_tts_text(text: str, max_chars: int = 850) -> list[str]:
  """Split oversized narration on sentence boundaries so Edge-TTS websockets never stall."""
  clean = (text or "").strip()
  if len(clean) <= max_chars:
    return [clean] if clean else []
  sents = [s.strip() for s in re.split(r"(?<=[.!?؟،])\s+", clean) if s.strip()]
  chunks = []
  buf = ""
  for s in sents:
    if buf and len(buf) + len(s) + 1 > max_chars:
      chunks.append(buf)
      buf = s
    elif len(s) > max_chars:
      if buf:
        chunks.append(buf)
        buf = ""
      words = s.split()
      wbuf = ""
      for w in words:
        if wbuf and len(wbuf) + len(w) + 1 > max_chars:
          chunks.append(wbuf)
          wbuf = w
        else:
          wbuf = f"{wbuf} {w}".strip()
      if wbuf:
        buf = wbuf
    else:
      buf = f"{buf} {s}".strip()
  if buf:
    chunks.append(buf)
  return chunks or [clean]


async def _tts_save_single(text, out_path, voice, rate="+0%", retries=4, tts_engine="edge"):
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

  fallback_voice = "ar-SA-ZariyahNeural" if is_ar_seg else "en-US-AriaNeural"
  voices_to_try = [voice] if voice == fallback_voice else [voice, fallback_voice]
  last_err = None
  sem = _get_edge_semaphore()

  for v_idx, active_voice in enumerate(voices_to_try):
    max_att = retries if v_idx == 0 else 2
    for attempt in range(max_att):
      try:
        async with sem:
          comm = _build_edge_communicate(text, active_voice, rate)
          await asyncio.wait_for(comm.save(out_path), timeout=50.0)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 300:
          return
      except Exception as err:
        last_err = err
        _LOGGER.debug(
            "Edge-TTS attempt %d/%d failed (voice=%s): %s",
            attempt + 1, max_att, active_voice, repr(err),
        )
        if attempt + 1 < max_att:
          await asyncio.sleep(min(8.0, (1.2 * (2 ** attempt)) + random.uniform(0.1, 0.6)))

  # Offline speech fallbacks when Edge-TTS endpoint is unreachable/throttled
  err_detail = f"{type(last_err).__name__}: {last_err}" if last_err is not None else "unknown error"
  loop = asyncio.get_running_loop()
  if await loop.run_in_executor(None, _synth_piper_sync, text, out_path, is_ar_seg):
    _LOGGER.warning("Edge-TTS unavailable (%s); used local Piper offline fallback.", err_detail)
    return
  if not is_ar_seg and await loop.run_in_executor(None, _synth_kokoro_sync, text, out_path):
    _LOGGER.warning("Edge-TTS unavailable (%s); used local Kokoro offline fallback.", err_detail)
    return
  if await loop.run_in_executor(None, _synth_espeak_sync, text, out_path, is_ar_seg):
    _LOGGER.warning("Edge-TTS unavailable (%s); used local espeak-ng offline fallback.", err_detail)
    return
  if os.environ.get("COURSE_ALLOW_SILENT_TTS_FALLBACK", "0").strip() == "1":
    if await loop.run_in_executor(None, _synth_calibrated_silence_sync, text, out_path):
      _LOGGER.warning("Edge-TTS unavailable (%s); generated silent fallback (COURSE_ALLOW_SILENT_TTS_FALLBACK=1).", err_detail)
      return

  raise RuntimeError(
      f"تعذر الاتصال بمحرك Edge-TTS (انتهت مهلة الشبكة أو الاتصال: {type(last_err).__name__}). "
      f"تحقق من اتصال الإنترنت/DNS في الحاوية، أو ثبّت نموذج Piper أو espeak-ng للعمل أوفلاين."
  ) from last_err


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

  raw_segments = _split_bilingual_tts_segments(tts_text, ar_voice, en_voice, dual_voice=dual_voice)
  segments = []
  for seg_v, seg_t in raw_segments:
    for sub_t in _split_long_tts_text(seg_t, max_chars=850):
      segments.append((seg_v, sub_t))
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
    _trim_trailing_silence_sync(out_path)
    tmp_cache = f"{cached_mp3}.{os.getpid()}_{random.randint(1000, 9999)}.tmp"
    try:
      shutil.copy2(out_path, tmp_cache)
      os.replace(tmp_cache, cached_mp3)
    except OSError:
      if os.path.exists(tmp_cache):
        os.remove(tmp_cache)


def _trim_trailing_silence_sync(audio_path: str) -> None:
  """Tighten dead-air tail silence (>120ms) without shifting start offsets or WordBoundary timings."""
  if os.environ.get("COURSE_TRIM_TTS_SILENCE", "1").strip() == "0":
    return
  if not os.path.exists(audio_path) or os.path.getsize(audio_path) <= 800:
    return
  try:
    orig_dur = get_audio_duration(audio_path)
    if orig_dur < 0.7:
      return
    tmp_trim = f"{audio_path}.trim_{os.getpid()}.mp3"
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", audio_path,
            "-af", "areverse,silenceremove=start_periods=1:start_duration=0.06:start_threshold=-42dB:detection=peak,areverse",
            "-c:a", "libmp3lame", "-q:a", "2",
            tmp_trim,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=15,
    )
    if os.path.exists(tmp_trim) and os.path.getsize(tmp_trim) > 800:
      new_dur = get_audio_duration(tmp_trim)
      # Protect synthetic silent test tracks from collapsing
      if new_dur >= max(0.35, orig_dur * 0.25):
        os.replace(tmp_trim, audio_path)
        return
    if os.path.exists(tmp_trim):
      os.remove(tmp_trim)
  except Exception:
    pass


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
  if tts_engine == "edge" and len(tts_text) <= 850 and not _split_bilingual_tts_segments(tts_text, ar_voice, en_voice, dual_voice=dual_voice)[1:]:
    voice = ar_voice if _has_ar(tts_text) else en_voice
    if hasattr(edge_tts.Communicate, "stream"):
      sem = _get_edge_semaphore()
      for attempt in range(retries):
        try:
          async with sem:
            comm = _build_edge_communicate(tts_text, voice, rate)
            boundaries = []

            async def _drain_stream():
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

            await asyncio.wait_for(_drain_stream(), timeout=50.0)
          if os.path.exists(out_path) and os.path.getsize(out_path) > 500:
            _trim_trailing_silence_sync(out_path)
            with open(words_path, "w", encoding="utf-8") as wf:
              json.dump(boundaries, wf, ensure_ascii=False)
            return boundaries
        except Exception as err:
          if attempt + 1 < retries:
            await asyncio.sleep(min(6.0, 1.0 * (2 ** attempt) + random.uniform(0.1, 0.5)))
          else:
            _LOGGER.debug("WordBoundary stream fallback for %s: %s", out_path, err)

  await generate_tts(
      text, out_path, ar_voice, en_voice, rate=rate, retries=retries, dual_voice=dual_voice, tts_engine=tts_engine
  )
  return []
