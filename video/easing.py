"""Motion easing curves and keyframe track interpolation for layered compositing."""

from dataclasses import dataclass
import math
from typing import Sequence


def clamp01(t: float) -> float:
  return max(0.0, min(1.0, float(t)))


def ease_linear(t: float) -> float:
  return clamp01(t)


def ease_in_out(t: float) -> float:
  x = clamp01(t)
  return x * x * (3.0 - 2.0 * x)


def ease_out_cubic(t: float) -> float:
  x = clamp01(t)
  return 1.0 - ((1.0 - x) ** 3)


def ease_out_expo(t: float) -> float:
  x = clamp01(t)
  return 1.0 if x >= 1.0 else (1.0 - (2.0 ** (-10.0 * x)))


def ease_out_back(t: float, overshoot: float = 1.45) -> float:
  x = clamp01(t) - 1.0
  c3 = overshoot + 1.0
  return 1.0 + c3 * (x ** 3) + overshoot * (x ** 2)


def spring_damped(t: float, damping: float = 0.68, freq: float = 12.0) -> float:
  x = clamp01(t)
  if x <= 0.0:
    return 0.0
  if x >= 1.0:
    return 1.0
  return 1.0 - math.exp(-damping * 8.0 * x) * math.cos(freq * x)


_EASING_MAP = {
    "linear": ease_linear,
    "in_out": ease_in_out,
    "out_cubic": ease_out_cubic,
    "out_expo": ease_out_expo,
    "out_back": ease_out_back,
    "spring": spring_damped,
}


def apply_easing(t: float, curve: str = "out_cubic") -> float:
  fn = _EASING_MAP.get(curve, ease_out_cubic)
  return fn(t)


@dataclass(frozen=True)
class Keyframe:
  time_norm: float  # [0.0, 1.0]
  x: float = 0.0
  y: float = 0.0
  scale: float = 1.0
  alpha: float = 1.0
  curve: str = "out_cubic"


def sample_keyframe_track(keyframes: Sequence[Keyframe], progress: float) -> Keyframe:
  """Interpolate (x, y, scale, alpha) across sorted keyframes at normalized progress."""
  if not keyframes:
    return Keyframe(time_norm=clamp01(progress))
  t = clamp01(progress)
  if t <= keyframes[0].time_norm:
    return keyframes[0]
  if t >= keyframes[-1].time_norm:
    return keyframes[-1]
  for i in range(len(keyframes) - 1):
    k0, k1 = keyframes[i], keyframes[i + 1]
    if k0.time_norm <= t <= k1.time_norm:
      span = max(1e-6, k1.time_norm - k0.time_norm)
      e = apply_easing((t - k0.time_norm) / span, k1.curve)
      return Keyframe(
          time_norm=t,
          x=k0.x + (k1.x - k0.x) * e,
          y=k0.y + (k1.y - k0.y) * e,
          scale=k0.scale + (k1.scale - k0.scale) * e,
          alpha=max(0.0, min(1.0, k0.alpha + (k1.alpha - k0.alpha) * e)),
          curve=k1.curve,
      )
  return keyframes[-1]
