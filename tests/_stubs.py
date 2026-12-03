"""Test helper to stub optional third-party modules only when absent from the host env."""

import importlib.util
import sys
import types


def install_stub_if_missing(name: str, attrs=None, is_package: bool = False) -> None:
  if name in sys.modules:
    return
  if "." in name:
    parent = name.rsplit(".", 1)[0]
    if parent not in sys.modules and importlib.util.find_spec(parent) is None:
      install_stub_if_missing(parent, is_package=True)
  try:
    if importlib.util.find_spec(name) is not None:
      return
  except (ModuleNotFoundError, ValueError):
    pass
  mod = types.ModuleType(name)
  if is_package:
    mod.__path__ = []  # type: ignore[attr-defined]
  for k, v in (attrs or {}).items():
    setattr(mod, k, v)
  sys.modules[name] = mod


def install_optional_media_stubs() -> None:
  install_stub_if_missing("pymupdf", {"open": None, "csGRAY": None})
  install_stub_if_missing("pytesseract", {"image_to_string": lambda *a, **kw: ""})
  install_stub_if_missing("edge_tts", {"Communicate": object})
  install_stub_if_missing("ddgs", {"DDGS": object})
  install_stub_if_missing("arabic_reshaper", {"reshape": lambda s: s})
  install_stub_if_missing("bidi", is_package=True)
  install_stub_if_missing("bidi.algorithm", {"get_display": lambda s, base_dir=None: s})
