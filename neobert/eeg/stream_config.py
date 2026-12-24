"""Single source of truth for resolving ``stream.mode`` / ``stream.growing``.

Kept dependency-free (stdlib only) so producer, growing producer, pipeline,
acquisition session and consumer can all share one parser without circular
imports.  Returns the normalized growing options mapping when growing mode is
enabled, or ``None`` when the stream is a regular (non-growing) producer/consumer.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, Optional

__all__ = ["resolve_growing_config", "stream_config_section"]


def stream_config_section(config_or_stream: Any) -> Mapping[str, Any]:
    if isinstance(config_or_stream, Mapping):
        inner = config_or_stream.get("stream")
        if isinstance(inner, Mapping):
            return inner
        return config_or_stream
    return {}


def resolve_growing_config(stream_cfg: Any) -> Optional[Dict[str, Any]]:
    """Normalize ``stream.growing`` into ``dict`` (enabled) or ``None`` (disabled).

    Rules:
    - ``growing`` mapping (including ``{}``) or ``True`` enables growing mode.
    - ``growing`` false/null/missing disables it, unless ``stream.mode`` is
      ``"growing"`` (where missing/null means default ``{}``).
    - Explicit contradictions fail fast with ``ValueError`` instead of letting
      producer and consumer disagree.
    """
    cfg = stream_cfg if isinstance(stream_cfg, Mapping) else {}
    mode = str(cfg.get("mode") or "").strip().lower()
    has_growing = "growing" in cfg
    raw = cfg.get("growing")

    if mode and mode != "growing":
        if raw is True or isinstance(raw, Mapping):
            raise ValueError(
                f"stream.mode={mode!r} conflicts with stream.growing={raw!r}; "
                "set stream.mode: growing or remove stream.growing"
            )
        if raw is not None and raw is not False:
            raise ValueError(
                f"stream.growing must be a mapping, boolean, or null, got {type(raw).__name__}"
            )
        return None

    if not has_growing or raw is None:
        return {} if mode == "growing" else None
    if raw is False:
        if mode == "growing":
            raise ValueError(
                "stream.mode is 'growing' but stream.growing is false; remove one of them"
            )
        return None
    if raw is True:
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    raise ValueError(
        f"stream.growing must be a mapping, boolean, or null, got {type(raw).__name__}"
    )
