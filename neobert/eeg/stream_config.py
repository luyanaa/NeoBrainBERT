"""Single source of truth for resolving ``stream.mode`` / ``stream.growing``.

Kept dependency-free (stdlib only) so producer, growing producer, pipeline,
acquisition session and consumer can all share one parser without circular
imports.  Returns the normalized growing options mapping when growing mode is
enabled, or ``None`` when the stream is a regular (non-growing) producer/consumer.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any, Dict, Optional

__all__ = [
    "resolve_growing_config",
    "resolve_token_buffer_config",
    "stream_config_section",
]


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


def resolve_token_buffer_config(stream_cfg: Any) -> Dict[str, Any]:
    """Normalize ``stream.buffer`` token-watermark prefetch options.

    Public options (all optional; disabled unless ``stream.buffer`` is provided):
    - ``enabled`` (bool, default True when ``buffer`` is a mapping/true)
    - ``unit``: ``valid_tokens`` (thresholds resolved to token counts)
    - ``low_watermark_tokens`` / ``high_watermark_tokens`` (explicit token counts)
    - ``low_watermark_seconds`` (default 600) / ``high_watermark_seconds``
      (default 5400) / ``startup_seconds`` (default 0): converted to token
      thresholds via ``reference_tokens_per_second`` when explicit token
      thresholds are not supplied.
    - ``reference_tokens_per_second``: fallback consumption rate for converting
      second budgets and estimating remaining buffer time (default 20000).
    - ``tokens_per_window``: optional explicit valid-token count per window
      (otherwise derived from patch geometry and window valid masks).
    - ``consumer_status_timeout_seconds``: freshness bound for trainer-reported
      consumption rate (default 3600s).
    """
    cfg = stream_cfg if isinstance(stream_cfg, Mapping) else {}
    raw = cfg.get("buffer")
    if raw is None or raw is False:
        return {"enabled": False}
    if raw is True:
        buf: Dict[str, Any] = {}
    elif isinstance(raw, Mapping):
        buf = dict(raw)
    else:
        raise ValueError(f"stream.buffer must be a mapping, boolean, or null, got {type(raw).__name__}")

    enabled = bool(buf.get("enabled", True))
    unit = str(buf.get("unit", "valid_tokens")).strip().lower()
    if unit not in ("valid_tokens", "seconds"):
        raise ValueError(f"buffer.unit must be valid_tokens or seconds, got {unit!r}")
    ref_tps = float(buf.get("reference_tokens_per_second", 20000.0))
    if ref_tps <= 0:
        raise ValueError("buffer.reference_tokens_per_second must be > 0")

    low_s = float(buf.get("low_watermark_seconds", 600.0))
    high_s = float(buf.get("high_watermark_seconds", 5400.0))
    startup_s = float(buf.get("startup_seconds", 0.0))
    if low_s < 0 or high_s <= 0 or startup_s < 0:
        raise ValueError("buffer watermark seconds must be non-negative (high > 0)")

    def _tokens(explicit_key: str, seconds_val: float) -> int:
        raw_t = buf.get(explicit_key)
        if raw_t is not None:
            return int(raw_t)
        return int(round(seconds_val * ref_tps))

    low_t = _tokens("low_watermark_tokens", low_s)
    high_t = _tokens("high_watermark_tokens", high_s)
    startup_t = _tokens("startup_tokens", startup_s)
    minimum = int(buf.get("min_startup_generations", cfg.get("min_startup_generations", 1)))
    ahead = int(cfg.get("max_prefetch_ahead", 2))
    if enabled:
        if not 1 <= minimum <= ahead:
            raise ValueError("min_startup_generations must be within max_prefetch_ahead")
        if not 0 <= startup_t <= high_t:
            raise ValueError("startup_tokens must be non-negative and <= high_watermark_tokens")
        # Compressed sizes cannot be inferred from tokens. Check the configured
        # worst-case reservation here, then gate on actual resident tokens.
        growing = resolve_growing_config(cfg) or {}
        quota = int(cfg.get("quota_bytes") or 0)
        reserve = int(growing.get("validation_max_bytes") or 0)
        gen_bytes = int(cfg.get("generation_max_bytes") or 0)
        if quota and (reserve >= quota or minimum * gen_bytes + reserve > quota):
            raise ValueError("quota_bytes cannot guarantee startup generation and validation budgets")
    if low_t < 0 or high_t <= 0 or low_t >= high_t:
        raise ValueError(
            f"buffer watermarks must satisfy 0 <= low < high tokens, got low={low_t}, high={high_t}"
        )
    tpw = buf.get("tokens_per_window")
    tokens_per_window = int(tpw) if tpw is not None else None
    if tokens_per_window is not None and tokens_per_window <= 0:
        raise ValueError("buffer.tokens_per_window must be a positive integer")
    status_timeout = float(buf.get("consumer_status_timeout_seconds", 3600.0))
    if status_timeout <= 0:
        raise ValueError("buffer.consumer_status_timeout_seconds must be > 0")
    return {
        "enabled": enabled,
        "unit": unit,
        "low_watermark_tokens": low_t,
        "high_watermark_tokens": high_t,
        "startup_tokens": startup_t,
        "min_startup_generations": minimum,
        "max_prefetch_ahead": ahead,
        "low_watermark_seconds": low_s,
        "high_watermark_seconds": high_s,
        "startup_seconds": startup_s,
        "reference_tokens_per_second": ref_tps,
        "tokens_per_window": tokens_per_window,
        "consumer_status_timeout_seconds": status_timeout,
    }


def resolve_watchdog(stream_cfg: Mapping[str, Any]) -> Dict[str, float]:
    raw = stream_cfg.get("watchdog") or {}
    result = {
        key: float(raw.get(key, default)) for key, default in (
            ("heartbeat_timeout_seconds", 120), ("no_progress_timeout_seconds", 1800),
            ("supervisor_max_wait_seconds", 7200),
        )
    }
    if any(not math.isfinite(v) or v <= 0 for v in result.values()):
        raise ValueError("watchdog timeouts must be positive and finite")
    return result
