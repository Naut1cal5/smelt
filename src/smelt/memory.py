"""Memory envelope: limits, polite preset, peak tracking, OOM retry-once policy."""

import mlx.core as mx

GB = 1024**3


def setup(limit_gb: float, wire_gb: float | None = None) -> None:
    mx.set_memory_limit(int(limit_gb * GB))
    if wire_gb:
        mx.set_wired_limit(int(wire_gb * GB))
    mx.reset_peak_memory()


def peak_gb() -> float:
    return mx.get_peak_memory() / GB


def _is_oom(err: BaseException) -> bool:
    msg = str(err).lower()
    return "memory" in msg or "buffer" in msg


def with_oom_retry(fn, shrink, log=print):
    """Run fn(); on Metal OOM: clear cache, shrink(), retry ONCE; else abort with sizing hint.

    Never silently degrades: the shrink is announced via log.
    """
    try:
        return fn()
    except Exception as e:
        if not _is_oom(e):
            raise
        mx.clear_cache()
        log(f"OOM: {e} — shrinking and retrying once")
        shrink()
        try:
            return fn()
        except Exception as e2:
            if _is_oom(e2):
                raise RuntimeError(
                    "OOM even after shrink retry. Try --polite, smaller --group/--max-tokens, "
                    "or a smaller model tier."
                ) from e2
            raise
