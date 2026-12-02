import time
from datetime import datetime

_started = datetime.now()


def step(label: str) -> float:
    """Print a step label (finished later by `done`); returns a start timestamp."""
    print(f"  {label} ...", end=" ", flush=True)
    return time.perf_counter()


def done(t0: float | None = None, text: str | None = None) -> None:
    print(text if text is not None else f"{time.perf_counter() - t0:.1f}s", flush=True)


def elapsed() -> str:
    minutes, seconds = divmod(int((datetime.now() - _started).total_seconds()), 60)
    return f"{minutes}m{seconds:02d}s"


def header(text: str) -> None:
    print(f"\n=== {text} (+{elapsed()}) ===", flush=True)


def fmt_bytes(n: float | None) -> str:
    if n is None:
        return "n/a"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"
