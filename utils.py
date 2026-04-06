from functools import wraps
from time import perf_counter
from typing import Any, Callable


def log_timing(func_name: str, elapsed_ms: float) -> None:
    print(f"[{func_name}] {elapsed_ms:.2f} ms")


def timed(func_name: str | None = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            started_at = perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed_ms = (perf_counter() - started_at) * 1000
                log_timing(func_name or func.__name__, elapsed_ms)

        return wrapper

    return decorator
