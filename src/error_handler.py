"""
error_handler.py - Project 3
Handles API timeouts, rate limits, and bad model outputs gracefully.

Analogy: Like a hospital emergency protocol.
When something goes wrong, there is a clear procedure:
  - Try again (retry)
  - Wait and try again (backoff)
  - Give up safely and tell the patient what happened (graceful degradation)
"""

import time
import logging
from functools import wraps
from typing import Callable, Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("rag.error_handler")

# ── Config ─────────────────────────────────────────────────────────────────
MAX_RETRIES        = 3
RETRY_DELAY        = 2.0    # seconds between retries
BACKOFF_MULTIPLIER = 2.0    # each retry waits 2x longer
# ───────────────────────────────────────────────────────────────────────────


# ── Custom exception types ──────────────────────────────────────────────────
class RateLimitError(Exception):
    """Raised when the API returns a 429 too many requests response."""
    pass


class APITimeoutError(Exception):
    """Raised when an API call takes too long to respond."""
    pass


class GarbageOutputError(Exception):
    """Raised when the LLM returns an unusable response."""
    pass
# ───────────────────────────────────────────────────────────────────────────


def with_retry(max_retries: int = MAX_RETRIES, delay: float = RETRY_DELAY):
    """
    Decorator that automatically retries a function when it fails.

    Exponential backoff pattern:
      Attempt 1 fails → wait 2s
      Attempt 2 fails → wait 4s  (2 x 2)
      Attempt 3 fails → wait 8s  (4 x 2)
      Give up → raise the error

    Why wait longer each time? If the API is overloaded,
    hammering it every 2 seconds makes it worse.
    Waiting longer gives it time to recover.
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            last_error    = None
            current_delay = delay

            for attempt in range(1, max_retries + 1):
                try:
                    return func(*args, **kwargs)

                except RateLimitError as e:
                    last_error = e
                    logger.warning(
                        f"Rate limit on attempt {attempt}/{max_retries}. "
                        f"Waiting {current_delay}s..."
                    )
                    time.sleep(current_delay)
                    current_delay *= BACKOFF_MULTIPLIER

                except APITimeoutError as e:
                    last_error = e
                    logger.warning(
                        f"Timeout on attempt {attempt}/{max_retries}. "
                        f"Waiting {current_delay}s..."
                    )
                    time.sleep(current_delay)
                    current_delay *= BACKOFF_MULTIPLIER

                except GarbageOutputError as e:
                    last_error = e
                    logger.warning(
                        f"Garbage output on attempt {attempt}/{max_retries}. "
                        f"Retrying immediately..."
                    )
                    # No delay — garbage output is not a server problem

                except Exception as e:
                    logger.error(f"Unexpected error: {type(e).__name__}: {e}")
                    raise

            logger.error(f"All {max_retries} attempts failed.")
            raise last_error

        return wrapper
    return decorator


def handle_groq_error(error: Exception) -> Exception:
    """
    Convert Groq API errors into our typed errors.
    This keeps our code independent from Groq-specific exceptions.
    """
    error_str = str(error).lower()

    if "rate limit" in error_str or "429" in error_str:
        return RateLimitError(f"Groq rate limit: {error}")

    if "timeout" in error_str or "timed out" in error_str:
        return APITimeoutError(f"Groq timeout: {error}")

    if "503" in error_str or "service unavailable" in error_str:
        return APITimeoutError(f"Groq unavailable: {error}")

    return error


def validate_llm_response(response: str, question: str) -> str:
    """
    Check that the LLM returned something actually useful.

    LLMs occasionally return:
    - Empty strings
    - Single characters
    - The question repeated back verbatim
    We catch all of these before they reach the user.
    """
    if not response or not response.strip():
        raise GarbageOutputError("LLM returned empty response")

    if len(response.strip()) < 10:
        raise GarbageOutputError(
            f"LLM response too short ({len(response)} chars)"
        )

    if response.strip().lower() == question.strip().lower():
        raise GarbageOutputError("LLM echoed the question as the answer")

    return response.strip()


class CircuitBreaker:
    """
    Stops calling a failing service to let it recover.

    Analogy: Like a circuit breaker in your home.
    When there is an electrical fault, it trips open to protect everything.
    After a while you reset it to test if the fault is fixed.

    States:
      CLOSED    → normal, requests go through
      OPEN      → too many failures, requests blocked immediately
      HALF_OPEN → testing if service recovered (allow one request)
    """

    CLOSED    = "CLOSED"
    OPEN      = "OPEN"
    HALF_OPEN = "HALF_OPEN"

    def __init__(self, failure_threshold: int = 5, recovery_timeout: float = 60.0):
        self.failure_threshold = failure_threshold
        self.recovery_timeout  = recovery_timeout
        self.failure_count     = 0
        self.last_failure_time = None
        self.state             = self.CLOSED

    def call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute a function through the circuit breaker."""
        if self.state == self.OPEN:
            elapsed = time.time() - self.last_failure_time
            if elapsed > self.recovery_timeout:
                logger.info("Circuit breaker: OPEN → HALF_OPEN (testing recovery)")
                self.state = self.HALF_OPEN
            else:
                remaining = self.recovery_timeout - elapsed
                raise APITimeoutError(
                    f"Circuit breaker OPEN. Retry in {remaining:.0f}s."
                )

        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except Exception:
            self._on_failure()
            raise

    def _on_success(self):
        if self.state == self.HALF_OPEN:
            logger.info("Circuit breaker: HALF_OPEN → CLOSED (recovered)")
        self.failure_count     = 0
        self.last_failure_time = None
        self.state             = self.CLOSED

    def _on_failure(self):
        self.failure_count    += 1
        self.last_failure_time = time.time()
        if self.failure_count >= self.failure_threshold:
            logger.error(
                f"Circuit breaker: CLOSED → OPEN "
                f"({self.failure_count} failures)"
            )
            self.state = self.OPEN
        else:
            logger.warning(
                f"Circuit breaker: failure "
                f"{self.failure_count}/{self.failure_threshold}"
            )


# Global circuit breaker instance for Groq API
groq_circuit_breaker = CircuitBreaker(failure_threshold=5, recovery_timeout=60)