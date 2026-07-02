"""
Rate Limiting Utility
======================
Custom decorator to gracefully catch and handle 429 RESOURCE_EXHAUSTED errors
from the Google Gemini API when using the free tier.
"""

import time
import logging
from functools import wraps

logger = logging.getLogger(__name__)

def with_rate_limit_retry(max_retries: int = 3, wait_seconds: int = 60):
    """
    Decorator that catches Google GenAI 429 RESOURCE_EXHAUSTED errors
    and automatically pauses execution to respect the rate limit before retrying.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            retries = 0
            while True:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    error_str = str(e)
                    if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                        retries += 1
                        if retries > max_retries:
                            logger.error(f"[RateLimit] Max retries ({max_retries}) exceeded.")
                            raise e
                        
                        logger.warning(
                            f"[RateLimit] Hit 429 API Quota. "
                            f"Sleeping for {wait_seconds}s before retry {retries}/{max_retries}..."
                        )
                        time.sleep(wait_seconds)
                    else:
                        # If it's a different error, raise it immediately
                        raise e
        return wrapper
    return decorator
