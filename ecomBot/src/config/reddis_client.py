import json
import redis
import logging
from ecomBot.src.config.settings import settings

log = logging.getLogger(__name__)
_client: redis.Redis | None = None

def save_session_state(session_id: str, state: dict) -> None:
    """Snapshot session working memory to Redis with TTL."""
    try:
        key = f"travelbot:state:{session_id}"
        _get_redis().setex(key, settings.redis_session_ttl, json.dumps(state))
    except redis.RedisError as exc:
        log.warning("Redis unavailable — state not cached: %s", exc)

def _get_redis() -> redis.Redis:
    global _client
    if _client is None:
        _client = redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            password=settings.redis_password or None,
            decode_responses=True,
            socket_connect_timeout=3,
        )
    return _client