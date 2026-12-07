import hashlib
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Literal, Optional

import httpx
import redis.asyncio as redis
from fastapi import Request, Response

from .clerk_auth import (
    ClerkAuthenticationError,
    ClerkInfrastructureError,
    authenticate_clerk_token_local,
    should_validate_clerk_azp,
)
from .dependencies import (
    CLERK_API_BASE_URL,
    build_clerk_api_headers,
    get_clerk_http_client,
)

logger = logging.getLogger(__name__)

# Configuration from environment
ANON_LIMIT = int(os.getenv("ANON_LIMIT", "10"))
FREE_USER_LIMIT = int(os.getenv("FREE_USER_LIMIT", "30"))
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "")
REDIS_USERNAME = os.getenv("REDIS_USERNAME", "default")
# Constants
TRACKING_COOKIE_NAME = "cf_track"
ANON_USAGE_TTL = 365 * 24 * 60 * 60  # 1 year
USAGE_TTL = ANON_USAGE_TTL  # 1 year for authenticated free-user usage too
TIER_CACHE_TTL = 3600  # Cache user tier for 1 hour
NEGATIVE_TIER_CACHE_TTL = 60  # Cache failed lookups for 1 minute
GRACE_PERIOD_TTL = int(
    os.getenv("CHECKOUT_GRACE_TTL", "300")
)  # 5 minutes - grace period for checkout completion


@dataclass
class UsageStatus:
    allowed: bool
    remaining: int
    limit: int
    is_authenticated: bool
    is_pro: bool
    tracking_id: str | None = None


@dataclass(frozen=True)
class SignedInCaller:
    user_id: str
    is_pro: bool


TierResolutionStatus = Literal[
    "confirmed_pro",
    "confirmed_non_pro",
    "transient_unavailable",
    "explicit_negative",
]


@dataclass(frozen=True)
class TierResolution:
    status: TierResolutionStatus
    tier: str | None = None


class QuotaUnavailableError(RuntimeError):
    """Raised when usage quota cannot be checked or updated reliably."""


TIER_CACHE_SENTINEL_NON_PRO = "__sentinel:non_pro"
TIER_CACHE_SENTINEL_EXPLICIT_NEGATIVE = "__sentinel:explicit_negative"
TIER_CACHE_SENTINEL_TRANSIENT_UNAVAILABLE = "__sentinel:transient_unavailable"


def get_client_ip(request: Request) -> str:
    """Extract client IP, handling proxies."""
    # Cloudflare header first (cannot be spoofed, CF overwrites client value)
    cf_ip = request.headers.get("cf-connecting-ip")
    if cf_ip:
        return cf_ip
    # Fallback to X-Forwarded-For for non-Cloudflare deployments
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def hash_ip(ip: str) -> str:
    """Hash IP for privacy."""
    return hashlib.sha256(ip.encode()).hexdigest()[:16]


async def set_checkout_grace(user_id: str, redis_client: redis.Redis | None) -> bool:
    """Set checkout grace period for user after a verified Polar webhook."""
    if not redis_client or not user_id:
        return False
    try:
        grace_key = f"checkout_grace:{user_id}"
        await redis_client.setex(grace_key, GRACE_PERIOD_TTL, "1")
        logger.info("Checkout grace period activated")
        return True
    except redis.RedisError as e:
        logger.error(f"Failed to set checkout grace period: {e}")
        return False


async def has_active_grace(user_id: str, redis_client: redis.Redis | None) -> bool:
    """Check if user has active checkout grace period."""
    if not redis_client or not user_id:
        return False
    try:
        grace_key = f"checkout_grace:{user_id}"
        exists = await redis_client.exists(grace_key)
        if exists:
            ttl = await redis_client.ttl(grace_key)
            logger.debug(f"Checkout grace period active with {ttl}s remaining")
        return bool(exists)
    except redis.RedisError as e:
        logger.error(f"Failed to check checkout grace period: {e}")
        return False


def get_or_create_tracking_id(request: Request) -> tuple[str, bool]:
    """Get tracking ID from cookie or create new one."""
    existing = request.cookies.get(TRACKING_COOKIE_NAME)
    if existing:
        try:
            uuid.UUID(existing)
            logger.debug(f"Using existing tracking ID from cookie: {existing}")
            return existing, False
        except ValueError:
            pass
    new_id = str(uuid.uuid4())
    logger.debug("Created new tracking ID: %s", new_id)
    return new_id, True


async def extract_user_info_from_token(
    request: Request,
) -> tuple[Optional[str], Optional[str]]:
    """
    Extract user_id and tier from verified JWT token.
    Returns (None, None) if token is invalid or unverifiable.
    """
    # First try: Authorization header (from Clerk JS)
    user_id, tier = await extract_from_auth_header(request)
    if user_id:
        return user_id, tier

    # Second try: __session cookie (available on page load, before Clerk JS)
    user_id, tier = await extract_from_session_cookie(request)
    if user_id:
        logger.debug("User authenticated via __session cookie: %s", user_id)
        return user_id, tier

    return None, None


async def extract_from_auth_header(
    request: Request,
) -> tuple[Optional[str], Optional[str]]:
    """Extract user info from Authorization header."""
    auth_header = request.headers.get("authorization", "")
    if not auth_header.startswith("Bearer "):
        return None, None

    token = auth_header[7:]
    return await _authenticate_clerk_token_or_none(
        token,
        validate_azp=should_validate_clerk_azp(),
        source_label="Bearer token",
    )


async def _authenticate_clerk_token_or_none(
    token: str,
    *,
    validate_azp: bool,
    source_label: str,
) -> tuple[Optional[str], Optional[str]]:
    try:
        return await authenticate_clerk_token_local(
            token,
            validate_azp=validate_azp,
        )
    except ClerkAuthenticationError as exc:
        logger.debug("%s authentication failed: %s", source_label, exc.detail)
        return None, None
    except ClerkInfrastructureError as exc:
        logger.warning(
            "%s verification temporarily unavailable; falling back to anonymous quota: %s",
            source_label,
            exc.detail,
        )
        return None, None


async def extract_from_session_cookie(
    request: Request,
) -> tuple[Optional[str], Optional[str]]:
    """Extract user info from Clerk's __session cookie."""
    session_cookie = request.cookies.get("__session")
    if not session_cookie:
        return None, None

    return await _authenticate_clerk_token_or_none(
        session_cookie,
        validate_azp=False,
        source_label="Session cookie",
    )


async def fetch_clerk_user_tier(user_id: str) -> TierResolution:
    """Fetch current tier directly from Clerk API and classify the result."""
    start_time = time.perf_counter()

    clerk_secret = os.getenv("CLERK_SECRET_KEY")
    if not clerk_secret or not user_id:
        logger.error("CLERK_SECRET_KEY missing or user_id empty during tier lookup")
        return TierResolution(status="explicit_negative")

    try:
        client = get_clerk_http_client()
        api_start = time.perf_counter()
        response = await client.get(
            f"{CLERK_API_BASE_URL}/users/{user_id}",
            headers=build_clerk_api_headers(clerk_secret),
            timeout=5.0,
        )
        api_duration = time.perf_counter() - api_start
        logger.debug(
            "Clerk API tier check: %.3fs, user_id=%s, status=%d",
            api_duration,
            user_id,
            response.status_code,
        )

        if response.status_code == 200:
            data = response.json()
            public_metadata = data.get("public_metadata")
            tier = (
                public_metadata.get("tier")
                if isinstance(public_metadata, dict)
                else None
            )
            if tier == "pro":
                return TierResolution(status="confirmed_pro", tier="pro")
            if isinstance(tier, str) and tier:
                return TierResolution(status="confirmed_non_pro", tier=tier)
            return TierResolution(status="confirmed_non_pro")

        if response.status_code in {401, 403, 404}:
            return TierResolution(status="explicit_negative")

        if response.status_code in {429, 500, 502, 503, 504}:
            return TierResolution(status="transient_unavailable")

        logger.warning(
            "Unexpected Clerk tier response status: user_id=%s, status=%d",
            user_id,
            response.status_code,
        )
        return TierResolution(status="explicit_negative")
    except (httpx.TimeoutException, httpx.RequestError) as e:
        elapsed = time.perf_counter() - start_time
        logger.warning(f"Failed to fetch tier from Clerk API: {e} ({elapsed:.3f}s)")
        return TierResolution(status="transient_unavailable")
    except (ValueError, KeyError, TypeError) as e:
        elapsed = time.perf_counter() - start_time
        logger.warning(f"Failed to parse tier from Clerk API: {e} ({elapsed:.3f}s)")
        return TierResolution(status="explicit_negative")
    except Exception as e:  # Fallback for unexpected errors
        elapsed = time.perf_counter() - start_time
        logger.error(f"Unexpected error fetching tier from Clerk: {e} ({elapsed:.3f}s)")
        return TierResolution(status="explicit_negative")


def _tier_resolution_from_cache(cached: bytes | str | None) -> TierResolution | None:
    if not cached:
        return None

    cached_value = cached.decode() if isinstance(cached, bytes) else cached
    if cached_value == "pro":
        return TierResolution(status="confirmed_pro", tier="pro")
    if cached_value == TIER_CACHE_SENTINEL_NON_PRO:
        return TierResolution(status="confirmed_non_pro")
    if cached_value == TIER_CACHE_SENTINEL_EXPLICIT_NEGATIVE:
        return TierResolution(status="explicit_negative")
    if cached_value == TIER_CACHE_SENTINEL_TRANSIENT_UNAVAILABLE:
        return TierResolution(status="transient_unavailable")
    return TierResolution(status="confirmed_non_pro", tier=cached_value)


async def _cache_tier_resolution(
    redis_client: redis.Redis,
    cache_key: str,
    user_id: str,
    resolution: TierResolution,
) -> None:
    cache_ttl = TIER_CACHE_TTL
    if resolution.status == "confirmed_pro":
        cache_value = "pro"
    elif resolution.status == "confirmed_non_pro":
        cache_value = resolution.tier or TIER_CACHE_SENTINEL_NON_PRO
    else:
        cache_ttl = NEGATIVE_TIER_CACHE_TTL
        cache_value = (
            TIER_CACHE_SENTINEL_EXPLICIT_NEGATIVE
            if resolution.status == "explicit_negative"
            else TIER_CACHE_SENTINEL_TRANSIENT_UNAVAILABLE
        )

    await redis_client.set(cache_key, cache_value, ex=cache_ttl, nx=True)
    logger.debug(
        "Tier cache fill attempted: user_id=%s, status=%s, tier=%s, ttl=%d",
        user_id,
        resolution.status,
        resolution.tier,
        cache_ttl,
    )


async def get_cached_user_tier(
    user_id: str, redis_client: redis.Redis | None
) -> TierResolution:
    """
    Preserve the distinction between confirmed non-Pro, explicit negatives,
    and transient outages so JWT Pro hints only fail open for infrastructure issues.
    """
    start_time = time.perf_counter()

    if not user_id:
        return TierResolution(status="explicit_negative")

    cache_key = f"user_tier:{user_id}"

    # Try cache first
    if redis_client:
        try:
            cached = await redis_client.get(cache_key)
            cached_resolution = _tier_resolution_from_cache(cached)
            if cached_resolution:
                logger.debug(
                    "Tier cache hit: user_id=%s, tier=%s",
                    user_id,
                    cached.decode() if isinstance(cached, bytes) else cached,
                )
                return cached_resolution
        except (redis.RedisError, ValueError):
            pass

    # Cache miss - fetch from Clerk API
    resolution = await fetch_clerk_user_tier(user_id)

    if redis_client:
        try:
            await _cache_tier_resolution(redis_client, cache_key, user_id, resolution)
            cached_resolution = _tier_resolution_from_cache(
                await redis_client.get(cache_key)
            )
            if cached_resolution:
                resolution = cached_resolution
        except (redis.RedisError, ValueError):
            pass

    total_elapsed = time.perf_counter() - start_time
    logger.info(
        "Tier check completed: %.3fs, user_id=%s, status=%s, tier=%s",
        total_elapsed,
        user_id,
        resolution.status,
        resolution.tier,
    )
    return resolution


async def set_cached_user_tier(
    user_id: str,
    tier: str,
    redis_client: redis.Redis | None,
) -> None:
    """Best-effort sync of a user's Clerk tier into the Redis tier cache."""
    if not user_id or not redis_client:
        return

    cache_key = f"user_tier:{user_id}"
    cache_value = "pro" if tier == "pro" else "free"
    try:
        await redis_client.setex(cache_key, TIER_CACHE_TTL, cache_value)
        logger.info("Synced tier cache for user_id=%s tier=%s", user_id, cache_value)
    except redis.RedisError as e:
        logger.warning("Failed to sync tier cache for user_id=%s: %s", user_id, e)


def _log_anonymous_auth_diagnostics(request: Request, user_id: str | None) -> None:
    if user_id:
        return

    auth_header = request.headers.get("authorization", "")
    session_cookie = request.cookies.get("__session")
    if not auth_header and not session_cookie:
        logger.debug("Anonymous request - no Authorization header, no __session cookie")
    elif not auth_header and session_cookie:
        logger.debug(
            "__session cookie present but token extraction failed - treating as anon"
        )
    elif auth_header:
        logger.debug("Auth header present but token extract failed - treating as anon")


def _usage_status(
    *,
    allowed: bool,
    remaining: int,
    limit: int,
    is_authenticated: bool,
    is_pro: bool = False,
    tracking_id: str | None = None,
) -> UsageStatus:
    return UsageStatus(
        allowed=allowed,
        remaining=remaining,
        limit=limit,
        is_authenticated=is_authenticated,
        is_pro=is_pro,
        tracking_id=tracking_id,
    )


def _unlimited_pro_usage(user_id: str) -> UsageStatus:
    return _usage_status(
        allowed=True,
        remaining=-1,
        limit=-1,
        is_authenticated=True,
        is_pro=True,
        tracking_id=user_id,
    )


async def _resolve_authenticated_pro_status(
    user_id: str,
    jwt_tier_hint: str | None,
    redis_client: redis.Redis | None,
) -> bool:
    if redis_client is not None and await has_active_grace(user_id, redis_client):
        logger.info(
            f"Checkout grace period active for user {user_id} - allowing unlimited access"
        )
        return True

    tier_resolution = await get_cached_user_tier(user_id, redis_client)
    if tier_resolution.status == "confirmed_pro":
        logger.info(f"Pro tier confirmed via Clerk for user {user_id}")
        return True

    if tier_resolution.status == "transient_unavailable" and jwt_tier_hint == "pro":
        logger.info(
            "Using JWT Pro hint for user %s because Clerk tier confirmation is temporarily unavailable",
            user_id,
        )
        return True

    if tier_resolution.status == "confirmed_non_pro" and jwt_tier_hint == "pro":
        logger.info(
            "Ignoring stale JWT Pro hint for user %s because Clerk tier is explicitly %s",
            user_id,
            tier_resolution.tier or TIER_CACHE_SENTINEL_NON_PRO,
        )
    if tier_resolution.status == "explicit_negative" and jwt_tier_hint == "pro":
        logger.info(
            "Ignoring JWT Pro hint for user %s because Clerk returned an explicit negative tier result",
            user_id,
        )
    return False


@dataclass(frozen=True)
class _UsageCounters:
    """The Redis counters a metered request is checked and charged against."""

    keys: tuple[str, ...]
    limit: int
    is_authenticated: bool
    tracking_id: str

    def usage_status(self, count: int, *, allowed: bool) -> UsageStatus:
        return _usage_status(
            allowed=allowed,
            remaining=max(0, self.limit - count),
            limit=self.limit,
            is_authenticated=self.is_authenticated,
            tracking_id=self.tracking_id,
        )


def _usage_counters(request: Request, caller: SignedInCaller | None) -> _UsageCounters:
    if caller is None:
        tracking_id, _ = get_or_create_tracking_id(request)
        ip_hash = hash_ip(get_client_ip(request))
        return _UsageCounters(
            keys=(
                f"anon:{tracking_id}:usage_count",
                f"anon:ip:{ip_hash}:usage_count",
            ),
            limit=ANON_LIMIT,
            is_authenticated=False,
            tracking_id=tracking_id,
        )
    return _UsageCounters(
        keys=(f"user:{caller.user_id}:usage_count",),
        limit=FREE_USER_LIMIT,
        is_authenticated=True,
        tracking_id=caller.user_id,
    )


async def resolve_signed_in_caller(
    request: Request,
    redis_client: redis.Redis | None,
) -> SignedInCaller | None:
    """Verify the Clerk token and resolve Pro access; None means anonymous."""
    user_id, tier = await extract_user_info_from_token(request)
    _log_anonymous_auth_diagnostics(request, user_id)
    if not user_id:
        return None

    is_pro = await _resolve_authenticated_pro_status(user_id, tier, redis_client)
    return SignedInCaller(user_id=user_id, is_pro=is_pro)


async def check_usage(
    request: Request,
    redis_client: redis.Redis | None,
    caller: SignedInCaller | None,
) -> UsageStatus:
    """
    Read whether one more classification fits the caller's quota, without writing.

    The charge in reserve_usage stays authoritative for concurrent requests.
    """
    if caller is not None and caller.is_pro:
        return _unlimited_pro_usage(caller.user_id)

    if not redis_client:
        logger.warning("Redis not available, denying metered request")
        raise QuotaUnavailableError("Usage tracking is temporarily unavailable")

    counters = _usage_counters(request, caller)
    try:
        stored_counts = await redis_client.mget(counters.keys)
    except redis.RedisError as e:
        logger.error(f"Redis error checking usage: {e}")
        raise QuotaUnavailableError("Usage tracking is temporarily unavailable") from e

    count = max(int(stored or 0) for stored in stored_counts)
    return counters.usage_status(count, allowed=count < counters.limit)


async def reserve_usage(
    request: Request,
    redis_client: redis.Redis | None,
    caller: SignedInCaller | None,
) -> UsageStatus:
    """
    Atomically reserve quota for a classification request.

    Returns UsageStatus with the admission result and post-reservation quota.
    """
    if caller is not None and caller.is_pro:
        return _unlimited_pro_usage(caller.user_id)

    if not redis_client:
        logger.warning("Redis not available, denying metered request")
        raise QuotaUnavailableError("Usage tracking is temporarily unavailable")

    counters = _usage_counters(request, caller)
    try:
        pipeline = redis_client.pipeline(transaction=True)
        for key in counters.keys:
            pipeline.incr(key)
            pipeline.expire(key, USAGE_TTL)
        results = await pipeline.execute()
    except redis.RedisError as e:
        logger.error(f"Redis error reserving usage: {e}")
        raise QuotaUnavailableError("Usage tracking is temporarily unavailable") from e

    counts = [int(count) for count in results[::2]]
    count = max(counts)
    usage_status = counters.usage_status(count, allowed=count <= counters.limit)
    logger.info(
        "Usage reserved: counts=%s, remaining=%s",
        dict(zip(counters.keys, counts)),
        usage_status.remaining,
    )
    return usage_status


def add_quota_headers(response: Response, usage_status: UsageStatus) -> None:
    """Add quota information headers to response."""
    if usage_status.remaining >= 0:
        response.headers["X-RateLimit-Remaining"] = str(usage_status.remaining)
        response.headers["X-RateLimit-Limit"] = str(usage_status.limit)
