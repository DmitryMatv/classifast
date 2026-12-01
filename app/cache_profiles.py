from dataclasses import dataclass


@dataclass(frozen=True)
class CacheProfile:
    browser_cache_control: str
    cloudflare_cache_control: str


# Cloudflare keeps pages for a day: a cached page links assets by content
# hash, but origin serves the current file for any hash, so a longer TTL
# pairs old HTML with new JS after a deploy unless the deploy purges the cache.
# `public` lets Cloudflare store pages fetched with Authorization, which HTMX
# history restores send for signed-in users.
HTML_PAGE = CacheProfile(
    browser_cache_control="public, max-age=600, stale-while-revalidate=3600",
    cloudflare_cache_control="public, max-age=86400, stale-while-revalidate=86400",
)

CLASSIFICATION_RESULT = CacheProfile(
    browser_cache_control="public, max-age=86400, stale-while-revalidate=604800",
    cloudflare_cache_control=("public, max-age=604800, stale-while-revalidate=604800"),
)

# Web result fragments keep the Cloudflare TTL but expire in browsers like
# pages do. A Cloudflare purge cannot reach browser caches, so a long browser
# TTL would keep pre-purge lock cards (for example after a deploy or a
# RESULT_KEY_SECRET rotation) that a Pro browser cannot open.
CLASSIFICATION_FRAGMENT = CacheProfile(
    browser_cache_control="public, max-age=600, stale-while-revalidate=3600",
    cloudflare_cache_control=CLASSIFICATION_RESULT.cloudflare_cache_control,
)

STATIC_CODE = CacheProfile(
    browser_cache_control="public, max-age=300, stale-while-revalidate=3600",
    cloudflare_cache_control="max-age=43200, stale-while-revalidate=86400",
)

STATIC_MEDIA = CacheProfile(
    browser_cache_control="public, max-age=3600, stale-while-revalidate=86400",
    cloudflare_cache_control="max-age=604800, stale-while-revalidate=86400",
)

STATIC_TEXT = CacheProfile(
    browser_cache_control="public, max-age=600, stale-while-revalidate=3600",
    cloudflare_cache_control="max-age=7200, stale-while-revalidate=86400",
)

NO_STORE = CacheProfile(
    browser_cache_control="no-store, max-age=0",
    cloudflare_cache_control="no-store",
)


def build_cache_headers(profile: CacheProfile) -> dict[str, str]:
    """Build the shared cache header set for a response profile."""
    return {
        "Cache-Control": profile.browser_cache_control,
        "Cloudflare-CDN-Cache-Control": profile.cloudflare_cache_control,
    }


def add_vary(headers: dict[str, str], value: str) -> None:
    """Merge a Vary token into an existing header value."""
    existing = headers.get("Vary", "")
    tokens = {part.strip().lower() for part in existing.split(",") if part.strip()}
    if value.lower() in tokens:
        return
    headers["Vary"] = f"{existing}, {value}" if existing else value
