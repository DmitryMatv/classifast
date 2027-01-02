import asyncio
import inspect
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, quote_from_bytes, urlencode, urlparse, urlunparse
from xml.sax.saxutils import escape as xml_escape

import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from qdrant_client import QdrantClient
from starlette.datastructures import URL, MutableHeaders, QueryParams
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import api, payments, web
from .blog_store import build_blog_canonical_url, list_blog_posts
from .cache_profiles import (
    STATIC_CODE,
    STATIC_MEDIA,
    STATIC_TEXT,
    CacheProfile,
    build_cache_headers,
)
from .classification_executor import ClassificationExecutor
from .classification_service import ClassificationService
from .classifier_page_delivery import RESULT_LOCK_ENABLED, BaseExampleCache
from .dependencies import close_clerk_http_client
from .embedder import AUTO_PROVIDER, OpenRouterEmbedder
from .hs_chapter_data import (
    build_hs_chapters_canonical_url,
    list_hs_chapter_codes,
)
from .qdrant_connection import create_qdrant_client, resolve_qdrant_url
from .qdrant_schema import (
    QdrantSchemaValidationError,
    validate_configured_collections,
)
from .query_enhancer import QueryEnhancer
from .reranker import OpenRouterReranker
from .result_seal import require_result_key_secret
from .usage_tracker import (
    REDIS_HOST,
    REDIS_PASSWORD,
    REDIS_PORT,
    REDIS_USERNAME,
)

BASE_DIR = Path(__file__).parent.parent


# Configure logging with Dozzle-friendly JSON formatter
class JsonFormatter(logging.Formatter):
    def format(self, record) -> str:
        log = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname.lower(),
            "msg": record.getMessage(),
            "logger": record.name,
        }
        if record.exc_info:
            log["error"] = self.formatException(record.exc_info)
        return json.dumps(log)


handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
logger = logging.getLogger(__name__)


@dataclass
class StartupClients:
    embed_client: OpenRouterEmbedder | None = None
    qdrant_client: QdrantClient | None = None
    collection_quantization_cache: dict[str, bool] = field(default_factory=dict)
    redis_client: redis.Redis | None = None
    reranker: OpenRouterReranker | None = None
    query_enhancer: QueryEnhancer | None = None


def initialize_embed_client() -> OpenRouterEmbedder | None:
    """Initialize the OpenRouter embedding client if credentials are present."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        logger.error("Error: OPENROUTER_API_KEY not found in environment variables.")
        return None

    try:
        provider = (
            os.getenv("OPENROUTER_EMBEDDING_PROVIDER", "").strip().lower()
            or AUTO_PROVIDER
        )
        timeout_seconds = float(os.getenv("OPENROUTER_EMBEDDING_TIMEOUT_SECONDS", "20"))
        if timeout_seconds <= 0:
            raise ValueError(
                "OPENROUTER_EMBEDDING_TIMEOUT_SECONDS must be greater than zero"
            )
        embed_client = OpenRouterEmbedder(
            api_key=api_key, provider=provider, timeout_seconds=timeout_seconds
        )
        logger.info(
            "OpenRouter embedding client initialized successfully with provider=%s timeout=%.1fs.",
            provider,
            timeout_seconds,
        )
        return embed_client
    except Exception as e:
        logger.error("Error initializing OpenRouter embedding client: %s", e)
        return None


def _close_qdrant_client_after_startup_failure(client: QdrantClient) -> None:
    """Close Qdrant without allowing cleanup to hide a startup failure."""
    try:
        client.close()
    except Exception:
        logger.exception("Error closing Qdrant client after startup failure.")


def initialize_qdrant_client() -> tuple[QdrantClient, dict[str, bool]]:
    """Initialize Qdrant and validate configured collections without mutation."""
    qdrant_client: QdrantClient | None = None
    try:
        logger.info("Connecting to Qdrant at %s...", resolve_qdrant_url())
        qdrant_client = create_qdrant_client(timeout=30)
        collection_quantization_cache = validate_configured_collections(qdrant_client)
        logger.info(
            "Qdrant schema validation succeeded for %d configured collections.",
            len(collection_quantization_cache),
        )
        return qdrant_client, collection_quantization_cache
    except QdrantSchemaValidationError as exc:
        for issue in exc.issues:
            logger.error("Qdrant contract violation: %s", issue)
        if qdrant_client is not None:
            _close_qdrant_client_after_startup_failure(qdrant_client)
        raise RuntimeError(
            "Failed to initialize Qdrant client: invalid schema"
        ) from exc
    except Exception as e:
        if qdrant_client is not None:
            _close_qdrant_client_after_startup_failure(qdrant_client)
        logger.error("Error initializing Qdrant client: %s", e)
        raise RuntimeError(f"Failed to initialize Qdrant client: {e}") from e


async def initialize_redis_client() -> redis.Redis | None:
    """Initialize Redis for usage tracking when available."""
    redis_client = None
    try:
        logger.info("Connecting to Redis at %s:%d...", REDIS_HOST, REDIS_PORT)
        redis_client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            password=REDIS_PASSWORD or None,
            username=REDIS_USERNAME if REDIS_PASSWORD else None,
            decode_responses=True,
            socket_timeout=5,
            socket_connect_timeout=5,
        )
        ping_result = redis_client.ping()
        if inspect.isawaitable(ping_result):
            await ping_result
        logger.info("Redis client initialized successfully.")
        return redis_client
    except asyncio.CancelledError:
        if redis_client:
            try:
                await redis_client.aclose()
            except Exception:
                logger.exception(
                    "Error closing Redis client after startup cancellation."
                )
        raise
    except Exception as e:
        logger.warning("Redis not available, usage tracking disabled: %s", e)
        if redis_client:
            try:
                await redis_client.aclose()
            except Exception:
                pass
        return None


def initialize_openrouter_reranker() -> OpenRouterReranker | None:
    """Initialize OpenRouter reranking when an API key is present."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        logger.warning("OPENROUTER_API_KEY not found - reranking disabled")
        return None

    try:
        model_name = (
            os.getenv("OPENROUTER_RERANK_MODEL", "").strip() or "voyageai/rerank-3-lite"
        )
        timeout_seconds = float(os.getenv("OPENROUTER_RERANK_TIMEOUT_SECONDS", "30"))
        if timeout_seconds <= 0:
            raise ValueError(
                "OPENROUTER_RERANK_TIMEOUT_SECONDS must be greater than zero"
            )
        reranker = OpenRouterReranker(
            api_key=api_key,
            model_name=model_name,
            timeout_seconds=timeout_seconds,
        )
        logger.info(
            "OpenRouter reranker initialized successfully with model=%s provider=openrouter.",
            model_name,
        )
        return reranker
    except Exception as e:
        logger.error("Error initializing OpenRouter reranker: %s", e)
        return None


async def initialize_startup_clients() -> StartupClients:
    """Initialize all startup clients using the existing fatal/non-fatal semantics."""
    clients = StartupClients()
    try:
        clients.embed_client = initialize_embed_client()
        (
            clients.qdrant_client,
            clients.collection_quantization_cache,
        ) = initialize_qdrant_client()
        clients.redis_client = await initialize_redis_client()
        clients.reranker = initialize_openrouter_reranker()
        api_key = os.getenv("OPENROUTER_API_KEY")
        if api_key:
            try:
                clients.query_enhancer = QueryEnhancer(api_key)
            except Exception as exc:
                logger.error("Error initializing query enhancer: %s", exc)
        return clients
    except BaseException:
        await close_startup_clients(clients)
        raise


def assign_startup_clients(
    app: FastAPI,
    clients: StartupClients,
    classification_executor: ClassificationExecutor,
) -> None:
    """Store initialized clients and caches on FastAPI app state."""
    app.state.embed_client = clients.embed_client
    app.state.reranker = clients.reranker
    app.state.qdrant_client = clients.qdrant_client
    app.state.collection_quantization_cache = clients.collection_quantization_cache
    app.state.redis_client = clients.redis_client
    app.state.classification_service = ClassificationService(
        embed_client=clients.embed_client,
        qdrant_client=clients.qdrant_client,
        quantization_cache=clients.collection_quantization_cache,
        reranker=clients.reranker,
        executor=classification_executor,
        enhancer=clients.query_enhancer,
    )
    app.state.base_example_cache = BaseExampleCache()


async def close_startup_clients(clients: StartupClients) -> None:
    """Close startup clients that expose shutdown hooks."""
    if clients.query_enhancer:
        try:
            await clients.query_enhancer.close()
        except Exception as exc:
            logger.error("Error closing query enhancer: %s", exc)
    if clients.embed_client:
        try:
            clients.embed_client.close()
            logger.info("OpenRouter embedding client closed.")
        except Exception as e:
            logger.error("Error closing OpenRouter embedding client: %s", e)
    if clients.reranker:
        try:
            clients.reranker.close()
            logger.info("OpenRouter reranker closed.")
        except Exception as e:
            logger.error("Error closing OpenRouter reranker: %s", e)
    if clients.qdrant_client:
        try:
            clients.qdrant_client.close()
            logger.info("Qdrant client closed.")
        except Exception as e:
            logger.error("Error closing Qdrant client: %s", e)
    if clients.redis_client:
        try:
            await clients.redis_client.aclose()
            logger.info("Redis client closed.")
        except Exception as e:
            logger.error("Error closing Redis client: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("FastAPI application startup...")
    if RESULT_LOCK_ENABLED:
        require_result_key_secret()
    classification_executor = ClassificationExecutor()
    clients: StartupClients | None = None
    try:
        clients = await initialize_startup_clients()
        assign_startup_clients(app, clients, classification_executor)
        yield
    finally:
        logger.info("FastAPI application shutdown...")
        try:
            await classification_executor.close()
        finally:
            try:
                if clients is not None:
                    await close_startup_clients(clients)
            finally:
                try:
                    await close_clerk_http_client()
                except Exception as exc:
                    logger.error("Error closing Clerk HTTP client: %s", exc)


app = FastAPI(lifespan=lifespan)


# Gzip excludes sitemap.xml and robots.txt because Googlebot may not handle
# gzipped sitemaps properly.
GZIP_EXCLUDED_PATHS = frozenset({"/sitemap.xml", "/robots.txt"})


class GZipMiddlewareExcludingSitemap(GZipMiddleware):
    def __init__(
        self, app: ASGIApp, minimum_size: int = 500, compresslevel: int = 6
    ) -> None:
        super().__init__(app, minimum_size, compresslevel)
        self.exclude_paths = GZIP_EXCLUDED_PATHS

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope.get("path") in self.exclude_paths:
            await self.app(scope, receive, send)
        else:
            await super().__call__(scope, receive, send)


SPAM_SIGNATURES = (
    "cfRLUnblockHandlers",
    "UnblockHandlers",
    "copyOriginalId",
)

ATTACK_PATTERNS = re.compile(
    r"(?:%25){3,}"  # Triple+ encoded % signs
    r"|"
    r"(\d{2,4})\1{15,}"  # 15+ repetitions of a 2-4 digit pattern
    r"|"
    r"\d{50,}"  # 50+ consecutive digits
    r"|"
    r"%3c%3c|%3e%3e"  # HTML injection attempts
    r"|"
    r"(?<![a-zA-Z0-9])[0-9A-Fa-f]{64,}(?![a-zA-Z0-9])",  # 64+ hex chars at word boundaries
    re.IGNORECASE,
)

QUERY_WHITESPACE_RE = re.compile(r"\s+")
QUERY_COMPONENT_EXTRA_SAFE_CHARS = "()*,:"

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    "X-XSS-Protection": "0",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
    "Content-Security-Policy": (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://www.googletagmanager.com https://www.google-analytics.com https://static.cloudflareinsights.com https://*.clerk.com https://clerk.classifast.com https://accounts.google.com https://challenges.cloudflare.com; "
        "script-src-elem 'self' 'unsafe-inline' https://www.googletagmanager.com https://www.google-analytics.com https://static.cloudflareinsights.com https://*.clerk.com https://clerk.classifast.com https://accounts.google.com https://challenges.cloudflare.com; "
        "worker-src 'self' blob:; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "style-src-elem 'self' 'unsafe-inline' https://fonts.googleapis.com https://accounts.google.com/gsi/style; "
        "img-src 'self' data: https: https://*.googleapis.com https://*.gstatic.com https://*.clerk.com https://clerk.classifast.com; "
        "font-src 'self' https://fonts.gstatic.com https://*.googleapis.com https://*.gstatic.com; "
        "connect-src 'self' https: https://*.clerk.com https://accounts.google.com https://accounts.google.com/gsi/ https://*.googleapis.com https://challenges.cloudflare.com; "
        "frame-src 'self' https://accounts.google.com https://challenges.cloudflare.com; "
        "base-uri 'self'; "
        "form-action 'self'; "
        "manifest-src 'self'; "
        "object-src 'none'; "
        "frame-ancestors 'none'; "
        "upgrade-insecure-requests;"
    ),
}


def _normalize_query_value(value: str) -> str:
    return QUERY_WHITESPACE_RE.sub(" ", value).strip()


def _normalize_query_items(
    query_items: list[tuple[str, str]],
) -> tuple[list[tuple[str, str]], bool]:
    normalized_items = []
    needs_redirect = False

    for key, value in query_items:
        normalized = _normalize_query_value(value)
        normalized_items.append((key, normalized))
        if normalized != value:
            needs_redirect = True

    return normalized_items, needs_redirect


def _quote_query_component(
    s: str | bytes,
    safe: str | bytes,
    encoding: str | None = None,
    errors: str | None = None,
) -> str:
    if isinstance(s, bytes):
        safe_bytes = safe if isinstance(safe, bytes) else safe.encode("ascii")
        return quote_from_bytes(
            s, safe=QUERY_COMPONENT_EXTRA_SAFE_CHARS.encode("ascii") + safe_bytes
        )

    safe_str = safe.decode("ascii") if isinstance(safe, bytes) else safe
    return quote(
        s,
        safe=QUERY_COMPONENT_EXTRA_SAFE_CHARS + safe_str,
        encoding=encoding,
        errors=errors,
    )


def _build_canonical_query(normalized_items: list[tuple[str, str]]) -> str:
    return urlencode(
        normalized_items,
        doseq=True,
        quote_via=_quote_query_component,
    )


def _build_canonical_url(request_url: str, canonical_query: str) -> str:
    parsed = urlparse(request_url)
    return urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            parsed.params,
            canonical_query,
            parsed.fragment,
        )
    )


def _rejected_url_response() -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={
            "detail": "Request rejected due to suspicious URL encoding patterns",
            "error": "INVALID_ENCODING",
        },
    )


def _policy_response(url: URL, query_params: QueryParams) -> Response | None:
    """Return the response that replaces this request, or None to route it."""
    normalized_items, needs_redirect = _normalize_query_items(
        list(query_params.multi_items())
    )
    if needs_redirect:
        canonical_query = _build_canonical_query(normalized_items)
        canonical_url = _build_canonical_url(str(url), canonical_query)
        logger.info("Redirecting to normalized URL for path: %s", url.path)
        return Response(status_code=308, headers={"Location": canonical_url})

    # Count the raw URL once so oversized keys and encoded query text are
    # bounded without double-counting decoded values.
    length_checked_content = (url.path or "") + (url.query or "")
    if len(length_checked_content) > 4000:
        logger.warning(
            "Suspicious URL encoding detected: %s...",
            length_checked_content[:100],
        )
        return _rejected_url_response()

    pattern_checked_content = " ".join(
        [
            url.path or "",
            url.query or "",
            *(value for _, value in query_params.multi_items()),
        ]
    )
    if ATTACK_PATTERNS.search(pattern_checked_content):
        logger.warning(
            "Suspicious pattern detected: %s...", pattern_checked_content[:100]
        )
        return _rejected_url_response()

    for signature in SPAM_SIGNATURES:
        if signature in pattern_checked_content:
            logger.warning("Known spam signature detected: %s...", signature)
            return _rejected_url_response()

    return None


def _dedupe_vary(headers: MutableHeaders) -> None:
    """GZip appends Accept-Encoding to the Vary that cache profiles already set.

    Reads every Vary field, because the assignment below replaces all of them.
    """
    fields = headers.getlist("vary")
    if not fields:
        return
    tokens: dict[str, str] = {}
    for token in (part.strip() for value in fields for part in value.split(",")):
        if token:
            tokens.setdefault(token.lower(), token)
    headers["vary"] = ", ".join(tokens.values())


class RequestPolicyMiddleware:
    """Redirect or reject non-canonical URLs, then stamp response headers.

    Every response gets the security headers. Only routed responses get
    X-Process-Time.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        policy_response = _policy_response(
            URL(scope=scope), QueryParams(scope["query_string"])
        )
        if policy_response is not None:
            policy_response.headers.update(SECURITY_HEADERS)
            await policy_response(scope, receive, send)
            return

        start_time = time.perf_counter()

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Process-Time"] = str(time.perf_counter() - start_time)
                headers.update(SECURITY_HEADERS)
                _dedupe_vary(headers)
            await send(message)

        await self.app(scope, receive, send_with_headers)


app.add_middleware(GZipMiddlewareExcludingSitemap, minimum_size=1000)
app.add_middleware(RequestPolicyMiddleware)


# Mount static files with cache-profile-based browser and Cloudflare TTLs.
def get_static_cache_profile(path: str) -> CacheProfile:
    """Map a static asset path to the cache profile used for the response."""
    normalized_path = path.lower()
    if normalized_path.endswith(
        (".png", ".jpg", ".gif", ".svg", ".ico", ".pdf", ".zip", ".xlsx")
    ):
        return STATIC_MEDIA
    if normalized_path.endswith((".css", ".js")):
        return STATIC_CODE
    return STATIC_TEXT


class CachedStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if isinstance(response, Response):
            response.headers.update(build_cache_headers(get_static_cache_profile(path)))

            # Let CF handle compression and vary cache by encoding
            response.headers["Vary"] = "Accept-Encoding"
            # CF-specific: tag for cache purging via API
            response.headers["Cache-Tag"] = "static-files"
        return response


app.mount(
    "/static", CachedStaticFiles(directory=BASE_DIR / "app" / "static"), name="static"
)


# Root-level static files (browsers/crawlers expect these at root).
def static_file_response(
    path: str, cache_profile: CacheProfile = STATIC_TEXT
) -> FileResponse:
    """Serve a static file with Cloudflare-optimized cache headers."""
    file_path = BASE_DIR / "app" / "static" / path
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    response = FileResponse(file_path)
    response.headers.update(build_cache_headers(cache_profile))
    response.headers["Cache-Tag"] = "static-files"
    return response


@app.get("/favicon.ico", response_class=FileResponse, include_in_schema=False)
async def favicon():
    return static_file_response("images/favicon.ico", cache_profile=STATIC_MEDIA)


@app.get("/robots.txt", response_class=FileResponse)
async def robots_txt():
    return static_file_response("robots.txt", cache_profile=STATIC_TEXT)


DYNAMIC_SITEMAP_URLS = (
    "https://classifast.com/hs-tariff-code-ebay/",
    "https://classifast.com/etim-for-electrical-wholesale/",
    "https://classifast.com/commodity-codes/",
    "https://classifast.com/hs-code-checker/",
    "https://classifast.com/hs-chapters/",
    "https://classifast.com/naics-code-api/",
    "https://classifast.com/product-classification-api/",
)


def build_sitemap_xml() -> str:
    """Return sitemap.xml with dynamic standalone, chapter, and blog URLs appended."""
    sitemap_path = BASE_DIR / "app" / "static" / "sitemap.xml"
    if not sitemap_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    base_xml = sitemap_path.read_text(encoding="utf-8")
    urls: list[str] = list(DYNAMIC_SITEMAP_URLS)
    urls.extend(
        build_hs_chapters_canonical_url(code) for code in list_hs_chapter_codes()
    )
    posts = list_blog_posts()
    if posts:
        urls.extend(
            [build_blog_canonical_url()]
            + [build_blog_canonical_url(post.slug) for post in posts]
        )
    entries = [
        f"    <url>\n"
        f"        <loc>{xml_escape(url)}</loc>\n"
        f"        <priority>0.8</priority>\n"
        f"    </url>"
        for url in urls
        if f"<loc>{url}</loc>" not in base_xml
    ]
    if not entries or "</urlset>" not in base_xml:
        return base_xml
    return base_xml.replace("</urlset>", "\n".join(entries) + "\n</urlset>", 1)


@app.get("/sitemap.xml")
@app.head("/sitemap.xml")
async def sitemap_xml(request: Request):
    headers = {
        **build_cache_headers(STATIC_TEXT),
        "Cache-Tag": "static-files",
    }
    if request.method == "HEAD":
        return Response(media_type="application/xml; charset=utf-8", headers=headers)
    return Response(
        content=build_sitemap_xml(),
        media_type="application/xml; charset=utf-8",
        headers=headers,
    )


@app.get(
    "/1011b17ff29cc2a17ffe25d0c32e049c.txt",
    response_class=FileResponse,
    include_in_schema=False,
)
async def indexnow_key():
    return static_file_response(
        "1011b17ff29cc2a17ffe25d0c32e049c.txt", cache_profile=STATIC_TEXT
    )


# Healthcheck
@app.get("/health")
async def health_check(request: Request):
    """
    Health check endpoint for Docker/Kubernetes.
    Returns generic status to avoid information disclosure.
    """
    embed_client = getattr(request.app.state, "embed_client", None)
    qdrant_client = getattr(request.app.state, "qdrant_client", None)

    if not embed_client or not qdrant_client:
        raise HTTPException(
            status_code=503,
            detail="Service Unavailable",
        )

    try:
        await asyncio.wait_for(
            asyncio.to_thread(qdrant_client.get_collections), timeout=5
        )
        return {"status": "healthy"}
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Service Unavailable",
        )


# Include routers
app.include_router(api.router, prefix="/api/v1/rapid", tags=["rapidapi"])
app.include_router(payments.router, prefix="/api", tags=["payments"])
app.include_router(web.router)
