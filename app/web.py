import html
import json
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from starlette.templating import _TemplateResponse

from .blog_store import (
    build_blog_canonical_url,
    get_blog_post,
    list_blog_posts,
    resolve_blog_asset_path,
    resolve_media_asset_path,
)
from .cache_profiles import (
    HTML_PAGE,
    NO_STORE,
    STATIC_MEDIA,
    STATIC_TEXT,
    CacheProfile,
    build_cache_headers,
)
from .classification_executor import QUEUE_CAPACITY, ClassificationQueueFull
from .classifier_config import CLASSIFIER_CONFIG
from .classifier_page_delivery import (
    ETIM_WHOLESALE_DEFAULT_EXAMPLE,
    HS_EBAY_DEFAULT_EXAMPLE,
    LANDING_PAGE_EXAMPLES,
    REMOVED_CLASSIFIER_TYPES,
    RESULT_LOCK_ENABLED,
    build_classification_results_context,
    build_classifier_canonical_url,
    build_classifier_page_context,
    build_classifier_redirect_url,
    build_fragment_page_title,
    build_fragment_push_url,
    decode_search_query,
    get_classifier_or_404,
    get_default_top_k,
    get_homepage_popular_lookup_links,
    is_example_query,
    maybe_seed_classifier_page_results,
    normalize_product_description,
    render_classification_results_fragment,
    render_empty_results_fragment,
    resolve_classifier_options,
    resolve_fragment_push_url,
    should_ssr,
)
from .dependencies import templates
from .google_crawlers import is_verified_google_search_crawler_request
from .hs_chapter_data import (
    build_hs_chapters_canonical_url,
    get_hs_chapter_detail,
    get_hs_chapters_index,
    is_valid_hs_chapter_code,
)
from .hs_structure_data import get_hs_structure_payload
from .mapping_store import (
    MappingProduct,
    get_mapping_product,
    list_mapping_products,
)
from .query_enhancer import EnhancementStatus
from .rapidapi_docs_data import (
    PRODUCT_CLASSIFICATION_API_CANONICAL_URL,
    PRODUCT_CLASSIFICATION_API_OPENAPI_URL,
    RAPIDAPI_HOST_PLACEHOLDER,
    RAPIDAPI_KEY_PLACEHOLDER,
    RAPIDAPI_URL,
    build_rapidapi_markdown_docs,
    build_rapidapi_openapi_spec,
    get_rapidapi_standard_groups,
    get_rapidapi_standards_catalog,
    get_standards_response_sample,
    get_verified_unspsc_response_example,
)
from .rate_limit import lookup_rate_limit_exceeded
from .usage_tracker import (
    QuotaUnavailableError,
    UsageStatus,
    add_quota_headers,
    check_usage,
    reserve_usage,
    resolve_signed_in_caller,
)

logger = logging.getLogger(__name__)

router = APIRouter()
BASE_DIR = Path(__file__).resolve().parent.parent
QUEUE_FULL_RETRY_AFTER_SECONDS = 120


class _QuotaDenied(Exception):
    def __init__(self, status: UsageStatus) -> None:
        super().__init__("Classification quota denied")
        self.status = status


def build_page_headers(canonical_url: str) -> dict[str, str]:
    headers = build_cache_headers(HTML_PAGE)
    headers["Vary"] = "Accept-Encoding"
    headers["Content-Type"] = "text/html; charset=utf-8"
    headers["Link"] = f'<{canonical_url}>; rel="canonical"'
    headers["X-Robots-Tag"] = "index, follow"
    return headers


def build_mapping_canonical_url(slug: str | None = None) -> str:
    canonical_url = "https://classifast.com/mapping"
    if slug:
        canonical_url += f"/{quote(slug, safe='')}"
    if not canonical_url.endswith("/"):
        canonical_url += "/"
    return canonical_url


def get_sample_cache_profile(sample_path: str) -> CacheProfile:
    if sample_path.endswith(".csv"):
        return STATIC_TEXT
    return STATIC_MEDIA


def _query_suffix(request: Request) -> str:
    return f"?{request.url.query}" if request.url.query else ""


def _get_redis_client(request: Request):
    return getattr(request.app.state, "redis_client", None)


async def _prepare_quota_reservation(
    request: Request,
) -> Callable[[], Awaitable[None]] | None:
    # Crawler and Clerk checks can be slow, so they run before queue admission.
    # The returned charge runs while holding the only classification turn.
    if await is_verified_google_search_crawler_request(request):
        logger.info("Bypassing quota for verified Google search crawler")
        return None

    redis_client = _get_redis_client(request)
    caller = await resolve_signed_in_caller(request, redis_client)
    current_usage = await check_usage(request, redis_client, caller)
    if not current_usage.allowed:
        raise _QuotaDenied(current_usage)

    async def reserve_quota() -> None:
        usage_status = await reserve_usage(request, redis_client, caller)
        if not usage_status.allowed:
            raise _QuotaDenied(usage_status)

    return reserve_quota


def _render_paywall_fragment(
    request: Request,
    usage_status: UsageStatus,
    push_url: bool,
    new_url: str,
) -> _TemplateResponse:
    response = templates.TemplateResponse(
        request,
        "paywall.html",
        {
            "limit": usage_status.limit,
            "is_authenticated": usage_status.is_authenticated,
        },
    )
    response.headers.update(build_cache_headers(NO_STORE))
    if push_url:
        response.headers["HX-Push-Url"] = new_url
    add_quota_headers(response, usage_status)

    return response


def _render_status_fragment(
    message: str,
    status_code: int,
) -> HTMLResponse:
    response = HTMLResponse(
        content=(
            '<div class="bg-white border border-amber-200 rounded-lg p-6 shadow">'
            f'<p class="text-gray-700">{html.escape(message)}</p>'
            "</div>"
        ),
        status_code=status_code,
    )
    response.headers.update(build_cache_headers(NO_STORE))
    return response


def get_related_mapping_products(product: MappingProduct) -> list[MappingProduct]:
    related_products: list[MappingProduct] = []
    for slug in product.related_slugs:
        related_product = get_mapping_product(slug)
        if related_product:
            related_products.append(related_product)
    return related_products


# Serve the main homepage
@router.get("/", response_class=HTMLResponse)
@router.head("/")  # Add HEAD support
async def read_root(request: Request):
    """Serves the main homepage with Cloudflare-friendly caching."""

    # For HEAD requests, return just headers
    if request.method == "HEAD":
        return Response(headers=build_page_headers("https://classifast.com/"))

    today = datetime.now()
    response = templates.TemplateResponse(
        request,
        "index.html",
        {
            "current_year": today.year,
            "popular_lookup_links": get_homepage_popular_lookup_links(),
        },
    )

    # Cloudflare-friendly cache headers (same as classifier pages)
    response.headers.update(build_page_headers("https://classifast.com/"))

    return response


@router.get("/mapping", include_in_schema=False)
@router.head("/mapping", include_in_schema=False)
@router.get("/mappings", include_in_schema=False)
@router.head("/mappings", include_in_schema=False)
@router.get("/mappings/", include_in_schema=False)
@router.head("/mappings/", include_in_schema=False)
async def redirect_mapping_index(request: Request):
    return RedirectResponse(url=f"/mapping/{_query_suffix(request)}", status_code=301)


@router.get("/mapping/", response_class=HTMLResponse)
@router.head("/mapping/")
async def show_mapping_index(request: Request):
    canonical_url = build_mapping_canonical_url()
    if request.method == "HEAD":
        return Response(headers=build_page_headers(canonical_url))

    today = datetime.now()
    products = list_mapping_products()
    response = templates.TemplateResponse(
        request,
        "mapping_index.html",
        {
            "products": products,
            "featured_products": [product for product in products if product.featured],
            "canonical_url": canonical_url,
            "current_year": today.year,
        },
    )
    response.headers.update(build_page_headers(canonical_url))
    return response


@router.get("/mapping/{slug}", include_in_schema=False)
@router.head("/mapping/{slug}", include_in_schema=False)
@router.get("/mappings/{slug}", include_in_schema=False)
@router.head("/mappings/{slug}", include_in_schema=False)
@router.get("/mappings/{slug}/", include_in_schema=False)
@router.head("/mappings/{slug}/", include_in_schema=False)
async def redirect_mapping_product(slug: str, request: Request):
    product = get_mapping_product(slug)
    if not product:
        raise HTTPException(status_code=404, detail="Mapping product not found")
    return RedirectResponse(
        url=f"/mapping/{product.slug}/{_query_suffix(request)}", status_code=301
    )


@router.get("/mapping/{slug}/sample")
async def download_mapping_sample(slug: str):
    product = get_mapping_product(slug)
    if not product:
        raise HTTPException(status_code=404, detail="Mapping product not found")

    file_path = BASE_DIR / product.sample_file_path
    # Resolve to absolute path and verify it's within BASE_DIR
    file_path = file_path.resolve()
    if not file_path.is_relative_to(BASE_DIR):
        raise HTTPException(status_code=403, detail="Access denied")
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Sample file not found")

    response = FileResponse(file_path, filename=file_path.name)
    response.headers.update(
        build_cache_headers(get_sample_cache_profile(product.sample_file_path))
    )
    response.headers["Vary"] = "Accept-Encoding"
    return response


@router.get("/mappings/{slug}/sample", include_in_schema=False)
async def redirect_legacy_mapping_sample(slug: str):
    product = get_mapping_product(slug)
    if not product:
        raise HTTPException(status_code=404, detail="Mapping product not found")
    return RedirectResponse(url=f"/mapping/{product.slug}/sample", status_code=301)


@router.get("/mapping/{slug}/", response_class=HTMLResponse)
@router.head("/mapping/{slug}/")
async def show_mapping_product_page(request: Request, slug: str):
    product = get_mapping_product(slug)
    if not product:
        raise HTTPException(status_code=404, detail="Mapping product not found")

    canonical_url = build_mapping_canonical_url(product.slug)
    if request.method == "HEAD":
        return Response(headers=build_page_headers(canonical_url))

    today = datetime.now()
    response = templates.TemplateResponse(
        request,
        "mapping_product.html",
        {
            "product": product,
            "canonical_url": canonical_url,
            "related_products": get_related_mapping_products(product),
            "all_products": list_mapping_products(),
            "current_year": today.year,
        },
    )
    response.headers.update(build_page_headers(canonical_url))
    return response


@router.get("/blog", include_in_schema=False)
@router.head("/blog", include_in_schema=False)
async def redirect_blog_index(request: Request):
    return RedirectResponse(url=f"/blog/{_query_suffix(request)}", status_code=301)


@router.get("/blog/", response_class=HTMLResponse)
@router.head("/blog/")
async def show_blog_index(request: Request):
    canonical_url = build_blog_canonical_url()
    if request.method == "HEAD":
        return Response(headers=build_page_headers(canonical_url))

    today = datetime.now()
    posts = list_blog_posts()
    response = templates.TemplateResponse(
        request,
        "blog_index.html",
        {
            "posts": posts,
            "canonical_url": canonical_url,
            "current_year": today.year,
        },
    )
    response.headers.update(build_page_headers(canonical_url))
    return response


@router.get("/blog/assets/{asset_path:path}", include_in_schema=False)
@router.head("/blog/assets/{asset_path:path}", include_in_schema=False)
async def serve_blog_asset(asset_path: str):
    file_path = resolve_blog_asset_path(asset_path)
    if not file_path:
        raise HTTPException(status_code=404, detail="Blog asset not found")
    response = FileResponse(file_path)
    response.headers.update(build_cache_headers(STATIC_MEDIA))
    response.headers["Vary"] = "Accept-Encoding"
    response.headers["Cache-Tag"] = "static-files"
    return response


@router.get("/media/{media_path:path}", include_in_schema=False)
@router.head("/media/{media_path:path}", include_in_schema=False)
async def serve_media_asset(media_path: str):
    file_path = resolve_media_asset_path(media_path)
    if not file_path:
        raise HTTPException(status_code=404, detail="Media asset not found")
    response = FileResponse(file_path)
    response.headers.update(build_cache_headers(STATIC_MEDIA))
    response.headers["Vary"] = "Accept-Encoding"
    response.headers["Cache-Tag"] = "static-files"
    return response


@router.get("/blog/{slug}", include_in_schema=False)
@router.head("/blog/{slug}", include_in_schema=False)
async def redirect_blog_post(slug: str, request: Request):
    post = get_blog_post(slug)
    if not post:
        raise HTTPException(status_code=404, detail="Blog post not found")
    return RedirectResponse(
        url=f"/blog/{post.slug}/{_query_suffix(request)}", status_code=301
    )


@router.get("/blog/{slug}/", response_class=HTMLResponse)
@router.head("/blog/{slug}/")
async def show_blog_post_page(request: Request, slug: str):
    post = get_blog_post(slug)
    if not post:
        raise HTTPException(status_code=404, detail="Blog post not found")
    if slug != post.slug:
        return RedirectResponse(
            url=f"/blog/{post.slug}/{_query_suffix(request)}", status_code=301
        )

    canonical_url = build_blog_canonical_url(post.slug)
    if request.method == "HEAD":
        return Response(headers=build_page_headers(canonical_url))

    today = datetime.now()
    response = templates.TemplateResponse(
        request,
        "blog_post.html",
        {
            "post": post,
            "canonical_url": canonical_url,
            "current_year": today.year,
        },
    )
    response.headers.update(build_page_headers(canonical_url))
    return response


@router.get("/hs-tariff-code-ebay", include_in_schema=False)
@router.head("/hs-tariff-code-ebay", include_in_schema=False)
async def redirect_hs_ebay_page(request: Request):
    return RedirectResponse(
        url=f"/hs-tariff-code-ebay/{_query_suffix(request)}", status_code=301
    )


@router.get("/hs-tariff-code-ebay/", response_class=HTMLResponse)
@router.head("/hs-tariff-code-ebay/")
async def show_hs_ebay_page(request: Request):
    """Serves the dedicated HS tariff code finder landing page for eBay sellers."""
    canonical_url = "https://classifast.com/hs-tariff-code-ebay/"
    if request.method == "HEAD":
        return Response(headers=build_page_headers(canonical_url))

    config = CLASSIFIER_CONFIG["HS"]
    first_version = next(iter(config["versions"]))
    default_top_k = get_default_top_k("HS")
    default_ebay_example = HS_EBAY_DEFAULT_EXAMPLE
    is_verified_crawler = await is_verified_google_search_crawler_request(request)
    (
        results_data,
        default_example_prefill,
        trigger_search_on_load,
        ssr_state,
    ) = await maybe_seed_classifier_page_results(
        request,
        "HS",
        "",
        default_ebay_example,
        first_version,
        default_top_k,
        allow_query_ssr=False,
        is_verified_crawler=is_verified_crawler,
    )

    retry_crawler_later = ssr_state == "overloaded" and is_verified_crawler
    response = templates.TemplateResponse(
        request,
        "hs_ebay_page.html",
        build_classifier_page_context(
            "HS",
            config,
            default_ebay_example,
            "",
            first_version,
            first_version,
            default_top_k,
            default_top_k,
            canonical_url,
            results_data,
            default_example_prefill,
            trigger_search_on_load,
            results_loaded=ssr_state == "success",
            ssr_state=ssr_state,
        ),
        status_code=503 if retry_crawler_later else 200,
    )
    response.headers.update(build_page_headers(canonical_url))
    if ssr_state in ("failure", "overloaded", "rate_limited"):
        response.headers.update(build_cache_headers(NO_STORE))
    if ssr_state == "failure":
        response.headers["X-Robots-Tag"] = "noindex, nofollow"
    if retry_crawler_later:
        response.headers["Retry-After"] = str(QUEUE_FULL_RETRY_AFTER_SECONDS)
    return response


@router.get("/etim-for-electrical-wholesale", include_in_schema=False)
@router.head("/etim-for-electrical-wholesale", include_in_schema=False)
async def redirect_etim_wholesale_page(request: Request):
    return RedirectResponse(
        url=f"/etim-for-electrical-wholesale/{_query_suffix(request)}", status_code=301
    )


@router.get("/etim-for-electrical-wholesale/", response_class=HTMLResponse)
@router.head("/etim-for-electrical-wholesale/")
async def show_etim_wholesale_page(request: Request):
    """Serves the dedicated ETIM 10.1 landing page for electrical wholesalers."""
    canonical_url = "https://classifast.com/etim-for-electrical-wholesale/"
    if request.method == "HEAD":
        return Response(headers=build_page_headers(canonical_url))

    config = CLASSIFIER_CONFIG["ETIM"]
    first_version = next(iter(config["versions"]))
    default_top_k = get_default_top_k("ETIM")
    default_etim_example = ETIM_WHOLESALE_DEFAULT_EXAMPLE
    is_verified_crawler = await is_verified_google_search_crawler_request(request)
    (
        results_data,
        default_example_prefill,
        trigger_search_on_load,
        ssr_state,
    ) = await maybe_seed_classifier_page_results(
        request,
        "ETIM",
        "",
        default_etim_example,
        first_version,
        default_top_k,
        allow_query_ssr=False,
        is_verified_crawler=is_verified_crawler,
    )

    retry_crawler_later = ssr_state == "overloaded" and is_verified_crawler
    response = templates.TemplateResponse(
        request,
        "etim_wholesale_page.html",
        build_classifier_page_context(
            "ETIM",
            config,
            default_etim_example,
            "",
            first_version,
            first_version,
            default_top_k,
            default_top_k,
            canonical_url,
            results_data,
            default_example_prefill,
            trigger_search_on_load,
            results_loaded=ssr_state == "success",
            ssr_state=ssr_state,
        ),
        status_code=503 if retry_crawler_later else 200,
    )
    response.headers.update(build_page_headers(canonical_url))
    if ssr_state in ("failure", "overloaded", "rate_limited"):
        response.headers.update(build_cache_headers(NO_STORE))
    if ssr_state == "failure":
        response.headers["X-Robots-Tag"] = "noindex, nofollow"
    if retry_crawler_later:
        response.headers["Retry-After"] = str(QUEUE_FULL_RETRY_AFTER_SECONDS)
    return response


COMMODITY_CODE_STANDARDS = ("HS", "HTS", "CN", "UNSPSC")


@router.get("/commodity-codes", include_in_schema=False)
@router.head("/commodity-codes", include_in_schema=False)
async def redirect_commodity_codes_page(request: Request):
    return RedirectResponse(
        url=f"/commodity-codes/{_query_suffix(request)}", status_code=301
    )


@router.get("/commodity-codes/", response_class=HTMLResponse)
@router.head("/commodity-codes/")
async def show_commodity_codes_page(request: Request):
    """Serves the multi-standard Commodity Code Finder for HS, HTS, CN, and UNSPSC."""
    canonical_url = "https://classifast.com/commodity-codes/"
    if request.method == "HEAD":
        return Response(headers=build_page_headers(canonical_url))

    commodity_standards: list[dict[str, object]] = []
    for code in COMMODITY_CODE_STANDARDS:
        std_config = CLASSIFIER_CONFIG[code]
        versions = list(std_config["versions"].keys())
        commodity_standards.append(
            {
                "code": code,
                "title": std_config["title"],
                "heading": std_config["heading"],
                "example": std_config["example"],
                "versions": versions,
                "first_version": versions[0],
                "default_top_k": get_default_top_k(code),
                "fragment_url": f"/{code}/fragment",
                "page_url": f"/{code}/",
            }
        )

    config = CLASSIFIER_CONFIG["HS"]
    first_version = next(iter(config["versions"]))
    default_top_k = get_default_top_k("HS")
    default_example = config["example"]
    is_verified_crawler = await is_verified_google_search_crawler_request(request)
    (
        results_data,
        default_example_prefill,
        trigger_search_on_load,
        ssr_state,
    ) = await maybe_seed_classifier_page_results(
        request,
        "HS",
        "",
        default_example,
        first_version,
        default_top_k,
        allow_query_ssr=False,
        is_verified_crawler=is_verified_crawler,
    )

    context = build_classifier_page_context(
        "HS",
        config,
        default_example,
        "",
        first_version,
        first_version,
        default_top_k,
        default_top_k,
        canonical_url,
        results_data,
        default_example_prefill,
        trigger_search_on_load,
        results_loaded=ssr_state == "success",
        ssr_state=ssr_state,
    )
    context["commodity_standards"] = commodity_standards

    retry_crawler_later = ssr_state == "overloaded" and is_verified_crawler
    response = templates.TemplateResponse(
        request,
        "commodity_codes_page.html",
        context,
        status_code=503 if retry_crawler_later else 200,
    )
    response.headers.update(build_page_headers(canonical_url))
    if ssr_state in ("failure", "overloaded", "rate_limited"):
        response.headers.update(build_cache_headers(NO_STORE))
    if ssr_state == "failure":
        response.headers["X-Robots-Tag"] = "noindex, nofollow"
    if retry_crawler_later:
        response.headers["Retry-After"] = str(QUEUE_FULL_RETRY_AFTER_SECONDS)
    return response


@router.get("/hs-chapters", include_in_schema=False)
@router.head("/hs-chapters", include_in_schema=False)
async def redirect_hs_chapters_index(request: Request):
    return RedirectResponse(
        url=f"/hs-chapters/{_query_suffix(request)}", status_code=301
    )


@router.get("/hs-chapters/", response_class=HTMLResponse)
@router.head("/hs-chapters/")
async def show_hs_chapters_index(request: Request):
    """Serves the WCO HS 2022 Chapter Reference Index hub."""
    canonical_url = build_hs_chapters_canonical_url()
    if request.method == "HEAD":
        return Response(headers=build_page_headers(canonical_url))

    today = datetime.now()
    response = templates.TemplateResponse(
        request,
        "hs_chapters_index.html",
        {
            "canonical_url": canonical_url,
            "index_data": get_hs_chapters_index(),
            "current_year": today.year,
        },
    )
    response.headers.update(build_page_headers(canonical_url))
    return response


@router.get("/hs-chapters/chapter-{chapter_code}", include_in_schema=False)
@router.head("/hs-chapters/chapter-{chapter_code}", include_in_schema=False)
async def redirect_hs_chapter_detail(chapter_code: str, request: Request):
    if not is_valid_hs_chapter_code(chapter_code):
        raise HTTPException(status_code=404, detail="HS chapter not found")
    return RedirectResponse(
        url=f"/hs-chapters/chapter-{chapter_code}/{_query_suffix(request)}",
        status_code=301,
    )


@router.get("/hs-chapters/chapter-{chapter_code}/", response_class=HTMLResponse)
@router.head("/hs-chapters/chapter-{chapter_code}/")
async def show_hs_chapter_detail(request: Request, chapter_code: str):
    """Serves a single WCO HS 2022 or EU CN special chapter reference page."""
    detail = get_hs_chapter_detail(chapter_code)
    if detail is None:
        raise HTTPException(status_code=404, detail="HS chapter not found")

    canonical_url = build_hs_chapters_canonical_url(chapter_code)
    if request.method == "HEAD":
        return Response(headers=build_page_headers(canonical_url))

    today = datetime.now()
    response = templates.TemplateResponse(
        request,
        "hs_chapter_detail.html",
        {
            "canonical_url": canonical_url,
            "detail": detail,
            "current_year": today.year,
        },
    )
    response.headers.update(build_page_headers(canonical_url))
    return response


@router.get("/hs-code-checker", include_in_schema=False)
@router.head("/hs-code-checker", include_in_schema=False)
async def redirect_hs_code_checker_page(request: Request):
    return RedirectResponse(
        url=f"/hs-code-checker/{_query_suffix(request)}", status_code=301
    )


@router.get("/hs-code-checker/", response_class=HTMLResponse)
@router.head("/hs-code-checker/")
async def show_hs_code_checker_page(request: Request):
    """Serves the client-side HS, CN & HTS Code Structure Checker."""
    canonical_url = "https://classifast.com/hs-code-checker/"
    if request.method == "HEAD":
        return Response(headers=build_page_headers(canonical_url))

    today = datetime.now()
    response = templates.TemplateResponse(
        request,
        "hs_code_checker_page.html",
        {
            "canonical_url": canonical_url,
            "hs_structure_data": get_hs_structure_payload(),
            "current_year": today.year,
        },
    )
    response.headers.update(build_page_headers(canonical_url))
    return response


@router.get("/naics-code-api", include_in_schema=False)
@router.head("/naics-code-api", include_in_schema=False)
async def redirect_naics_code_api_page(request: Request):
    return RedirectResponse(
        url=f"/naics-code-api/{_query_suffix(request)}", status_code=301
    )


@router.get("/naics-code-api/", response_class=HTMLResponse)
@router.head("/naics-code-api/")
async def show_naics_code_api_page(request: Request):
    """Serves the RapidAPI NAICS Code Classification API documentation and request builder."""
    canonical_url = "https://classifast.com/naics-code-api/"
    if request.method == "HEAD":
        return Response(headers=build_page_headers(canonical_url))

    naics_config = CLASSIFIER_CONFIG["NAICS"]
    naics_versions = list(naics_config["versions"].keys())
    naics_first_version = naics_config["versions"][naics_versions[0]]
    standards_list = [
        {
            "key": key,
            "title": cfg["title"],
            "versions": list(cfg["versions"].keys()),
        }
        for key, cfg in CLASSIFIER_CONFIG.items()
    ]

    today = datetime.now()
    response = templates.TemplateResponse(
        request,
        "naics_api_page.html",
        {
            "canonical_url": canonical_url,
            "current_year": today.year,
            "naics_example": naics_config["example"],
            "naics_versions": naics_versions,
            "naics_base_url": naics_first_version.get("base_url", ""),
            "standards_list": standards_list,
        },
    )
    response.headers.update(build_page_headers(canonical_url))
    return response


@router.get("/product-classification-api", include_in_schema=False)
@router.head("/product-classification-api", include_in_schema=False)
async def redirect_product_classification_api_page(request: Request):
    return RedirectResponse(
        url=f"/product-classification-api/{_query_suffix(request)}", status_code=301
    )


@router.get("/product-classification-api/openapi.json")
@router.head("/product-classification-api/openapi.json")
async def serve_product_classification_api_openapi(request: Request):
    """Serves the machine-readable OpenAPI 3.1 JSON spec for the RapidAPI endpoints."""
    headers = {
        **build_cache_headers(STATIC_TEXT),
        "Vary": "Accept-Encoding",
    }
    if request.method == "HEAD":
        return Response(
            media_type="application/json; charset=utf-8",
            headers=headers,
        )
    return JSONResponse(content=build_rapidapi_openapi_spec(), headers=headers)


@router.get("/product-classification-api/", response_class=HTMLResponse)
@router.head("/product-classification-api/")
async def show_product_classification_api_page(request: Request):
    """Serves the multi-standard RapidAPI Product Classification JSON API page."""
    canonical_url = PRODUCT_CLASSIFICATION_API_CANONICAL_URL
    if request.method == "HEAD":
        return Response(headers=build_page_headers(canonical_url))

    standards_catalog = get_rapidapi_standards_catalog()
    standard_groups = get_rapidapi_standard_groups(standards_catalog)
    total_editions = sum(len(item["versions"]) for item in standards_catalog)
    unspsc_config = CLASSIFIER_CONFIG["UNSPSC"]
    default_unspsc_versions = list(unspsc_config["versions"].keys())
    default_unspsc_example = unspsc_config["example"].replace("Example:", "").strip()

    today = datetime.now()
    response = templates.TemplateResponse(
        request,
        "product_classification_api_page.html",
        {
            "canonical_url": canonical_url,
            "current_year": today.year,
            "rapidapi_url": RAPIDAPI_URL,
            "rapidapi_host_placeholder": RAPIDAPI_HOST_PLACEHOLDER,
            "rapidapi_key_placeholder": RAPIDAPI_KEY_PLACEHOLDER,
            "openapi_url": PRODUCT_CLASSIFICATION_API_OPENAPI_URL,
            "standards_catalog": standards_catalog,
            "standard_groups": standard_groups,
            "total_editions": total_editions,
            "default_unspsc_example": default_unspsc_example,
            "default_unspsc_versions": default_unspsc_versions,
            "verified_unspsc_json": json.dumps(
                get_verified_unspsc_response_example(), indent=2
            ),
            "standards_sample_json": json.dumps(
                get_standards_response_sample(), indent=2
            ),
            "markdown_docs": build_rapidapi_markdown_docs(),
            "queue_capacity": QUEUE_CAPACITY,
        },
    )
    response.headers.update(build_page_headers(canonical_url))
    return response


@router.get("/{classifier_type}", include_in_schema=False)
@router.head("/{classifier_type}", include_in_schema=False)
async def redirect_classifier_page_no_slash(classifier_type: str, request: Request):
    """
    Redirects URLs without trailing slash to versions with trailing slash for SEO consistency.
    Also redirects lowercase classifier types to uppercase.
    """
    upper_type = classifier_type.strip().upper()
    if upper_type in REMOVED_CLASSIFIER_TYPES:
        raise HTTPException(
            status_code=410,
            detail=f"Classifier '{classifier_type}' is no longer available",
        )
    if upper_type in CLASSIFIER_CONFIG:
        return RedirectResponse(
            url=f"/{upper_type}/{_query_suffix(request)}", status_code=301
        )
    raise HTTPException(status_code=404, detail=f"Type '{classifier_type}' not found")


@router.get("/{classifier_type}/", response_class=HTMLResponse)
@router.head("/{classifier_type}/")
async def show_classifier_page(
    request: Request,
    classifier_type: str,
    version: str | None = None,
    top_k: int | None = None,
):
    """
    Serves the base classifier page.
    """
    return await show_classifier_page_with_query(
        request, classifier_type, "", version, top_k
    )


@router.get("/{classifier_type}/fragment", response_class=HTMLResponse)
async def get_classification_fragment(
    request: Request,
    classifier_type: str,
    product_description: str = Query(..., alias="product_description"),
    top_k: int | None = Query(None, ge=1, le=100),
    version: str | None = Query(None),
    push_url: bool | None = Query(None),
    url_change: bool | None = Query(None),
    enhance_query: str | None = Query(None),
    unlock: str | None = Query(None),
):
    """
    GET endpoint for retrieving classification results as an HTML fragment.
    Optimized for HTMX lazy loading and caching.
    """
    normalized_description = normalize_product_description(product_description)
    enhancement_enabled = enhance_query == "1"
    unlock_requested = unlock == "1"
    upper_type, config = get_classifier_or_404(classifier_type)
    version, top_k, default_version = resolve_classifier_options(
        config,
        version,
        top_k,
        get_default_top_k(upper_type),
        allow_invalid_version=True,
    )

    logger.info(
        "WEB received GET fragment request for '%s' with version '%s'. Push URL: %s",
        upper_type,
        version,
        push_url,
    )

    push_url = resolve_fragment_push_url(push_url, url_change)
    new_url = build_fragment_push_url(
        upper_type,
        normalized_description,
        version,
        default_version,
        top_k,
        get_default_top_k(upper_type),
        enhance_query=enhancement_enabled,
    )

    if not normalized_description:
        return render_empty_results_fragment(request, normalized_description)

    unlocked = False
    try:
        if RESULT_LOCK_ENABLED:
            authorize = None
            # Pro browsers unseal the shared fragment without unlock=1, so the
            # caller decides the lookup cap even when the response stays shared.
            # Verified Google crawlers render query pages from many lookups on
            # few IPs, so the cap would index "Too many lookups" instead.
            caller = await resolve_signed_in_caller(request, _get_redis_client(request))
            is_pro = caller is not None and caller.is_pro
            if (
                not is_pro
                and not await is_verified_google_search_crawler_request(request)
                and await lookup_rate_limit_exceeded(request)
            ):
                return _render_status_fragment(
                    "Too many lookups from your network. Please try again later.",
                    status_code=429,
                )
            unlocked = (unlock_requested and is_pro) or is_example_query(
                normalized_description,
                config["example"],
                *LANDING_PAGE_EXAMPLES.get(upper_type, ()),
            )
        else:
            authorize = await _prepare_quota_reservation(request)
        outcome = await request.app.state.classification_service.classify(
            classifier_type=upper_type,
            query=normalized_description,
            version=version,
            top_k=top_k,
            enhancement_enabled=enhancement_enabled,
            authorize=authorize,
        )
    except _QuotaDenied as exc:
        return _render_paywall_fragment(request, exc.status, push_url, new_url)
    except QuotaUnavailableError as exc:
        logger.warning("Quota unavailable for '%s' fragment: %s", upper_type, exc)
        return _render_status_fragment(str(exc), status_code=503)
    except ClassificationQueueFull as exc:
        logger.warning("Classification queue full for '%s' fragment", upper_type)
        return _render_status_fragment(str(exc), status_code=503)
    except HTTPException as exc:
        exc.headers = {
            **(exc.headers or {}),
            **build_cache_headers(NO_STORE),
        }
        raise
    except Exception:
        logger.exception("Error during '%s' fragment classification", upper_type)
        raise HTTPException(
            status_code=500,
            detail="Error processing request",
            headers=build_cache_headers(NO_STORE),
        )

    results_context = build_classification_results_context(
        outcome=outcome,
        classifier_type=upper_type,
        query=normalized_description,
        unlocked=unlocked,
        share_url=new_url,
    )
    page_title = (
        build_fragment_page_title(upper_type, normalized_description)
        if push_url
        else None
    )
    response = render_classification_results_fragment(
        request, results_context, page_title, push_url, new_url
    )
    # The CDN cache key ignores Authorization, so per-caller unlock responses
    # must never be stored under any flag state.
    if (
        unlock_requested
        or results_context.get("enhancement_status") is EnhancementStatus.FAILED
    ):
        response.headers.update(build_cache_headers(NO_STORE))

    return response


@router.get("/{classifier_type}/{search_query:path}", response_class=HTMLResponse)
@router.head("/{classifier_type}/{search_query:path}")
async def show_classifier_page_with_query(
    request: Request,
    classifier_type: str,
    search_query: str = "",
    version: str | None = None,
    top_k: int | None = None,
):
    """
    Serves the specific classifier page with clean URL structure.
    Handles both base URLs like /NAICS and search URLs like /NAICS/gamedev-studio
    Also redirects lowercase classifier types to uppercase.
    """
    upper_type, config = get_classifier_or_404(classifier_type)

    normalized_search_query = search_query.rstrip("/")
    canonical_search_query = (
        f"{normalized_search_query}/" if normalized_search_query else ""
    )
    if classifier_type != upper_type or search_query != canonical_search_query:
        redirect_url = build_classifier_redirect_url(
            upper_type, search_query, request.url.query
        )
        return RedirectResponse(url=redirect_url, status_code=301)

    default_top_k = get_default_top_k(upper_type)

    decoded_search_query = decode_search_query(search_query)
    canonical_url = build_classifier_canonical_url(upper_type, decoded_search_query)

    canonical_path = unquote(urlparse(canonical_url).path)
    if request.url.path != canonical_path:
        redirect_url = build_classifier_redirect_url(
            upper_type, search_query, request.url.query
        )
        return RedirectResponse(url=redirect_url, status_code=301)

    if request.method == "HEAD":
        return Response(headers=build_page_headers(canonical_url))

    validated_version, top_k, first_version = resolve_classifier_options(
        config, version, top_k, default_top_k
    )
    raw_example = config["example"].strip()
    display_example = raw_example if raw_example else ""
    is_verified_crawler = await is_verified_google_search_crawler_request(request)
    allow_query_ssr = is_verified_crawler and should_ssr(
        decoded_search_query,
        bool(request.query_params),
        canonical_url,
    )
    (
        results_data,
        default_example_prefill,
        trigger_search_on_load,
        ssr_state,
    ) = await maybe_seed_classifier_page_results(
        request,
        upper_type,
        decoded_search_query,
        raw_example,
        validated_version,
        top_k,
        allow_query_ssr=allow_query_ssr,
        is_verified_crawler=is_verified_crawler,
    )

    retry_crawler_later = ssr_state == "overloaded" and is_verified_crawler
    response = templates.TemplateResponse(
        request,
        "classifier_page.html",
        build_classifier_page_context(
            upper_type,
            config,
            display_example,
            decoded_search_query,
            validated_version,
            first_version,
            top_k,
            default_top_k,
            canonical_url,
            results_data,
            default_example_prefill,
            trigger_search_on_load,
            results_loaded=ssr_state == "success",
            ssr_state=ssr_state,
        ),
        status_code=503 if retry_crawler_later else 200,
    )
    response.headers.update(build_page_headers(canonical_url))
    if ssr_state in ("failure", "overloaded", "rate_limited"):
        response.headers.update(build_cache_headers(NO_STORE))
    if ssr_state == "failure":
        response.headers["X-Robots-Tag"] = "noindex, nofollow"
    if retry_crawler_later:
        response.headers["Retry-After"] = str(QUEUE_FULL_RETRY_AFTER_SECONDS)

    return response
