import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx
from fastapi.templating import Jinja2Templates
from jwt.jwks_client import PyJWKClient
from markupsafe import Markup, escape

from .blog_store import has_blog_posts
from .og_image import build_og_image_url

# Line markers used by the ISIC and NACE explanatory notes, by nesting level.
DEFINITION_BULLET_LEVELS = {"-": 1, "*": 2, "•": 2, "◦": 3}
# ISIC marks some sub-items with a repeated marker ("- - item", "** item").
_DEFINITION_BULLET_LINE = re.compile(r"^\s*([-*•◦])((?:\s*[-*•◦])*)\s+(.+)$")
_DEFINITION_MARKER = re.compile(r"[-*•◦]")
# Eurostat's CN self-texts spell "at least" as ">=" or "=>", and the Inter
# font draws "=>" as an arrow that reads as "implies".
_COMPARISON_SYMBOLS = {">=": "≥", "=>": "≥", "<=": "≤"}
_COMPARISON_OPERATOR = re.compile("|".join(map(re.escape, _COMPARISON_SYMBOLS)))


def format_comparisons(text: object) -> str:
    """Show ASCII comparison operators as the symbols ≥ and ≤."""
    return _COMPARISON_OPERATOR.sub(
        lambda match: _COMPARISON_SYMBOLS[match.group()], str(text or "")
    )


def format_definition(definition: object) -> Markup:
    """Render a definition's lines as paragraphs and its bullet lines as nested lists."""
    html: list[str] = []
    # Marker level of each open <ul>, outermost first. Rendered depth is its
    # length, so a list whose parent levels are absent still nests only once.
    open_list_levels: list[int] = []
    # The last block's <p> or <li> stays unclosed in html[-1], so a wrapped
    # continuation line can still be appended to it.
    paragraph_open = False

    def close_paragraph() -> None:
        nonlocal paragraph_open
        if paragraph_open:
            html.append("</p>")
            paragraph_open = False

    def close_lists_deeper_than(level: int) -> None:
        while open_list_levels and open_list_levels[-1] > level:
            html.append("</li></ul>")
            open_list_levels.pop()

    for line in str(definition or "").splitlines():
        text = line.strip()
        if not text:
            continue
        bullet = _DEFINITION_BULLET_LINE.match(line)
        if bullet is None:
            # ISIC Rev. 5 and NAICS hard-wrap long sentences and items.
            if text[0].islower() and (paragraph_open or open_list_levels):
                html[-1] += f" {escape(text)}"
                continue
            close_paragraph()
            close_lists_deeper_than(0)
            html.append(f"<p>{escape(text)}")
            paragraph_open = True
            continue

        close_paragraph()
        marker, repeated_markers, item = bullet.groups()
        level = DEFINITION_BULLET_LEVELS[marker] + len(
            _DEFINITION_MARKER.findall(repeated_markers)
        )
        close_lists_deeper_than(level)
        if open_list_levels and open_list_levels[-1] == level:
            html.append("</li>")
        else:
            html.append("<ul>")
            open_list_levels.append(level)
        html.append(f"<li>{escape(item.strip())}")

    close_paragraph()
    close_lists_deeper_than(0)
    return Markup("".join(html))


def group_original_id_tokens(original_id: object) -> list[dict[str, object]]:
    """Mark letter-prefix boundaries and right-aligned pair gaps in digit runs."""
    if original_id is None:
        return []

    id_str = str(original_id)
    tokens: list[dict[str, object]] = [
        {"char": char, "gap_after": False} for char in id_str
    ]

    for index in range(len(id_str) - 1):
        if id_str[index].isalpha() and id_str[index + 1].isdigit():
            tokens[index]["gap_after"] = True

    digit_run_start: int | None = None

    for index in range(len(id_str) + 1):
        if index < len(id_str) and id_str[index].isdigit():
            if digit_run_start is None:
                digit_run_start = index
            continue

        if digit_run_start is None:
            continue

        run_length = index - digit_run_start
        first_group_size = 1 if run_length % 2 else 2
        gap_index = digit_run_start + first_group_size - 1
        while gap_index < index - 1:
            tokens[gap_index]["gap_after"] = True
            gap_index += 2
        digit_run_start = None

    return tokens


def is_hierarchy_path_definition(definition: object, hierarchy: object) -> bool:
    """Return True when definition is a ' > '-joined path of titles from hierarchy."""
    text = str(definition or "").strip()
    if not text or not isinstance(hierarchy, (list, tuple)):
        return False

    titles = {
        str(step.get("title", "")).strip()
        for step in hierarchy
        if isinstance(step, dict)
    }
    titles.discard("")
    if not titles:
        return False

    segments = [segment.strip() for segment in text.split(" > ")]
    return all(segment in titles for segment in segments)


def build_code_detail_url(
    base_url: object,
    original_id: object,
    classifier_type: object = "",
    *,
    append_code_to_url: bool = True,
    code_url_suffix: object = "",
) -> str:
    """Build the external reference URL for a classification code."""
    normalized_base_url = str(base_url or "")
    if not normalized_base_url.strip():
        return ""

    code = str(original_id or "")
    if not code:
        return ""

    if str(classifier_type or "").strip().upper() == "NACE":
        code = code.replace(".", "")

    suffix = str(code_url_suffix or "")
    if append_code_to_url:
        return f"{normalized_base_url}{code}{suffix}"
    return f"{normalized_base_url}{suffix}"


# Setup Jinja2 templates
APP_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=APP_DIR / "templates")
templates.env.filters["group_original_id_tokens"] = group_original_id_tokens
templates.env.filters["format_definition"] = format_definition
templates.env.filters["format_comparisons"] = format_comparisons

# Content-hash versioning for static assets. Appending ?v=<hash> to built
# js/css URLs keeps Cloudflare's cache key per deploy, so freshly deployed
# bundles are fetched instead of serving stale code against new HTML.
_STATIC_DIR = APP_DIR / "static"
_ASSET_VERSION_LENGTH = 10
_asset_version_cache: dict[str, str] = {}


def _asset_content_version(path: str) -> str | None:
    file_path = _STATIC_DIR / path.lstrip("/")
    try:
        content = file_path.read_bytes()
    except OSError:
        return None
    return hashlib.sha256(content).hexdigest()[:_ASSET_VERSION_LENGTH]


def asset_url(path: str) -> str:
    """Static URL with a content-hash version query for cache busting.

    Missing files fall back to the unversioned URL so pages still render
    before the first frontend build (e.g. in development).
    """
    version = _asset_version_cache.get(path)
    if version is None:
        version = _asset_content_version(path) or ""
        if version:
            _asset_version_cache[path] = version
    suffix = f"?v={version}" if version else ""
    return f"/static{path}{suffix}"


def asset_import_map() -> Markup:
    js_dir = _STATIC_DIR / "js"
    if js_dir.is_dir():
        imports = {
            f"/static/js/{file_path.name}": asset_url(f"/js/{file_path.name}")
            for file_path in sorted(js_dir.glob("*.js"))
        }
    else:
        imports = {}
    return Markup(
        json.dumps({"imports": imports}, separators=(",", ":")).replace("</", "<\\/")
    )


env_globals: dict[str, Any] = templates.env.globals
env_globals["asset_import_map"] = asset_import_map
env_globals["asset_url"] = asset_url
env_globals["build_code_detail_url"] = build_code_detail_url
env_globals["has_blog_posts"] = has_blog_posts
env_globals["is_hierarchy_path_definition"] = is_hierarchy_path_definition
env_globals["og_image_url"] = build_og_image_url

# Clerk Authentication Configuration
CLERK_SECRET_KEY = os.getenv("CLERK_SECRET_KEY")
CLERK_FRONTEND_API = os.getenv("CLERK_FRONTEND_API", "")
if CLERK_FRONTEND_API:
    CLERK_FRONTEND_API = (
        CLERK_FRONTEND_API.replace("https://", "").replace("http://", "").rstrip("/")
    )
CLERK_PERMITTED_ORIGINS = os.getenv("CLERK_PERMITTED_ORIGINS", "")
CLERK_API_BASE_URL = "https://api.clerk.com/v1"
CLERK_API_VERSION = "2026-08-20"

# Cached JWKS client for Clerk JWT verification
_jwks_client = None
# Shared pooled HTTP client for Clerk Backend API requests
_clerk_http_client: httpx.AsyncClient | None = None


def build_clerk_api_headers(secret_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {secret_key}",
        "Clerk-API-Version": CLERK_API_VERSION,
    }


def get_clerk_http_client() -> httpx.AsyncClient:
    """Return a shared, pooled AsyncClient for Clerk Backend API calls."""
    global _clerk_http_client
    if _clerk_http_client is None or _clerk_http_client.is_closed:
        _clerk_http_client = httpx.AsyncClient(timeout=10.0)
    return _clerk_http_client


async def close_clerk_http_client() -> None:
    """Close the shared Clerk AsyncClient during application shutdown."""
    global _clerk_http_client
    client = _clerk_http_client
    _clerk_http_client = None
    if client is not None and not client.is_closed:
        await client.aclose()


def get_jwks_client() -> PyJWKClient | None:
    global _jwks_client
    if _jwks_client is None and CLERK_FRONTEND_API:
        _jwks_client = PyJWKClient(
            f"https://{CLERK_FRONTEND_API}/.well-known/jwks.json"
        )
    return _jwks_client
