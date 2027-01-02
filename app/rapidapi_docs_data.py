import json
from typing import Any, TypedDict

from .classification_executor import QUEUE_CAPACITY
from .classifier_config import CLASSIFIER_CONFIG
from .dependencies import build_code_detail_url

RAPIDAPI_URL = "https://rapidapi.com/DmitryMatv/api/classifast-api"
RAPIDAPI_HOST_PLACEHOLDER = "<rapidapi-host-from-classifast-api-listing>"
RAPIDAPI_KEY_PLACEHOLDER = "<your-rapidapi-key>"
PRODUCT_CLASSIFICATION_API_CANONICAL_URL = (
    "https://classifast.com/product-classification-api/"
)
PRODUCT_CLASSIFICATION_API_OPENAPI_URL = (
    "https://classifast.com/product-classification-api/openapi.json"
)

_GROUP_DEFINITIONS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "product_procurement",
        "Product & Procurement",
        ("UNSPSC", "GPC", "ETIM", "EMDN", "CPV", "NSN"),
    ),
    (
        "customs_trade",
        "Customs & Trade",
        ("HS", "HTS", "CN"),
    ),
    (
        "industry_business",
        "Industry & Business",
        ("NAICS", "ISIC", "NACE", "NIC", "UK-SIC"),
    ),
)

_STANDARD_GROUP_MAP: dict[str, tuple[str, str]] = {
    standard_key: (group_key, group_label)
    for group_key, group_label, keys in _GROUP_DEFINITIONS
    for standard_key in keys
}

_STANDARD_ORDER: dict[str, int] = {
    standard_key: index
    for index, standard_key in enumerate(
        key for _, _, keys in _GROUP_DEFINITIONS for key in keys
    )
}

_VERIFIED_UNSPSC_DEMO_ROWS: tuple[tuple[str, str, float], ...] = (
    ("43211503", "Notebook computers", 0.97),
    ("43211508", "Personal computers", 0.93),
    ("43211507", "Desktop computers", 0.91),
)


class RapidAPIStandardEntry(TypedDict):
    key: str
    title: str
    description: str
    group: str
    group_label: str
    versions: list[str]
    default_version: str
    example: str
    sandbox_url: str
    url_behavior: str
    api_guide_url: str | None


class RapidAPIStandardGroupSummary(TypedDict):
    key: str
    label: str
    standard_count: int
    edition_count: int


def _describe_url_behavior(standard_key: str) -> str:
    config = CLASSIFIER_CONFIG[standard_key]
    version_configs = list(config["versions"].values())
    base_urls = [str(v.get("base_url", "")).strip() for v in version_configs]
    if not any(base_urls):
        return "null (no external reference URL configured)"
    if all(v.get("append_code_to_url", True) is False for v in version_configs):
        return "Fixed official viewer root URL (code not appended)"
    if standard_key == "NACE":
        return "Appends dotless code (for example 45.11 -> 4511)"
    suffixes = [
        str(v.get("code_url_suffix", "")).strip()
        for v in version_configs
        if str(v.get("code_url_suffix", "")).strip()
    ]
    if suffixes:
        return f"Appends matched code + {suffixes[0]}"
    return "Appends matched code to official reference URL"


def get_rapidapi_standards_catalog() -> list[RapidAPIStandardEntry]:
    """Return structured metadata for all configured RapidAPI classification standards."""
    ordered_keys = sorted(
        CLASSIFIER_CONFIG.keys(),
        key=lambda key: (_STANDARD_ORDER.get(key, 999), key),
    )
    entries: list[RapidAPIStandardEntry] = []
    for key in ordered_keys:
        config = CLASSIFIER_CONFIG[key]
        versions = list(config["versions"].keys())
        group_key, group_label = _STANDARD_GROUP_MAP.get(key, ("other", "Other"))
        entries.append(
            RapidAPIStandardEntry(
                key=key,
                title=config["title"],
                description=config["description"],
                group=group_key,
                group_label=group_label,
                versions=versions,
                default_version=versions[0],
                example=config["example"].replace("Example:", "").strip(),
                sandbox_url=f"/{key}/",
                url_behavior=_describe_url_behavior(key),
                api_guide_url="/naics-code-api/" if key == "NAICS" else None,
            )
        )
    return entries


def get_rapidapi_standard_groups(
    catalog: list[RapidAPIStandardEntry],
) -> list[RapidAPIStandardGroupSummary]:
    """Summarize standard and edition counts per developer category."""
    summaries: list[RapidAPIStandardGroupSummary] = []
    for group_key, group_label, _ in _GROUP_DEFINITIONS:
        members = [item for item in catalog if item["group"] == group_key]
        summaries.append(
            RapidAPIStandardGroupSummary(
                key=group_key,
                label=group_label,
                standard_count=len(members),
                edition_count=sum(len(item["versions"]) for item in members),
            )
        )
    return summaries


def get_verified_unspsc_response_example() -> dict[str, Any]:
    """Return the verified homepage UNSPSC demo output in RapidAPIResponse shape."""
    unspsc_config = CLASSIFIER_CONFIG["UNSPSC"]
    default_version = next(iter(unspsc_config["versions"]))
    version_cfg = unspsc_config["versions"][default_version]
    base_url = version_cfg.get("base_url", "")
    append_code = version_cfg.get("append_code_to_url", True)
    suffix = version_cfg.get("code_url_suffix", "")

    return {
        "query": "MacBook Air (13-inch, M3, 2024)",
        "standard": "unspsc",
        "version": default_version,
        "results": [
            {
                "code": code,
                "name": name,
                "score": score,
                "url": build_code_detail_url(
                    base_url,
                    code,
                    "UNSPSC",
                    append_code_to_url=append_code,
                    code_url_suffix=suffix,
                )
                or None,
            }
            for code, name, score in _VERIFIED_UNSPSC_DEMO_ROWS
        ],
        "processing_time": 0.0,
    }


def get_standards_response_sample() -> dict[str, Any]:
    """Return a sample subset of GET /api/v1/rapid/standards from CLASSIFIER_CONFIG."""
    sample_keys = ("UNSPSC", "CN", "NAICS")
    standards_subset: dict[str, dict[str, Any]] = {}
    for key in sample_keys:
        if key not in CLASSIFIER_CONFIG:
            continue
        config = CLASSIFIER_CONFIG[key]
        standards_subset[key] = {
            "title": config["title"],
            "description": config["description"],
            "versions": list(config["versions"].keys()),
            "example": config["example"].replace("Example:", "").strip(),
        }
    return {
        "standards": standards_subset,
        "timestamp": 0.0,
    }


def _json_schema_response(
    description: str,
    schema_name: str,
    *,
    example: dict[str, Any] | None = None,
    headers: dict[str, Any] | None = None,
) -> dict[str, Any]:
    media: dict[str, Any] = {
        "schema": {"$ref": f"#/components/schemas/{schema_name}"},
    }
    if example is not None:
        media["example"] = example
    response: dict[str, Any] = {
        "description": description,
        "content": {"application/json": media},
    }
    if headers is not None:
        response["headers"] = headers
    return response


def build_rapidapi_openapi_spec() -> dict[str, Any]:
    """Build an OpenAPI 3.1.0 document for the RapidAPI consumer endpoints."""
    catalog = get_rapidapi_standards_catalog()
    standard_keys = [item["key"] for item in catalog]
    total_editions = sum(len(item["versions"]) for item in catalog)
    unspsc_example = get_verified_unspsc_response_example()
    standards_sample = get_standards_response_sample()
    queue_waiting = QUEUE_CAPACITY - 1
    classify_headers = {
        "Cache-Control": {
            "description": (
                "Browser cache policy (24h fresh, 7d stale-while-revalidate)."
            ),
            "schema": {"type": "string"},
        },
        "Cloudflare-CDN-Cache-Control": {
            "description": "CDN cache policy (7d fresh, 7d stale-while-revalidate).",
            "schema": {"type": "string"},
        },
    }
    ping_example = {
        "status": "healthy",
        "timestamp": 0.0,
        "services": {
            "embedding": "configured",
            "database": "healthy",
        },
    }

    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Classifast Product Classification API",
            "version": "1.0.0",
            "description": (
                "Read-only JSON API on RapidAPI for classifying plain-text product, "
                "service, and business descriptions into ranked official codes across "
                f"{len(catalog)} standards ({total_editions} configured editions) "
                "using semantic search and reranking."
            ),
            "contact": {
                "name": "Classifast",
                "url": PRODUCT_CLASSIFICATION_API_CANONICAL_URL,
            },
        },
        "externalDocs": {
            "description": "Classifast API on RapidAPI Hub",
            "url": RAPIDAPI_URL,
        },
        "servers": [
            {
                "url": f"https://{RAPIDAPI_HOST_PLACEHOLDER}",
                "description": (
                    "RapidAPI proxy host shown in your classifast-api "
                    "RapidAPI Hub listing"
                ),
            }
        ],
        "tags": [
            {
                "name": "Classification",
                "description": (
                    "Classify free-text descriptions and inspect configured standards."
                ),
            },
            {
                "name": "Health",
                "description": "Public service health check requiring no API key.",
            },
        ],
        "paths": {
            "/api/v1/rapid/classify": {
                "get": {
                    "tags": ["Classification"],
                    "operationId": "classifyDescription",
                    "summary": "Classify a product, service, or business description",
                    "description": (
                        "Maps a plain-text description in any language (or an exact "
                        "known code) to ranked classification codes for the requested "
                        "standard and edition. Server processes 1 active "
                        f"classification plus {queue_waiting} waiting (queue capacity "
                        f"{QUEUE_CAPACITY}); excess concurrent calls return HTTP 503."
                    ),
                    "security": [{"RapidAPIKey": [], "RapidAPIHost": []}],
                    "parameters": [
                        {
                            "name": "query",
                            "in": "query",
                            "required": True,
                            "description": (
                                "Plain-text product, service, or business description "
                                "(2 to 4000 characters after trimming whitespace)."
                            ),
                            "schema": {
                                "type": "string",
                                "minLength": 2,
                                "maxLength": 4000,
                            },
                            "example": CLASSIFIER_CONFIG["UNSPSC"]["example"].strip(),
                        },
                        {
                            "name": "standard",
                            "in": "query",
                            "required": True,
                            "description": (
                                "Classification standard key (case-insensitive; "
                                "normalized to uppercase)."
                            ),
                            "schema": {
                                "type": "string",
                                "enum": standard_keys,
                            },
                            "example": "UNSPSC",
                        },
                        {
                            "name": "top_k",
                            "in": "query",
                            "required": False,
                            "description": (
                                "Number of ranked matches to return (1 to 100)."
                            ),
                            "schema": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 100,
                                "default": 3,
                            },
                            "example": 3,
                        },
                        {
                            "name": "version",
                            "in": "query",
                            "required": False,
                            "description": (
                                "Optional exact edition string from "
                                "GET /api/v1/rapid/standards. Omit for default edition."
                            ),
                            "schema": {"type": "string"},
                            "example": catalog[0]["default_version"],
                        },
                    ],
                    "responses": {
                        "200": _json_schema_response(
                            "Ranked classification matches.",
                            "RapidAPIResponse",
                            example=unspsc_example,
                            headers=classify_headers,
                        ),
                        "400": _json_schema_response(
                            (
                                "Empty query or standard, query shorter than 2 "
                                "characters or longer than 4000 characters, or "
                                "disallowed characters/encoding."
                            ),
                            "ErrorResponse",
                        ),
                        "401": _json_schema_response(
                            "Missing or invalid RapidAPI proxy authentication.",
                            "ErrorResponse",
                        ),
                        "404": _json_schema_response(
                            (
                                "Unknown standard key or unknown version for the "
                                "requested standard."
                            ),
                            "ErrorResponse",
                        ),
                        "422": _json_schema_response(
                            (
                                "Missing required query parameter or top_k outside "
                                "1..100."
                            ),
                            "ValidationErrorResponse",
                        ),
                        "500": _json_schema_response(
                            "Internal classification error.",
                            "ErrorResponse",
                        ),
                        "503": _json_schema_response(
                            (
                                "API authentication not configured or classification "
                                f"queue full (1 active + {queue_waiting} waiting; "
                                "Cache-Control: no-store)."
                            ),
                            "ErrorResponse",
                        ),
                    },
                }
            },
            "/api/v1/rapid/standards": {
                "get": {
                    "tags": ["Classification"],
                    "operationId": "listStandards",
                    "summary": "List all supported standards and configured versions",
                    "description": (
                        "Returns metadata, exact version keys, and example inputs for "
                        f"all {len(catalog)} supported classification standards."
                    ),
                    "security": [{"RapidAPIKey": [], "RapidAPIHost": []}],
                    "responses": {
                        "200": _json_schema_response(
                            "Configured standards keyed by uppercase standard code.",
                            "StandardsListResponse",
                            example=standards_sample,
                        ),
                        "401": _json_schema_response(
                            "Missing or invalid RapidAPI proxy authentication.",
                            "ErrorResponse",
                        ),
                        "503": _json_schema_response(
                            "API authentication not configured.",
                            "ErrorResponse",
                        ),
                    },
                }
            },
            "/api/v1/rapid/ping": {
                "servers": [
                    {
                        "url": "https://classifast.com",
                        "description": (
                            "Direct Classifast origin for the public unauthenticated "
                            "health check (RapidAPI proxy hosts require X-RapidAPI-Key)"
                        ),
                    }
                ],
                "get": {
                    "tags": ["Health"],
                    "operationId": "pingHealth",
                    "summary": "Public service health check",
                    "description": (
                        "Checks embedding configuration and database availability "
                        "directly on classifast.com without requiring an API key "
                        "or triggering inference. RapidAPI proxy hosts reject "
                        "unauthenticated requests missing X-RapidAPI-Key."
                    ),
                    "security": [],
                    "responses": {
                        "200": _json_schema_response(
                            "All checked services are healthy or configured.",
                            "PingResponse",
                            example=ping_example,
                        ),
                        "503": _json_schema_response(
                            (
                                "One or more backend dependencies are unavailable "
                                "or unhealthy."
                            ),
                            "PingResponse",
                        ),
                    },
                }
            },
        },
        "components": {
            "securitySchemes": {
                "RapidAPIKey": {
                    "type": "apiKey",
                    "in": "header",
                    "name": "X-RapidAPI-Key",
                    "description": (
                        "Subscription key from your RapidAPI Hub classifast-api "
                        "listing."
                    ),
                },
                "RapidAPIHost": {
                    "type": "apiKey",
                    "in": "header",
                    "name": "X-RapidAPI-Host",
                    "description": (
                        "Proxy host value from your RapidAPI Hub classifast-api "
                        "listing."
                    ),
                },
            },
            "schemas": {
                "ClassificationResult": {
                    "type": "object",
                    "required": ["code", "name", "score"],
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Official classification code.",
                        },
                        "name": {
                            "type": "string",
                            "description": "Official classification title.",
                        },
                        "score": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                            "description": "Similarity score on a 0 to 1 scale.",
                        },
                        "url": {
                            "type": ["string", "null"],
                            "format": "uri",
                            "description": (
                                "Official reference URL when configured, or null."
                            ),
                        },
                    },
                },
                "RapidAPIResponse": {
                    "type": "object",
                    "required": [
                        "query",
                        "standard",
                        "version",
                        "results",
                        "processing_time",
                    ],
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Normalized (trimmed) input description.",
                        },
                        "standard": {
                            "type": "string",
                            "description": "Lowercase classification standard key.",
                        },
                        "version": {
                            "type": "string",
                            "description": "Resolved edition name used for lookup.",
                        },
                        "results": {
                            "type": "array",
                            "items": {
                                "$ref": "#/components/schemas/ClassificationResult",
                            },
                            "description": "Ranked classification matches.",
                        },
                        "processing_time": {
                            "type": "number",
                            "description": "Server-side processing duration in seconds.",
                        },
                    },
                },
                "StandardInfo": {
                    "type": "object",
                    "required": ["title", "description", "versions", "example"],
                    "properties": {
                        "title": {"type": "string"},
                        "description": {"type": "string"},
                        "versions": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "example": {"type": "string"},
                    },
                },
                "StandardsListResponse": {
                    "type": "object",
                    "required": ["standards", "timestamp"],
                    "properties": {
                        "standards": {
                            "type": "object",
                            "additionalProperties": {
                                "$ref": "#/components/schemas/StandardInfo",
                            },
                        },
                        "timestamp": {"type": "number"},
                    },
                },
                "PingResponse": {
                    "type": "object",
                    "required": ["status", "timestamp", "services"],
                    "properties": {
                        "status": {"type": "string"},
                        "timestamp": {"type": "number"},
                        "services": {
                            "type": "object",
                            "properties": {
                                "embedding": {"type": "string"},
                                "database": {"type": "string"},
                            },
                        },
                    },
                },
                "ErrorResponse": {
                    "type": "object",
                    "required": ["detail"],
                    "properties": {
                        "detail": {"type": "string"},
                    },
                },
                "ValidationErrorResponse": {
                    "type": "object",
                    "required": ["detail"],
                    "properties": {
                        "detail": {
                            "type": "array",
                            "items": {"type": "object"},
                        },
                    },
                },
            },
        },
    }


def build_rapidapi_markdown_docs() -> str:
    """Build concise, AI-agent-ready Markdown API reference from live config."""
    catalog = get_rapidapi_standards_catalog()
    total_editions = sum(len(item["versions"]) for item in catalog)
    unspsc_example_json = json.dumps(get_verified_unspsc_response_example(), indent=2)
    queue_waiting = QUEUE_CAPACITY - 1

    standards_rows = "\n".join(
        f"| `{item['key']}` | {item['group_label']} | {item['title']} | "
        f"{'; '.join(f'`{ver}`' for ver in item['versions'])} | {item['url_behavior']} | "
        f"https://classifast.com{item['sandbox_url']} |"
        for item in catalog
    )

    return (
        "# Classifast Product Classification API (RapidAPI JSON)\n\n"
        f"- Docs: {PRODUCT_CLASSIFICATION_API_CANONICAL_URL}\n"
        f"- OpenAPI 3.1 JSON: {PRODUCT_CLASSIFICATION_API_OPENAPI_URL}\n"
        f"- RapidAPI Hub (plans, pricing, API key): {RAPIDAPI_URL}\n"
        f"- Coverage: {len(catalog)} official standards ({total_editions} configured editions)\n"
        "- Access scope: Read-only GET endpoints only (no data mutation)\n\n"
        "## Authentication\n\n"
        "Send requests through RapidAPI Hub with:\n\n"
        f"- `X-RapidAPI-Key: {RAPIDAPI_KEY_PLACEHOLDER}`\n"
        f"- `X-RapidAPI-Host: {RAPIDAPI_HOST_PLACEHOLDER}`\n\n"
        "RapidAPI validates your subscription key and forwards `X-RapidAPI-Proxy-Secret` "
        "to Classifast. Revoke access at any time by canceling your subscription or rotating "
        "your API key in the RapidAPI dashboard.\n\n"
        "## Endpoints\n\n"
        "| Method & Path | Auth | Purpose |\n"
        "| --- | --- | --- |\n"
        "| `GET /api/v1/rapid/classify` | Auth Required | Classify a plain-text description (any language) or exact code into ranked official codes |\n"
        f"| `GET /api/v1/rapid/standards` | Auth Required | List all {len(catalog)} standards, exact version keys, and example inputs |\n"
        "| `GET /api/v1/rapid/ping` | Public (No Auth) | Health check returning HTTP 200 or 503 |\n\n"
        "## Parameters (`GET /api/v1/rapid/classify`)\n\n"
        "| Parameter | Type | Required | Rules |\n"
        "| --- | --- | --- | --- |\n"
        "| `query` | string | Yes | 2 to 4000 characters after trimming whitespace; any input language or known code |\n"
        "| `standard` | string | Yes | Case-insensitive standard key (normalized to uppercase); see table below |\n"
        "| `top_k` | integer | No (default `3`) | Integer from `1` to `100` inclusive |\n"
        "| `version` | string | No | Exact edition string from `/api/v1/rapid/standards`; omit for default edition |\n\n"
        f"## Supported Standards ({len(catalog)} Standards, {total_editions} Editions)\n\n"
        "| Standard | Group | Title | Exact `version` Keys | `results[].url` Behavior | Live Sandbox |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        f"{standards_rows}\n\n"
        "## Quick cURL Example\n\n"
        "```bash\n"
        "curl --request GET \\\n"
        f"  --url 'https://{RAPIDAPI_HOST_PLACEHOLDER}/api/v1/rapid/classify?query=Apple%20MacBook%20Air%20%2813-inch%2C%20M3%2C%202024%29&standard=UNSPSC&top_k=3' \\\n"
        f"  --header 'X-RapidAPI-Key: {RAPIDAPI_KEY_PLACEHOLDER}' \\\n"
        f"  --header 'X-RapidAPI-Host: {RAPIDAPI_HOST_PLACEHOLDER}'\n"
        "```\n\n"
        "## Public Connection Test\n\n"
        "Call `/api/v1/rapid/ping` directly on `classifast.com` without an API key "
        "(RapidAPI proxy hosts reject unauthenticated requests missing `X-RapidAPI-Key`).\n\n"
        "```bash\n"
        "curl --request GET \\\n"
        "  --url 'https://classifast.com/api/v1/rapid/ping'\n"
        "```\n\n"
        "## Verified UNSPSC Response Example\n\n"
        "Formatted from the homepage UNSPSC demo (`MacBook Air (13-inch, M3, 2024)`); "
        "`processing_time` reflects per-request server latency in seconds.\n\n"
        "```json\n"
        f"{unspsc_example_json}\n"
        "```\n\n"
        "## Concurrency, Queue Limits & Caching\n\n"
        f"- Per-process queue capacity is {QUEUE_CAPACITY} (1 active classification + {queue_waiting} waiting).\n"
        "- Excess concurrent requests return HTTP `503` with `Cache-Control: no-store`.\n"
        "- For large catalog batches, cap client concurrency to 1 to 2 in-flight requests, "
        "deduplicate normalized descriptions first, and retry HTTP `503` with exponential backoff.\n"
        "- Identical successful GET requests return `Cache-Control: public, max-age=86400, "
        "stale-while-revalidate=604800` (24h browser) and `Cloudflare-CDN-Cache-Control: public, "
        "max-age=604800, stale-while-revalidate=604800` (7d CDN).\n\n"
        "## HTTP Error Codes\n\n"
        "- `400`: Empty `query` or `standard`, `query` shorter than 2 chars or longer than 4000 chars, or invalid characters/encoding.\n"
        "- `401`: Missing or invalid `X-RapidAPI-Proxy-Secret` (send via RapidAPI Hub with `X-RapidAPI-Key`).\n"
        "- `404`: Unknown `standard` key or unknown `version` string.\n"
        "- `422`: Missing required parameter or `top_k` outside `1..100`.\n"
        "- `500`: Internal classification failure.\n"
        f"- `503`: Unconfigured API auth, full queue (1 active + {queue_waiting} waiting), or unhealthy `/ping` dependency.\n"
    )
