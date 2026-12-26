from __future__ import annotations

import logging
import posixpath
import re
import struct
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from markdown_it import MarkdownIt
from markdown_it.token import Token
from markupsafe import Markup

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
_REPO_BLOG_DIR = BASE_DIR / "blog"
DEFAULT_BLOG_DIR = _REPO_BLOG_DIR
APP_BLOG_DIR = Path(__file__).resolve().parent / "content" / "blog"
MEDIA_DIRS = (
    BASE_DIR / "app" / "static" / "media",
    BASE_DIR / "public" / "media",
)
SITE_TITLE_SUFFIX = " | Classifast"
BLOG_ASSET_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".avif", ".ico", ".pdf"}
)
_RESERVED_SLUGS = frozenset({"assets"})

_SLUG_SAFE_RE = re.compile(r"^[a-z0-9]+(?:[-_][a-z0-9]+)*$")
_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9_-]+")
_FRONTMATTER_CLOSE_RE = re.compile(r"^---[ \t]*(?:\n|\Z)", re.MULTILINE)
_MARKDOWN = (
    MarkdownIt("commonmark", {"html": False}).enable("table").enable("strikethrough")
)


@dataclass(frozen=True)
class BlogPost:
    slug: str
    title: str
    h1: str
    description: str
    published_at: date | None
    author: str
    body_html: Markup
    source_filename: str

    @property
    def published_iso(self) -> str | None:
        return self.published_at.isoformat() if self.published_at else None

    @property
    def published_display(self) -> str | None:
        if not self.published_at:
            return None
        return f"{self.published_at.strftime('%B')} {self.published_at.day}, {self.published_at.year}"


def build_blog_canonical_url(slug: str | None = None) -> str:
    base = "https://classifast.com/blog/"
    return f"{base}{quote(slug, safe='')}/" if slug else base


def _parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    text = raw.lstrip("\ufeff").replace("\r\n", "\n")
    if not text.startswith("---\n"):
        return {}, text
    rest = text[4:]
    close_match = _FRONTMATTER_CLOSE_RE.search(rest)
    if not close_match:
        return {}, text

    meta: dict[str, str] = {}
    for line in rest[: close_match.start()].splitlines():
        if ":" not in line or line.lstrip().startswith("#"):
            continue
        key, value = line.split(":", 1)
        cleaned = value.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
            cleaned = cleaned[1:-1]
        meta[key.strip().lower()] = cleaned
    return meta, rest[close_match.end() :].lstrip("\n")


def _normalize_slug(raw: str) -> str:
    candidate = _SLUG_CLEAN_RE.sub("-", raw.strip().strip("/").lower()).strip("-_")
    if candidate in _RESERVED_SLUGS or not _SLUG_SAFE_RE.match(candidate):
        return ""
    return candidate


def _parse_date(raw: str) -> date | None:
    try:
        return date.fromisoformat(raw.strip()[:10]) if raw.strip() else None
    except ValueError:
        return None


def _inline_plain_text(token: Token) -> str:
    parts: list[str] = []
    for child in token.children or ():
        if child.type in ("text", "code_inline", "html_inline"):
            parts.append(child.content)
        elif child.type in ("softbreak", "hardbreak"):
            parts.append(" ")
        elif child.children:
            parts.append(_inline_plain_text(child))
    return "".join(parts).strip()


def _resolve_blog_dirs(blog_dir: Path | None = None) -> tuple[Path, ...]:
    if blog_dir is not None:
        return (blog_dir.resolve(),)
    if DEFAULT_BLOG_DIR != _REPO_BLOG_DIR:
        return (DEFAULT_BLOG_DIR.resolve(),)
    return (DEFAULT_BLOG_DIR.resolve(), APP_BLOG_DIR.resolve())


def _safe_asset_subpath(asset_path: str) -> str | None:
    if not asset_path or asset_path.startswith("/"):
        return None
    normalized = posixpath.normpath(asset_path)
    parts = normalized.split("/")
    if any(part in ("", ".", "..") or part.startswith(".") for part in parts):
        return None
    if Path(normalized).suffix.lower() not in BLOG_ASSET_EXTENSIONS:
        return None
    return normalized


def resolve_media_asset_path(media_path: str) -> Path | None:
    """Resolve a safe static media asset under app/static/media or public/media."""
    normalized = _safe_asset_subpath(media_path)
    if not normalized:
        return None
    for media_dir in MEDIA_DIRS:
        base = media_dir.resolve()
        candidate = (base / normalized).resolve()
        if candidate.is_relative_to(base) and candidate.is_file():
            return candidate
    return None


def _read_image_dimensions(path: Path) -> tuple[int, int] | None:
    """Read width and height from WebP or PNG headers without external libraries."""
    try:
        header = path.read_bytes()[:32]
    except OSError:
        return None

    if (
        len(header) >= 24
        and header[:8] == b"\x89PNG\r\n\x1a\n"
        and header[12:16] == b"IHDR"
    ):
        width, height = struct.unpack(">II", header[16:24])
        return (width, height) if width > 0 and height > 0 else None

    if len(header) >= 30 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        chunk = header[12:16]
        if chunk == b"VP8X":
            width = 1 + int.from_bytes(header[24:27], "little")
            height = 1 + int.from_bytes(header[27:30], "little")
            return width, height
        if chunk == b"VP8 " and header[23:26] == b"\x9d\x01\x2a":
            raw_w, raw_h = struct.unpack("<HH", header[26:30])
            width, height = raw_w & 0x3FFF, raw_h & 0x3FFF
            return (width, height) if width > 0 and height > 0 else None
        if chunk == b"VP8L" and header[20] == 0x2F:
            bits = struct.unpack("<I", header[21:25])[0]
            width = (bits & 0x3FFF) + 1
            height = ((bits >> 14) & 0x3FFF) + 1
            return width, height

    return None


def _rewrite_relative_image_srcs(tokens: list[Token]) -> None:
    """Point relative Markdown image paths to /blog/assets/ and add dimensions for /media/."""
    for token in tokens:
        if token.type == "image":
            src = str(token.attrGet("src") or "").strip()
            parsed = urlsplit(src)
            if (
                src
                and not parsed.scheme
                and not parsed.netloc
                and parsed.path
                and not parsed.path.startswith("/")
            ):
                normalized = posixpath.normpath(unquote(parsed.path))
                if not normalized.startswith("..") and normalized != ".":
                    rewritten = urlunsplit(
                        (
                            "",
                            "",
                            f"/blog/assets/{quote(normalized, safe='/')}",
                            parsed.query,
                            parsed.fragment,
                        )
                    )
                    token.attrSet("src", rewritten)
            elif (
                src
                and not parsed.scheme
                and not parsed.netloc
                and parsed.path.startswith("/media/")
            ):
                token.attrSet("loading", "lazy")
                media_file = resolve_media_asset_path(
                    unquote(parsed.path.removeprefix("/media/"))
                )
                if media_file:
                    dims = _read_image_dimensions(media_file)
                    if dims:
                        token.attrSet("width", str(dims[0]))
                        token.attrSet("height", str(dims[1]))
        if token.children:
            _rewrite_relative_image_srcs(token.children)


def resolve_blog_asset_path(
    asset_path: str, blog_dir: Path | None = None
) -> Path | None:
    """Resolve a safe static asset file inside the blog directories."""
    normalized = _safe_asset_subpath(asset_path)
    if not normalized:
        return None

    for directory in _resolve_blog_dirs(blog_dir):
        base = directory.resolve()
        candidate = (base / normalized).resolve()
        if candidate.is_relative_to(base) and candidate.is_file():
            return candidate
    return None


def _load_post(file_path: Path) -> BlogPost | None:
    meta, body = _parse_frontmatter(file_path.read_text(encoding="utf-8"))
    if meta.get("draft", "").lower() in ("true", "yes", "1"):
        return None

    slug = _normalize_slug(meta.get("slug") or file_path.stem)
    if not slug:
        logger.warning("Skipping blog file with invalid slug: %s", file_path.name)
        return None

    tokens = _MARKDOWN.parse(body)
    h1 = meta.get("h1", "")
    if (
        len(tokens) >= 3
        and tokens[0].type == "heading_open"
        and tokens[0].tag == "h1"
        and tokens[1].type == "inline"
        and tokens[2].type == "heading_close"
    ):
        extracted = _inline_plain_text(tokens[1])
        if extracted and (not h1 or extracted.lower() == h1.lower()):
            h1 = h1 or extracted
            tokens = tokens[3:]

    raw_title = meta.get("title", "")
    if not h1:
        if raw_title.lower().endswith(SITE_TITLE_SUFFIX.lower()):
            h1 = raw_title[: -len(SITE_TITLE_SUFFIX)].strip()
        else:
            h1 = raw_title or slug.replace("-", " ").replace("_", " ").title()

    _rewrite_relative_image_srcs(tokens)
    rendered_html = _MARKDOWN.renderer.render(tokens, _MARKDOWN.options, {})
    return BlogPost(
        slug=slug,
        title=raw_title or f"{h1}{SITE_TITLE_SUFFIX}",
        h1=h1,
        description=meta.get("description", ""),
        published_at=_parse_date(meta.get("date", "")),
        author=meta.get("author") or "Dmitry Matv",
        body_html=Markup(rendered_html),
        source_filename=file_path.name,
    )


def _dir_signature(
    blog_dirs: tuple[Path, ...],
) -> tuple[tuple[str, str, int, int], ...]:
    sig: list[tuple[str, str, int, int]] = []
    for blog_dir in blog_dirs:
        if not blog_dir.is_dir():
            continue
        for path in sorted(blog_dir.glob("*.md"), key=lambda p: p.name):
            if path.name.startswith(("_", ".")) or path.name.lower() == "readme.md":
                continue
            if path.is_file():
                st = path.stat()
                sig.append((str(blog_dir), path.name, st.st_mtime_ns, st.st_size))
    return tuple(sig)


@lru_cache(maxsize=8)
def _load_posts_cached(
    blog_dirs: tuple[Path, ...], signature: tuple[tuple[str, str, int, int], ...]
) -> tuple[tuple[BlogPost, ...], dict[str, BlogPost], tuple[str, ...]]:
    by_slug: dict[str, BlogPost] = {}
    errors: list[str] = []
    for dir_str, filename, _, _ in signature:
        try:
            post = _load_post(Path(dir_str) / filename)
        except Exception:
            logger.exception("Failed to parse blog post %s", filename)
            continue
        if not post:
            continue
        if post.slug in by_slug:
            message = (
                f"Duplicate blog slug '{post.slug}' in "
                f"'{by_slug[post.slug].source_filename}' and '{filename}'"
            )
            logger.error(message)
            errors.append(message)
            continue
        by_slug[post.slug] = post

    ordered = tuple(
        sorted(
            by_slug.values(),
            key=lambda p: (
                p.published_at is None,
                -p.published_at.toordinal() if p.published_at else 0,
                p.slug,
            ),
        )
    )
    return ordered, by_slug, tuple(errors)


def validate_blog_posts(blog_dir: Path | None = None) -> None:
    """Raise ValueError when duplicate blog slugs exist (for tests/CI)."""
    resolved = _resolve_blog_dirs(blog_dir)
    _, _, errors = _load_posts_cached(resolved, _dir_signature(resolved))
    if errors:
        raise ValueError("; ".join(errors))


def has_blog_posts(blog_dir: Path | None = None) -> bool:
    return bool(list_blog_posts(blog_dir))


def list_blog_posts(blog_dir: Path | None = None) -> list[BlogPost]:
    resolved = _resolve_blog_dirs(blog_dir)
    ordered, _, _ = _load_posts_cached(resolved, _dir_signature(resolved))
    return list(ordered)


def get_blog_post(slug: str, blog_dir: Path | None = None) -> BlogPost | None:
    normalized = slug.strip().strip("/").lower()
    if not normalized:
        return None
    resolved = _resolve_blog_dirs(blog_dir)
    _, by_slug, _ = _load_posts_cached(resolved, _dir_signature(resolved))
    return by_slug.get(normalized)
