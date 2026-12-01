# AGENTS.md

The role of this file is to describe common mistakes and confusion points that agents might encounter as they work in this project. If you ever encounter something in this project that surprises you, please alert the developer working with you and indicate that this is the case in the AGENTS.md file to help prevent future agents from having the same issue.

## Testing

Always use `npm test` or `npm run test:watch` for frontend tests.

Always use `pytest` for backend tests. The suite retains `unittest`-compatible
test classes and standard-library mocks, but pytest is the official runner.

Fresh checkouts may lack `.venv`, `node_modules`, and generated frontend assets
because they are ignored. If `.venv` is absent, run `python -m venv .venv` and
`.venv/bin/pip install -r requirements-dev.txt` before `pytest`. If
`node_modules` is absent, run `npm ci` before frontend tests or builds. The
verification driver (`.agents/skills/verify/`) also requires a frontend build
(`npm run build`).

pytest.ini scopes pytest collection to `tests/`. The `utilities/test_*.py` files are
manual live/debug helpers, and the ignored `embedders/tests/` tree contains
separate experimental tests that are not part of the maintained backend suite.
`tests/test_emdn_embedder.py` imports the ignored
`embedders/embedder_remote_EMDN_hf.py`; a checkout without that local file cannot
collect the full suite. Report that limitation when excluding this test.

Activate the Python environment with `source .venv/bin/activate` before backend
tests or the verification driver.

jsdom prints an exception thrown inside an event listener, but the test still
passes and `npm test` exits 0. Read the test output as well as the exit status.
To prove a listener does not throw, capture `window` `error` events in the test,
as `common.test.ts` does for `ResultCopier`.

`utilities/qdrant_config.py` is an executable migration-style script, not passive configuration. Importing or running it updates a hardcoded Qdrant collection, so review it carefully before execution.

`utilities/sync_payload_indexes.py check` is read-only.
`utilities/sync_payload_indexes.py apply` is a migration-style command that
backfills payloads and creates or replaces indexes in configured Qdrant
collections. Runtime startup must validate Qdrant without creating, replacing,
or deleting indexes.
Adding a field to `PAYLOAD_INDEX_FIELDS` makes startup fail on every
collection that lacks it, so run `apply` against production before deploying
that code.
Collection builders in `embedders/` must write `build_normalized_id_payload()`
from `app/id_lookup.py` into each point and create every `PAYLOAD_INDEX_FIELDS`
index with `get_payload_index_schema()`.
`tests/test_embedder_payload_contract.py` checks every builder present in
`embedders/` and skips one whose third-party imports are not installed. For
example, `embedder_remote_UNSPSC_OR.py` needs `openai`, which
`requirements-dev.txt` does not include.

## Project Snapshot

Classifast is a classification service web application that uses embeddings and vector search (Qdrant) to classify any text input (mostly product descriptions) into categories of various industry standard classifications, like UNSPSC, NAICS, CN/HS codes, ISIC, ETIM, CPV, etc.

## Tech Stack

- Backend: Python FastAPI
- Frontend: TypeScript with Tailwind CSS (built with Node/npm and Vite, served via FastAPI)
- Infrastructure: Redis (usage tracking), Qdrant (vector database), OpenRouter (query embeddings, deployed-service reranking, and opt-in query enhancement), Clerk (authentication), Polar (payments)

## Hardware, Deployment, Cache

Self-hosted from Raspberry Pi 4 (4GB) via Coolify behind Cloudflare Tunnel (Full HTTPS/TLS Setup for All Resources). The app uses Cloudflare's CDN edge caching to reduce API costs and improve performance. Classification results are cached at edge for 7 days.

## When Modifying Cache Behaviour

Cache headers are defined in `app/cache_profiles.py` - edit the profiles there instead of hand-rolling headers.

- Never add `Set-Cookie` to fragment responses - breaks CDN caching
- Paywalls must use `no-store` - prevents serving cached paywall to allowed users
- Never set cookies on full pages either - the server has a blanket no-cookie
  policy; set per-user state from client-side JavaScript instead
- Generate per-user state client-side when possible (e.g., tracking IDs via `crypto.randomUUID()`) instead of server-side templating - keeps HTML cacheable across all users
- `HTML_PAGE` keeps pages in Cloudflare for a day, plus a day of
  stale-while-revalidate. A cached page links assets by content hash, but
  origin serves the current file for any `?v=` value, so for up to two days
  after a deploy an old page can load new JS and CSS. Purge Cloudflare after
  any deploy that changes a template together with its JS or CSS.
- Web result fragments use `CLASSIFICATION_FRAGMENT`: Cloudflare keeps them
  for 7 days, but browsers only for 10 minutes plus an hour of
  stale-while-revalidate, as pages. A Cloudflare purge cannot reach browser
  caches, and HTMX fetches honor them, so a long browser TTL would keep
  pre-purge fragments on screen after a deploy, a lock toggle, or a
  `RESULT_KEY_SECRET` rotation. RapidAPI responses keep `CLASSIFICATION_RESULT`.
- GZip appends `Accept-Encoding` to the `Vary` that cache profiles set;
  `RequestPolicyMiddleware` removes the duplicate token. It merges every
  `Vary` field into one, because Starlette's `MutableHeaders` reads only the
  first field and its assignment replaces them all.
- `Cloudflare-CDN-Cache-Control` controls Cloudflare independently of browser
  `Cache-Control`. Responses that may be requested with `Authorization` must
  explicitly include `public` (or another authorization-compatible shared-cache
  directive) in the Cloudflare-specific header.

## Built Frontend Files

`app/static/js/*.js` and `app/static/css/styles.css` are Vite build outputs
from `app/assets/ts/` and `app/assets/css/`. Never hand-edit them; edit the TS
sources and run `npm run build`.

## Rapid API (API.py)

`app/api.py` is specifically made for the Rapid API platform. It contains endpoints that make the classification service accessible on that platform. Ignore api.py unless explicitly asked to work on Rapid API service integration.

## Gotchas and Non-Obvious Behaviors

- Polar SDK version range is declared in `requirements.txt`.
  SDK 1.x uses versioned `polar` imports, direct checkout keyword arguments, and
  webhook dataclasses with `event.type` instead of `event.TYPE`.
  The `polar.v2026_10` webhook parser requires `api_version` and complete
  subscription fields even when their values are null. Check the dashboard
  endpoint version when migrating older webhook payloads.
  Invalid signatures return 403. Verified unknown event types are acknowledged
  without changing entitlements; malformed webhook payloads return 400.
- `data/`, `embedders/`, and `mapping/` are gitignored and may be absent from
  a checkout. Ripgrep silently returns zero hits inside them because it
  respects `.gitignore`; use `--no-ignore` or explicit paths. If `embedders/`
  is absent, `pytest` fails while collecting `tests/test_emdn_embedder.py`.
  Run `pytest --ignore=tests/test_emdn_embedder.py` for the remaining suite.
- `app/classifier_page_delivery.py` parses `app/static/sitemap.xml` at import
  time to build `SITEMAP_QUERY_PATHS`, which gates SSR eligibility and homepage
  anchor links. Editing the sitemap only changes app behavior after a restart.
- `asset_url` hashes are cached per process (`app/dependencies.py`). After
  `npm run build`, restart the FastAPI process or the browser keeps loading
  the old JS with stale `?v=` values.
- The server never sets cookies on any response, cacheable or not. `cf_track`
  is set by client-side JavaScript. On HTML or fragment routes a server-side
  cookie additionally breaks the `HTML_PAGE`/`CLASSIFICATION_RESULT` CDN cache
  profiles; on other routes it is still forbidden by design, so use
  client-side JavaScript for any per-user state.
- `RESULT_LOCK_ENABLED=1` replaces web result ranks 2 and 3 with score-only
  lock cards and skips the web quota entirely. Every caller gets the same
  cached fragment or page. Each lock card carries its full unlocked card in
  `data-sealed`, encrypted with AES-256-GCM (`app/result_seal.py`). Each
  render has a random key id, emitted as `data-result-key-id` on the results
  list, and its key is HMAC-SHA256 of `RESULT_KEY_SECRET` and that id. The
  template never prints a locked rank's fields in plaintext. Startup fails
  when the flag is on and `RESULT_KEY_SECRET` is shorter than 32 characters.
  There is no random fallback, because cached fragments live for 7 days.
  `GET /api/result-key?id=<key id>` returns the key to Pro callers only:
  400 for a malformed id, 401 anonymous, 403 non-Pro, and `no-store` on
  every response. `resolve_signed_in_caller` absorbs Clerk and Redis outages:
  an unverifiable token reads as anonymous, and an unconfirmable tier falls
  back to the JWT's Pro hint, so the endpoint returns 503 only when the
  resolver raises. When the Clerk user's
  `publicMetadata.tier` is `pro`, `result-unseal.ts` fetches the key and
  replaces each lock card with its decrypted card. It runs on page load,
  after each results swap, and on `htmx:authReady`. Any failure restores the
  lock card and its Unlock button. Rotating `RESULT_KEY_SECRET` makes every
  cached sealed card unreadable, so purge everything in Cloudflare after a
  rotation. A lookup of the classifier's configured `example` is never
  locked (`is_example_query`), on the base page or through the fragment, so
  visitors see what Pro returns. Without the quota, non-Pro lookups are capped
  per IP by `lookup_rate_limit_exceeded` (`LOOKUP_RATE_LIMIT` per
  `LOOKUP_RATE_LIMIT_WINDOW` seconds, default 60 per hour) and get a 429.
  The fragment route resolves every caller first, so Pro lookups skip the cap
  without `unlock=1` and still get the shared, cacheable response. Verified
  Google crawlers skip it too, on the fragment route and in base-page SSR,
  because rendering pages would otherwise index the 429 message or a page
  without results.
  Base-page SSR counts too, because any query string misses the page cache; a
  limited caller gets the page without results, `no-store`, and the browser
  loads the example through the fragment. That limit fails open on Redis
  errors, unlike the checkout limit. Only checkout recovery sends `unlock=1`;
  it needs an unlocked server response to detect that Pro is active. Ordinary
  lookups never send it. The server still checks Pro before it returns every
  rank. Every `unlock=1` response is `no-store` under any flag state, because
  the CDN cache key ignores `Authorization`.
  The page keeps the Clerk user it loaded with, so `paywall.ts` calls
  `Clerk.user.reload()` before each checkout recovery check and before each
  checkout. Without the reload, a tab opened before an upgrade never opens
  sealed cards and offers checkout to a Pro user.
  Toggling the flag leaves old fragments and pages in Cloudflare and browsers,
  so purge everything in Cloudflare after a toggle.
  An Unlock click from a Pro user reruns the lookup instead of opening checkout.
  The rerun fetches the cached fragment and opens its sealed cards again.
  `/api/create-checkout` returns 409 for a user whose Clerk tier is `pro`,
  because Polar would sell an existing subscriber a second subscription. A
  failed Clerk lookup leaves checkout available.
- Two client-IP trust policies coexist: `app/usage_tracker.py` always trusts
  `CF-Connecting-IP`; `app/google_crawlers.py` requires the explicit
  `GOOGLE_CRAWLER_TRUST_CF_CONNECTING_IP` opt-in. Pick one policy deliberately
  for new IP-dependent code.
- Never grant access based on `request.client.host`. The Dockerfile runs
  uvicorn with `--forwarded-allow-ips "*"`, so that value is the leftmost
  `X-Forwarded-For` entry, which the caller controls. Crawler verification
  reads only `CF-Connecting-IP` and fails closed without it.
- `paywall.ts` is wrapped in a parse guard on purpose (class declarations
  re-execute on bfcache/history-restore re-parsing). Do not remove the guard.
- HTMX 4 history restore preserves `document.body` and replaces its children.
  Initialize restored controls after the BODY `htmx:after:swap` with
  `HX-History-Restore-Request`, and retire handlers for the previous form.
  Restored result autoload must use `push_url=false` to preserve Forward.
- `common.ts` can load through both a versioned template URL and the classifier's
  unversioned module import. Both instances must share one document owner for
  Clerk bootstrap, token refresh, and global handlers.
- `htmx.min.js` is vendored in `app/static` and must use `asset_url` like the
  application scripts. An unversioned URL can pair cached HTMX with incompatible
  event handlers after an upgrade. `emptyOutDir: false` in `vite.config.ts`
  protects it from build cleanup.
- The app assumes a single uvicorn worker. The JWKS client, asset versions,
  crawler IP ranges, and the classification queue capacity are all
  process-local. Scaling workers changes their semantics.
- There is no integration test suite. Most tests use mocks, including the checkout
  rate-limit tests. The suite does not prove deployed Qdrant, Redis, or
  OpenRouter connectivity. Manual live helpers live in `utilities/test_*.py`, which
  pytest excludes from collection.
- `/health` requires initialized embedding and Qdrant clients, then probes
  Qdrant only. If `OPENROUTER_API_KEY` is missing, public pages can still serve
  while `/health` returns 503, provided Qdrant startup succeeds. It does not
  check Redis or live OpenRouter requests. A Qdrant startup failure stops the app.
- Patching `tenacity.nap.sleep` does not skip retry waits, because
  `tenacity.Retrying` binds its `sleep` default when the class is defined.
  Patch `tenacity.nap.time.sleep`, as `tests/test_embedder.py` does.
- `.env` is a personal cross-project secrets file (it contains keys unrelated
  to classifast too). Never print, copy, or commit it.
- Checkout endpoints are rate limited per IP via `app/rate_limit.py`
  (fixed-window Redis counter, fails closed with 503). Checkout grace
  (`checkout_grace:*` in Redis) is activated only by the signature-verified
  Polar webhook; the success URL carries no token and grants nothing.
- The homepage and classifier templates load production Clerk scripts and
  Google Analytics. Production Clerk rejects localhost, while analytics may
  still send traffic. The UI can render a fallback `Sign In` link when Clerk
  fails; that link does not prove authentication works. Use a Clerk test
  configuration that accepts the local origin to verify sign-in.
- Template `url_for` links render as absolute URLs with the request origin.
  Browser checks should use accessible names or inspect the URL pathname,
  rather than match an exact relative `href`.
- `app.routes` lists only routes registered directly on the app. FastAPI keeps
  each `include_router` target as an `_IncludedRouter`; read its
  `original_router.routes` to inspect the web, payments, and RapidAPI routes.
- Write middleware as plain ASGI, as `RequestPolicyMiddleware` in `app/main.py`
  is. A `BaseHTTPMiddleware` inside GZip streams every response, so GZip
  compresses bodies under `minimum_size` and removes `Content-Length`.
  `tests/test_request_validation_and_metadata.py` checks both.
- `CachedStaticFiles` must not replace the `ETag` that Starlette sets.
  Starlette compares `If-None-Match` with its own ETag inside `file_response`,
  before `CachedStaticFiles.get_response` adds headers. A replaced ETag turns
  every revalidation into a 200. `tests/test_static_headers.py` covers 304
  responses and changed-file revalidation on the real mount.
- Checkout rate limiting requires Redis 7+ for `EXPIRE NX`. Queue `INCR` and
  `EXPIRE NX` in one transactional pipeline. This assigns missing TTLs, including
  on stranded counters, while preserving existing deadlines. Redis errors must
  still return 503, and counters above the allowance must still return 429.
- Tier-cache lookup fills use `SET EX NX` and reread the winning value.
  Webhook tier updates use authoritative `SETEX`; a lookup completing afterward
  must preserve and return that tier. Upgrade and downgrade overlap tests also
  verify quota behavior without checkout grace.
- `ClassificationExecutor` holds one turn per complete classification, not per
  thread stage. Asynchronous query enhancement between stages keeps the turn.
  Each process admits one active and four waiting classifications
  (`QUEUE_CAPACITY`). The next request raises `ClassificationQueueFull`. The
  fragment and RapidAPI routes log a warning and return 503 with `no-store`.
  An overloaded SSR page falls back to client-side loading with `no-store`
  but stays indexable. Verified Google crawlers get that page as a 503 with
  `Retry-After` instead. Only genuine SSR failures send `noindex`, because
  Google drops a 200 page marked `noindex` but retries a 503.
- A fragment request runs crawler verification, Clerk caller resolution, a
  read-only quota check (`check_usage`), queue admission, the turn, the quota
  charge (`authorize`), and the pipeline. Over-quota callers get the paywall
  without a queue slot. Racing requests can all pass the check, so the charge
  decides. Overflowed and cancelled waiting requests are never charged. Keep
  networked checks out of `authorize`, which holds the only turn. A Clerk key
  fetch can take 30 seconds.
- Cancelling a waiting classification frees its slot without running it.
  Cancelling the active one returns immediately, but the job keeps its slot
  until the running thread stage finishes. Shutdown cancels waiting jobs and
  drains the active one before shared clients close.
- Python 3.14's `asyncio.shield` logs a late failure of the shielded future
  after its waiter is cancelled, even when code retrieves that failure. The
  executor waits with `_wait_through_cancellation` (`asyncio.wait` plus
  explicit retrieval) instead. Keep the raced worker-error regression tests
  when changing these waits.
- Checkout recovery retries two seconds after each completed request and has a
  60-second deadline. An input or change inside the form cancels recovery,
  switches to the existing manual-retry message, and enables Try again.
  Keep displayed status consistent with whether automatic checks are running;
  update only the recovery status paragraph, preserving a fresh ordinary paywall.
  Successful recovery must leave results visible without recreating a warning.
