import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { extractResultsFromDOM } from "./results-export";

const KEY_ID = "AAECAwQFBgcICQoLDA0ODw";

function toBase64(bytes: Uint8Array): string {
  return btoa(String.fromCharCode(...bytes));
}

// The server seals each card as base64(nonce || ciphertext || tag) under
// one AES-256-GCM key per render.
async function sealCards(
  cards: string[],
): Promise<{ key: string; sealed: string[] }> {
  const rawKey = crypto.getRandomValues(new Uint8Array(32));
  const key = await crypto.subtle.importKey("raw", rawKey, "AES-GCM", false, [
    "encrypt",
  ]);
  const sealed = await Promise.all(
    cards.map(async (card) => {
      const nonce = crypto.getRandomValues(new Uint8Array(12));
      const ciphertext = new Uint8Array(
        await crypto.subtle.encrypt(
          { name: "AES-GCM", iv: nonce },
          key,
          new TextEncoder().encode(card),
        ),
      );
      const payload = new Uint8Array(nonce.length + ciphertext.length);
      payload.set(nonce);
      payload.set(ciphertext, nonce.length);
      return toBase64(payload);
    }),
  );
  return { key: toBase64(rawKey), sealed };
}

function openCardMarkup(code: string, name: string, score: string): string {
  return `
<li role="listitem" data-classification-result data-code="${code}" data-name="${name}" data-score="${score}">
    <div class="score-bar" data-score-bar data-score-width="${score}"></div>
    <div><button type="button" data-copy-original-id="${code}">Copy</button><h3>${name}</h3></div>
</li>`;
}

function lockCardMarkup(rank: number, sealed: string, score: string): string {
  return `<li role="listitem" data-sealed="${sealed}">
    <div class="score-bar" data-score-bar data-score-width="${score}"></div>
    <div data-result-lock><p>Result #${rank} is locked.</p>
      <button type="button" data-upgrade-button>Unlock with Pro</button></div>
  </li>`;
}

async function buildLockedFragment(options?: {
  keyId?: string;
  oobTitle?: string;
}): Promise<{ key: string; html: string }> {
  const { key, sealed } = await sealCards([
    openCardMarkup("2020", "Rank two valves", "80.00"),
    openCardMarkup("3030", "Rank three hoses", "70.00"),
  ]);
  const keyId = options?.keyId ?? KEY_ID;
  const title = options?.oobTitle
    ? `<title id="page-title" hx-swap-oob="true">${options.oobTitle}</title>`
    : "";
  const html = `${title}
    <section data-results-section data-query="pump" data-classifier="NAICS">
      <ul data-result-key-id="${keyId}">
        ${openCardMarkup("1010", "Rank one pumps", "90.00")}
        ${lockCardMarkup(2, sealed[0] ?? "", "80.00")}
        ${lockCardMarkup(3, sealed[1] ?? "", "70.00")}
      </ul>
    </section>`;
  return { key, html };
}

async function renderLockedResults(): Promise<{ key: string }> {
  const { key, html } = await buildLockedFragment();
  results().innerHTML = html;
  return { key };
}

function results(): HTMLElement {
  const element = document.getElementById("results-container");
  if (!element) throw new Error("Missing results container");
  return element;
}

function exportedCodes(): string[] {
  return extractResultsFromDOM(results()).items.map((item) => item.code);
}

// What a visitor sees and can click on each lock card.
function lockCards(): Array<Record<string, unknown>> {
  return Array.from(
    results().querySelectorAll<HTMLElement>("li[data-sealed]"),
  ).map((card) => ({
    sealed: card.dataset["sealed"],
    busy: card.getAttribute("aria-busy"),
    text: card.textContent,
    unlockHidden: card.querySelector<HTMLElement>("[data-upgrade-button]")
      ?.hidden,
  }));
}

function unlockButtons(): HTMLButtonElement[] {
  return Array.from(
    results().querySelectorAll<HTMLButtonElement>("[data-upgrade-button]"),
  );
}

function signIn(tier: string): void {
  const clerk = window.Clerk;
  if (!clerk) throw new Error("Missing Clerk");
  clerk.user = { id: "user_123", publicMetadata: { tier } };
  clerk.session = { getToken: vi.fn(async () => "token_123") };
}

function createResultsContext(
  transport?: typeof window.fetch,
): HtmxRequestContext {
  const ctx: HtmxRequestContext = {
    sourceElement: document.getElementById("classifier-form") as Element,
    target: results(),
    request: {
      action: "/NAICS/fragment",
      method: "GET",
      headers: {},
      body: null,
    },
  };
  if (transport) ctx.fetch = transport;
  return ctx;
}

function swapResults(ctx: HtmxRequestContext = createResultsContext()): void {
  document.body.dispatchEvent(
    new CustomEvent("htmx:after:swap", { detail: { ctx } }),
  );
}

function beforeResultsRequest(ctx: HtmxRequestContext): void {
  document.body.dispatchEvent(
    new CustomEvent("htmx:before:request", { detail: { ctx } }),
  );
}

function settleResults(): void {
  results().dispatchEvent(
    new CustomEvent("htmx:after:settle", { bubbles: true }),
  );
}

function htmlResponse(
  html: string,
  init?: { status?: number; headers?: Record<string, string> },
): Response {
  return new Response(html, {
    status: init?.status ?? 200,
    headers: { "Content-Type": "text/html; charset=utf-8", ...init?.headers },
  });
}

function keyResponse(key: string): Response {
  return new Response(JSON.stringify({ key }), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}

function pendingKeyResponse(signal?: AbortSignal | null): Promise<Response> {
  return new Promise<Response>((_resolve, reject) => {
    signal?.addEventListener("abort", () => reject(signal.reason), {
      once: true,
    });
  });
}

describe("sealed Pro results", () => {
  const errors: string[] = [];
  const onError = (event: ErrorEvent) => {
    errors.push(event.message);
    event.preventDefault();
  };

  beforeEach(() => {
    vi.resetModules();
    errors.length = 0;
    window.addEventListener("error", onError);
    vi.spyOn(console, "warn").mockImplementation(() => {});
    document.body.innerHTML = `
      <form id="classifier-form" hx-get="/NAICS/fragment" data-autoload-enabled="false">
        <textarea id="product_description_area" name="product_description"></textarea>
      </form>
      <section id="results-section"><div id="results-container"></div></section>`;
  });

  afterEach(() => {
    window.removeEventListener("error", onError);
    expect(errors).toEqual([]);
  });

  it("opens a Pro user's sealed cards on page load and makes them exportable", async () => {
    const { key } = await renderLockedResults();
    signIn("pro");
    const fetchMock = vi.fn(async () => keyResponse(key));
    vi.stubGlobal("fetch", fetchMock);
    expect(exportedCodes()).toEqual(["1010"]);

    await import("./classifier");

    await vi.waitFor(() =>
      expect(exportedCodes()).toEqual(["1010", "2020", "3030"]),
    );
    expect(results().querySelector("[data-result-lock]")).toBeNull();
    expect(results().querySelector("[data-sealed]")).toBeNull();
    expect(results().textContent).toContain("Rank two valves");
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledWith(
      `/api/result-key?id=${KEY_ID}`,
      expect.objectContaining({
        headers: { Authorization: "Bearer token_123" },
      }),
    );
    const bars = Array.from(
      results().querySelectorAll<HTMLElement>("li [data-score-bar]"),
    );
    expect(bars.map((bar) => bar.style.width)).toEqual(["90%", "80%", "70%"]);
    expect(
      bars.every((bar) => bar.classList.contains("is-score-bar-visible")),
    ).toBe(true);
  });

  it("opens cards swapped in by a lookup and fetches each render key once", async () => {
    signIn("pro");
    await import("./classifier");
    const { key } = await renderLockedResults();
    let release: (response: Response) => void = () => {};
    const fetchMock = vi.fn(
      () => new Promise<Response>((resolve) => (release = resolve)),
    );
    vi.stubGlobal("fetch", fetchMock);

    swapResults();
    swapResults();
    document.body.dispatchEvent(new CustomEvent("htmx:authReady"));
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    expect(unlockButtons().every((button) => button.hidden)).toBe(true);
    release(keyResponse(key));

    await vi.waitFor(() =>
      expect(exportedCodes()).toEqual(["1010", "2020", "3030"]),
    );
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("opens server-rendered cards once auth is ready", async () => {
    const { key } = await renderLockedResults();
    const fetchMock = vi.fn(async () => keyResponse(key));
    vi.stubGlobal("fetch", fetchMock);
    await import("./classifier");
    expect(fetchMock).not.toHaveBeenCalled();

    signIn("pro");
    document.body.dispatchEvent(new CustomEvent("htmx:authReady"));

    await vi.waitFor(() =>
      expect(exportedCodes()).toEqual(["1010", "2020", "3030"]),
    );
  });

  it.each([
    ["a refused key", async () => new Response(null, { status: 403 })],
    ["a network failure", async () => Promise.reject(new TypeError("offline"))],
    [
      "a key that does not open the cards",
      async () => keyResponse(toBase64(new Uint8Array(32))),
    ],
  ])(
    "leaves lock cards and Unlock buttons intact after %s",
    async (_, respond) => {
      await renderLockedResults();
      const locked = lockCards();
      signIn("pro");
      const fetchMock = vi.fn(respond);
      vi.stubGlobal("fetch", fetchMock);

      await import("./classifier");

      await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
      await vi.waitFor(() => expect(lockCards()).toEqual(locked));
      expect(unlockButtons()).toHaveLength(2);
      expect(unlockButtons().every((button) => !button.hidden)).toBe(true);
      expect(exportedCodes()).toEqual(["1010"]);
    },
  );

  it("leaves results alone for users without Pro", async () => {
    await renderLockedResults();
    const locked = lockCards();
    signIn("free");

    await import("./classifier");
    swapResults();
    document.body.dispatchEvent(new CustomEvent("htmx:authReady"));
    await Promise.resolve();

    expect(fetch).not.toHaveBeenCalled();
    expect(lockCards()).toEqual(locked);
  });

  it("ignores results that were swapped away while the key loaded", async () => {
    const { key } = await renderLockedResults();
    signIn("pro");
    let release: (response: Response) => void = () => {};
    vi.stubGlobal(
      "fetch",
      vi.fn(() => new Promise<Response>((resolve) => (release = resolve))),
    );
    await import("./classifier");
    await vi.waitFor(() => expect(fetch).toHaveBeenCalledTimes(1));

    results().innerHTML = '<p id="next-results">Next lookup</p>';
    release(keyResponse(key));
    await new Promise((resolve) => setTimeout(resolve, 20));

    expect(results().innerHTML).toBe('<p id="next-results">Next lookup</p>');
  });

  it("unseals HTMX result fragments before swap, skips refetch on swap, and animates all score bars on settle", async () => {
    signIn("pro");
    await import("./classifier");
    const { key, html } = await buildLockedFragment({
      oobTitle: "pump - NAICS",
    });
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).startsWith("/api/result-key")) {
        return keyResponse(key);
      }
      return htmlResponse(html, {
        headers: { "HX-Push-Url": "/NAICS?product_description=pump" },
      });
    });
    vi.stubGlobal("fetch", fetchMock);
    const ctx = createResultsContext();

    beforeResultsRequest(ctx);
    expect(ctx.fetch).toBeTypeOf("function");
    const response = await ctx.fetch!("/NAICS/fragment", { method: "GET" });
    const unsealedHtml = await response.text();

    expect(response.status).toBe(200);
    expect(response.headers.get("HX-Push-Url")).toBe(
      "/NAICS?product_description=pump",
    );
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(fetchMock).toHaveBeenCalledWith(
      `/api/result-key?id=${KEY_ID}`,
      expect.objectContaining({
        headers: { Authorization: "Bearer token_123" },
      }),
    );

    const template = document.createElement("template");
    template.innerHTML = unsealedHtml;
    expect(
      template.content.querySelector('title#page-title[hx-swap-oob="true"]')
        ?.textContent,
    ).toBe("pump - NAICS");
    expect(template.content.querySelector("[data-result-lock]")).toBeNull();
    expect(template.content.querySelector("[data-sealed]")).toBeNull();

    results().innerHTML = unsealedHtml;
    expect(exportedCodes()).toEqual(["1010", "2020", "3030"]);
    const bars = Array.from(
      results().querySelectorAll<HTMLElement>("li [data-score-bar]"),
    );
    expect(bars).toHaveLength(3);
    expect(
      bars.some((bar) => bar.classList.contains("is-score-bar-visible")),
    ).toBe(false);

    swapResults(ctx);
    settleResults();
    await Promise.resolve();

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(bars.map((bar) => bar.style.width)).toEqual(["90%", "80%", "70%"]);
    expect(
      bars.map((bar) => bar.style.getPropertyValue("--score-animation-delay")),
    ).toEqual(["0ms", "100ms", "200ms"]);
    expect(
      bars.every((bar) => bar.classList.contains("is-score-bar-visible")),
    ).toBe(true);
  });

  it("falls back to locked HTML on pre-swap 403 and does not refetch on after:swap", async () => {
    signIn("pro");
    await import("./classifier");
    const { html } = await buildLockedFragment();
    const fetchMock = vi.fn(async () => new Response(null, { status: 403 }));
    vi.stubGlobal("fetch", fetchMock);
    const ctx = createResultsContext(vi.fn(async () => htmlResponse(html)));

    beforeResultsRequest(ctx);
    const response = await ctx.fetch!("/NAICS/fragment", { method: "GET" });
    results().innerHTML = await response.text();

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(lockCards()).toHaveLength(2);
    expect(unlockButtons().every((button) => !button.hidden)).toBe(true);

    swapResults(ctx);
    await new Promise((resolve) => setTimeout(resolve, 20));

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(lockCards()).toHaveLength(2);
    expect(unlockButtons().every((button) => !button.hidden)).toBe(true);
    expect(exportedCodes()).toEqual(["1010"]);
  });

  it.each([
    ["cancellation", undefined],
    ["timeout", "timeout"],
  ])(
    "aborts the key request without warning on pre-swap %s",
    async (_, reason) => {
      signIn("pro");
      await import("./classifier");
      const { html } = await buildLockedFragment();
      let keySignal: AbortSignal | null | undefined;
      const fetchMock = vi.fn(
        (_input: RequestInfo | URL, init?: RequestInit) => {
          keySignal = init?.signal;
          return pendingKeyResponse(init?.signal);
        },
      );
      vi.stubGlobal("fetch", fetchMock);
      const ctx = createResultsContext(vi.fn(async () => htmlResponse(html)));
      const controller = new AbortController();

      beforeResultsRequest(ctx);
      const pending = ctx.fetch!("/NAICS/fragment", {
        method: "GET",
        signal: controller.signal,
      });
      await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));

      controller.abort(reason);

      if (reason === undefined) {
        await expect(pending).rejects.toMatchObject({ name: "AbortError" });
      } else {
        await expect(pending).rejects.toBe(reason);
      }
      await Promise.resolve();
      expect(keySignal?.aborted).toBe(true);
      expect(console.warn).not.toHaveBeenCalled();
    },
  );

  it("rejects immediately without fetching a key when the pre-swap signal is already aborted", async () => {
    signIn("pro");
    await import("./classifier");
    const { html } = await buildLockedFragment();
    const fetchMock = vi.fn(async () => keyResponse("unused"));
    vi.stubGlobal("fetch", fetchMock);
    const ctx = createResultsContext(vi.fn(async () => htmlResponse(html)));
    const controller = new AbortController();
    controller.abort("timeout");

    beforeResultsRequest(ctx);
    await expect(
      ctx.fetch!("/NAICS/fragment", {
        method: "GET",
        signal: controller.signal,
      }),
    ).rejects.toBe("timeout");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("retries the same cached key cleanly after cancelling a stalled key request", async () => {
    signIn("pro");
    await import("./classifier");
    const { key, html } = await buildLockedFragment();
    let firstSignal: AbortSignal | null | undefined;
    const fetchMock = vi.fn(
      (_input: RequestInfo | URL, init?: RequestInit) => {
        if (fetchMock.mock.calls.length === 1) {
          firstSignal = init?.signal;
          return new Promise<Response>(() => {});
        }
        return Promise.resolve(keyResponse(key));
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const firstCtx = createResultsContext(
      vi.fn(async () => htmlResponse(html)),
    );
    const controller = new AbortController();
    beforeResultsRequest(firstCtx);
    const firstPending = firstCtx.fetch!("/NAICS/fragment", {
      method: "GET",
      signal: controller.signal,
    });
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));

    controller.abort();
    await expect(firstPending).rejects.toMatchObject({ name: "AbortError" });
    expect(firstSignal?.aborted).toBe(true);

    const retryCtx = createResultsContext(
      vi.fn(async () => htmlResponse(html)),
    );
    beforeResultsRequest(retryCtx);
    const retryResponse = await retryCtx.fetch!("/NAICS/fragment", {
      method: "GET",
    });
    results().innerHTML = await retryResponse.text();

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(exportedCodes()).toEqual(["1010", "2020", "3030"]);
    expect(lockCards()).toEqual([]);
  });

  it("falls back to locked HTML when the key request times out and allows a later retry", async () => {
    vi.useFakeTimers();
    try {
      signIn("pro");
      await import("./classifier");
      const { key, html } = await buildLockedFragment();
      let firstSignal: AbortSignal | null | undefined;
      const fetchMock = vi.fn(
        (_input: RequestInfo | URL, init?: RequestInit) => {
          if (fetchMock.mock.calls.length === 1) {
            firstSignal = init?.signal;
            return pendingKeyResponse(init?.signal);
          }
          return Promise.resolve(keyResponse(key));
        },
      );
      vi.stubGlobal("fetch", fetchMock);

      const firstCtx = createResultsContext(
        vi.fn(async () => htmlResponse(html)),
      );
      beforeResultsRequest(firstCtx);
      const pending = firstCtx.fetch!("/NAICS/fragment", { method: "GET" });
      await vi.advanceTimersByTimeAsync(5000);
      const response = await pending;
      results().innerHTML = await response.text();
      swapResults(firstCtx);

      expect(firstSignal?.aborted).toBe(true);
      expect(fetchMock).toHaveBeenCalledTimes(1);
      expect(lockCards()).toHaveLength(2);
      expect(unlockButtons().every((button) => !button.hidden)).toBe(true);

      const retryCtx = createResultsContext(
        vi.fn(async () => htmlResponse(html)),
      );
      beforeResultsRequest(retryCtx);
      const retryResponse = await retryCtx.fetch!("/NAICS/fragment", {
        method: "GET",
      });
      results().innerHTML = await retryResponse.text();

      expect(fetchMock).toHaveBeenCalledTimes(2);
      expect(exportedCodes()).toEqual(["1010", "2020", "3030"]);
    } finally {
      vi.useRealTimers();
    }
  });

  it("falls back to locked HTML at 5 seconds when token refresh stalls", async () => {
    vi.useFakeTimers();
    try {
      signIn("pro");
      window.Clerk!.session = {
        getToken: vi.fn(() => new Promise<string | null>(() => {})),
      };
      await import("./classifier");
      const { html } = await buildLockedFragment();
      const fetchMock = vi.fn(async () => keyResponse("unused"));
      vi.stubGlobal("fetch", fetchMock);

      const ctx = createResultsContext(vi.fn(async () => htmlResponse(html)));
      beforeResultsRequest(ctx);
      const pending = ctx.fetch!("/NAICS/fragment", { method: "GET" });
      await vi.advanceTimersByTimeAsync(5000);
      const response = await pending;
      results().innerHTML = await response.text();

      expect(fetchMock).not.toHaveBeenCalled();
      expect(lockCards()).toHaveLength(2);
      expect(unlockButtons().every((button) => !button.hidden)).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });

  it("skips pre-swap key fetches for non-Pro users and non-OK responses", async () => {
    const { html } = await buildLockedFragment();
    const fetchMock = vi.fn(async () => keyResponse("unused"));
    vi.stubGlobal("fetch", fetchMock);

    signIn("free");
    await import("./classifier");
    const freeCtx = createResultsContext(vi.fn(async () => htmlResponse(html)));
    beforeResultsRequest(freeCtx);
    const freeResponse = await freeCtx.fetch!("/NAICS/fragment", {
      method: "GET",
    });
    expect(await freeResponse.text()).toBe(html);

    signIn("pro");
    const errorCtx = createResultsContext(
      vi.fn(async () => htmlResponse("error", { status: 500 })),
    );
    beforeResultsRequest(errorCtx);
    const errorResponse = await errorCtx.fetch!("/NAICS/fragment", {
      method: "GET",
    });
    expect(errorResponse.status).toBe(500);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("unseals before swap when Pro signs in while a request started before authReady is in flight", async () => {
    const clerk = window.Clerk;
    if (!clerk) throw new Error("Missing Clerk");
    await import("./classifier");
    window.__authReady = false;
    delete window.Clerk;
    const { key, html } = await buildLockedFragment();
    const fetchMock = vi.fn(async () => keyResponse(key));
    vi.stubGlobal("fetch", fetchMock);

    let resolveTransport: (response: Response) => void = () => {};
    const transport = vi.fn(
      () => new Promise<Response>((resolve) => (resolveTransport = resolve)),
    );
    const ctx = createResultsContext(transport);
    beforeResultsRequest(ctx);
    expect(ctx.fetch).not.toBe(transport);
    const pending = ctx.fetch!("/NAICS/fragment", { method: "GET" });

    window.Clerk = clerk;
    signIn("pro");
    window.__authReady = true;
    resolveTransport(htmlResponse(html));

    const response = await pending;
    results().innerHTML = await response.text();
    expect(exportedCodes()).toEqual(["1010", "2020", "3030"]);
    expect(results().querySelector("[data-result-lock]")).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);

    swapResults(ctx);
    await Promise.resolve();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("unseals swapped cards on htmx:authReady when a request finishes before Clerk resolves", async () => {
    const clerk = window.Clerk;
    if (!clerk) throw new Error("Missing Clerk");
    await import("./classifier");
    window.__authReady = false;
    delete window.Clerk;
    const { key, html } = await buildLockedFragment();
    const fetchMock = vi.fn(async () => keyResponse(key));
    vi.stubGlobal("fetch", fetchMock);

    const transport = vi.fn(async () => htmlResponse(html));
    const ctx = createResultsContext(transport);
    beforeResultsRequest(ctx);
    expect(ctx.fetch).not.toBe(transport);
    const response = await ctx.fetch!("/NAICS/fragment", { method: "GET" });
    results().innerHTML = await response.text();
    swapResults(ctx);

    expect(fetchMock).not.toHaveBeenCalled();
    expect(exportedCodes()).toEqual(["1010"]);
    expect(lockCards()).toHaveLength(2);

    window.Clerk = clerk;
    signIn("pro");
    window.__authReady = true;
    document.body.dispatchEvent(new CustomEvent("htmx:authReady"));

    await vi.waitFor(() =>
      expect(exportedCodes()).toEqual(["1010", "2020", "3030"]),
    );
    expect(results().querySelector("[data-result-lock]")).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("animates freshly opened live-DOM score bars across two animation frames", async () => {
    const frames: FrameRequestCallback[] = [];
    const raf = vi.fn((callback: FrameRequestCallback) => {
      frames.push(callback);
      return frames.length;
    });
    vi.stubGlobal("requestAnimationFrame", raf);
    const flushFrame = () => {
      frames.splice(0, frames.length).forEach((callback) => callback(0));
    };

    const { key } = await renderLockedResults();
    vi.stubGlobal("fetch", vi.fn(async () => keyResponse(key)));

    await import("./classifier");
    flushFrame();
    flushFrame();

    const rankOneBar = results().querySelector<HTMLElement>(
      'li[data-code="1010"] [data-score-bar]',
    );
    const lockBars = Array.from(
      results().querySelectorAll<HTMLElement>(
        "li[data-sealed] [data-score-bar]",
      ),
    );
    expect(rankOneBar?.classList.contains("is-score-bar-visible")).toBe(true);

    signIn("pro");
    document.body.dispatchEvent(new CustomEvent("htmx:authReady"));
    await vi.waitFor(() =>
      expect(exportedCodes()).toEqual(["1010", "2020", "3030"]),
    );

    const openedBars = Array.from(
      results().querySelectorAll<HTMLElement>(
        'li[data-code="2020"] [data-score-bar], li[data-code="3030"] [data-score-bar]',
      ),
    );
    expect(openedBars).toHaveLength(2);
    expect(openedBars[0]).not.toBe(lockBars[0]);
    expect(openedBars[1]).not.toBe(lockBars[1]);
    expect(openedBars.map((bar) => bar.style.width)).toEqual(["80%", "70%"]);
    expect(
      openedBars.some((bar) => bar.classList.contains("is-score-bar-visible")),
    ).toBe(false);

    flushFrame();
    expect(
      openedBars.some((bar) => bar.classList.contains("is-score-bar-visible")),
    ).toBe(false);

    flushFrame();
    expect(
      openedBars.every((bar) => bar.classList.contains("is-score-bar-visible")),
    ).toBe(true);
    expect(rankOneBar?.classList.contains("is-score-bar-visible")).toBe(true);
  });
});
