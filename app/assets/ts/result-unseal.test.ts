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

async function renderLockedResults(): Promise<{ key: string }> {
  const { key, sealed } = await sealCards([
    openCardMarkup("2020", "Rank two valves", "80.00"),
    openCardMarkup("3030", "Rank three hoses", "70.00"),
  ]);
  results().innerHTML = `
    <section data-results-section data-query="pump" data-classifier="NAICS">
      <ul data-result-key-id="${KEY_ID}">
        ${openCardMarkup("1010", "Rank one pumps", "90.00")}
        ${lockCardMarkup(2, sealed[0] ?? "", "80.00")}
        ${lockCardMarkup(3, sealed[1] ?? "", "70.00")}
      </ul>
    </section>`;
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

function swapResults(): void {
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
  document.body.dispatchEvent(
    new CustomEvent("htmx:after:swap", { detail: { ctx } }),
  );
}

function keyResponse(key: string): Response {
  return new Response(JSON.stringify({ key }), {
    status: 200,
    headers: { "Content-Type": "application/json" },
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
});
