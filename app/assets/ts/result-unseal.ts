import { ClerkAuth } from "./common";

const NONCE_BYTES = 12;
const RESULT_KEY_TIMEOUT_MS = 5000;

type KeyRequest = {
  promise: Promise<CryptoKey>;
  controller: AbortController;
  waiters: number;
};

const keyRequests = new Map<string, KeyRequest>();

export function isProUser(): boolean {
  return window.Clerk?.user?.publicMetadata?.tier === "pro";
}

function decodeBase64(value: string): Uint8Array<ArrayBuffer> {
  return Uint8Array.from(atob(value), (char) => char.charCodeAt(0));
}

async function fetchResultKey(
  keyId: string,
  signal: AbortSignal,
): Promise<CryptoKey> {
  const token =
    ClerkAuth.getCachedAuthToken() ?? (await ClerkAuth.refreshAuthToken());
  signal.throwIfAborted();
  if (!token) throw new Error("No Clerk token for the result key");
  const response = await fetch(
    `/api/result-key?id=${encodeURIComponent(keyId)}`,
    {
      headers: { Authorization: `Bearer ${token}` },
      cache: "no-store",
      signal,
    },
  );
  signal.throwIfAborted();
  if (!response.ok)
    throw new Error(`Result key request failed with ${response.status}`);
  const data: unknown = await response.json();
  signal.throwIfAborted();
  if (
    typeof data !== "object" ||
    data === null ||
    !("key" in data) ||
    typeof data.key !== "string"
  ) {
    throw new Error("Result key response has no key");
  }
  return crypto.subtle.importKey(
    "raw",
    decodeBase64(data.key),
    "AES-GCM",
    false,
    ["decrypt"],
  );
}

function getResultKey(
  keyId: string,
  signal?: AbortSignal,
): Promise<CryptoKey> {
  if (signal?.aborted) return Promise.reject(signal.reason);
  let entry = keyRequests.get(keyId);
  if (!entry) {
    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => {
      if (keyRequests.get(keyId) === created) keyRequests.delete(keyId);
      controller.abort(new Error("Result key request timed out"));
    }, RESULT_KEY_TIMEOUT_MS);
    controller.signal.addEventListener(
      "abort",
      () => window.clearTimeout(timeoutId),
      { once: true },
    );
    const created: KeyRequest = {
      controller,
      waiters: 0,
      promise: fetchResultKey(keyId, controller.signal).finally(() => {
        window.clearTimeout(timeoutId);
        if (keyRequests.get(keyId) === created) keyRequests.delete(keyId);
      }),
    };
    keyRequests.set(keyId, created);
    entry = created;
  }
  const active = entry;
  active.waiters += 1;
  let released = false;
  const release = (abortIfUnused: boolean) => {
    if (released) return;
    released = true;
    active.waiters -= 1;
    if (abortIfUnused && active.waiters === 0) {
      if (keyRequests.get(keyId) === active) keyRequests.delete(keyId);
      active.controller.abort();
    }
  };
  if (!signal) {
    return active.promise.finally(() => release(false));
  }
  return new Promise<CryptoKey>((resolve, reject) => {
    const onAbort = () => {
      release(true);
      reject(signal.reason);
    };
    signal.addEventListener("abort", onAbort, { once: true });
    active.promise.then(resolve, reject).finally(() => {
      signal.removeEventListener("abort", onAbort);
      release(false);
    });
  });
}

async function openCard(key: CryptoKey, sealed: string): Promise<HTMLElement> {
  const payload = decodeBase64(sealed);
  const plaintext = await crypto.subtle.decrypt(
    { name: "AES-GCM", iv: payload.subarray(0, NONCE_BYTES) },
    key,
    payload.subarray(NONCE_BYTES),
  );
  const template = document.createElement("template");
  template.innerHTML = new TextDecoder().decode(plaintext);
  const card = template.content.firstElementChild;
  if (
    !(card instanceof HTMLElement) ||
    card.localName !== "li" ||
    !card.hasAttribute("data-classification-result")
  )
    throw new Error("Sealed result is not a result card");
  return card;
}

function setUnsealing(card: Element, unsealing: boolean): void {
  if (unsealing) card.setAttribute("aria-busy", "true");
  else card.removeAttribute("aria-busy");
  for (const button of card.querySelectorAll<HTMLElement>(
    "[data-upgrade-button]",
  ))
    button.hidden = unsealing;
}

export async function unsealResults(
  root: ParentNode,
  signal?: AbortSignal,
): Promise<HTMLElement[]> {
  signal?.throwIfAborted();
  if (!isProUser()) return [];
  const list = root.querySelector<HTMLElement>("[data-result-key-id]");
  const keyId = list?.dataset["resultKeyId"];
  if (!list || !keyId) return [];
  const cards = Array.from(
    list.querySelectorAll<HTMLElement>("li[data-sealed]"),
  );
  if (cards.length === 0) return [];

  const isLive = root instanceof Element && root.isConnected;
  if (isLive) cards.forEach((card) => setUnsealing(card, true));
  let key: CryptoKey;
  try {
    key = await getResultKey(keyId, signal);
    signal?.throwIfAborted();
  } catch (error: unknown) {
    if (isLive) cards.forEach((card) => setUnsealing(card, false));
    if (signal?.aborted) throw signal.reason;
    console.warn("Could not unlock Pro results:", error);
    return [];
  }
  const opened = await Promise.all(
    cards.map(async (card) => {
      try {
        const next = await openCard(key, card.dataset["sealed"] ?? "");
        if (signal?.aborted) {
          if (isLive) setUnsealing(card, false);
          return null;
        }
        if (isLive && !card.isConnected) return null;
        card.replaceWith(next);
        return next;
      } catch (error: unknown) {
        if (isLive) setUnsealing(card, false);
        if (!signal?.aborted) console.warn("Could not open a Pro result:", error);
        return null;
      }
    }),
  );
  signal?.throwIfAborted();
  return opened.filter((card): card is HTMLElement => card !== null);
}

export async function unsealResultsHtml(
  html: string,
  signal?: AbortSignal,
): Promise<string> {
  signal?.throwIfAborted();
  if (!html.includes("data-result-key-id") || !html.includes("data-sealed")) {
    return html;
  }
  const template = document.createElement("template");
  template.innerHTML = html;
  const opened = await unsealResults(template.content, signal);
  return opened.length > 0 ? template.innerHTML : html;
}
