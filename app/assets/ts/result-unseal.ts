import { ClerkAuth } from "./common";

const NONCE_BYTES = 12;
const RESULT_KEY_TIMEOUT_MS = 5000;
const keyRequests = new Map<string, Promise<CryptoKey>>();

export function isProUser(): boolean {
  return window.Clerk?.user?.publicMetadata?.tier === "pro";
}

function raceAbort<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) return Promise.reject(signal.reason);
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(signal.reason);
    signal.addEventListener("abort", onAbort, { once: true });
    promise
      .then(resolve, reject)
      .finally(() => signal.removeEventListener("abort", onAbort));
  });
}

function decodeBase64(value: string): Uint8Array<ArrayBuffer> {
  return Uint8Array.from(atob(value), (char) => char.charCodeAt(0));
}

async function fetchResultKey(
  keyId: string,
  callerSignal?: AbortSignal,
): Promise<CryptoKey> {
  callerSignal?.throwIfAborted();
  const controller = new AbortController();
  const { signal } = controller;
  const onCallerAbort = () => controller.abort(callerSignal?.reason);
  callerSignal?.addEventListener("abort", onCallerAbort, { once: true });
  const timeoutId = window.setTimeout(
    () => controller.abort(new Error("Result key request timed out")),
    RESULT_KEY_TIMEOUT_MS,
  );
  try {
    const token =
      ClerkAuth.getCachedAuthToken() ??
      (await raceAbort(ClerkAuth.refreshAuthToken(), signal));
    signal.throwIfAborted();
    if (!token) throw new Error("No Clerk token for the result key");
    const response = await raceAbort(
      fetch(`/api/result-key?id=${encodeURIComponent(keyId)}`, {
        headers: { Authorization: `Bearer ${token}` },
        cache: "no-store",
        signal,
      }),
      signal,
    );
    if (!response.ok)
      throw new Error(`Result key request failed with ${response.status}`);
    const data: unknown = await raceAbort(response.json(), signal);
    if (
      typeof data !== "object" ||
      data === null ||
      !("key" in data) ||
      typeof data.key !== "string"
    ) {
      throw new Error("Result key response has no key");
    }
    return await crypto.subtle.importKey(
      "raw",
      decodeBase64(data.key),
      "AES-GCM",
      false,
      ["decrypt"],
    );
  } finally {
    window.clearTimeout(timeoutId);
    callerSignal?.removeEventListener("abort", onCallerAbort);
  }
}

function getResultKey(keyId: string): Promise<CryptoKey> {
  let request = keyRequests.get(keyId);
  if (!request) {
    request = fetchResultKey(keyId).finally(() => keyRequests.delete(keyId));
    keyRequests.set(keyId, request);
  }
  return request;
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

function findSealedCards(
  root: ParentNode,
): { keyId: string; cards: HTMLElement[] } | null {
  const list = root.querySelector<HTMLElement>("[data-result-key-id]");
  const keyId = list?.dataset["resultKeyId"];
  if (!list || !keyId) return null;
  const cards = Array.from(
    list.querySelectorAll<HTMLElement>("li[data-sealed]"),
  );
  return cards.length > 0 ? { keyId, cards } : null;
}

export async function unsealResults(
  container: Element,
): Promise<HTMLElement[]> {
  if (!isProUser()) return [];
  const sealed = findSealedCards(container);
  if (!sealed) return [];

  sealed.cards.forEach((card) => setUnsealing(card, true));
  let key: CryptoKey;
  try {
    key = await getResultKey(sealed.keyId);
  } catch (error: unknown) {
    console.warn("Could not unlock Pro results:", error);
    sealed.cards.forEach((card) => setUnsealing(card, false));
    return [];
  }
  const opened = await Promise.all(
    sealed.cards.map(async (card) => {
      try {
        const next = await openCard(key, card.dataset["sealed"] ?? "");
        if (!card.isConnected) return null;
        card.replaceWith(next);
        return next;
      } catch (error: unknown) {
        console.warn("Could not open a Pro result:", error);
        setUnsealing(card, false);
        return null;
      }
    }),
  );
  return opened.filter((card): card is HTMLElement => card !== null);
}

export async function unsealResultsHtml(
  html: string,
  signal?: AbortSignal,
): Promise<string> {
  signal?.throwIfAborted();
  if (
    !isProUser() ||
    !html.includes("data-result-key-id") ||
    !html.includes("data-sealed")
  ) {
    return html;
  }
  const template = document.createElement("template");
  template.innerHTML = html;
  const sealed = findSealedCards(template.content);
  if (!sealed) return html;

  let key: CryptoKey;
  try {
    key = await fetchResultKey(sealed.keyId, signal);
  } catch (error: unknown) {
    if (signal?.aborted) throw signal.reason;
    console.warn("Could not unlock Pro results:", error);
    return html;
  }
  signal?.throwIfAborted();
  let openedCount = 0;
  await Promise.all(
    sealed.cards.map(async (card) => {
      try {
        const next = await openCard(key, card.dataset["sealed"] ?? "");
        if (signal?.aborted) return;
        card.replaceWith(next);
        openedCount += 1;
      } catch (error: unknown) {
        if (!signal?.aborted)
          console.warn("Could not open a Pro result:", error);
      }
    }),
  );
  signal?.throwIfAborted();
  return openedCount > 0 ? template.innerHTML : html;
}
