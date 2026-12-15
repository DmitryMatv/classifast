import { ClerkAuth } from "./common";

const NONCE_BYTES = 12;
const keyRequests = new Map<string, Promise<CryptoKey>>();

export function isProUser(): boolean {
  return window.Clerk?.user?.publicMetadata?.tier === "pro";
}

function raceAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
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

async function fetchResultKey(keyId: string): Promise<CryptoKey> {
  const token =
    ClerkAuth.getCachedAuthToken() ?? (await ClerkAuth.refreshAuthToken());
  if (!token) throw new Error("No Clerk token for the result key");
  const response = await fetch(
    `/api/result-key?id=${encodeURIComponent(keyId)}`,
    { headers: { Authorization: `Bearer ${token}` }, cache: "no-store" },
  );
  if (!response.ok)
    throw new Error(`Result key request failed with ${response.status}`);
  const data: unknown = await response.json();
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

export async function unsealResults(root: ParentNode): Promise<HTMLElement[]> {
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
    key = await getResultKey(keyId);
  } catch (error: unknown) {
    console.warn("Could not unlock Pro results:", error);
    if (isLive) cards.forEach((card) => setUnsealing(card, false));
    return [];
  }
  const opened = await Promise.all(
    cards.map(async (card) => {
      try {
        const next = await openCard(key, card.dataset["sealed"] ?? "");
        if (isLive && !card.isConnected) return null;
        card.replaceWith(next);
        return next;
      } catch (error: unknown) {
        console.warn("Could not open a Pro result:", error);
        if (isLive) setUnsealing(card, false);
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
  if (!html.includes("data-result-key-id") || !html.includes("data-sealed")) {
    return html;
  }
  const template = document.createElement("template");
  template.innerHTML = html;
  const opened = await raceAbort(unsealResults(template.content), signal);
  return opened.length > 0 ? template.innerHTML : html;
}
