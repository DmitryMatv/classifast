import { ClerkAuth } from "./common";

// Every visitor gets the same cached results. Locked ranks carry their full
// card encrypted in data-sealed; a Pro browser fetches the render's key and
// swaps each lock card for the card it seals.

const NONCE_BYTES = 12;
// Overlapping passes over one render (a swap, auth ready, a history
// restore) share its key request.
const keyRequests = new Map<string, Promise<CryptoKey>>();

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

async function openCard(key: CryptoKey, sealed: string): Promise<Element> {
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
    card?.localName !== "li" ||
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

// The lock card's score bar already has its width and animation state, so
// it moves into the opened card instead of restarting from zero.
function replaceCard(lockCard: Element, opened: Element): void {
  const scoreBar = lockCard.querySelector("[data-score-bar]");
  if (scoreBar) opened.querySelector("[data-score-bar]")?.replaceWith(scoreBar);
  lockCard.replaceWith(opened);
}

/**
 * Open the sealed result cards in `container` for a Pro user. Any failure
 * leaves the lock card as it was, so its Unlock button still works.
 * Never rejects.
 */
export async function unsealResults(container: Element): Promise<void> {
  if (window.Clerk?.user?.publicMetadata?.tier !== "pro") return;
  const list = container.querySelector<HTMLElement>("[data-result-key-id]");
  const keyId = list?.dataset["resultKeyId"];
  if (!list || !keyId) return;
  const cards = Array.from(
    list.querySelectorAll<HTMLElement>("li[data-sealed]"),
  );
  if (cards.length === 0) return;

  cards.forEach((card) => setUnsealing(card, true));
  let key: CryptoKey;
  try {
    key = await getResultKey(keyId);
  } catch (error: unknown) {
    console.warn("Could not unlock Pro results:", error);
    cards.forEach((card) => setUnsealing(card, false));
    return;
  }
  await Promise.all(
    cards.map(async (card) => {
      try {
        const opened = await openCard(key, card.dataset["sealed"] ?? "");
        replaceCard(card, opened);
      } catch (error: unknown) {
        console.warn("Could not open a Pro result:", error);
        setUnsealing(card, false);
      }
    }),
  );
}
