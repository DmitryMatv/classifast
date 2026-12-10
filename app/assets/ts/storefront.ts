import "./types/globals";

const CHECKOUT_TIMEOUT_MS = 30000;
const ERROR_RESTORE_DELAY_MS = 3000;

type ButtonCheckoutState = {
  originalHtml: string;
  originalDisabled: boolean;
  controller: AbortController | null;
  restoreTimeout: ReturnType<typeof setTimeout> | null;
  busy: boolean;
};

const checkoutStates = new Map<HTMLButtonElement, ButtonCheckoutState>();

function redirectToStorefrontUrl(url: string): void {
  if (window.__storefrontNavigate) {
    window.__storefrontNavigate(url);
    return;
  }

  window.location.assign(url);
}

function restoreButton(button: HTMLButtonElement): void {
  const state = checkoutStates.get(button);
  if (!state) return;

  const controller = state.controller;
  state.controller = null;
  controller?.abort();

  if (state.restoreTimeout !== null) {
    clearTimeout(state.restoreTimeout);
    state.restoreTimeout = null;
  }

  button.innerHTML = state.originalHtml;
  button.disabled = state.originalDisabled;
  checkoutStates.delete(button);
}

function abortInFlightCheckouts(): void {
  for (const state of checkoutStates.values()) {
    if (!state.controller) continue;
    const controller = state.controller;
    state.controller = null;
    controller.abort();
  }
}

function restoreAllButtons(): void {
  for (const button of Array.from(checkoutStates.keys())) {
    restoreButton(button);
  }
}

async function startCheckout(button: HTMLButtonElement): Promise<void> {
  const slug = button.dataset["mappingSlug"];
  if (!slug) return;

  let state = checkoutStates.get(button);
  if (state?.busy) return;

  if (state && state.restoreTimeout !== null) {
    clearTimeout(state.restoreTimeout);
    state.restoreTimeout = null;
  }

  if (!state) {
    state = {
      originalHtml: button.innerHTML,
      originalDisabled: button.disabled,
      controller: null,
      restoreTimeout: null,
      busy: true,
    };
    checkoutStates.set(button, state);
  } else {
    state.busy = true;
  }

  const returnUrl = new URL(
    button.dataset["returnUrl"] || window.location.href,
    window.location.origin,
  ).toString();

  const controller = new AbortController();
  state.controller = controller;

  const timeoutId = setTimeout(
    () => controller.abort(),
    CHECKOUT_TIMEOUT_MS,
  );
  const aborted = new Promise<never>((_resolve, reject) => {
    controller.signal.addEventListener(
      "abort",
      () => reject(new DOMException("Checkout timed out", "AbortError")),
      { once: true },
    );
  });

  button.disabled = true;
  button.innerHTML = "Preparing...";

  try {
    const url = await Promise.race([
      aborted,
      (async () => {
        const response = await fetch("/api/create-mapping-checkout", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          signal: controller.signal,
          body: JSON.stringify({
            slug,
            return_url: returnUrl,
          }),
        });

        if (!response.ok) {
          throw new Error("Checkout creation failed");
        }

        const data = (await response.json()) as { url?: string };
        if (!data.url) {
          throw new Error("No checkout URL returned");
        }

        return data.url;
      })(),
    ]);

    if (state.controller !== controller) return;
    redirectToStorefrontUrl(url);
    if (state.controller === controller) {
      state.controller = null;
    }
  } catch (error: unknown) {
    if (state.controller !== controller) return;
    state.controller = null;
    state.busy = false;

    console.error("Mapping checkout failed:", error);
    button.innerHTML = "Error - Try again";
    button.disabled = false;

    state.restoreTimeout = setTimeout(() => {
      restoreButton(button);
    }, ERROR_RESTORE_DELAY_MS);
  } finally {
    clearTimeout(timeoutId);
  }
}

function initializeBuyButtons(): void {
  const buttons = document.querySelectorAll<HTMLButtonElement>(
    "[data-mapping-buy-button]",
  );

  buttons.forEach((button) => {
    const replacement = button.cloneNode(true) as HTMLButtonElement;
    button.parentNode?.replaceChild(replacement, button);
    replacement.addEventListener("click", async (event) => {
      event.preventDefault();
      await startCheckout(replacement);
    });
  });
}

function showCheckoutSuccessMessage(): void {
  const successBanners = document.querySelectorAll<HTMLElement>(
    "[data-storefront-success]",
  );

  if (!successBanners.length) return;

  successBanners.forEach((banner) => {
    banner.classList.remove("hidden");
  });
}

function cleanupCheckoutParams(): void {
  const url = new URL(window.location.href);
  const params = url.searchParams;
  const isCheckoutSuccess = params.get("checkout") === "success";

  if (!isCheckoutSuccess) return;

  showCheckoutSuccessMessage();

  params.delete("checkout");
  params.delete("checkout_token");
  params.delete("customer_session_token");

  const cleanUrl = `${url.pathname}${params.toString() ? `?${params.toString()}` : ""}${url.hash}`;
  window.history.replaceState({}, "", cleanUrl);
}

export function initStorefront(): void {
  if (window.__storefrontInitialized) return;
  window.__storefrontInitialized = true;

  window.__storefrontLifecycleAbort?.abort();
  const lifecycle = new AbortController();
  window.__storefrontLifecycleAbort = lifecycle;

  window.addEventListener(
    "pagehide",
    () => {
      abortInFlightCheckouts();
    },
    { signal: lifecycle.signal },
  );
  window.addEventListener(
    "pageshow",
    () => {
      restoreAllButtons();
    },
    { signal: lifecycle.signal },
  );

  cleanupCheckoutParams();
  initializeBuyButtons();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", () => {
    initStorefront();
  });
} else {
  initStorefront();
}
