import { afterEach, beforeEach, vi } from "vitest";

function createMatchMediaMock(): typeof window.matchMedia {
  return vi.fn((query: string): MediaQueryList => {
    return {
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(() => false),
    };
  });
}

function createHtmxMock(): HtmxInstance {
  return {
    trigger: vi.fn(),
    process: vi.fn(),
    ajax: vi.fn(async () => {}),
  };
}

function createClerkMock(): ClerkInstance {
  return {
    load: vi.fn(async (_options?: ClerkLoadOptions) => {}),
    addListener: vi.fn(() => vi.fn()),
    mountUserButton: vi.fn(),
    openSignIn: vi.fn(),
    openSignUp: vi.fn(),
    openGoogleOneTap: vi.fn(),
  };
}

function ensureJsdomWebStorage(): void {
  // Node 25+ defines globalThis.localStorage/sessionStorage getters, causing
  // Vitest's jsdom populateGlobal to skip copying jsdom's Storage instances.
  const jsdomWindow = (
    globalThis as typeof globalThis & {
      jsdom?: { window?: { localStorage?: Storage; sessionStorage?: Storage } };
    }
  ).jsdom?.window;
  if (!jsdomWindow) return;

  for (const key of ["localStorage", "sessionStorage"] as const) {
    const storage = jsdomWindow[key];
    if (!storage) continue;
    Object.defineProperty(window, key, {
      configurable: true,
      writable: true,
      value: storage,
    });
  }
}

ensureJsdomWebStorage();

beforeEach(() => {
  ensureJsdomWebStorage();
  window.__commonLifecycleAbort?.abort();
  window.__classifierLifecycleAbort?.abort();
  window.__classifierHistoryAbort?.abort();
  window.__storefrontLifecycleAbort?.abort();
  delete window.__commonLifecycleAbort;
  delete window.__commonController;
  delete window.__classifierLifecycleAbort;
  delete window.__classifierHistoryAbort;
  delete window.__storefrontLifecycleAbort;
  delete window.__checkoutRecoveryActive;
  delete window.__checkoutReturnUrl;
  document.body.innerHTML = "";
  document.head.innerHTML = "";
  document.documentElement.className = "";
  try {
    window.localStorage.clear();
  } catch {}
  try {
    window.sessionStorage.clear();
  } catch {}

  delete window.__authReady;
  delete window.__clerkAuthListenerRegistered;
  delete window.__clerkInteractionListenersRegistered;
  delete window.__clerkScriptFailed;
  delete window.__internal_ClerkUICtor;
  delete window.__initPaywall;
  delete window.__paywallClerkListenerRegistered;
  delete window.__paywallInitialized;
  delete window.__paywallNavigate;
  delete window.__paywallScriptParsed;
  delete window.__storefrontInitialized;
  delete window.__storefrontNavigate;
  delete window.ShareLink;

  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    writable: true,
    value: createMatchMediaMock(),
  });

  Object.defineProperty(window, "requestAnimationFrame", {
    configurable: true,
    writable: true,
    value: vi.fn((callback: FrameRequestCallback) => {
      callback(0);
      return 1;
    }),
  });

  vi.stubGlobal("requestAnimationFrame", window.requestAnimationFrame);

  Object.defineProperty(window, "scrollTo", {
    configurable: true,
    writable: true,
    value: vi.fn(),
  });

  Object.defineProperty(document, "execCommand", {
    configurable: true,
    writable: true,
    value: vi.fn(() => true),
  });

  Object.defineProperty(HTMLFormElement.prototype, "requestSubmit", {
    configurable: true,
    writable: true,
    value: vi.fn(),
  });

  Object.defineProperty(navigator, "clipboard", {
    configurable: true,
    value: {
      writeText: vi.fn(async () => {}),
    },
  });

  window.htmx = createHtmxMock();
  window.Clerk = createClerkMock();
  window.__internal_ClerkUICtor = {};

  vi.stubGlobal(
    "fetch",
    vi.fn(async () => {
      throw new Error("Unexpected fetch call");
    }),
  );
});

afterEach(() => {
  vi.clearAllMocks();
  vi.clearAllTimers();
  vi.unstubAllGlobals();
});
