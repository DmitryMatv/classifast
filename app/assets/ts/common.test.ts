import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ClerkHelpers } from "./clerk-helpers";

async function flushAsyncWork(): Promise<void> {
  for (let turn = 0; turn < 12; turn += 1) await Promise.resolve();
}

async function advanceTimersAndFlushAsync(ms: number): Promise<void> {
  vi.advanceTimersByTime(ms);
  await flushAsyncWork();
}

function createJwtWithExpiration(exp: number): string {
  const payload = btoa(JSON.stringify({ exp }))
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/, "");
  return `header.${payload}.signature`;
}

function createPasteEvent(text: string): ClipboardEvent {
  const event = new Event("paste", {
    bubbles: true,
    cancelable: true,
  }) as ClipboardEvent;
  Object.defineProperty(event, "clipboardData", {
    value: { getData: () => text },
  });
  return event;
}

function createAuthRequestContext(
  sourceElement: Element,
  transport: typeof window.fetch,
): HtmxConfigRequestEvent["detail"]["ctx"] {
  return {
    sourceElement,
    target: document.body,
    swap: "outerSync",
    fetch: transport,
    request: {
      action: "/NAICS?product_description=pump",
      method: "GET",
      headers: { "HX-History-Restore-Request": "true", "HX-Request": "true" },
      body: new FormData(),
      signal: new AbortController().signal,
    },
  };
}

function configureAuthRequest(
  ctx: HtmxConfigRequestEvent["detail"]["ctx"],
): HtmxConfigRequestEvent {
  const event = new CustomEvent("htmx:config:request", {
    bubbles: true,
    cancelable: true,
    detail: { ctx },
  });
  document.body.dispatchEvent(event);
  return event;
}

function authAndMobileMarkup(): string {
  return `<div id="desktop-auth-container"></div><div id="mobile-auth-container"></div>
    <button id="mobile-menu-button" class="hamburger"></button><div id="mobile-menu"><a href="/">Home</a></div>
    <button data-copy-original-id="123">Copy</button>`;
}

describe("common.ts", () => {
  beforeEach(() => {
    vi.resetModules();
    vi.useFakeTimers();
    const freshBody = document.body.cloneNode(false) as HTMLBodyElement;
    document.body.replaceWith(freshBody);
    document.body.innerHTML = "";
    document.body.removeAttribute("data-common-initialized");
    document.body.removeAttribute("data-auth-ui");
    delete document.body.dataset["commonInitialized"];
    delete document.body.dataset["authUi"];
    window.__authReady = false;
    delete window.__clerkScriptFailed;
    window.__internal_ClerkUICtor = {};
    window.self = window;
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("uses clipboard copy and shows feedback on the share button", async () => {
    document.body.innerHTML = '<button id="share-button">Share</button>';
    const writeText = vi.mocked(navigator.clipboard.writeText);
    const { ShareLink } = await import("./common");

    await ShareLink.copyShareableLink();

    expect(writeText).toHaveBeenCalledWith("http://localhost:3000/");
    expect(document.getElementById("share-button")?.innerHTML).toBe("Copied!");

    vi.advanceTimersByTime(2000);

    expect(document.getElementById("share-button")?.innerHTML).toBe("Share");
  });

  it("copies an explicit share URL when provided", async () => {
    document.body.innerHTML = '<button id="share-button">Copy link</button>';
    const writeText = vi.mocked(navigator.clipboard.writeText);
    const { ShareLink } = await import("./common");

    await ShareLink.copyShareableLink("https://classifast.com/HS/cotton_shirt/");

    expect(writeText).toHaveBeenCalledWith(
      "https://classifast.com/HS/cotton_shirt/",
    );
    expect(document.getElementById("share-button")?.innerHTML).toBe("Copied!");
  });

  it("restores original share button label after repeated clicks within 2 seconds", async () => {
    document.body.innerHTML = '<button id="share-button">Copy link</button>';
    const { ShareLink } = await import("./common");
    const button = document.getElementById("share-button") as HTMLElement;

    await ShareLink.copyShareableLink();
    expect(button.innerHTML).toBe("Copied!");

    vi.advanceTimersByTime(1000);
    await ShareLink.copyShareableLink();
    expect(button.innerHTML).toBe("Copied!");

    vi.advanceTimersByTime(1000);
    expect(button.innerHTML).toBe("Copied!");

    vi.advanceTimersByTime(1000);
    expect(button.innerHTML).toBe("Copy link");
    expect(button.classList.contains("bg-green-600")).toBe(false);
  });

  it("falls back to execCommand when clipboard write fails", async () => {
    document.body.innerHTML = '<button id="share-button">Share</button>';
    vi.mocked(navigator.clipboard.writeText).mockRejectedValueOnce(
      new Error("copy failed"),
    );
    const execCommand = vi.mocked(document.execCommand);
    const { ShareLink } = await import("./common");

    await ShareLink.copyShareableLink();

    expect(execCommand).toHaveBeenCalledWith("copy");
    expect(document.getElementById("share-button")?.innerHTML).toBe("Copied!");
  });

  it("toggles mobile menu and closes on Escape and outside click", async () => {
    document.body.innerHTML = `
      <button id="mobile-menu-button" class="hamburger" aria-expanded="false">
        <span></span>
        <span></span>
        <span></span>
      </button>
      <div id="mobile-menu"><a href="/x">Link</a></div>
    `;
    await import("./common");
    const button = document.getElementById("mobile-menu-button") as HTMLElement;
    const menu = document.getElementById("mobile-menu") as HTMLElement;

    button.click();
    expect(menu.classList.contains("active")).toBe(true);
    expect(button.getAttribute("aria-expanded")).toBe("true");
    expect(button.getAttribute("aria-controls")).toBe("mobile-menu");

    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    expect(menu.classList.contains("active")).toBe(false);

    button.click();
    document.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(menu.classList.contains("active")).toBe(false);
  });

  it("does not bind the mobile menu twice when initCommon runs again", async () => {
    document.body.innerHTML = `
      <button id="mobile-menu-button" class="hamburger" aria-expanded="false">
        <span></span>
        <span></span>
        <span></span>
      </button>
      <div id="mobile-menu"><a href="/x">Link</a></div>
    `;
    const { initCommon } = await import("./common");
    const button = document.getElementById("mobile-menu-button") as HTMLElement;
    const menu = document.getElementById("mobile-menu") as HTMLElement;

    initCommon();
    button.click();

    expect(menu.classList.contains("active")).toBe(true);
    expect(button.getAttribute("aria-expanded")).toBe("true");
  });

  it("closes mobile menu on mobile auth modal buttons but keeps it open for user button", async () => {
    document.body.innerHTML = `
      <button id="mobile-menu-button" class="hamburger" aria-expanded="false">
        <span></span>
        <span></span>
        <span></span>
      </button>
      <div id="mobile-menu">
        <div id="mobile-auth-container"></div>
      </div>
    `;
    await import("./common");
    const button = document.getElementById("mobile-menu-button") as HTMLElement;
    const menu = document.getElementById("mobile-menu") as HTMLElement;
    const mobileAuth = document.getElementById(
      "mobile-auth-container",
    ) as HTMLElement;

    const signIn = document.createElement("button");
    signIn.id = "clerk-sign-in-button-mobile";
    const userButton = document.createElement("div");
    userButton.id = "clerk-user-button-mobile";
    mobileAuth.append(signIn, userButton);

    button.click();
    expect(menu.classList.contains("active")).toBe(true);

    userButton.click();
    expect(menu.classList.contains("active")).toBe(true);

    signIn.click();
    expect(menu.classList.contains("active")).toBe(false);
  });

  it("submits textarea form on Enter but not Shift+Enter", async () => {
    document.body.dataset["authUi"] = "disabled";
    document.body.innerHTML = `
      <form>
        <textarea id="product_description_area"></textarea>
        <button type="submit">Submit</button>
      </form>
    `;
    await import("./common");
    const submitButton = document.querySelector(
      'button[type="submit"]',
    ) as HTMLButtonElement;
    const clickSpy = vi.fn();
    submitButton.click = clickSpy;

    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;

    textarea.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
    );
    expect(clickSpy).toHaveBeenCalledTimes(1);

    textarea.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: "Enter",
        shiftKey: true,
        bubbles: true,
      }),
    );
    expect(clickSpy).toHaveBeenCalledTimes(1);

    textarea.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: "Enter",
        isComposing: true,
        bubbles: true,
      }),
    );
    expect(clickSpy).toHaveBeenCalledTimes(1);

    const imeKeyCodeEvent = new KeyboardEvent("keydown", {
      key: "Enter",
      bubbles: true,
    });
    Object.defineProperty(imeKeyCodeEvent, "keyCode", { value: 229 });
    textarea.dispatchEvent(imeKeyCodeEvent);
    expect(clickSpy).toHaveBeenCalledTimes(1);
  });

  it("keeps textarea focus and selection when Enter submits the form", async () => {
    document.body.dataset["authUi"] = "disabled";
    document.body.innerHTML = `
      <form>
        <textarea id="product_description_area">Industrial pump</textarea>
        <button type="submit">Submit</button>
      </form>
    `;
    const form = document.querySelector("form") as HTMLFormElement;
    form.addEventListener("submit", (event) => event.preventDefault());

    await import("./common");

    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.focus();
    textarea.setSelectionRange(10, 10);

    textarea.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
    );

    expect(document.activeElement).toBe(textarea);
    expect(textarea.selectionStart).toBe(10);
    expect(textarea.selectionEnd).toBe(10);
  });

  it("keeps direct-link prefilled text unselected", async () => {
    document.body.dataset["authUi"] = "disabled";
    document.body.innerHTML = `
      <form data-initial-query-present="true">
        <textarea id="product_description_area">Industrial pump</textarea>
      </form>
    `;

    await import("./common");

    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;

    expect(document.activeElement).toBe(textarea);
    expect(textarea.selectionStart).toBe(textarea.value.length);
    expect(textarea.selectionEnd).toBe(textarea.value.length);
  });

  it("does not steal existing focus while preselecting prefilled text", async () => {
    document.body.dataset["authUi"] = "disabled";
    document.body.innerHTML = `
      <button id="existing-focus">Existing focus</button>
      <textarea id="product_description_area">Industrial pump</textarea>
    `;
    const existingFocus = document.getElementById(
      "existing-focus",
    ) as HTMLButtonElement;
    existingFocus.focus();

    await import("./common");

    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;

    expect(document.activeElement).toBe(existingFocus);
    expect(textarea.selectionStart).toBe(0);
    expect(textarea.selectionEnd).toBe(textarea.value.length);
  });

  it("replaces untouched prefilled text on a quick paste", async () => {
    document.body.dataset["authUi"] = "disabled";
    document.body.innerHTML = `
      <textarea id="product_description_area">SH203-C20 Miniature Circuit Breaker 6kA 20A 3P</textarea>
    `;

    await import("./common");

    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.setSelectionRange(0, 0);

    const pasteEvent = createPasteEvent("water pump");
    textarea.dispatchEvent(pasteEvent);

    expect(pasteEvent.defaultPrevented).toBe(true);
    expect(textarea.value).toBe("water pump");
    expect(textarea.defaultValue).toBe("water pump");
    expect(textarea.textContent).toBe("water pump");
  });

  it("does not intercept paste once the prefilled text has been modified", async () => {
    document.body.dataset["authUi"] = "disabled";
    document.body.innerHTML = `
      <textarea id="product_description_area">Industrial pump</textarea>
    `;

    await import("./common");

    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.value = "Industrial pump updated";
    textarea.dispatchEvent(new Event("input", { bubbles: true }));

    const pasteEvent = createPasteEvent("water pump");
    textarea.dispatchEvent(pasteEvent);

    expect(pasteEvent.defaultPrevented).toBe(false);
    expect(textarea.value).toBe("Industrial pump updated");
  });

  it("replaces the default example on a quick paste instead of appending", async () => {
    document.body.dataset["authUi"] = "disabled";
    document.body.innerHTML = `
      <form data-default-example-prefill="true">
        <textarea id="product_description_area">Industrial pump</textarea>
      </form>
    `;

    await import("./common");

    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.setSelectionRange(0, 0);

    const pasteEvent = createPasteEvent("water pump");
    textarea.dispatchEvent(pasteEvent);

    expect(pasteEvent.defaultPrevented).toBe(true);
    expect(textarea.value).toBe("water pump");

    await advanceTimersAndFlushAsync(300);

    expect(textarea.value).toBe("water pump");
    expect(textarea.defaultValue).toBe("water pump");
  });

  it("clears the default example text after the configured delay", async () => {
    document.body.dataset["authUi"] = "disabled";
    document.body.innerHTML = `
      <form data-default-example-prefill="true">
        <textarea id="product_description_area">Industrial pump</textarea>
      </form>
    `;

    await import("./common");

    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;

    expect(textarea.value).toBe("Industrial pump");

    await advanceTimersAndFlushAsync(99);

    expect(textarea.value).toBe("Industrial pump");

    await advanceTimersAndFlushAsync(1);

    expect(textarea.value).toBe("");
    expect(textarea.defaultValue).toBe("");
    expect(textarea.textContent).toBe("");
  });

  it("does not clear the default example text if the user edits it before the timeout", async () => {
    document.body.dataset["authUi"] = "disabled";
    document.body.innerHTML = `
      <form data-default-example-prefill="true">
        <textarea id="product_description_area">Industrial pump</textarea>
      </form>
    `;

    await import("./common");

    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.value = "Industrial pump updated";
    textarea.dispatchEvent(new Event("input", { bubbles: true }));

    await advanceTimersAndFlushAsync(300);

    expect(textarea.value).toBe("Industrial pump updated");
  });

  it("does not schedule auto-clear for non-default prefilled text", async () => {
    document.body.dataset["authUi"] = "disabled";
    document.body.innerHTML = `
      <form data-default-example-prefill="false">
        <textarea id="product_description_area">helicopter taxi</textarea>
      </form>
    `;

    await import("./common");

    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;

    await advanceTimersAndFlushAsync(1000);

    expect(textarea.value).toBe("helicopter taxi");
  });

  it("ignores document click targets without reporting an error or copying", async () => {
    document.body.dataset["authUi"] = "disabled";
    await import("./common");
    const errors: string[] = [];
    const onError = (event: ErrorEvent): void => {
      errors.push(event.message);
      event.preventDefault();
    };
    window.addEventListener("error", onError);

    try {
      document.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await flushAsyncWork();

      expect(errors).toEqual([]);
      expect(navigator.clipboard.writeText).not.toHaveBeenCalled();
      expect(document.execCommand).not.toHaveBeenCalled();
    } finally {
      window.removeEventListener("error", onError);
    }
  });

  it.each(["button", "descendant"])(
    "copies from a data-copy-original-id %s click and shows a tooltip",
    async (target) => {
      const button = document.createElement("button");
      button.dataset["copyOriginalId"] = "8471";
      const icon = document.createElementNS(
        "http://www.w3.org/2000/svg",
        "svg",
      );
      button.appendChild(icon);
      document.body.appendChild(button);
      await import("./common");

      const clickTarget = target === "button" ? button : icon;
      clickTarget.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await flushAsyncWork();

      expect(navigator.clipboard.writeText).toHaveBeenCalledExactlyOnceWith(
        "8471",
      );
      expect(document.body.textContent).toContain("Copied!");
    },
  );

  it("falls back to execCommand when clipboard API is unavailable for result copy", async () => {
    document.body.innerHTML =
      '<button id="copy-button" data-copy-original-id="8471">Copy</button>';
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: undefined,
    });
    const execCommand = vi.mocked(document.execCommand);
    await import("./common");
    const button = document.getElementById("copy-button") as HTMLButtonElement;

    button.click();
    await flushAsyncWork();

    expect(execCommand).toHaveBeenCalledWith("copy");
  });

  it("falls back to execCommand when clipboard write rejects for result copy", async () => {
    document.body.innerHTML =
      '<button id="copy-button" data-copy-original-id="8471">Copy</button>';
    vi.mocked(navigator.clipboard.writeText).mockRejectedValue(
      new Error("clipboard denied"),
    );
    const execCommand = vi.mocked(document.execCommand);
    await import("./common");
    const button = document.getElementById("copy-button") as HTMLButtonElement;

    button.click();
    await flushAsyncWork();

    expect(execCommand).toHaveBeenCalledWith("copy");
    expect(document.body.textContent).toContain("Copied!");
  });

  it("shows copy failed when clipboard write rejects and fallback copy fails", async () => {
    document.body.innerHTML =
      '<button id="copy-button" data-copy-original-id="8471">Copy</button>';
    vi.mocked(navigator.clipboard.writeText).mockRejectedValue(
      new Error("clipboard denied"),
    );
    vi.mocked(document.execCommand).mockReturnValue(false);
    await import("./common");
    const button = document.getElementById("copy-button") as HTMLButtonElement;

    button.click();
    await flushAsyncWork();

    expect(document.body.textContent).toContain("Copy failed");
    expect(document.body.textContent).not.toContain("Copied!");
  });

  it("submits forms through ClerkHelpers when present and returns false otherwise", () => {
    document.body.innerHTML = '<form hx-get="/"></form>';
    const form = document.querySelector("form") as HTMLFormElement;
    const requestSubmitSpy = vi.fn();
    form.requestSubmit = requestSubmitSpy;

    expect(ClerkHelpers.submitForm()).toBe(true);
    expect(requestSubmitSpy).toHaveBeenCalledTimes(1);

    document.body.innerHTML = "";
    expect(ClerkHelpers.submitForm()).toBe(false);
  });

  it("dispatches htmx:authReady after successful Clerk bootstrap", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;
    const authReadyListener = vi.fn();
    document.body.addEventListener("htmx:authReady", authReadyListener);
    if (window.Clerk) {
      window.Clerk.user = { id: "user_123" } as ClerkUser;
      window.Clerk.session = {
        getToken: vi.fn(async () => "token-123"),
      };
    }

    await import("./common");
    await flushAsyncWork();

    expect(window.Clerk?.load).toHaveBeenCalledWith({
      ui: {
        ClerkUI: window.__internal_ClerkUICtor,
      },
    });
    expect(window.Clerk?.session?.getToken).toHaveBeenCalled();
    expect(window.__authReady).toBe(true);
    expect(authReadyListener).toHaveBeenCalledTimes(1);
    expect(document.body.textContent).not.toContain("Sign In");
    expect(window.Clerk?.openGoogleOneTap).not.toHaveBeenCalled();
  });

  it("opens Google One Tap with FedCM enabled for anonymous users", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;

    await import("./common");
    await flushAsyncWork();

    expect(window.Clerk?.openGoogleOneTap).toHaveBeenCalledTimes(1);
    expect(window.Clerk?.openGoogleOneTap).toHaveBeenCalledWith({
      cancelOnTapOutside: false,
      itpSupport: true,
      fedCmSupport: true,
    });
  });

  it("does not open Google One Tap when the user is already signed in", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;
    if (window.Clerk) {
      window.Clerk.user = { id: "user_123" } as ClerkUser;
      window.Clerk.session = {
        getToken: vi.fn(async () => "token-123"),
      };
    }

    await import("./common");
    await flushAsyncWork();

    expect(window.Clerk?.openGoogleOneTap).not.toHaveBeenCalled();
  });

  it("opens Google One Tap only once across anonymous auth UI rerenders", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;

    let listener: (() => Promise<void>) | undefined;
    if (window.Clerk) {
      window.Clerk.addListener = vi.fn((callback) => {
        listener = callback as () => Promise<void>;
        return vi.fn();
      });
    }

    await import("./common");
    await flushAsyncWork();

    expect(window.Clerk?.openGoogleOneTap).toHaveBeenCalledTimes(1);
    expect(listener).toBeTypeOf("function");

    await listener?.();
    await flushAsyncWork();
    await listener?.();
    await flushAsyncWork();

    expect(window.Clerk?.openGoogleOneTap).toHaveBeenCalledTimes(1);
  });

  it("skips Google One Tap in an embedded browsing context", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;
    // Embedded context is detected via `window.self !== window`
    window.self = { embedded: true } as unknown as Window & typeof globalThis;

    await import("./common");
    await flushAsyncWork();

    expect(window.Clerk?.openGoogleOneTap).not.toHaveBeenCalled();
  });

  it("mounts Clerk user buttons without the extra trigger ring or background chrome", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;
    if (window.Clerk) {
      window.Clerk.user = { id: "user_123" } as ClerkUser;
      window.Clerk.session = {
        getToken: vi.fn(async () => "token-123"),
      };
    }

    await import("./common");
    await flushAsyncWork();

    expect(window.Clerk?.mountUserButton).toHaveBeenCalledTimes(2);

    const desktopCall = vi.mocked(window.Clerk!.mountUserButton).mock.calls[0];
    const desktopOptions = desktopCall?.[1];
    const desktopTriggerClasses =
      desktopOptions?.appearance?.elements?.userButtonTrigger ?? "";

    expect(desktopTriggerClasses).toContain("focus:outline-none");
    expect(desktopTriggerClasses).toContain("focus-visible:ring-0");
    expect(desktopTriggerClasses).not.toContain("focus-visible:ring-2");
    expect(desktopTriggerClasses).not.toContain("ring-offset");
    expect(desktopOptions?.appearance?.elements?.userButtonPopoverRootBox).toBe(
      "z-[80]",
    );
    expect(desktopOptions?.appearance?.elements?.userButtonPopoverCard).toBe(
      "z-[80]",
    );
  });

  it("renders mobile auth controls without trailing bottom margin or conflicting display classes", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;

    await import("./common");
    await flushAsyncWork();

    const mobileSignIn = document.getElementById("clerk-sign-in-button-mobile");
    const mobileSignUp = document.getElementById("clerk-sign-up-button-mobile");
    expect(mobileSignIn?.classList.contains("mb-2")).toBe(true);
    expect(mobileSignUp?.classList.contains("mb-2")).toBe(false);
  });

  it("dispatches htmx:authReady when Clerk falls back", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;
    delete window.Clerk;
    const authReadyListener = vi.fn();
    document.body.addEventListener("htmx:authReady", authReadyListener);

    await import("./common");
    await flushAsyncWork();

    expect(window.__authReady).toBe(true);
    expect(authReadyListener).toHaveBeenCalledTimes(1);
    expect(document.body.textContent).toContain("Sign In");
    expect(document.body.textContent).toContain("Sign Up");

    const mobileLinks = document.querySelectorAll<HTMLAnchorElement>(
      "#mobile-auth-container a",
    );
    expect(mobileLinks).toHaveLength(2);
    expect(mobileLinks[0]?.classList.contains("mb-2")).toBe(true);
    expect(mobileLinks[0]?.classList.contains("block")).toBe(false);
    expect(mobileLinks[1]?.classList.contains("mb-2")).toBe(false);
    expect(mobileLinks[1]?.classList.contains("block")).toBe(false);
  });

  it("falls back when Clerk.load hangs and still signals auth ready once", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;
    if (window.Clerk) {
      window.Clerk.load = vi.fn(
        () => new Promise<void>(() => undefined),
      ) as ClerkInstance["load"];
    }
    const authReadyListener = vi.fn();
    document.body.addEventListener("htmx:authReady", authReadyListener);

    await import("./common");
    await advanceTimersAndFlushAsync(10000);

    expect(window.__authReady).toBe(true);
    expect(authReadyListener).toHaveBeenCalledTimes(1);
    expect(document.body.textContent).toContain("Sign In");
    expect(document.body.textContent).toContain("Sign Up");
  });

  it("falls back when the Clerk UI bundle never becomes available", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;
    delete window.__internal_ClerkUICtor;

    const authReadyListener = vi.fn();
    document.body.addEventListener("htmx:authReady", authReadyListener);

    await import("./common");
    await advanceTimersAndFlushAsync(10000);

    expect(window.__authReady).toBe(true);
    expect(authReadyListener).toHaveBeenCalledTimes(1);
    expect(document.body.textContent).toContain("Sign In");
    expect(document.body.textContent).toContain("Sign Up");
  });

  it("starts Clerk when window.Clerk appears after a missed script load event", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;
    delete window.Clerk;

    const consoleErrorSpy = vi
      .spyOn(console, "error")
      .mockImplementation(() => undefined);
    const script = document.createElement("script");
    script.src = "https://cdn.jsdelivr.net/npm/@clerk/clerk-js";
    document.head.appendChild(script);

    const commonModule = import("./common");
    await flushAsyncWork();
    await advanceTimersAndFlushAsync(5000);

    window.Clerk = {
      load: vi.fn(async () => {}),
      addListener: vi.fn(() => vi.fn()),
      mountUserButton: vi.fn(),
      openSignIn: vi.fn(),
      openSignUp: vi.fn(),
      openGoogleOneTap: vi.fn(),
    } as ClerkInstance;
    if (window.Clerk) {
      window.Clerk.session = {
        getToken: vi.fn(async () => "token-123"),
      };
    }
    await advanceTimersAndFlushAsync(100);
    await commonModule;

    expect(window.Clerk?.load).toHaveBeenCalledTimes(1);
    expect(consoleErrorSpy).not.toHaveBeenCalledWith(
      "Timed out waiting for Clerk script readiness",
    );
  });

  it("falls back immediately when Clerk script emits error before timeout", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;
    delete window.Clerk;

    const authReadyListener = vi.fn();
    const consoleErrorSpy = vi
      .spyOn(console, "error")
      .mockImplementation(() => undefined);
    document.body.addEventListener("htmx:authReady", authReadyListener);
    const script = document.createElement("script");
    script.src = "https://cdn.jsdelivr.net/npm/@clerk/clerk-js";
    document.head.appendChild(script);

    const commonModule = await import("./common");
    commonModule.initCommon();
    await advanceTimersAndFlushAsync(50);

    script.dispatchEvent(new Event("error"));
    vi.runAllTimers();
    await flushAsyncWork();

    expect(window.__authReady).toBe(true);
    expect(authReadyListener).toHaveBeenCalledTimes(1);
    expect(document.body.textContent).toContain("Sign In");
    expect(document.body.textContent).toContain("Sign Up");
    expect(consoleErrorSpy).toHaveBeenCalledWith("Clerk script failed to load");
    expect(consoleErrorSpy).not.toHaveBeenCalledWith(
      "Timed out waiting for Clerk script readiness",
    );
    expect(window.__clerkScriptFailed).toBe(true);
  });

  it("falls back immediately when Clerk script failure is already known before init", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;
    delete window.Clerk;
    window.__clerkScriptFailed = true;
    const script = document.createElement("script");
    script.src = "https://cdn.jsdelivr.net/npm/@clerk/clerk-js";
    document.head.appendChild(script);

    const authReadyListener = vi.fn();
    const consoleErrorSpy = vi
      .spyOn(console, "error")
      .mockImplementation(() => undefined);
    document.body.addEventListener("htmx:authReady", authReadyListener);

    await import("./common");
    await flushAsyncWork();

    expect(window.__authReady).toBe(true);
    expect(authReadyListener).toHaveBeenCalledTimes(1);
    expect(document.body.textContent).toContain("Sign In");
    expect(document.body.textContent).toContain("Sign Up");
    expect(consoleErrorSpy).toHaveBeenCalledWith("Clerk script failed to load");
  });

  it("starts Clerk as soon as window.Clerk appears without waiting for the full timeout", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;
    delete window.Clerk;

    const consoleErrorSpy = vi
      .spyOn(console, "error")
      .mockImplementation(() => undefined);
    const script = document.createElement("script");
    script.src = "https://cdn.jsdelivr.net/npm/@clerk/clerk-js";
    document.head.appendChild(script);

    const commonModule = import("./common");
    await flushAsyncWork();
    await advanceTimersAndFlushAsync(500);

    window.Clerk = {
      load: vi.fn(async () => {}),
      addListener: vi.fn(() => vi.fn()),
      mountUserButton: vi.fn(),
      openSignIn: vi.fn(),
      openSignUp: vi.fn(),
      openGoogleOneTap: vi.fn(),
    } as ClerkInstance;
    if (window.Clerk) {
      window.Clerk.session = {
        getToken: vi.fn(async () => "token-123"),
      };
    }

    expect(window.Clerk?.load).not.toHaveBeenCalled();
    await advanceTimersAndFlushAsync(100);
    await commonModule;

    expect(window.Clerk?.load).toHaveBeenCalledTimes(1);
    expect(consoleErrorSpy).not.toHaveBeenCalledWith(
      "Timed out waiting for Clerk script readiness",
    );
  });

  it("falls back when initial token refresh hangs and still signals auth ready once", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;
    if (window.Clerk) {
      window.Clerk.user = { id: "user_123" } as ClerkUser;
      window.Clerk.session = {
        getToken: vi.fn(() => new Promise<string | null>(() => undefined)),
      };
    }
    const authReadyListener = vi.fn();
    document.body.addEventListener("htmx:authReady", authReadyListener);

    await import("./common");
    await advanceTimersAndFlushAsync(10000);

    expect(window.__authReady).toBe(true);
    expect(authReadyListener).toHaveBeenCalledTimes(1);
    expect(document.body.textContent).toContain("Sign In");
    expect(document.body.textContent).toContain("Sign Up");
  });

  it("renders semantic auth buttons that call Clerk helpers", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;
    const { ClerkHelpers: ImportedClerkHelpers } =
      await import("./clerk-helpers");
    const openSignInSpy = vi.spyOn(ImportedClerkHelpers, "openSignIn");
    const openSignUpSpy = vi.spyOn(ImportedClerkHelpers, "openSignUp");

    await import("./common");
    await flushAsyncWork();

    const signInButton = document.getElementById(
      "clerk-sign-in-button-desktop",
    ) as HTMLButtonElement;
    const signUpButton = document.getElementById(
      "clerk-sign-up-button-desktop",
    ) as HTMLButtonElement;

    expect(signInButton.tagName).toBe("BUTTON");
    expect(signInButton.type).toBe("button");
    expect(signUpButton.tagName).toBe("BUTTON");
    expect(signUpButton.type).toBe("button");

    signInButton.click();
    signUpButton.click();

    expect(openSignInSpy).toHaveBeenCalledTimes(1);
    expect(openSignUpSpy).toHaveBeenCalledTimes(1);
  });

  it("preserves checkout=success, strips sensitive checkout tokens, and keeps the hash after successful auth bootstrap", async () => {
    document.body.innerHTML = `
      <div id="desktop-auth-container"></div>
      <div id="mobile-auth-container"></div>
    `;
    if (window.Clerk) {
      window.Clerk.user = { id: "user_123" } as ClerkUser;
      window.Clerk.session = {
        getToken: vi.fn(async () => "token-123"),
      };
    }
    window.history.replaceState(
      {},
      "",
      "/NAICS/?checkout=success&checkout_token=checkout-secret&customer_session_token=customer-secret&foo=bar#results",
    );

    await import("./common");
    await flushAsyncWork();

    expect(window.location.pathname).toBe("/NAICS/");
    expect(window.location.search).toBe("?checkout=success&foo=bar");
    expect(window.location.hash).toBe("#results");
  });

  it("caches a refreshed Clerk session token", async () => {
    document.body.dataset["authUi"] = "disabled";
    const token = createJwtWithExpiration(Math.floor(Date.now() / 1000) + 60);
    if (window.Clerk) {
      window.Clerk.session = {
        getToken: vi.fn(async () => token),
      };
    }
    const { ClerkAuth } = await import("./common");

    await expect(ClerkAuth.refreshAuthToken()).resolves.toBe(token);

    expect(ClerkAuth.getCachedAuthToken()).toBe(token);
    expect(window.Clerk?.session?.getToken).toHaveBeenCalledWith({
      expirationBufferSeconds: 15,
    });
  });

  it("clears the cached Clerk token when session token refresh returns empty", async () => {
    document.body.dataset["authUi"] = "disabled";
    const token = createJwtWithExpiration(Math.floor(Date.now() / 1000) + 60);
    if (window.Clerk) {
      window.Clerk.session = {
        getToken: vi
          .fn()
          .mockResolvedValueOnce(token)
          .mockResolvedValueOnce(null),
      };
    }
    const { ClerkAuth } = await import("./common");

    await ClerkAuth.refreshAuthToken();
    await expect(ClerkAuth.refreshAuthToken()).resolves.toBeNull();

    expect(ClerkAuth.getCachedAuthToken()).toBeNull();
  });

  it("recovers a missing Clerk session before refreshing the token", async () => {
    document.body.dataset["authUi"] = "disabled";
    const recoveredToken = createJwtWithExpiration(
      Math.floor(Date.now() / 1000) + 60,
    );
    if (window.Clerk) {
      window.Clerk.user = { id: "user_123" } as ClerkUser;
      window.Clerk.load = vi.fn(async () => {
        if (window.Clerk) {
          window.Clerk.session = {
            getToken: vi.fn(async () => recoveredToken),
          };
        }
      });
      delete window.Clerk.session;
    }
    const { ClerkAuth } = await import("./common");

    await expect(ClerkAuth.refreshAuthToken()).resolves.toBe(recoveredToken);

    expect(window.Clerk?.load).toHaveBeenCalledWith({
      ui: {
        ClerkUI: window.__internal_ClerkUICtor,
      },
    });
    expect(ClerkAuth.getCachedAuthToken()).toBe(recoveredToken);
  });

  it("returns a still-valid cached token when token refresh fails", async () => {
    document.body.dataset["authUi"] = "disabled";
    const validCachedToken = createJwtWithExpiration(
      Math.floor(Date.now() / 1000) + 60,
    );
    if (window.Clerk) {
      window.Clerk.session = {
        getToken: vi
          .fn()
          .mockResolvedValueOnce(validCachedToken)
          .mockRejectedValueOnce(new Error("refresh failed")),
      };
    }
    const { ClerkAuth } = await import("./common");

    await ClerkAuth.refreshAuthToken();
    await expect(ClerkAuth.refreshAuthToken()).resolves.toBe(validCachedToken);
  });

  it("does not recapture a consumed return hint through a duplicate common URL", async () => {
    window.history.replaceState({}, "", "/NAICS?checkout=success");
    try {
      const first = await import("./common");
      expect(window.__checkoutReturnUrl).toBe(
        "http://localhost:3000/NAICS?checkout=success",
      );
      delete window.__checkoutReturnUrl;
      first.initCommon();
      const duplicateModuleUrl = "./common?version=consumed-return";
      const duplicate: typeof first = await import(duplicateModuleUrl);
      duplicate.initCommon();
      expect(window.__checkoutReturnUrl).toBeUndefined();
    } finally {
      window.history.replaceState({}, "", "/");
    }
  });

  it("shares one auth owner across repeated common module evaluations", async () => {
    document.body.innerHTML = authAndMobileMarkup();
    const token = createJwtWithExpiration(Math.floor(Date.now() / 1000) + 60);
    if (window.Clerk) {
      window.Clerk.user = { id: "user_123" };
      window.Clerk.session = { getToken: vi.fn(async () => token) };
    }
    const first = await import("./common");
    await vi.advanceTimersByTimeAsync(0);
    const owner = window.__commonController;
    const timerCount = vi.getTimerCount();
    const duplicateModuleUrl = "./common?version=second";
    const second: typeof first = await import(duplicateModuleUrl);
    await vi.advanceTimersByTimeAsync(0);

    expect(window.__commonController).toBe(owner);
    expect(window.__commonLifecycleAbort?.signal.aborted).toBe(false);
    expect(window.Clerk?.load).toHaveBeenCalledOnce();
    expect(window.Clerk?.addListener).toHaveBeenCalledOnce();
    expect(vi.getTimerCount()).toBe(timerCount);
    expect(second.ClerkAuth.getCachedAuthToken()).toBe(token);
    await second.ClerkAuth.refreshAuthToken();
    expect(first.ClerkAuth.getCachedAuthToken()).toBe(token);
    const ctx = createAuthRequestContext(
      document.body,
      vi.fn(async () => new Response()),
    );
    configureAuthRequest(ctx);
    expect(ctx.request.headers["Authorization"]).toBe(`Bearer ${token}`);
  });

  it("gates the finalized history GET after its cached token expires", async () => {
    const initialToken = createJwtWithExpiration(
      Math.floor(Date.now() / 1000) + 60,
    );
    const token = createJwtWithExpiration(Math.floor(Date.now() / 1000) + 180);
    if (window.Clerk) {
      window.Clerk.user = { id: "user_123" };
      window.Clerk.session = {
        getToken: vi
          .fn()
          .mockResolvedValueOnce(initialToken)
          .mockResolvedValueOnce(token),
      };
    }
    await import("./common");
    await vi.advanceTimersByTimeAsync(0);
    vi.setSystemTime(Date.now() + 120000);
    const transport = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) =>
        new Response("restored"),
    );
    const ctx = createAuthRequestContext(document.body, transport);
    const event = configureAuthRequest(ctx);
    const request: RequestInit = {
      ...ctx.request,
      body: null,
      credentials: "include",
    };
    if (!ctx.fetch) throw new Error("Missing request transport");

    await ctx.fetch("/NAICS?product_description=pump", request);

    expect(event.defaultPrevented).toBe(false);
    expect(window.htmx?.ajax).not.toHaveBeenCalled();
    expect(transport).toHaveBeenCalledOnce();
    expect(transport).toHaveBeenCalledWith("/NAICS?product_description=pump", {
      ...request,
      headers: expect.any(Headers),
    });
    expect([...new Headers(transport.mock.calls[0]?.[1]?.headers)]).toEqual([
      ...new Headers({
        ...ctx.request.headers,
        Authorization: `Bearer ${token}`,
      }),
    ]);
    expect(ctx.swap).toBe("outerSync");
    expect(ctx.target).toBe(document.body);
  });

  it("retains parameters finalized by later config handlers and the original POST body", async () => {
    const token = createJwtWithExpiration(Math.floor(Date.now() / 1000) + 60);
    if (window.Clerk) {
      window.Clerk.user = { id: "user_123" };
      window.Clerk.session = {
        getToken: vi
          .fn()
          .mockResolvedValueOnce(null)
          .mockResolvedValueOnce(token),
      };
    }
    await import("./common");
    await vi.advanceTimersByTimeAsync(0);
    const transport = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) => new Response(),
    );
    const ctx = createAuthRequestContext(document.body, transport);
    configureAuthRequest(ctx);
    ctx.request.body.set("product_description", "changed after auth config");
    const body = new URLSearchParams();
    body.set(
      "product_description",
      String(ctx.request.body.get("product_description")),
    );
    const request = { ...ctx.request, method: "POST", body };
    if (!ctx.fetch) throw new Error("Missing request transport");

    await ctx.fetch("/NAICS/fragment", request);

    expect(transport.mock.calls[0]?.[1]?.body).toBe(body);
    expect(transport.mock.calls[0]?.[1]?.method).toBe("POST");
  });

  it("shares a refresh while promptly retiring an aborted history traversal", async () => {
    let resolveToken: (token: string) => void = () => {};
    const tokenPromise = new Promise<string>((resolve) => {
      resolveToken = resolve;
    });
    const token = createJwtWithExpiration(Math.floor(Date.now() / 1000) + 60);
    const getToken = vi
      .fn()
      .mockResolvedValueOnce(null)
      .mockReturnValueOnce(tokenPromise);
    if (window.Clerk) {
      window.Clerk.user = { id: "user_123" };
      window.Clerk.session = { getToken };
    }
    await import("./common");
    await vi.advanceTimersByTimeAsync(0);
    const failed = vi.fn();
    document.body.addEventListener("htmx:authRefreshFailed", failed);
    const transport = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) => new Response(),
    );
    const first = createAuthRequestContext(document.body, transport);
    const second = createAuthRequestContext(document.body, transport);
    const abort = new AbortController();
    first.request.signal = abort.signal;
    configureAuthRequest(first);
    configureAuthRequest(second);
    if (!first.fetch || !second.fetch)
      throw new Error("Missing request transport");
    const obsolete = first.fetch("/old", { ...first.request, body: null });
    const rejected = expect(obsolete).rejects.toMatchObject({
      name: "AbortError",
    });
    const current = second.fetch("/current", { ...second.request, body: null });
    abort.abort();
    await rejected;
    resolveToken(token);
    await current;

    expect(getToken).toHaveBeenCalledTimes(2);
    expect(transport).toHaveBeenCalledOnce();
    expect(transport.mock.calls[0]?.[0]).toBe("/current");
    expect(failed).not.toHaveBeenCalled();
  });

  it("fails closed when refresh supplies no valid token", async () => {
    if (window.Clerk) {
      window.Clerk.user = { id: "user_123" };
      window.Clerk.session = { getToken: vi.fn(async () => null) };
    }
    await import("./common");
    await vi.advanceTimersByTimeAsync(0);
    const failed = vi.fn();
    document.body.addEventListener("htmx:authRefreshFailed", failed);
    const transport = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) => new Response(),
    );
    const ctx = createAuthRequestContext(document.body, transport);
    configureAuthRequest(ctx);
    if (!ctx.fetch) throw new Error("Missing request transport");

    await expect(
      ctx.fetch("/NAICS", { ...ctx.request, body: null }),
    ).rejects.toThrow();

    expect(failed).toHaveBeenCalledOnce();
    expect(transport).not.toHaveBeenCalled();
  });

  it("fails closed if the signed-in identity changes while awaiting refresh", async () => {
    let resolveToken: (token: string) => void = () => {};
    const pending = new Promise<string>((resolve) => {
      resolveToken = resolve;
    });
    if (window.Clerk) {
      window.Clerk.user = { id: "original" };
      window.Clerk.session = {
        getToken: vi
          .fn()
          .mockResolvedValueOnce(null)
          .mockReturnValueOnce(pending),
      };
    }
    await import("./common");
    await vi.advanceTimersByTimeAsync(0);
    const transport = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) => new Response(),
    );
    const ctx = createAuthRequestContext(document.body, transport);
    configureAuthRequest(ctx);
    if (!ctx.fetch) throw new Error("Missing request transport");
    const result = ctx.fetch("/NAICS", { ...ctx.request, body: null });
    const rejected = expect(result).rejects.toThrow();
    if (window.Clerk) window.Clerk.user = { id: "different" };
    resolveToken(createJwtWithExpiration(Math.floor(Date.now() / 1000) + 60));
    await rejected;

    expect(transport).not.toHaveBeenCalled();
  });

  it("bounds a hung auth refresh independently of the HTMX timeout", async () => {
    if (window.Clerk) {
      window.Clerk.user = { id: "user_123" };
      window.Clerk.session = {
        getToken: vi
          .fn()
          .mockResolvedValueOnce(null)
          .mockReturnValueOnce(new Promise(() => {})),
      };
    }
    await import("./common");
    await vi.advanceTimersByTimeAsync(0);
    const transport = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) => new Response(),
    );
    const ctx = createAuthRequestContext(document.body, transport);
    configureAuthRequest(ctx);
    if (!ctx.fetch) throw new Error("Missing request transport");
    const result = ctx.fetch("/NAICS", { ...ctx.request, body: null }).then(
      () => ({ kind: "sent" }),
      (error: unknown) => ({ kind: "failed", error }),
    );
    await vi.advanceTimersByTimeAsync(10000);
    await expect(result).resolves.toMatchObject({ kind: "failed" });
    expect(transport).not.toHaveBeenCalled();
  });

  it("captures checkout return before asynchronous Clerk bootstrap", async () => {
    window.history.replaceState(
      {},
      "",
      "/NAICS?product_description=pump&checkout=success",
    );
    if (window.Clerk)
      window.Clerk.load = vi.fn(() => new Promise<void>(() => {}));
    await import("./common");
    try {
      expect(window.__checkoutReturnUrl).toBe(
        "http://localhost:3000/NAICS?product_description=pump&checkout=success",
      );
    } finally {
      window.history.replaceState({}, "", "/");
    }
  });

  it("remounts auth and current controls after a BODY history swap without another bootstrap", async () => {
    document.body.innerHTML = authAndMobileMarkup();
    const token = createJwtWithExpiration(Math.floor(Date.now() / 1000) + 60);
    if (window.Clerk) {
      window.Clerk.user = { id: "user_123" };
      window.Clerk.session = { getToken: vi.fn(async () => token) };
    }
    const { initCommon } = await import("./common");
    await vi.advanceTimersByTimeAsync(0);
    const timers = vi.getTimerCount();
    const body = document.body;
    document.body.innerHTML = authAndMobileMarkup();
    const ctx = createAuthRequestContext(
      document.body,
      vi.fn(async () => new Response()),
    );
    document.dispatchEvent(
      new CustomEvent("htmx:after:swap", { detail: { ctx } }),
    );
    initCommon();
    const button = document.getElementById("mobile-menu-button");
    if (!(button instanceof HTMLButtonElement))
      throw new Error("Missing mobile menu button");
    button.click();

    expect(document.body).toBe(body);
    expect(
      document.getElementById("mobile-menu")?.classList.contains("active"),
    ).toBe(true);
    expect(window.Clerk?.load).toHaveBeenCalledOnce();
    expect(window.Clerk?.mountUserButton).toHaveBeenCalledTimes(4);
    expect(vi.getTimerCount()).toBe(timers);
    const copy = document.querySelector("[data-copy-original-id]");
    if (!(copy instanceof HTMLButtonElement))
      throw new Error("Missing copy button");
    copy.click();
    await flushAsyncWork();
    expect(navigator.clipboard.writeText).toHaveBeenCalledOnce();
  });
});
