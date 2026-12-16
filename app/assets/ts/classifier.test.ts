import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

function createScoreBarsMarkup(count = 3): string {
  return Array.from({ length: count }, (_, index) => {
    const width = Math.max(10, 100 - index * 20);
    return `<div class="score-bar" data-score-bar data-score-width="${width}"></div>`;
  }).join("");
}

async function flushAsyncWork(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
}

function setResultsMarkup(markup: string): HTMLElement {
  const resultsContainer = document.getElementById(
    "results-container",
  ) as HTMLElement;
  resultsContainer.innerHTML = markup;
  return resultsContainer;
}

function getScoreBars(): HTMLElement[] {
  return Array.from(document.querySelectorAll<HTMLElement>("[data-score-bar]"));
}

function getClassifierForm(): HTMLFormElement {
  return document.getElementById("classifier-form") as HTMLFormElement;
}

function createConfigRequestDetail(
  form: HTMLFormElement,
): HtmxConfigRequestEvent["detail"] {
  const body = new FormData();
  body.set(
    "product_description",
    (document.getElementById("product_description_area") as HTMLTextAreaElement)
      .value,
  );
  body.set(
    "top_k",
    (document.getElementById("show_top_k_categories") as HTMLSelectElement)
      .value,
  );
  body.set(
    "version",
    (document.getElementById("version_selector") as HTMLSelectElement).value,
  );
  return {
    ctx: {
      sourceElement: form,
      target: document.getElementById("results-container") as Element,
      request: {
        action: "/NAICS/fragment",
        method: "GET",
        headers: {},
        body,
      },
    },
  };
}

function restoreBodyMarkup(markup: string): void {
  document.body.innerHTML = markup;
  const ctx: HtmxRequestContext = {
    sourceElement: document.body,
    target: document.body,
    swap: "outerSync",
    request: {
      action: "/NAICS",
      method: "GET",
      headers: { "HX-History-Restore-Request": "true" },
      body: null,
    },
  };
  document.dispatchEvent(
    new CustomEvent("htmx:after:swap", { detail: { ctx } }),
  );
}

function createMediaQueryList(query: string, matches: boolean): MediaQueryList {
  return {
    matches,
    media: query,
    onchange: null,
    addListener: vi.fn(),
    removeListener: vi.fn(),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    dispatchEvent: vi.fn(() => false),
  };
}

function createAnimationFrameController() {
  const callbacks: FrameRequestCallback[] = [];
  const requestAnimationFrameMock = vi.fn((callback: FrameRequestCallback) => {
    callbacks.push(callback);
    return callbacks.length;
  });

  Object.defineProperty(window, "requestAnimationFrame", {
    configurable: true,
    writable: true,
    value: requestAnimationFrameMock,
  });
  vi.stubGlobal("requestAnimationFrame", requestAnimationFrameMock);

  return {
    requestAnimationFrameMock,
    flush: () => {
      let iterations = 0;
      while (callbacks.length > 0) {
        const callback = callbacks.shift();
        callback?.(0);
        iterations += 1;
        if (iterations > 10) {
          throw new Error("Unexpected requestAnimationFrame loop");
        }
      }
    },
  };
}

describe("classifier.ts", () => {
  beforeEach(() => {
    vi.resetModules();
    vi.useFakeTimers();
    const freshBody = document.body.cloneNode(false) as HTMLBodyElement;
    document.body.replaceWith(freshBody);
    document.body.innerHTML = `
      <form
        id="classifier-form"
        hx-get="/NAICS/fragment"
        hx-sync="this:replace"
        data-default-example-prefill="false"
        data-initial-query-present="false"
        data-autoload-enabled="false"
        data-default-top-k="10"
        data-default-version="v1"
      >
        <textarea id="product_description_area" name="product_description"></textarea>
        <input type="checkbox" id="enhance-query-switch" name="enhance_query" value="1" role="switch">
        <select id="show_top_k_categories" name="top_k">
          <option value="5">5</option>
          <option value="10" selected>10</option>
          <option value="30">30</option>
        </select>
        <select id="version_selector" name="version">
          <option value="v1" selected>v1</option>
          <option value="v2">v2</option>
        </select>
        <button type="submit">Submit</button>
      </form>
      <div id="loading-indicator"></div>
      <section id="results-section" class="hidden">
        <div id="results-container"></div>
      </section>
      <button id="description-toggle" aria-expanded="false" data-classifier-type="NAICS"></button>
      <div id="description-container">
        <div id="description-content" aria-hidden="true">Useful description</div>
      </div>
      <div data-classifier-logo="true"></div>
      <button id="share-button">Share</button>
    `;
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("sends the beta flag only while enabled and snapshots switch state for history", async () => {
    await import("./classifier");
    const form = getClassifierForm();
    const enhancementSwitch = document.getElementById(
      "enhance-query-switch",
    ) as HTMLInputElement;
    const makeRequest = () => {
      const detail = createConfigRequestDetail(form);
      document.body.dispatchEvent(
        new CustomEvent("htmx:config:request", { detail, bubbles: true }),
      );
      return detail.ctx.request.body;
    };

    expect(makeRequest().has("enhance_query")).toBe(false);
    enhancementSwitch.checked = true;
    expect(makeRequest().get("enhance_query")).toBe("1");
    document.dispatchEvent(new CustomEvent("htmx:before:history:update"));
    expect(enhancementSwitch.defaultChecked).toBe(true);
    enhancementSwitch.checked = false;
    expect(makeRequest().has("enhance_query")).toBe(false);
  });

  it("never requests unlocked results for ordinary lookups, even for Pro users", async () => {
    await import("./classifier");
    const form = getClassifierForm();
    const clerk = window.Clerk;
    if (!clerk) throw new Error("Missing Clerk");
    const makeRequest = () => {
      const detail = createConfigRequestDetail(form);
      document.body.dispatchEvent(
        new CustomEvent("htmx:config:request", { detail, bubbles: true }),
      );
      return detail.ctx.request.body;
    };

    expect(makeRequest().has("unlock")).toBe(false);
    clerk.user = { id: "user_123", publicMetadata: { tier: "pro" } };
    setResultsMarkup(
      '<ul data-result-key-id="k"><li data-sealed="x"><div data-result-lock></div></li></ul>',
    );
    expect(makeRequest().has("unlock")).toBe(false);
  });

  it("restores the beta switch from a shared URL on browser navigation", async () => {
    await import("./classifier");
    const enhancementSwitch = document.getElementById(
      "enhance-query-switch",
    ) as HTMLInputElement;
    const initialUrl = window.location.href;

    try {
      window.history.replaceState({}, "", "/NAICS/bolt/?enhance_query=1");
      window.dispatchEvent(new PopStateEvent("popstate"));
      expect(enhancementSwitch.checked).toBe(true);

      window.history.replaceState({}, "", "/NAICS/bolt/");
      window.dispatchEvent(new PopStateEvent("popstate"));
      expect(enhancementSwitch.checked).toBe(false);
    } finally {
      window.history.replaceState({}, "", initialUrl);
    }
  });

  it("restores beta requests after BODY replacement without losing Forward history", async () => {
    window.__authReady = true;
    vi.doMock("./common", () => ({
      ShareLink: { copyShareableLink: vi.fn() },
    }));
    await import("./classifier");
    const originalSwitch = document.querySelector<HTMLInputElement>(
      "#enhance-query-switch",
    );
    if (!originalSwitch) throw new Error("Missing enhancement switch");
    originalSwitch.checked = true;
    getClassifierForm().dataset["autoloadEnabled"] = "true";
    document.dispatchEvent(new CustomEvent("htmx:before:history:update"));

    restoreBodyMarkup(document.body.innerHTML);
    const restoredForm = getClassifierForm();
    const restoredSwitch = document.querySelector<HTMLInputElement>(
      "#enhance-query-switch",
    );
    if (!restoredSwitch) throw new Error("Missing restored enhancement switch");
    expect(restoredSwitch).not.toBe(originalSwitch);
    expect(restoredSwitch.checked).toBe(true);
    vi.advanceTimersByTime(0);
    expect(window.htmx?.trigger).toHaveBeenCalledExactlyOnceWith(
      restoredForm,
      "submit",
    );

    const restoredRequest = createConfigRequestDetail(restoredForm);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", { detail: restoredRequest }),
    );
    expect(restoredRequest.ctx.request.body.get("enhance_query")).toBe("1");
    expect(restoredRequest.ctx.request.body.get("push_url")).toBe("false");
    document.body.dispatchEvent(
      new CustomEvent("htmx:after:request", { detail: restoredRequest }),
    );

    restoredSwitch.checked = false;
    const manualRequest = createConfigRequestDetail(restoredForm);
    manualRequest.ctx.request.body.set("enhance_query", "1");
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", { detail: manualRequest }),
    );
    expect(manualRequest.ctx.request.body.has("enhance_query")).toBe(false);
    expect(manualRequest.ctx.request.body.has("push_url")).toBe(false);
  });

  it("initializes fresh classifier shells once after BODY replacement and retires old handlers", async () => {
    window.__authReady = true;
    vi.doMock("./common", () => ({
      ShareLink: { copyShareableLink: vi.fn() },
    }));
    const originalMarkup = document.body.innerHTML;
    const { initClassifierPage } = await import("./classifier");
    const body = document.body;
    document.body.innerHTML = originalMarkup;
    const restored = getClassifierForm();
    restored.dataset["autoloadEnabled"] = "true";
    const textarea = document.getElementById("product_description_area");
    if (!(textarea instanceof HTMLTextAreaElement))
      throw new Error("Missing textarea");
    textarea.value = "restored query";
    const ctx: HtmxRequestContext = {
      sourceElement: body,
      target: body,
      swap: "outerSync",
      request: {
        action: "/NAICS",
        method: "GET",
        headers: { "HX-History-Restore-Request": "true" },
        body: null,
      },
    };
    document.dispatchEvent(
      new CustomEvent("htmx:after:swap", { detail: { ctx } }),
    );
    initClassifierPage();
    vi.advanceTimersByTime(0);

    expect(document.body).toBe(body);
    expect(window.htmx?.trigger).toHaveBeenCalledExactlyOnceWith(
      restored,
      "submit",
    );
    const details = createConfigRequestDetail(restored);
    const bodySet = vi.spyOn(details.ctx.request.body, "set");
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", { detail: details }),
    );
    expect(
      bodySet.mock.calls.filter(([name]) => name === "product_description"),
    ).toHaveLength(1);
    expect(details.ctx.request.body.get("push_url")).toBe("false");
    document.body.dispatchEvent(
      new CustomEvent("htmx:after:request", { detail: details }),
    );
    const manualDetails = createConfigRequestDetail(restored);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", { detail: manualDetails }),
    );
    expect(manualDetails.ctx.request.body.get("push_url")).toBeNull();
  });

  it("cancels pending old-form autoload and auth-ready submission on replacement", async () => {
    window.__authReady = false;
    vi.doMock("./common", () => ({
      ShareLink: { copyShareableLink: vi.fn() },
    }));
    const originalMarkup = document.body.innerHTML;
    const oldForm = getClassifierForm();
    oldForm.dataset["autoloadEnabled"] = "true";
    const { initClassifierPage } = await import("./classifier");
    oldForm.dispatchEvent(
      new Event("submit", { bubbles: true, cancelable: true }),
    );
    document.body.innerHTML = originalMarkup;
    initClassifierPage();
    window.__authReady = true;
    document.body.dispatchEvent(new CustomEvent("htmx:authReady"));
    vi.advanceTimersByTime(0);

    expect(window.htmx?.trigger).not.toHaveBeenCalled();
  });

  it("sizes each score bar gradient to the full card width", async () => {
    setResultsMarkup(
      [100, 60, 25, 0]
        .map(
          (width) =>
            `<div class="score-bar" data-score-bar data-score-width="${width}"></div>`,
        )
        .join(""),
    );

    await import("./classifier");

    expect(getScoreBars().map((bar) => bar.style.backgroundSize)).toEqual([
      "100% 100%",
      "166.667% 100%",
      "400% 100%",
      "",
    ]);
  });

  it("staggers score bar animations starting with the second result", async () => {
    const animationFrameController = createAnimationFrameController();
    setResultsMarkup(createScoreBarsMarkup());

    await import("./classifier");
    animationFrameController.flush();

    const scoreBars = getScoreBars();
    expect(scoreBars).toHaveLength(3);
    expect(scoreBars[0]?.classList.contains("is-score-bar-visible")).toBe(true);
    expect(scoreBars[1]?.classList.contains("is-score-bar-visible")).toBe(true);
    expect(scoreBars[2]?.classList.contains("is-score-bar-visible")).toBe(true);
    expect(
      scoreBars[0]?.style.getPropertyValue("--score-animation-delay"),
    ).toBe("0ms");
    expect(
      scoreBars[1]?.style.getPropertyValue("--score-animation-delay"),
    ).toBe("100ms");
    expect(
      scoreBars[2]?.style.getPropertyValue("--score-animation-delay"),
    ).toBe("200ms");
  });

  it("caps the score bar animation stagger at one second", async () => {
    const animationFrameController = createAnimationFrameController();
    setResultsMarkup(createScoreBarsMarkup(12));

    await import("./classifier");
    animationFrameController.flush();

    const scoreBars = getScoreBars();
    expect(scoreBars).toHaveLength(12);
    expect(
      scoreBars[10]?.style.getPropertyValue("--score-animation-delay"),
    ).toBe("1000ms");
    expect(
      scoreBars[11]?.style.getPropertyValue("--score-animation-delay"),
    ).toBe("1000ms");
  });

  it("does not auto-submit on top-k change even when textarea has content", async () => {
    await import("./classifier");
    const trigger = vi.mocked(window.htmx?.trigger);
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    const topK = document.getElementById(
      "show_top_k_categories",
    ) as HTMLSelectElement;

    topK.dispatchEvent(new Event("change", { bubbles: true }));
    expect(trigger).not.toHaveBeenCalled();

    textarea.value = "industrial pump";
    topK.dispatchEvent(new Event("change", { bubbles: true }));
    expect(trigger).not.toHaveBeenCalled();
  });

  it("waits for auth readiness before sending a manual form submission", async () => {
    window.__authReady = false;
    await import("./classifier");
    const form = getClassifierForm();
    const firstSubmit = new Event("submit", {
      bubbles: true,
      cancelable: true,
    });
    const duplicateSubmit = new Event("submit", {
      bubbles: true,
      cancelable: true,
    });

    form.dispatchEvent(firstSubmit);
    form.dispatchEvent(duplicateSubmit);

    expect(firstSubmit.defaultPrevented).toBe(true);
    expect(duplicateSubmit.defaultPrevented).toBe(true);
    expect(window.htmx?.trigger).not.toHaveBeenCalledWith(form, "submit");

    window.__authReady = true;
    document.body.dispatchEvent(new CustomEvent("htmx:authReady"));

    expect(window.htmx?.trigger).toHaveBeenCalledTimes(1);
    expect(window.htmx?.trigger).toHaveBeenCalledWith(form, "submit");
  });

  it("keeps default top-k and omits default version on manual requests", async () => {
    await import("./classifier");
    const form = getClassifierForm();
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.value = "industrial pump";

    const detail = createConfigRequestDetail(form);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail,
      } as CustomEventInit),
    );

    expect(detail.ctx.request.body.get("product_description")).toBe(
      "industrial pump",
    );
    expect(detail.ctx.request.body.get("top_k")).toBeNull();
    expect(detail.ctx.request.body.get("version")).toBeNull();
    expect(detail.ctx.request.body.get("push_url")).toBeNull();
    expect(detail.ctx.request.body.get("track_usage")).toBeNull();
  });

  it("normalizes whitespace in the product description before sending", async () => {
    await import("./classifier");
    const form = getClassifierForm();
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.value =
      "  Retail   facility and equipment maintenance\t\n service  ";

    const detail = createConfigRequestDetail(form);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail,
      } as CustomEventInit),
    );

    expect(detail.ctx.request.body.get("product_description")).toBe(
      "Retail facility and equipment maintenance service",
    );
  });

  it("keeps non-default top-k on manual requests", async () => {
    await import("./classifier");
    const form = getClassifierForm();
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    const topK = document.getElementById(
      "show_top_k_categories",
    ) as HTMLSelectElement;
    textarea.value = "industrial pump";
    topK.value = "30";

    const detail = createConfigRequestDetail(form);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail,
      } as CustomEventInit),
    );

    expect(detail.ctx.request.body.get("top_k")).toBe("30");
    expect(detail.ctx.request.body.get("version")).toBeNull();
  });

  it("keeps non-default version on manual requests", async () => {
    await import("./classifier");
    const form = getClassifierForm();
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    const versionSelector = document.getElementById(
      "version_selector",
    ) as HTMLSelectElement;
    textarea.value = "industrial pump";
    versionSelector.value = "v2";

    const detail = createConfigRequestDetail(form);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail,
      } as CustomEventInit),
    );

    expect(detail.ctx.request.body.get("top_k")).toBeNull();
    expect(detail.ctx.request.body.get("version")).toBe("v2");
  });

  it("shows and hides the loading indicator across HTMX request events", async () => {
    await import("./classifier");
    const indicator = document.getElementById(
      "loading-indicator",
    ) as HTMLElement;

    document.body.dispatchEvent(
      new CustomEvent("htmx:before:request", {
        detail: {
          ctx: { target: document.getElementById("results-container") },
        },
      } as CustomEventInit),
    );
    expect(indicator.classList.contains("htmx-request")).toBe(true);

    document.body.dispatchEvent(
      new CustomEvent("htmx:after:request", {
        detail: {
          ctx: {
            target: document.getElementById("results-container"),
            sourceElement: document.createElement("div"),
          },
        },
      } as CustomEventInit),
    );
    expect(indicator.classList.contains("htmx-request")).toBe(false);
  });

  it("waits until HTMX afterSettle to animate swapped score bars", async () => {
    const animationFrameController = createAnimationFrameController();
    await import("./classifier");
    const resultsContainer = setResultsMarkup(createScoreBarsMarkup());
    const resultsSection = document.getElementById(
      "results-section",
    ) as HTMLElement;

    document.body.dispatchEvent(
      new CustomEvent("htmx:after:swap", {
        detail: { ctx: { target: resultsContainer } },
      } as CustomEventInit),
    );

    let scoreBars = getScoreBars();
    expect(resultsSection.classList.contains("hidden")).toBe(false);
    expect(scoreBars[0]?.classList.contains("is-score-bar-visible")).toBe(
      false,
    );
    expect(
      scoreBars[0]?.style.getPropertyValue("--score-animation-delay"),
    ).toBe("");

    resultsContainer.dispatchEvent(
      new CustomEvent("htmx:after:settle", { bubbles: true }),
    );
    animationFrameController.flush();

    scoreBars = getScoreBars();
    expect(scoreBars[0]?.classList.contains("is-score-bar-visible")).toBe(true);
    expect(scoreBars[1]?.classList.contains("is-score-bar-visible")).toBe(true);
    expect(scoreBars[2]?.classList.contains("is-score-bar-visible")).toBe(true);
    expect(
      scoreBars[0]?.style.getPropertyValue("--score-animation-delay"),
    ).toBe("0ms");
    expect(
      scoreBars[1]?.style.getPropertyValue("--score-animation-delay"),
    ).toBe("100ms");
    expect(
      scoreBars[2]?.style.getPropertyValue("--score-animation-delay"),
    ).toBe("200ms");
  });

  it("reveals the results section on rate limit responses", async () => {
    await import("./classifier");
    const resultsContainer = document.getElementById(
      "results-container",
    ) as HTMLElement;
    const resultsSection = document.getElementById(
      "results-section",
    ) as HTMLElement;

    document.body.dispatchEvent(
      new CustomEvent("htmx:response:error", {
        detail: {
          ctx: {
            response: { status: 429, headers: new Headers() },
            text: "<div>Paywall</div>",
            target: resultsContainer,
          },
        },
      } as CustomEventInit),
    );

    // htmx 4 core swaps the error body into the target after response:error
    resultsContainer.innerHTML = "<div>Paywall</div>";
    document.body.dispatchEvent(
      new CustomEvent("htmx:after:swap", {
        detail: { ctx: { target: resultsContainer } },
      } as CustomEventInit),
    );

    expect(resultsSection.classList.contains("hidden")).toBe(false);
  });

  it("shows a readable error and suppresses raw JSON swaps on 500 responses", async () => {
    await import("./classifier");
    const resultsContainer = document.getElementById(
      "results-container",
    ) as HTMLElement;
    const resultsSection = document.getElementById(
      "results-section",
    ) as HTMLElement;
    resultsSection.classList.add("hidden");

    const ctx: {
      response: { status: number; headers: Headers };
      text: string;
      target: HTMLElement;
      swap?: string;
    } = {
      response: {
        status: 500,
        headers: new Headers({ "content-type": "application/json" }),
      },
      text: '{"detail":"Error processing request"}',
      target: resultsContainer,
    };

    document.body.dispatchEvent(
      new CustomEvent("htmx:response:error", {
        detail: { ctx },
      } as CustomEventInit),
    );

    expect(ctx.swap).toBe("none");
    expect(resultsSection.classList.contains("hidden")).toBe(false);
    expect(resultsContainer.querySelector('[role="alert"]')?.textContent).toBe(
      "Could not load classification results. Please try again.",
    );
  });

  it("shows a network error message on htmx:error failures", async () => {
    await import("./classifier");
    const resultsContainer = document.getElementById(
      "results-container",
    ) as HTMLElement;
    const resultsSection = document.getElementById(
      "results-section",
    ) as HTMLElement;
    resultsSection.classList.add("hidden");

    document.body.dispatchEvent(
      new CustomEvent("htmx:error", {
        detail: {
          ctx: { target: resultsContainer, request: {} },
          error: new TypeError("Failed to fetch"),
        },
      } as CustomEventInit),
    );

    expect(resultsSection.classList.contains("hidden")).toBe(false);
    expect(resultsContainer.querySelector('[role="alert"]')?.textContent).toBe(
      "Network error. Check your connection and try again.",
    );
  });

  it("shows a timeout message on timeout aborts but ignores superseded aborts", async () => {
    await import("./classifier");
    const resultsContainer = document.getElementById(
      "results-container",
    ) as HTMLElement;
    resultsContainer.innerHTML = "<p>Previous results</p>";

    const abortError = new DOMException("Aborted", "AbortError");
    document.body.dispatchEvent(
      new CustomEvent("htmx:error", {
        detail: {
          ctx: { target: resultsContainer, request: { signal: {} } },
          error: abortError,
        },
      } as CustomEventInit),
    );
    expect(resultsContainer.textContent).toBe("Previous results");

    document.body.dispatchEvent(
      new CustomEvent("htmx:error", {
        detail: {
          ctx: {
            target: resultsContainer,
            request: { signal: { reason: "timeout" } },
          },
          error: abortError,
        },
      } as CustomEventInit),
    );
    expect(resultsContainer.querySelector('[role="alert"]')?.textContent).toBe(
      "The request timed out. Please try again.",
    );
  });

  it("auto-grows the description textarea on input up to its max-height", async () => {
    await import("./classifier");
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.style.maxHeight = "256px";

    Object.defineProperty(textarea, "scrollHeight", {
      configurable: true,
      get: () => 140,
    });
    textarea.value = "Line 1\nLine 2\nLine 3\nLine 4";
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
    expect(textarea.style.height).toBe("140px");

    Object.defineProperty(textarea, "scrollHeight", {
      configurable: true,
      get: () => 500,
    });
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
    expect(textarea.style.height).toBe("256px");
  });

  it("toggles description content and updates labels", async () => {
    await import("./classifier");
    const toggle = document.getElementById(
      "description-toggle",
    ) as HTMLButtonElement;
    const content = document.getElementById(
      "description-content",
    ) as HTMLElement;
    const logo = document.querySelector(
      '[data-classifier-logo="true"]',
    ) as HTMLElement;

    expect(toggle.textContent).toBe("Learn more about NAICS");
    expect(content.style.display).toBe("none");

    toggle.click();
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(toggle.textContent).toBe("Show less");
    expect(content.style.display).toBe("block");
    expect(logo.style.display).toBe("none");

    toggle.click();
    expect(toggle.textContent).toBe("Learn more about NAICS");
    expect(content.style.display).toBe("none");
  });

  it("hides the description block when description text is empty", async () => {
    const toggle = document.getElementById(
      "description-toggle",
    ) as HTMLButtonElement;
    const container = document.getElementById(
      "description-container",
    ) as HTMLElement;
    const content = document.getElementById(
      "description-content",
    ) as HTMLElement;
    content.textContent = "   ";

    await import("./classifier");

    expect(toggle.style.display).toBe("none");
    expect(container.style.display).toBe("none");
  });

  it("applies initially expanded description state", async () => {
    const toggle = document.getElementById(
      "description-toggle",
    ) as HTMLButtonElement;
    const content = document.getElementById(
      "description-content",
    ) as HTMLElement;
    const logo = document.querySelector(
      '[data-classifier-logo="true"]',
    ) as HTMLElement;
    toggle.setAttribute("aria-expanded", "true");

    await import("./classifier");

    expect(toggle.textContent).toBe("Show less");
    expect(content.style.display).toBe("block");
    expect(content.getAttribute("aria-hidden")).toBe("false");
    expect(logo.style.display).toBe("none");
  });

  it("replays score bar animation during history restore", async () => {
    const animationFrameController = createAnimationFrameController();
    await import("./classifier");
    setResultsMarkup(createScoreBarsMarkup());
    restoreBodyMarkup(document.body.innerHTML);
    const resultsContainer = document.getElementById("results-container");
    const resultsSection = document.getElementById(
      "results-section",
    ) as HTMLElement;

    animationFrameController.flush();

    const scoreBars = getScoreBars();
    expect(resultsSection.classList.contains("hidden")).toBe(false);
    expect(scoreBars[0]?.classList.contains("is-score-bar-visible")).toBe(true);
    expect(scoreBars[1]?.classList.contains("is-score-bar-visible")).toBe(true);
    expect(scoreBars[2]?.classList.contains("is-score-bar-visible")).toBe(true);
    expect(
      scoreBars[0]?.style.getPropertyValue("--score-animation-delay"),
    ).toBe("0ms");
    expect(
      scoreBars[1]?.style.getPropertyValue("--score-animation-delay"),
    ).toBe("100ms");
    expect(
      scoreBars[2]?.style.getPropertyValue("--score-animation-delay"),
    ).toBe("200ms");
    expect(resultsContainer?.innerHTML).toContain("score-bar");
  });

  it("syncs form state before history save and re-runs results visibility on restore", async () => {
    await import("./classifier");
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    const version = document.getElementById(
      "version_selector",
    ) as HTMLSelectElement;
    const topK = document.getElementById(
      "show_top_k_categories",
    ) as HTMLSelectElement;
    const resultsContainer = document.getElementById(
      "results-container",
    ) as HTMLElement;
    const resultsSection = document.getElementById(
      "results-section",
    ) as HTMLElement;

    textarea.value = "updated query";
    version.selectedIndex = 1;
    Array.from(version.options).forEach((option, index) => {
      option.selected = index === 1;
    });
    topK.selectedIndex = 0;
    Array.from(topK.options).forEach((option, index) => {
      option.selected = index === 0;
    });

    document.dispatchEvent(new CustomEvent("htmx:before:history:update"));

    expect(textarea.defaultValue).toBe("updated query");
    expect(version.options[1]?.defaultSelected).toBe(true);
    expect(topK.options[0]?.defaultSelected).toBe(true);

    resultsContainer.innerHTML = "<div>Results</div>";
    restoreBodyMarkup(document.body.innerHTML);

    expect(
      document.getElementById("results-section")?.classList.contains("hidden"),
    ).toBe(false);
  });

  it("shows reduced-motion score bars immediately without animation delay", async () => {
    vi.mocked(window.matchMedia).mockImplementation((query: string) =>
      createMediaQueryList(query, true),
    );
    setResultsMarkup(createScoreBarsMarkup());

    await import("./classifier");

    const scoreBars = getScoreBars();
    expect(scoreBars).toHaveLength(3);
    expect(scoreBars[0]?.classList.contains("is-score-bar-visible")).toBe(true);
    expect(scoreBars[1]?.classList.contains("is-score-bar-visible")).toBe(true);
    expect(scoreBars[2]?.classList.contains("is-score-bar-visible")).toBe(true);
    expect(
      scoreBars[0]?.style.getPropertyValue("--score-animation-delay"),
    ).toBe("");
  });

  it("ignores empty results containers during HTMX swap and settle", async () => {
    await import("./classifier");
    const resultsContainer = document.getElementById(
      "results-container",
    ) as HTMLElement;
    const resultsSection = document.getElementById(
      "results-section",
    ) as HTMLElement;

    expect(resultsContainer.innerHTML).toBe("");

    document.body.dispatchEvent(
      new CustomEvent("htmx:after:swap", {
        detail: { ctx: { target: resultsContainer } },
      } as CustomEventInit),
    );
    resultsContainer.dispatchEvent(
      new CustomEvent("htmx:after:settle", { bubbles: true }),
    );

    expect(resultsContainer.innerHTML).toBe("");
    expect(resultsSection.classList.contains("hidden")).toBe(true);
    expect(getScoreBars()).toHaveLength(0);
  });

  it("autoloads auth-gated initial results when auth is already ready", async () => {
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";
    window.__authReady = true;

    await import("./classifier");
    vi.advanceTimersByTime(0);

    expect(window.htmx?.trigger).toHaveBeenCalledWith(form, "submit");

    const detail = createConfigRequestDetail(form);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail,
      } as CustomEventInit),
    );

    expect(detail.ctx.request.body.get("push_url")).toBeNull();
    expect(detail.ctx.request.body.get("track_usage")).toBeNull();
    expect(detail.ctx.request.body.get("top_k")).toBeNull();
    expect(detail.ctx.request.body.get("version")).toBeNull();
  });

  it("waits for authReady before autoloading auth-gated initial results", async () => {
    window.__authReady = false;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";

    await import("./classifier");
    vi.advanceTimersByTime(0);

    expect(window.htmx?.trigger).not.toHaveBeenCalledWith(form, "submit");

    document.body.dispatchEvent(new CustomEvent("htmx:authReady"));
    vi.advanceTimersByTime(0);

    expect(window.htmx?.trigger).toHaveBeenCalledWith(form, "submit");
  });

  it("suppresses deep-link autoload history pushes without changing the request URL", async () => {
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";
    window.__authReady = true;

    window.history.replaceState({}, "", "/NAICS/industrial_pump?version=v2");

    await import("./classifier");
    vi.advanceTimersByTime(0);

    const historyDetail = {
      history: {
        type: "push",
        path: "/NAICS/industrial_pump?version=v2",
      },
    };
    document.dispatchEvent(
      new CustomEvent("htmx:before:history:update", {
        detail: historyDetail,
      } as CustomEventInit),
    );

    expect(historyDetail.history.type).toBe("replace");
    expect(historyDetail.history.path).toBe(
      "/NAICS/industrial_pump?version=v2",
    );
  });

  it("preserves the deep-link textarea caret when saving HTMX history", async () => {
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["initialQueryPresent"] = "true";
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.value = "coolaid";

    await import("./classifier");

    textarea.focus();
    textarea.setSelectionRange(textarea.value.length, textarea.value.length);
    const setSelectionRangeSpy = vi.spyOn(textarea, "setSelectionRange");
    document.dispatchEvent(new CustomEvent("htmx:before:history:update"));

    expect(textarea.selectionStart).toBe(textarea.value.length);
    expect(textarea.selectionEnd).toBe(textarea.value.length);
    expect(setSelectionRangeSpy).toHaveBeenCalled();
  });

  it("suppresses history changes for base example autoload", async () => {
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["defaultExamplePrefill"] = "true";
    form.dataset["initialQueryPresent"] = "false";
    window.__authReady = true;
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.value = "Industrial pump";
    window.history.replaceState({}, "", "/NAICS/");

    await import("./classifier");
    vi.advanceTimersByTime(0);

    const historyDetail = {
      history: {
        type: "push",
        path: "/NAICS/industrial_pump",
      },
    };
    document.dispatchEvent(
      new CustomEvent("htmx:before:history:update", {
        detail: historyDetail,
      } as CustomEventInit),
    );

    expect(historyDetail.history.type).toBe("replace");
    expect(historyDetail.history.path).toBe("/NAICS/");
  });

  it("cancels auth-gated autoload when a manual results request starts before authReady", async () => {
    window.__authReady = false;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";

    await import("./classifier");

    document.body.dispatchEvent(
      new CustomEvent("htmx:before:request", {
        detail: {
          ctx: {
            target: document.getElementById("results-container"),
            sourceElement: form,
          },
        },
      } as CustomEventInit),
    );
    document.body.dispatchEvent(new CustomEvent("htmx:authReady"));
    vi.advanceTimersByTime(0);

    expect(window.htmx?.trigger).not.toHaveBeenCalledWith(form, "submit");
  });

  it("deep-link autoload only submits once even if authReady fires again later", async () => {
    window.__authReady = false;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";

    await import("./classifier");

    document.body.dispatchEvent(new CustomEvent("htmx:authReady"));
    vi.advanceTimersByTime(0);
    expect(window.htmx?.trigger).toHaveBeenCalledTimes(1);

    document.body.dispatchEvent(
      new CustomEvent("htmx:after:request", {
        detail: {
          ctx: {
            target: document.getElementById("results-container"),
            sourceElement: form,
          },
        },
      } as CustomEventInit),
    );
    document.body.dispatchEvent(new CustomEvent("htmx:authReady"));
    vi.advanceTimersByTime(0);

    expect(window.htmx?.trigger).toHaveBeenCalledTimes(1);
  });

  it("waits for auth before autoloading the base example query", async () => {
    window.__authReady = false;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "false";
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    form.dataset["defaultExamplePrefill"] = "true";
    textarea.value = "Industrial pump";

    await import("./classifier");
    vi.advanceTimersByTime(0);

    expect(window.htmx?.trigger).not.toHaveBeenCalledWith(form, "submit");

    document.body.dispatchEvent(new CustomEvent("htmx:authReady"));
    vi.advanceTimersByTime(0);

    expect(window.htmx?.trigger).toHaveBeenCalledWith(form, "submit");
    expect(textarea.value).toBe("Industrial pump");

    const detail = createConfigRequestDetail(form);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail,
      } as CustomEventInit),
    );

    expect(detail.ctx.request.body.get("push_url")).toBeNull();
    expect(detail.ctx.request.body.get("track_usage")).toBeNull();
    expect(detail.ctx.request.body.get("product_description")).toBe(
      "Industrial pump",
    );
    expect(detail.ctx.request.body.get("top_k")).toBeNull();
    expect(detail.ctx.request.body.get("version")).toBeNull();
  });

  it("uses the stored default example query when configRequest runs after timer clear", async () => {
    window.__authReady = true;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["defaultExamplePrefill"] = "true";
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "false";
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.value = "Industrial pump";

    await import("./classifier");
    vi.advanceTimersByTime(0);

    textarea.value = "";

    const detail = createConfigRequestDetail(form);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail,
      } as CustomEventInit),
    );

    expect(detail.ctx.request.body.get("product_description")).toBe(
      "Industrial pump",
    );
    expect(detail.ctx.request.body.get("push_url")).toBeNull();
    expect(detail.ctx.request.body.get("track_usage")).toBeNull();
    expect(detail.ctx.request.body.get("top_k")).toBeNull();
    expect(detail.ctx.request.body.get("version")).toBeNull();
  });

  it("replaces the stored default example query after real user input", async () => {
    window.__authReady = false;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["defaultExamplePrefill"] = "true";
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "false";
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.value = "Industrial pump";

    await import("./classifier");

    textarea.value = "custom typed query";
    textarea.dispatchEvent(new Event("input", { bubbles: true }));

    const detail = createConfigRequestDetail(form);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail,
      } as CustomEventInit),
    );

    expect(detail.ctx.request.body.get("product_description")).toBe(
      "custom typed query",
    );
  });

  it("drops the hidden fallback query after the user clears the textarea", async () => {
    window.__authReady = false;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["defaultExamplePrefill"] = "true";
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "false";
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.value = "Industrial pump";

    await import("./classifier");
    vi.advanceTimersByTime(0);

    textarea.value = "";
    textarea.dispatchEvent(new Event("input", { bubbles: true }));

    const detail = createConfigRequestDetail(form);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail,
      } as CustomEventInit),
    );

    expect(detail.ctx.request.body.get("product_description")).toBe("");
  });

  it("does not create a hidden fallback query for deep-link prefills", async () => {
    window.__authReady = true;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["defaultExamplePrefill"] = "false";
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.value = "helicopter taxi";

    await import("./classifier");

    textarea.value = "";

    const detail = createConfigRequestDetail(form);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail,
      } as CustomEventInit),
    );

    expect(detail.ctx.request.body.get("product_description")).toBe("");
  });

  it("preserves history metadata for the hidden active query without repopulating the textarea", async () => {
    window.__authReady = false;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["defaultExamplePrefill"] = "true";
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "false";
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.value = "Industrial pump";

    await import("./classifier");

    textarea.value = "";
    document.dispatchEvent(new CustomEvent("htmx:before:history:update"));

    expect(textarea.value).toBe("");
    expect(textarea.defaultValue).toBe("Industrial pump");
    expect(textarea.textContent).toBe("Industrial pump");
  });

  it("keeps the deep-link query in the textarea during auth-gated autoload", async () => {
    window.__authReady = true;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";
    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.value = "helicopter taxi";

    await import("./classifier");
    vi.advanceTimersByTime(0);

    expect(window.htmx?.trigger).toHaveBeenCalledWith(form, "submit");
    expect(textarea.value).toBe("helicopter taxi");
  });

  it("clears one-shot autoload overrides immediately after configRequest", async () => {
    window.__authReady = true;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";

    await import("./classifier");
    vi.advanceTimersByTime(0);

    const firstDetail = createConfigRequestDetail(form);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail: firstDetail,
      } as CustomEventInit),
    );
    expect(firstDetail.ctx.request.body.get("push_url")).toBeNull();
    expect(firstDetail.ctx.request.body.get("track_usage")).toBeNull();

    const secondDetail = createConfigRequestDetail(form);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail: secondDetail,
      } as CustomEventInit),
    );

    expect(secondDetail.ctx.request.body.get("push_url")).toBeNull();
    expect(secondDetail.ctx.request.body.get("track_usage")).toBeNull();
  });

  it("completes autoload state on 429 responses from the form request", async () => {
    window.__authReady = true;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";
    const resultsContainer = document.getElementById(
      "results-container",
    ) as HTMLElement;

    await import("./classifier");
    vi.advanceTimersByTime(0);

    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail: createConfigRequestDetail(form),
      } as CustomEventInit),
    );
    document.body.dispatchEvent(
      new CustomEvent("htmx:response:error", {
        detail: {
          ctx: {
            response: { status: 429, headers: new Headers() },
            text: "<div>Paywall</div>",
            target: resultsContainer,
            sourceElement: form,
          },
        },
      } as CustomEventInit),
    );

    const detail = createConfigRequestDetail(form);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail,
      } as CustomEventInit),
    );

    expect(detail.ctx.request.body.get("push_url")).toBeNull();
    expect(detail.ctx.request.body.get("track_usage")).toBeNull();
  });

  it("handles quota-unavailable 503 responses", async () => {
    window.__authReady = true;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";
    const resultsContainer = document.getElementById(
      "results-container",
    ) as HTMLElement;

    await import("./classifier");
    vi.advanceTimersByTime(0);

    document.body.dispatchEvent(
      new CustomEvent("htmx:response:error", {
        detail: {
          ctx: {
            response: { status: 503, headers: new Headers() },
            text: "<div>Usage tracking is temporarily unavailable</div>",
            target: resultsContainer,
            sourceElement: form,
          },
        },
      } as CustomEventInit),
    );

    // htmx 4 core swaps the error body into the target after response:error
    resultsContainer.innerHTML =
      "<div>Usage tracking is temporarily unavailable</div>";
    document.body.dispatchEvent(
      new CustomEvent("htmx:after:swap", {
        detail: { ctx: { target: resultsContainer } },
      } as CustomEventInit),
    );

    const resultsSection = document.getElementById(
      "results-section",
    ) as HTMLElement;
    expect(resultsSection.classList.contains("hidden")).toBe(false);
  });

  it("clears autoload override state after request completion", async () => {
    window.__authReady = true;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";

    await import("./classifier");
    vi.advanceTimersByTime(0);

    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail: createConfigRequestDetail(form),
      } as CustomEventInit),
    );
    document.body.dispatchEvent(
      new CustomEvent("htmx:after:request", {
        detail: {
          ctx: {
            target: document.getElementById("results-container"),
            sourceElement: form,
          },
        },
      } as CustomEventInit),
    );

    const detail = createConfigRequestDetail(form);
    document.body.dispatchEvent(
      new CustomEvent("htmx:config:request", {
        detail,
      } as CustomEventInit),
    );

    expect(detail.ctx.request.body.get("push_url")).toBeNull();
    expect(detail.ctx.request.body.get("track_usage")).toBeNull();
  });

  it("does not retrigger autoload during history restore", async () => {
    window.__authReady = true;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";

    await import("./classifier");
    vi.advanceTimersByTime(0);
    vi.mocked(window.htmx!.trigger).mockClear();

    document.dispatchEvent(new CustomEvent("htmx:before:history:restore"));

    expect(window.htmx?.trigger).not.toHaveBeenCalled();
  });

  it("cancels pending autoload when the user edits the textarea before authReady", async () => {
    window.__authReady = false;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";

    await import("./classifier");

    const textarea = document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement;
    textarea.value = "edited query";
    textarea.dispatchEvent(new Event("input", { bubbles: true }));

    document.body.dispatchEvent(new CustomEvent("htmx:authReady"));
    vi.advanceTimersByTime(0);

    expect(window.htmx?.trigger).not.toHaveBeenCalledWith(form, "submit");
  });

  it("shows the loading indicator while waiting for authReady", async () => {
    window.__authReady = false;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";
    const indicator = document.getElementById(
      "loading-indicator",
    ) as HTMLElement;

    await import("./classifier");

    expect(indicator.classList.contains("htmx-request")).toBe(true);
    expect(window.htmx?.trigger).not.toHaveBeenCalled();
  });

  it("autoloads auth-gated initial results after a delayed authReady fallback signal", async () => {
    window.__authReady = false;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";
    window.setTimeout(() => {
      window.__authReady = true;
      document.body.dispatchEvent(new CustomEvent("htmx:authReady"));
    }, 4000);

    await import("./classifier");

    expect(window.htmx?.trigger).not.toHaveBeenCalled();

    vi.advanceTimersByTime(4000);
    vi.runOnlyPendingTimers();
    await flushAsyncWork();

    expect(window.__authReady).toBe(true);
    expect(window.htmx?.trigger).toHaveBeenCalledWith(form, "submit");
  });

  it("manual request path keeps spinner behavior consistent", async () => {
    window.__authReady = false;
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    form.dataset["autoloadEnabled"] = "true";
    form.dataset["initialQueryPresent"] = "true";
    const indicator = document.getElementById(
      "loading-indicator",
    ) as HTMLElement;

    await import("./classifier");
    indicator.classList.remove("htmx-request"); // Clear initial state

    document.body.dispatchEvent(
      new CustomEvent("htmx:before:request", {
        detail: {
          ctx: {
            target: document.getElementById("results-container"),
            sourceElement: form,
          },
        },
      } as CustomEventInit),
    );
    expect(indicator.classList.contains("htmx-request")).toBe(true);

    document.body.dispatchEvent(
      new CustomEvent("htmx:after:request", {
        detail: {
          ctx: {
            target: document.getElementById("results-container"),
            sourceElement: form,
          },
        },
      } as CustomEventInit),
    );
    expect(indicator.classList.contains("htmx-request")).toBe(false);
  });

  it("keeps results-container aria-busy until htmx:finally:request across normal, aborted, and superseded requests", async () => {
    vi.doMock("./common", () => ({
      ShareLink: {
        copyShareableLink: vi.fn(),
      },
    }));
    const form = getClassifierForm();
    const resultsContainer = document.getElementById(
      "results-container",
    ) as HTMLElement;
    const indicator = document.getElementById(
      "loading-indicator",
    ) as HTMLElement;

    await import("./classifier");

    const normalCtx = { target: resultsContainer, sourceElement: form };
    document.body.dispatchEvent(
      new CustomEvent("htmx:before:request", {
        detail: { ctx: normalCtx },
      } as CustomEventInit),
    );
    expect(resultsContainer.getAttribute("aria-busy")).toBe("true");

    document.body.dispatchEvent(
      new CustomEvent("htmx:after:request", {
        detail: { ctx: normalCtx },
      } as CustomEventInit),
    );
    expect(resultsContainer.getAttribute("aria-busy")).toBe("true");

    document.body.dispatchEvent(
      new CustomEvent("htmx:finally:request", {
        detail: { ctx: normalCtx },
      } as CustomEventInit),
    );
    expect(resultsContainer.hasAttribute("aria-busy")).toBe(false);

    const abortedCtx = { target: resultsContainer, sourceElement: form };
    document.body.dispatchEvent(
      new CustomEvent("htmx:before:request", {
        detail: { ctx: abortedCtx },
      } as CustomEventInit),
    );
    expect(resultsContainer.getAttribute("aria-busy")).toBe("true");
    expect(indicator.classList.contains("htmx-request")).toBe(true);

    document.body.dispatchEvent(
      new CustomEvent("htmx:finally:request", {
        detail: { ctx: abortedCtx },
      } as CustomEventInit),
    );
    expect(resultsContainer.hasAttribute("aria-busy")).toBe(false);
    expect(indicator.classList.contains("htmx-request")).toBe(false);

    const firstCtx = { target: resultsContainer, sourceElement: form };
    const secondCtx = { target: resultsContainer, sourceElement: form };
    document.body.dispatchEvent(
      new CustomEvent("htmx:before:request", {
        detail: { ctx: firstCtx },
      } as CustomEventInit),
    );
    document.body.dispatchEvent(
      new CustomEvent("htmx:before:request", {
        detail: { ctx: secondCtx },
      } as CustomEventInit),
    );

    document.body.dispatchEvent(
      new CustomEvent("htmx:error", {
        detail: {
          ctx: { ...firstCtx, request: { signal: {} } },
          error: new DOMException("Aborted", "AbortError"),
        },
      } as CustomEventInit),
    );
    document.body.dispatchEvent(
      new CustomEvent("htmx:finally:request", {
        detail: { ctx: firstCtx },
      } as CustomEventInit),
    );
    expect(resultsContainer.getAttribute("aria-busy")).toBe("true");
    expect(indicator.classList.contains("htmx-request")).toBe(true);

    document.body.dispatchEvent(
      new CustomEvent("htmx:finally:request", {
        detail: { ctx: secondCtx },
      } as CustomEventInit),
    );
    expect(resultsContainer.hasAttribute("aria-busy")).toBe(false);
    expect(indicator.classList.contains("htmx-request")).toBe(false);

    const errorCtx = {
      target: resultsContainer,
      sourceElement: form,
      request: {},
    };
    document.body.dispatchEvent(
      new CustomEvent("htmx:before:request", {
        detail: { ctx: errorCtx },
      } as CustomEventInit),
    );
    document.body.dispatchEvent(
      new CustomEvent("htmx:error", {
        detail: {
          ctx: errorCtx,
          error: new TypeError("Failed to fetch"),
        },
      } as CustomEventInit),
    );
    document.body.dispatchEvent(
      new CustomEvent("htmx:finally:request", {
        detail: { ctx: errorCtx },
      } as CustomEventInit),
    );
    expect(resultsContainer.hasAttribute("aria-busy")).toBe(false);

    document.body.dispatchEvent(
      new CustomEvent("htmx:before:request", {
        detail: { ctx: { target: resultsContainer, sourceElement: form } },
      } as CustomEventInit),
    );
    expect(resultsContainer.getAttribute("aria-busy")).toBe("true");
    window.dispatchEvent(new Event("pageshow"));
    expect(resultsContainer.hasAttribute("aria-busy")).toBe(false);
  });

  describe("result-lock unblocked requests and rate-limit recovery", () => {
    let initialUrl = "";

    beforeEach(() => {
      initialUrl = window.location.href;
      vi.doMock("./common", () => ({
        ShareLink: { copyShareableLink: vi.fn() },
      }));
    });

    afterEach(() => {
      window.history.replaceState({}, "", initialUrl);
      delete window.__checkoutReturnUrl;
      try {
        window.sessionStorage.removeItem("classifast:checkout-recovery");
      } catch {}
    });

    it("autoloads immediately on timer tick when data-auth-gated is false and auth is not ready", async () => {
      window.__authReady = false;
      const form = getClassifierForm();
      form.dataset["autoloadEnabled"] = "true";
      form.dataset["initialQueryPresent"] = "true";
      form.dataset["authGated"] = "false";

      await import("./classifier");
      vi.advanceTimersByTime(0);

      expect(window.htmx?.trigger).toHaveBeenCalledExactlyOnceWith(
        form,
        "submit",
      );
    });

    it("does not prevent manual form submission when data-auth-gated is false and auth is not ready", async () => {
      window.__authReady = false;
      const form = getClassifierForm();
      form.dataset["authGated"] = "false";

      await import("./classifier");
      const submitEvent = new Event("submit", {
        bubbles: true,
        cancelable: true,
      });
      form.dispatchEvent(submitEvent);

      expect(submitEvent.defaultPrevented).toBe(false);
      expect(window.htmx?.trigger).not.toHaveBeenCalled();
    });

    it.each([
      {
        label: "?checkout=success query param",
        setup: () => {
          window.history.replaceState({}, "", "/NAICS/?checkout=success");
        },
      },
      {
        label: "window.__checkoutReturnUrl",
        setup: () => {
          window.__checkoutReturnUrl = "http://localhost:3000/NAICS/?checkout=success";
        },
      },
      {
        label: "sessionStorage checkout-recovery entry",
        setup: () => {
          window.sessionStorage.setItem(
            "classifast:checkout-recovery",
            '{"startedAt":1}',
          );
        },
      },
    ])(
      "still waits for htmx:authReady during checkout recovery ($label)",
      async ({ setup }) => {
        window.__authReady = false;
        setup();
        const form = getClassifierForm();
        form.dataset["autoloadEnabled"] = "true";
        form.dataset["initialQueryPresent"] = "true";
        form.dataset["authGated"] = "false";

        await import("./classifier");
        vi.advanceTimersByTime(0);

        expect(window.htmx?.trigger).not.toHaveBeenCalled();

        window.__authReady = true;
        document.body.dispatchEvent(new CustomEvent("htmx:authReady"));
        vi.advanceTimersByTime(0);

        expect(window.htmx?.trigger).toHaveBeenCalledExactlyOnceWith(
          form,
          "submit",
        );
      },
    );

    it("retries a 429 early unauthenticated request once for Pro users when htmx:authReady arrives later", async () => {
      window.__authReady = false;
      const form = getClassifierForm();
      form.dataset["authGated"] = "false";
      const resultsContainer = document.getElementById(
        "results-container",
      ) as HTMLElement;

      await import("./classifier");

      const ctx = {
        sourceElement: form,
        target: resultsContainer,
        response: { status: 429, headers: new Headers() },
        text: "<div>Too many lookups</div>",
      };
      document.body.dispatchEvent(
        new CustomEvent("htmx:before:request", {
          detail: { ctx },
        } as CustomEventInit),
      );
      document.body.dispatchEvent(
        new CustomEvent("htmx:response:error", {
          detail: { ctx },
        } as CustomEventInit),
      );

      expect(window.htmx?.trigger).not.toHaveBeenCalled();

      if (!window.Clerk) throw new Error("Missing Clerk");
      window.Clerk.user = { id: "user_pro", publicMetadata: { tier: "pro" } };
      window.__authReady = true;
      document.body.dispatchEvent(new CustomEvent("htmx:authReady"));
      document.body.dispatchEvent(new CustomEvent("htmx:authReady"));

      expect(window.htmx?.trigger).toHaveBeenCalledExactlyOnceWith(
        form,
        "submit",
      );
    });

    it("retries a 429 early unauthenticated request immediately for Pro users when htmx:authReady arrived before the 429", async () => {
      window.__authReady = false;
      const form = getClassifierForm();
      form.dataset["authGated"] = "false";
      const resultsContainer = document.getElementById(
        "results-container",
      ) as HTMLElement;

      await import("./classifier");

      const ctx: {
        sourceElement: HTMLFormElement;
        target: HTMLElement;
        response: { status: number; headers: Headers };
        text: string;
        swap?: string;
      } = {
        sourceElement: form,
        target: resultsContainer,
        response: { status: 429, headers: new Headers() },
        text: "<div>Too many lookups</div>",
      };
      document.body.dispatchEvent(
        new CustomEvent("htmx:before:request", {
          detail: { ctx },
        } as CustomEventInit),
      );

      if (!window.Clerk) throw new Error("Missing Clerk");
      window.Clerk.user = { id: "user_pro", publicMetadata: { tier: "pro" } };
      window.__authReady = true;
      document.body.dispatchEvent(new CustomEvent("htmx:authReady"));
      expect(window.htmx?.trigger).not.toHaveBeenCalled();

      document.body.dispatchEvent(
        new CustomEvent("htmx:response:error", {
          detail: { ctx },
        } as CustomEventInit),
      );
      expect(ctx.swap).toBe("none");
      vi.advanceTimersByTime(0);

      expect(window.htmx?.trigger).toHaveBeenCalledExactlyOnceWith(
        form,
        "submit",
      );
    });

    it("does not retry a 429 early unauthenticated request for anonymous users", async () => {
      window.__authReady = false;
      const form = getClassifierForm();
      form.dataset["authGated"] = "false";
      const resultsContainer = document.getElementById(
        "results-container",
      ) as HTMLElement;

      await import("./classifier");

      const ctx = {
        sourceElement: form,
        target: resultsContainer,
        response: { status: 429, headers: new Headers() },
        text: "<div>Too many lookups</div>",
      };
      document.body.dispatchEvent(
        new CustomEvent("htmx:before:request", {
          detail: { ctx },
        } as CustomEventInit),
      );
      document.body.dispatchEvent(
        new CustomEvent("htmx:response:error", {
          detail: { ctx },
        } as CustomEventInit),
      );

      window.__authReady = true;
      document.body.dispatchEvent(new CustomEvent("htmx:authReady"));

      expect(window.htmx?.trigger).not.toHaveBeenCalled();
    });

    it("cancels a pending 429 auth-ready retry when the user edits the textarea", async () => {
      window.__authReady = false;
      const form = getClassifierForm();
      form.dataset["authGated"] = "false";
      const resultsContainer = document.getElementById(
        "results-container",
      ) as HTMLElement;
      const textarea = document.getElementById(
        "product_description_area",
      ) as HTMLTextAreaElement;

      await import("./classifier");

      const ctx = {
        sourceElement: form,
        target: resultsContainer,
        response: { status: 429, headers: new Headers() },
        text: "<div>Too many lookups</div>",
      };
      document.body.dispatchEvent(
        new CustomEvent("htmx:before:request", {
          detail: { ctx },
        } as CustomEventInit),
      );
      document.body.dispatchEvent(
        new CustomEvent("htmx:response:error", {
          detail: { ctx },
        } as CustomEventInit),
      );

      textarea.value = "new product description";
      textarea.dispatchEvent(new Event("input", { bubbles: true }));

      if (!window.Clerk) throw new Error("Missing Clerk");
      window.Clerk.user = { id: "user_pro", publicMetadata: { tier: "pro" } };
      window.__authReady = true;
      document.body.dispatchEvent(new CustomEvent("htmx:authReady"));

      expect(window.htmx?.trigger).not.toHaveBeenCalled();
    });
  });

  describe("version preference persistence", () => {
    let initialUrl = "";

    beforeEach(() => {
      initialUrl = window.location.href;
      vi.doMock("./common", () => ({
        ShareLink: { copyShareableLink: vi.fn() },
      }));
    });

    afterEach(() => {
      window.history.replaceState({}, "", initialUrl);
    });

    function renderVersionForm(options: {
      classifierType: string;
      versions: readonly string[];
      selectedVersion?: string;
      defaultVersion?: string;
      initialQueryPresent?: boolean;
      autoloadEnabled?: boolean;
      query?: string;
      resultsHtml?: string;
      omitClassifierTypeAttr?: boolean;
      hxGet?: string;
    }): HTMLFormElement {
      const defaultVersion = options.defaultVersion ?? options.versions[0] ?? "";
      const selectedVersion = options.selectedVersion ?? defaultVersion;
      const optionMarkup = options.versions
        .map(
          (version) =>
            `<option value="${version}"${version === selectedVersion ? " selected" : ""}>${version}</option>`,
        )
        .join("");
      const classifierTypeAttr = options.omitClassifierTypeAttr
        ? ""
        : `data-classifier-type="${options.classifierType}"`;
      const selectorMarkup =
        options.versions.length > 0
          ? `<select id="version_selector" name="version">${optionMarkup}</select>`
          : "";

      document.body.innerHTML = `
        <form
          id="classifier-form"
          hx-get="${options.hxGet ?? `/${options.classifierType}/fragment`}"
          ${classifierTypeAttr}
          data-initial-query-present="${options.initialQueryPresent ? "true" : "false"}"
          data-autoload-enabled="${options.autoloadEnabled ? "true" : "false"}"
          data-default-top-k="10"
          data-default-version="${defaultVersion}"
        >
          <textarea id="product_description_area" name="product_description">${options.query ?? ""}</textarea>
          <select id="show_top_k_categories" name="top_k">
            <option value="10" selected>10</option>
          </select>
          ${selectorMarkup}
          <button type="submit">Submit</button>
        </form>
        <div id="loading-indicator"></div>
        <section id="results-section">
          <div id="results-container">${options.resultsHtml ?? ""}</div>
        </section>
      `;

      return getClassifierForm();
    }

    it("saves non-default selections per classifier and clears only that classifier on default", async () => {
      window.history.replaceState({}, "", "/NIC/");
      renderVersionForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
      });

      await import("./classifier");

      const nicSelector = document.getElementById(
        "version_selector",
      ) as HTMLSelectElement;
      nicSelector.value = "NIC 2025";
      nicSelector.dispatchEvent(new Event("change", { bubbles: true }));

      expect(window.localStorage.getItem("classifast:version:NIC")).toBe(
        "NIC 2025",
      );
      expect(window.htmx?.trigger).not.toHaveBeenCalled();

      window.history.replaceState({}, "", "/ISIC/");
      renderVersionForm({
        classifierType: "ISIC",
        versions: ["ISIC Rev. 5", "ISIC Rev. 4"],
      });
      vi.resetModules();
      await import("./classifier");

      const isicSelector = document.getElementById(
        "version_selector",
      ) as HTMLSelectElement;
      isicSelector.value = "ISIC Rev. 4";
      isicSelector.dispatchEvent(new Event("change", { bubbles: true }));

      expect(window.localStorage.getItem("classifast:version:ISIC")).toBe(
        "ISIC Rev. 4",
      );
      expect(window.localStorage.getItem("classifast:version:NIC")).toBe(
        "NIC 2025",
      );

      window.history.replaceState({}, "", "/NIC/");
      renderVersionForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
      });
      vi.resetModules();
      await import("./classifier");

      const reloadedNicSelector = document.getElementById(
        "version_selector",
      ) as HTMLSelectElement;
      expect(reloadedNicSelector.value).toBe("NIC 2025");

      reloadedNicSelector.value = "NIC 2008";
      reloadedNicSelector.dispatchEvent(new Event("change", { bubbles: true }));

      expect(window.localStorage.getItem("classifast:version:NIC")).toBeNull();
      expect(window.localStorage.getItem("classifast:version:ISIC")).toBe(
        "ISIC Rev. 4",
      );
    });

    it("restores saved version on base pages without reloading and serializes it on submit", async () => {
      window.__authReady = true;
      window.localStorage.setItem("classifast:version:NIC", "NIC 2025");
      window.history.replaceState({}, "", "/NIC/");
      const form = renderVersionForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
        autoloadEnabled: false,
        query: "software consultancy",
        resultsHtml: "<div>SSR NIC 2008 example</div>",
      });

      await import("./classifier");
      vi.advanceTimersByTime(0);

      const selector = document.getElementById(
        "version_selector",
      ) as HTMLSelectElement;
      expect(selector.value).toBe("NIC 2025");
      expect(
        selector.querySelector('option[value="NIC 2025"]')?.hasAttribute(
          "selected",
        ),
      ).toBe(true);
      expect(window.htmx?.trigger).not.toHaveBeenCalled();
      expect(
        document.getElementById("results-container")?.textContent,
      ).toContain("SSR NIC 2008 example");

      const savedSubmitDetail = createConfigRequestDetail(form);
      document.body.dispatchEvent(
        new CustomEvent("htmx:config:request", {
          detail: savedSubmitDetail,
        } as CustomEventInit),
      );
      expect(savedSubmitDetail.ctx.request.body.get("version")).toBe(
        "NIC 2025",
      );

      selector.value = "NIC 2008";
      selector.dispatchEvent(new Event("change", { bubbles: true }));

      const defaultSubmitDetail = createConfigRequestDetail(form);
      document.body.dispatchEvent(
        new CustomEvent("htmx:config:request", {
          detail: defaultSubmitDetail,
        } as CustomEventInit),
      );
      expect(defaultSubmitDetail.ctx.request.body.get("version")).toBeNull();
    });

    it("falls back to hx-get fragment path when cached HTML omits data-classifier-type", async () => {
      window.localStorage.setItem("classifast:version:UK-SIC", "UK SIC 2026");
      window.history.replaceState({}, "", "/UK-SIC/");
      renderVersionForm({
        classifierType: "UK-SIC",
        versions: ["UK SIC 2007", "UK SIC 2026"],
        omitClassifierTypeAttr: true,
        hxGet: "/uk-sic/fragment/",
      });

      await import("./classifier");

      const selector = document.getElementById(
        "version_selector",
      ) as HTMLSelectElement;
      expect(selector.value).toBe("UK SIC 2026");

      selector.value = "UK SIC 2007";
      selector.dispatchEvent(new Event("change", { bubbles: true }));
      expect(
        window.localStorage.getItem("classifast:version:UK-SIC"),
      ).toBeNull();
    });

    it("keeps rendered default version on query pages without ?version= regardless of autoload state", async () => {
      window.__authReady = true;
      window.localStorage.setItem("classifast:version:NIC", "NIC 2025");
      window.history.replaceState({}, "", "/NIC/trucking/");
      const autoloadForm = renderVersionForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
        selectedVersion: "NIC 2008",
        initialQueryPresent: true,
        autoloadEnabled: true,
        query: "trucking",
      });

      await import("./classifier");
      vi.advanceTimersByTime(0);

      expect(
        (document.getElementById("version_selector") as HTMLSelectElement)
          .value,
      ).toBe("NIC 2008");
      expect(window.localStorage.getItem("classifast:version:NIC")).toBe(
        "NIC 2025",
      );
      expect(window.htmx?.trigger).toHaveBeenCalledWith(autoloadForm, "submit");

      const autoloadDetail = createConfigRequestDetail(autoloadForm);
      document.body.dispatchEvent(
        new CustomEvent("htmx:config:request", {
          detail: autoloadDetail,
        } as CustomEventInit),
      );
      expect(autoloadDetail.ctx.request.body.get("version")).toBeNull();

      window.history.replaceState({}, "", "/NIC/pharmacy/");
      renderVersionForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
        selectedVersion: "NIC 2008",
        initialQueryPresent: true,
        autoloadEnabled: false,
        query: "pharmacy",
        resultsHtml: "<div>Cached SSR NIC 2008 results</div>",
      });
      vi.resetModules();
      await import("./classifier");

      expect(
        (document.getElementById("version_selector") as HTMLSelectElement)
          .value,
      ).toBe("NIC 2008");
      expect(window.localStorage.getItem("classifast:version:NIC")).toBe(
        "NIC 2025",
      );
    });

    it("respects explicit ?version= links on query and base pages without overwriting saved localStorage", async () => {
      window.localStorage.setItem("classifast:version:ISIC", "ISIC Rev. 4");
      window.history.replaceState(
        {},
        "",
        "/ISIC/trucking/?version=ISIC+Rev.+5",
      );
      renderVersionForm({
        classifierType: "ISIC",
        versions: ["ISIC Rev. 5", "ISIC Rev. 4"],
        selectedVersion: "ISIC Rev. 5",
        initialQueryPresent: true,
        query: "trucking",
      });

      await import("./classifier");

      expect(
        (document.getElementById("version_selector") as HTMLSelectElement)
          .value,
      ).toBe("ISIC Rev. 5");
      expect(window.localStorage.getItem("classifast:version:ISIC")).toBe(
        "ISIC Rev. 4",
      );

      window.history.replaceState({}, "", "/ISIC/?version=ISIC+Rev.+5");
      renderVersionForm({
        classifierType: "ISIC",
        versions: ["ISIC Rev. 5", "ISIC Rev. 4"],
        selectedVersion: "ISIC Rev. 5",
        initialQueryPresent: false,
      });
      vi.resetModules();
      await import("./classifier");

      expect(
        (document.getElementById("version_selector") as HTMLSelectElement)
          .value,
      ).toBe("ISIC Rev. 5");
      expect(window.localStorage.getItem("classifast:version:ISIC")).toBe(
        "ISIC Rev. 4",
      );
    });

    it("uses last-value-wins ?version= matching FastAPI and falls back to saved version when invalid", async () => {
      window.localStorage.setItem("classifast:version:NIC", "NIC 2025");

      window.history.replaceState(
        {},
        "",
        "/NIC/?version=invalid&version=NIC+2008",
      );
      renderVersionForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
      });
      await import("./classifier");
      expect(
        (document.getElementById("version_selector") as HTMLSelectElement)
          .value,
      ).toBe("NIC 2008");

      window.history.replaceState(
        {},
        "",
        "/NIC/?version=NIC+2008&version=invalid",
      );
      renderVersionForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
      });
      vi.resetModules();
      await import("./classifier");
      expect(
        (document.getElementById("version_selector") as HTMLSelectElement)
          .value,
      ).toBe("NIC 2025");

      window.history.replaceState({}, "", "/NIC/?version=");
      renderVersionForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
      });
      vi.resetModules();
      await import("./classifier");
      expect(
        (document.getElementById("version_selector") as HTMLSelectElement)
          .value,
      ).toBe("NIC 2025");
    });

    it("clears stale and empty saved versions that do not match any selector option", async () => {
      window.history.replaceState({}, "", "/NIC/");

      for (const staleValue of ["NIC 1998", ""]) {
        window.localStorage.setItem("classifast:version:NIC", staleValue);
        renderVersionForm({
          classifierType: "NIC",
          versions: ["NIC 2008", "NIC 2025"],
        });
        vi.resetModules();
        await import("./classifier");

        expect(
          (document.getElementById("version_selector") as HTMLSelectElement)
            .value,
        ).toBe("NIC 2008");
        expect(
          window.localStorage.getItem("classifast:version:NIC"),
        ).toBeNull();
      }
    });

    it("keeps rendered version on query-page history restore and restores saved version on base-page history restore", async () => {
      window.__authReady = true;
      window.history.replaceState({}, "", "/NIC/pharmacy/");
      renderVersionForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
        selectedVersion: "NIC 2008",
        initialQueryPresent: true,
        query: "pharmacy",
      });

      await import("./classifier");
      const querySnapshot = document.body.innerHTML;

      window.localStorage.setItem("classifast:version:NIC", "NIC 2025");
      restoreBodyMarkup(querySnapshot);
      expect(
        (document.getElementById("version_selector") as HTMLSelectElement)
          .value,
      ).toBe("NIC 2008");

      window.history.replaceState({}, "", "/NIC/");
      renderVersionForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
        selectedVersion: "NIC 2008",
        initialQueryPresent: false,
      });
      const baseSnapshot = document.body.innerHTML;
      restoreBodyMarkup(baseSnapshot);

      expect(
        (document.getElementById("version_selector") as HTMLSelectElement)
          .value,
      ).toBe("NIC 2025");
    });

    it("resyncs base-page dropdown on bfcache pageshow without mutating HTMX-navigated query paths", async () => {
      window.history.replaceState({}, "", "/NIC/");
      renderVersionForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
      });

      await import("./classifier");

      const selector = document.getElementById(
        "version_selector",
      ) as HTMLSelectElement;
      expect(selector.value).toBe("NIC 2008");

      window.localStorage.setItem("classifast:version:NIC", "NIC 2025");
      window.dispatchEvent(
        new PageTransitionEvent("pageshow", { persisted: false }),
      );
      expect(selector.value).toBe("NIC 2008");

      window.dispatchEvent(
        new PageTransitionEvent("pageshow", { persisted: true }),
      );
      expect(selector.value).toBe("NIC 2025");
      expect(
        selector.querySelector('option[value="NIC 2025"]')?.hasAttribute(
          "selected",
        ),
      ).toBe(true);

      window.localStorage.removeItem("classifast:version:NIC");
      window.dispatchEvent(
        new PageTransitionEvent("pageshow", { persisted: true }),
      );
      expect(selector.value).toBe("NIC 2008");

      window.history.replaceState({}, "", "/NIC/trucking/");
      window.localStorage.setItem("classifast:version:NIC", "NIC 2025");
      window.dispatchEvent(
        new PageTransitionEvent("pageshow", { persisted: true }),
      );
      expect(selector.value).toBe("NIC 2008");

      window.history.replaceState({}, "", "/NIC/?version=NIC+2008");
      window.dispatchEvent(
        new PageTransitionEvent("pageshow", { persisted: true }),
      );
      expect(selector.value).toBe("NIC 2008");
    });

    it("handles single-version and versionless classifiers cleanly", async () => {
      window.localStorage.setItem("classifast:version:NAICS", "2017 NAICS");
      window.history.replaceState({}, "", "/NAICS/");
      renderVersionForm({
        classifierType: "NAICS",
        versions: ["2022 NAICS"],
      });

      await import("./classifier");
      expect(
        (document.getElementById("version_selector") as HTMLSelectElement)
          .value,
      ).toBe("2022 NAICS");
      expect(
        window.localStorage.getItem("classifast:version:NAICS"),
      ).toBeNull();

      renderVersionForm({
        classifierType: "NAICS",
        versions: [],
      });
      vi.resetModules();
      await expect(import("./classifier")).resolves.toBeDefined();
    });

    it("tolerates localStorage errors during init, bfcache restore, and version changes", async () => {
      window.history.replaceState({}, "", "/NIC/");
      vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
        throw new DOMException("Blocked", "SecurityError");
      });
      vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
        throw new DOMException("Quota exceeded", "QuotaExceededError");
      });
      vi.spyOn(Storage.prototype, "removeItem").mockImplementation(() => {
        throw new DOMException("Blocked", "SecurityError");
      });
      renderVersionForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
      });

      await expect(import("./classifier")).resolves.toBeDefined();

      const selector = document.getElementById(
        "version_selector",
      ) as HTMLSelectElement;
      selector.value = "NIC 2025";
      expect(() =>
        selector.dispatchEvent(new Event("change", { bubbles: true })),
      ).not.toThrow();

      window.dispatchEvent(
        new PageTransitionEvent("pageshow", { persisted: true }),
      );
      expect(selector.value).toBe("NIC 2025");

      const descriptor = Object.getOwnPropertyDescriptor(
        window,
        "localStorage",
      );
      Object.defineProperty(window, "localStorage", {
        configurable: true,
        get() {
          throw new DOMException("Access denied", "SecurityError");
        },
      });
      try {
        renderVersionForm({
          classifierType: "NIC",
          versions: ["NIC 2008", "NIC 2025"],
        });
        vi.resetModules();
        await expect(import("./classifier")).resolves.toBeDefined();
      } finally {
        if (descriptor) {
          Object.defineProperty(window, "localStorage", descriptor);
        }
      }
    });
  });
});
