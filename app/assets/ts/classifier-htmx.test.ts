import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  afterAll,
  afterEach,
  beforeAll,
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from "vitest";

const HTMX_SOURCE = readFileSync(
  resolve(process.cwd(), "app/static/htmx.min.js"),
  "utf8",
);

let realHtmx: HtmxInstance;
let originalXPathEvaluate: typeof XPathExpression.prototype.evaluate;
let originalCssDescriptor: PropertyDescriptor | undefined;

function createDeferred<T>() {
  let resolvePromise!: (value: T) => void;
  let rejectPromise!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolvePromise = res;
    rejectPromise = rej;
  });
  return { promise, resolve: resolvePromise, reject: rejectPromise };
}

function renderForm(options: {
  classifierType: string;
  versions: string[];
  selectedVersion?: string;
  defaultVersion?: string;
  defaultExamplePrefill?: boolean;
  autoloadEnabled?: boolean;
  initialQueryPresent?: boolean;
  query?: string;
  resultsHtml?: string;
}): HTMLFormElement {
  const defaultVersion = options.defaultVersion ?? options.versions[0] ?? "";
  const selectedVersion = options.selectedVersion ?? defaultVersion;
  const optionMarkup = options.versions
    .map(
      (version) =>
        `<option value="${version}"${version === selectedVersion ? " selected" : ""}>${version}</option>`,
    )
    .join("");

  document.body.innerHTML = `
    <form
      id="classifier-form"
      hx-get="/${options.classifierType}/fragment"
      hx-target="#results-container"
      hx-swap="innerHTML"
      hx-indicator="#loading-indicator"
      hx-sync="this:replace"
      data-classifier-type="${options.classifierType}"
      data-initial-query-present="${options.initialQueryPresent ? "true" : "false"}"
      data-default-example-prefill="${options.defaultExamplePrefill ? "true" : "false"}"
      data-autoload-enabled="${options.autoloadEnabled ? "true" : "false"}"
      data-default-top-k="10"
      data-default-version="${defaultVersion}"
    >
      <textarea id="product_description_area" name="product_description" required>${options.query ?? ""}</textarea>
      <input type="checkbox" id="enhance-query-switch" name="enhance_query" value="1" role="switch">
      <select id="show_top_k_categories" name="top_k">
        <option value="10" selected>10</option>
        <option value="30">30</option>
      </select>
      <select id="version_selector" name="version">
        ${optionMarkup}
      </select>
      <button type="submit">Submit</button>
    </form>
    <div id="loading-indicator"></div>
    <section id="results-section">
      <div id="results-container">${options.resultsHtml ?? ""}</div>
    </section>
  `;

  const form = document.getElementById("classifier-form") as HTMLFormElement;
  realHtmx.process(form);
  return form;
}

async function flushMicrotasks(): Promise<void> {
  for (let i = 0; i < 6; i += 1) {
    await Promise.resolve();
  }
}

describe("ClassifierPage with real htmx 4 runtime", () => {
  beforeAll(async () => {
    originalXPathEvaluate = window.XPathExpression.prototype.evaluate;
    window.XPathExpression.prototype.evaluate = function (
      contextNode: Node,
      type?: number,
      result?: XPathResult | null,
    ): XPathResult {
      return originalXPathEvaluate.call(
        this,
        contextNode,
        type ?? 0,
        result ?? null,
      );
    };

    originalCssDescriptor = Object.getOwnPropertyDescriptor(globalThis, "CSS");
    if (typeof globalThis.CSS === "undefined") {
      Object.defineProperty(globalThis, "CSS", {
        configurable: true,
        writable: true,
        value: {
          escape: (value: string) => value.replace(/([^\w-])/g, "\\$1"),
          supports: () => false,
        },
      });
    }

    window.eval(HTMX_SOURCE);
    if (!window.htmx) {
      throw new Error("Expected real htmx.min.js to initialize window.htmx");
    }
    realHtmx = window.htmx;
    await new Promise((resolveTimer) => setTimeout(resolveTimer, 0));
  });

  afterAll(() => {
    window.XPathExpression.prototype.evaluate = originalXPathEvaluate;
    if (originalCssDescriptor) {
      Object.defineProperty(globalThis, "CSS", originalCssDescriptor);
    } else {
      Reflect.deleteProperty(globalThis, "CSS");
    }
  });

  beforeEach(() => {
    vi.resetModules();
    vi.useFakeTimers();
    window.htmx = realHtmx;
    vi.doMock("./common", () => ({
      ShareLink: { copyShareableLink: vi.fn() },
    }));
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("completes base-page version autoload after 100ms textarea clear, keeps URL, and preserves document title", async () => {
    const initialUrl = window.location.href;
    const pushStateSpy = vi.spyOn(window.history, "pushState");
    const replaceStateSpy = vi.spyOn(window.history, "replaceState");
    const fetchMock = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) => {
        return new Response(
          '<div id="restored-results">NIC 2025 example results</div><title id="page-title" hx-swap-oob="true">NIC code for \'Basmati rice farming\' (India)</title>',
          {
            status: 200,
            headers: {
              "Content-Type": "text/html",
              "HX-Push-Url": "/NIC/Basmati_rice_farming/?version=NIC+2025",
            },
          },
        );
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const enhancerAbort = new AbortController();
    try {
      window.localStorage.setItem("classifast:version:NIC", "NIC 2025");
      window.history.replaceState({}, "", "/NIC/");
      document.head.innerHTML =
        '<script src="https://clerk.classifast.com/npm/@clerk/clerk-js@6/dist/clerk.browser.js"></script>';
      document.title = "NIC Code Finder (India)";
      pushStateSpy.mockClear();
      replaceStateSpy.mockClear();

      renderForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
        defaultExamplePrefill: true,
        autoloadEnabled: false,
        initialQueryPresent: false,
        query: "Basmati rice farming",
        resultsHtml: "<div>SSR NIC 2008 results</div>",
      });

      const { TextareaEnhancer } = await vi.importActual<
        typeof import("./common")
      >("./common");
      new TextareaEnhancer("product_description_area", enhancerAbort.signal);
      await import("./classifier");

      const textarea = document.getElementById(
        "product_description_area",
      ) as HTMLTextAreaElement;
      const resultsSection = document.getElementById(
        "results-section",
      ) as HTMLElement;
      const resultsContainer = document.getElementById(
        "results-container",
      ) as HTMLElement;

      expect(resultsSection.classList.contains("hidden")).toBe(false);
      expect(resultsContainer.textContent).toContain("Loading...");

      vi.advanceTimersByTime(150);
      expect(textarea.value).toBe("");

      window.__authReady = true;
      document.body.dispatchEvent(new CustomEvent("htmx:authReady"));
      vi.advanceTimersByTime(0);
      await flushMicrotasks();

      expect(fetchMock).toHaveBeenCalledTimes(1);
      const requestUrl = new URL(
        String(fetchMock.mock.calls[0]?.[0]),
        window.location.origin,
      );
      expect(requestUrl.pathname).toBe("/NIC/fragment");
      expect(requestUrl.searchParams.get("product_description")).toBe(
        "Basmati rice farming",
      );
      expect(requestUrl.searchParams.get("version")).toBe("NIC 2025");

      expect(resultsContainer.textContent).toContain(
        "NIC 2025 example results",
      );
      expect(textarea.value).toBe("");
      expect(window.location.pathname + window.location.search).toBe("/NIC/");
      expect(document.title).toBe("NIC Code Finder (India)");
      expect(pushStateSpy).not.toHaveBeenCalled();
      expect(replaceStateSpy).toHaveBeenCalled();
    } finally {
      enhancerAbort.abort();
      window.history.replaceState({}, "", initialUrl);
    }
  });

  it("replaces history with response URL on query page autoload without adding a pushState entry", async () => {
    const initialUrl = window.location.href;
    const pushStateSpy = vi.spyOn(window.history, "pushState");
    const replaceStateSpy = vi.spyOn(window.history, "replaceState");
    const fetchMock = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) => {
        return new Response(
          '<div>v2 query results</div><title id="page-title" hx-swap-oob="true">NAICS codes for \'industrial pump\'</title>',
          {
            status: 200,
            headers: {
              "Content-Type": "text/html",
              "HX-Push-Url": "/NAICS/industrial_pump/?version=v2",
            },
          },
        );
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    try {
      window.__authReady = true;
      window.localStorage.setItem("classifast:version:NAICS", "v2");
      window.history.replaceState({}, "", "/NAICS/industrial_pump/");
      document.title = "NAICS Code Finder";
      pushStateSpy.mockClear();
      replaceStateSpy.mockClear();

      renderForm({
        classifierType: "NAICS",
        versions: ["v1", "v2"],
        initialQueryPresent: true,
        autoloadEnabled: true,
        query: "industrial pump",
      });

      await import("./classifier");
      vi.advanceTimersByTime(0);
      await flushMicrotasks();

      expect(fetchMock).toHaveBeenCalledTimes(1);
      expect(window.location.pathname + window.location.search).toBe(
        "/NAICS/industrial_pump/?version=v2",
      );
      expect(document.title).toBe("NAICS codes for 'industrial pump'");
      expect(pushStateSpy).not.toHaveBeenCalled();
      expect(replaceStateSpy).toHaveBeenCalled();
    } finally {
      window.history.replaceState({}, "", initialUrl);
    }
  });

  it("keeps explicit default ?version= links intact during autoload without overwriting localStorage", async () => {
    const initialUrl = window.location.href;
    const pushStateSpy = vi.spyOn(window.history, "pushState");
    const fetchMock = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) => {
        return new Response("<div>NIC 2008 pharmacy results</div>", {
          status: 200,
          headers: {
            "Content-Type": "text/html",
            "HX-Push-Url": "/NIC/pharmacy/",
          },
        });
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    try {
      window.__authReady = true;
      window.localStorage.setItem("classifast:version:NIC", "NIC 2025");
      window.history.replaceState({}, "", "/NIC/pharmacy/?version=NIC+2008");
      pushStateSpy.mockClear();

      renderForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
        selectedVersion: "NIC 2008",
        initialQueryPresent: true,
        autoloadEnabled: true,
        query: "pharmacy",
      });

      await import("./classifier");
      vi.advanceTimersByTime(0);
      await flushMicrotasks();

      expect(fetchMock).toHaveBeenCalledTimes(1);
      const requestUrl = new URL(
        String(fetchMock.mock.calls[0]?.[0]),
        window.location.origin,
      );
      expect(requestUrl.searchParams.get("version")).toBeNull();
      expect(window.location.pathname + window.location.search).toBe(
        "/NIC/pharmacy/?version=NIC+2008",
      );
      expect(window.localStorage.getItem("classifast:version:NIC")).toBe(
        "NIC 2025",
      );
      expect(pushStateSpy).not.toHaveBeenCalled();
    } finally {
      window.history.replaceState({}, "", initialUrl);
    }
  });

  it("pushes URL and updates title when a manual submit supersedes an in-flight autoload via hx-sync", async () => {
    const initialUrl = window.location.href;
    const pushStateSpy = vi.spyOn(window.history, "pushState");
    const firstFetch = createDeferred<Response>();
    let firstAborted = false;

    const fetchMock = vi.fn(
      (_input: RequestInfo | URL, init?: RequestInit) => {
        if (fetchMock.mock.calls.length === 1) {
          init?.signal?.addEventListener("abort", () => {
            firstAborted = true;
            firstFetch.reject(new DOMException("Aborted", "AbortError"));
          });
          return firstFetch.promise;
        }
        return Promise.resolve(
          new Response(
            '<div>Solar panel results</div><title id="page-title" hx-swap-oob="true">NIC code for \'solar panels\' (India)</title>',
            {
              status: 200,
              headers: {
                "Content-Type": "text/html",
                "HX-Push-Url": "/NIC/solar_panels/?version=NIC+2025",
              },
            },
          ),
        );
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    try {
      window.__authReady = true;
      window.localStorage.setItem("classifast:version:NIC", "NIC 2025");
      window.history.replaceState({}, "", "/NIC/");
      document.title = "NIC Code Finder (India)";
      pushStateSpy.mockClear();

      const form = renderForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
        defaultExamplePrefill: true,
        autoloadEnabled: false,
        initialQueryPresent: false,
        query: "Basmati rice farming",
        resultsHtml: "<div>SSR NIC 2008 results</div>",
      });

      await import("./classifier");
      vi.advanceTimersByTime(0);
      await flushMicrotasks();
      expect(fetchMock).toHaveBeenCalledTimes(1);

      const textarea = document.getElementById(
        "product_description_area",
      ) as HTMLTextAreaElement;
      textarea.value = "solar panels";
      textarea.dispatchEvent(new Event("input", { bubbles: true }));
      realHtmx.trigger(form, "submit");
      await flushMicrotasks();

      expect(firstAborted).toBe(true);
      expect(fetchMock).toHaveBeenCalledTimes(2);
      expect(window.location.pathname + window.location.search).toBe(
        "/NIC/solar_panels/?version=NIC+2025",
      );
      expect(document.title).toBe("NIC code for 'solar panels' (India)");
      expect(pushStateSpy).toHaveBeenCalledTimes(1);
    } finally {
      window.history.replaceState({}, "", initialUrl);
    }
  });

  it("restores saved version on HTMX history restore to a base page without mutating history", async () => {
    const initialUrl = window.location.href;
    const pushStateSpy = vi.spyOn(window.history, "pushState");
    const replaceStateSpy = vi.spyOn(window.history, "replaceState");
    const fetchMock = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) => {
        return new Response("<div>Restored NIC 2025 base results</div>", {
          status: 200,
          headers: {
            "Content-Type": "text/html",
          },
        });
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    try {
      window.__authReady = true;
      window.localStorage.setItem("classifast:version:NIC", "NIC 2025");
      window.history.replaceState({}, "", "/NIC/solar_panels/?version=NIC+2025");
      renderForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
        selectedVersion: "NIC 2025",
        initialQueryPresent: true,
        autoloadEnabled: false,
        query: "solar panels",
      });

      await import("./classifier");

      window.history.replaceState({ htmx: true }, "", "/NIC/");
      pushStateSpy.mockClear();
      replaceStateSpy.mockClear();

      renderForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
        selectedVersion: "NIC 2008",
        defaultExamplePrefill: true,
        autoloadEnabled: false,
        initialQueryPresent: false,
        query: "Basmati rice farming",
        resultsHtml: "<div>SSR NIC 2008 results</div>",
      });

      const restoreCtx: HtmxRequestContext = {
        sourceElement: document.body,
        target: document.body,
        swap: "outerSync",
        request: {
          action: "/NIC/",
          method: "GET",
          headers: { "HX-History-Restore-Request": "true" },
          body: null,
        },
      };
      document.dispatchEvent(
        new CustomEvent("htmx:after:swap", { detail: { ctx: restoreCtx } }),
      );
      vi.advanceTimersByTime(0);
      await flushMicrotasks();

      const selector = document.getElementById(
        "version_selector",
      ) as HTMLSelectElement;
      expect(selector.value).toBe("NIC 2025");
      expect(fetchMock).toHaveBeenCalledTimes(1);
      const requestUrl = new URL(
        String(fetchMock.mock.calls[0]?.[0]),
        window.location.origin,
      );
      expect(requestUrl.searchParams.get("version")).toBe("NIC 2025");
      expect(requestUrl.searchParams.get("push_url")).toBe("false");
      expect(
        document.getElementById("results-container")?.textContent,
      ).toContain("Restored NIC 2025 base results");
      expect(pushStateSpy).not.toHaveBeenCalled();
      expect(replaceStateSpy).not.toHaveBeenCalled();
    } finally {
      window.history.replaceState({}, "", initialUrl);
    }
  });

  it("keeps rendered default version on HTMX history restore to a query page", async () => {
    const initialUrl = window.location.href;
    const fetchMock = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) => {
        return new Response("<div>NIC 2008 pharmacy results</div>", {
          status: 200,
          headers: {
            "Content-Type": "text/html",
          },
        });
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    try {
      window.__authReady = true;
      window.localStorage.setItem("classifast:version:NIC", "NIC 2025");
      window.history.replaceState({}, "", "/NIC/solar_panels/?version=NIC+2025");
      renderForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
        selectedVersion: "NIC 2025",
        initialQueryPresent: true,
        autoloadEnabled: false,
        query: "solar panels",
      });

      await import("./classifier");

      window.history.replaceState({}, "", "/NIC/pharmacy/");
      renderForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
        selectedVersion: "NIC 2008",
        initialQueryPresent: true,
        autoloadEnabled: true,
        query: "pharmacy",
      });

      const restoreCtx: HtmxRequestContext = {
        sourceElement: document.body,
        target: document.body,
        swap: "outerSync",
        request: {
          action: "/NIC/pharmacy/",
          method: "GET",
          headers: { "HX-History-Restore-Request": "true" },
          body: null,
        },
      };
      document.dispatchEvent(
        new CustomEvent("htmx:after:swap", { detail: { ctx: restoreCtx } }),
      );
      vi.advanceTimersByTime(0);
      await flushMicrotasks();

      const selector = document.getElementById(
        "version_selector",
      ) as HTMLSelectElement;
      expect(selector.value).toBe("NIC 2008");
      expect(fetchMock).toHaveBeenCalledTimes(1);
      const requestUrl = new URL(
        String(fetchMock.mock.calls[0]?.[0]),
        window.location.origin,
      );
      expect(requestUrl.searchParams.get("version")).toBeNull();
      expect(requestUrl.searchParams.get("push_url")).toBe("false");
    } finally {
      window.history.replaceState({}, "", initialUrl);
    }
  });

  it("aborts an in-flight query autoload when the user manually switches version", async () => {
    const initialUrl = window.location.href;
    const firstFetch = createDeferred<Response>();
    let aborted = false;
    const fetchMock = vi.fn(
      (_input: RequestInfo | URL, init?: RequestInit) => {
        init?.signal?.addEventListener("abort", () => {
          aborted = true;
          firstFetch.reject(new DOMException("Aborted", "AbortError"));
        });
        return firstFetch.promise;
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    try {
      window.__authReady = true;
      window.localStorage.setItem("classifast:version:NIC", "NIC 2025");
      window.history.replaceState({}, "", "/NIC/pharmacy/");

      renderForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
        initialQueryPresent: true,
        autoloadEnabled: true,
        query: "pharmacy",
      });

      await import("./classifier");
      vi.advanceTimersByTime(0);
      await flushMicrotasks();
      expect(fetchMock).toHaveBeenCalledTimes(1);

      const selector = document.getElementById(
        "version_selector",
      ) as HTMLSelectElement;
      selector.value = "NIC 2008";
      selector.dispatchEvent(new Event("change", { bubbles: true }));
      await flushMicrotasks();

      expect(aborted).toBe(true);
      expect(selector.value).toBe("NIC 2008");
      expect(window.localStorage.getItem("classifast:version:NIC")).toBeNull();
      expect(window.location.pathname + window.location.search).toBe(
        "/NIC/pharmacy/",
      );
      expect(
        document.getElementById("results-container")?.getAttribute("aria-busy"),
      ).toBeNull();
    } finally {
      window.history.replaceState({}, "", initialUrl);
    }
  });

  it("recovers cleanly for a subsequent manual submit after a 503 autoload error", async () => {
    const initialUrl = window.location.href;
    const pushStateSpy = vi.spyOn(window.history, "pushState");
    const fetchMock = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) => {
        if (fetchMock.mock.calls.length === 1) {
          return new Response("<div>Queue full. Please try again.</div>", {
            status: 503,
            headers: { "Content-Type": "text/html" },
          });
        }
        return new Response(
          '<div>Solar panel results</div><title id="page-title" hx-swap-oob="true">NIC code for \'solar panels\' (India)</title>',
          {
            status: 200,
            headers: {
              "Content-Type": "text/html",
              "HX-Push-Url": "/NIC/solar_panels/?version=NIC+2025",
            },
          },
        );
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    try {
      window.__authReady = true;
      window.localStorage.setItem("classifast:version:NIC", "NIC 2025");
      window.history.replaceState({}, "", "/NIC/");
      document.title = "NIC Code Finder (India)";
      pushStateSpy.mockClear();

      const form = renderForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
        defaultExamplePrefill: true,
        autoloadEnabled: false,
        initialQueryPresent: false,
        query: "Basmati rice farming",
        resultsHtml: "<div>SSR NIC 2008 results</div>",
      });

      await import("./classifier");
      vi.advanceTimersByTime(0);
      await flushMicrotasks();

      expect(
        document.getElementById("results-container")?.textContent,
      ).toContain("Queue full. Please try again.");

      const textarea = document.getElementById(
        "product_description_area",
      ) as HTMLTextAreaElement;
      textarea.value = "solar panels";
      textarea.dispatchEvent(new Event("input", { bubbles: true }));
      realHtmx.trigger(form, "submit");
      await flushMicrotasks();

      expect(fetchMock).toHaveBeenCalledTimes(2);
      expect(window.location.pathname + window.location.search).toBe(
        "/NIC/solar_panels/?version=NIC+2025",
      );
      expect(document.title).toBe("NIC code for 'solar panels' (India)");
      expect(pushStateSpy).toHaveBeenCalledTimes(1);
    } finally {
      window.history.replaceState({}, "", initialUrl);
    }
  });

  it("reloads SSR query pages with the saved version and replaces the URL", async () => {
    const initialUrl = window.location.href;
    const pushStateSpy = vi.spyOn(window.history, "pushState");
    const replaceStateSpy = vi.spyOn(window.history, "replaceState");
    const fetchMock = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) => {
        return new Response("<div>NIC 2025 pharmacy results</div>", {
          status: 200,
          headers: {
            "Content-Type": "text/html",
            "HX-Push-Url": "/NIC/pharmacy/?version=NIC+2025",
          },
        });
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    try {
      window.__authReady = true;
      window.localStorage.setItem("classifast:version:NIC", "NIC 2025");
      window.history.replaceState({}, "", "/NIC/pharmacy/");
      pushStateSpy.mockClear();
      replaceStateSpy.mockClear();

      renderForm({
        classifierType: "NIC",
        versions: ["NIC 2008", "NIC 2025"],
        selectedVersion: "NIC 2008",
        initialQueryPresent: true,
        autoloadEnabled: false,
        query: "pharmacy",
        resultsHtml: "<div>SSR NIC 2008 pharmacy results</div>",
      });

      await import("./classifier");
      expect(
        document.getElementById("results-container")?.textContent,
      ).toContain("Loading...");

      vi.advanceTimersByTime(0);
      await flushMicrotasks();

      expect(fetchMock).toHaveBeenCalledTimes(1);
      expect(
        document.getElementById("results-container")?.textContent,
      ).toContain("NIC 2025 pharmacy results");
      expect(window.location.pathname + window.location.search).toBe(
        "/NIC/pharmacy/?version=NIC+2025",
      );
      expect(pushStateSpy).not.toHaveBeenCalled();
      expect(replaceStateSpy).toHaveBeenCalled();
    } finally {
      window.history.replaceState({}, "", initialUrl);
    }
  });
});
