import { ShareLink } from "./common";
import { unsealResults } from "./result-unseal";
import {
  clearSavedVersion,
  decideVersionPersistence,
  readSavedVersion,
  readUrlVersion,
  resolveClassifierType,
  resolveInitialVersion,
  writeSavedVersion,
} from "./version-preference";

const BASE_SCORE_BAR_DELAY_MS = 0;
const SCORE_BAR_STAGGER_MS = 100;
const MAX_SCORE_BAR_STAGGER_MS = 1000;

type AutoloadHistoryMode = "keep-url" | "replace-with-response-url";

type AutoloadState =
  | { kind: "idle" }
  | { kind: "pending"; historyMode: AutoloadHistoryMode }
  | { kind: "triggering"; historyMode: AutoloadHistoryMode }
  | {
      kind: "in-flight";
      ctx: HtmxRequestContext;
      historyMode: AutoloadHistoryMode;
    }
  | { kind: "done" };

type DescriptionToggleElements = {
  toggleButton: HTMLButtonElement;
  descriptionContent: HTMLElement;
  container: HTMLElement;
};

/**
 * Classifier page specific functionality
 * Handles form auto-submission, HTMX event handling, and UI interactions
 */

class ClassifierPage {
  private autoload: AutoloadState = { kind: "idle" };
  private readonly classifierType: string | null;
  private pendingAuthReadySubmission = false;
  private activeQuery: string | null = null;
  private defaultExampleQuery: string | null = null;
  private readonly activeResultsRequests = new Set<HtmxRequestContext>();
  private readonly lifecycle = new AbortController();
  private readonly timers = new Set<number>();

  constructor(
    private readonly form: HTMLFormElement,
    private readonly historyRestored: boolean,
  ) {
    this.classifierType = resolveClassifierType(form);
    window.__classifierLifecycleAbort?.abort();
    window.__classifierLifecycleAbort = this.lifecycle;
    this.lifecycle.signal.addEventListener(
      "abort",
      () => {
        this.timers.forEach((timer) => window.clearTimeout(timer));
        this.timers.clear();
        this.activeResultsRequests.clear();
        this.setResultsBusy(false);
        this.pendingAuthReadySubmission = false;
        this.autoload = { kind: "done" };
      },
      { once: true },
    );
    this.init();
  }

  private init(): void {
    document.documentElement.classList.add("js-score-animations");
    this.initializeQueryState();
    const restoredVersionHistoryMode = this.restoreVersionPreference();
    this.setupAuthReadySubmissionGate();
    this.setupInitialResultsAutoload(restoredVersionHistoryMode);
    this.setupTopKAutosubmit();
    this.setupVersionPersistence();
    this.setupHTMXListeners();
    this.setupDescriptionToggle();
    this.setupTextareaAutoGrow();
    this.setupAutoloadCancellationListeners();
    this.setupQueryStateTracking();
    this.attachShareButtonListener();
    this.animateScoreBars(document);
    this.ensureResultsSectionVisible();
    this.setupResultUnsealing();
  }

  dispose(): void {
    this.lifecycle.abort();
  }

  private schedule(callback: () => void, delay: number): number {
    const timer = window.setTimeout(() => {
      this.timers.delete(timer);
      if (!this.lifecycle.signal.aborted && this.form.isConnected) callback();
    }, delay);
    this.timers.add(timer);
    return timer;
  }

  private getLoadingIndicator(): HTMLElement | null {
    return document.getElementById("loading-indicator");
  }

  private showLoadingIndicator(): void {
    this.getLoadingIndicator()?.classList.add("htmx-request");
  }

  private hideLoadingIndicator(): void {
    this.getLoadingIndicator()?.classList.remove("htmx-request");
  }

  private setResultsBusy(busy: boolean): void {
    const resultsContainer = document.getElementById("results-container");
    if (!resultsContainer) {
      return;
    }
    if (busy) {
      resultsContainer.setAttribute("aria-busy", "true");
    } else {
      resultsContainer.removeAttribute("aria-busy");
    }
  }

  private isResultsTarget(target: EventTarget | null): target is HTMLElement {
    return (
      target instanceof HTMLElement &&
      target === document.getElementById("results-container")
    );
  }

  private getClassifierForm(): HTMLFormElement | null {
    return this.form.isConnected ? this.form : null;
  }

  private getAvailableVersions(versionSelector: HTMLSelectElement): string[] {
    return Array.from(versionSelector.options, (option) => option.value);
  }

  private getDefaultTopK(): string | null {
    return this.getClassifierForm()?.dataset["defaultTopK"] ?? null;
  }

  private getDefaultVersion(): string | null {
    return this.getClassifierForm()?.dataset["defaultVersion"] ?? null;
  }

  private getTopKSelector(): HTMLSelectElement | null {
    return document.getElementById(
      "show_top_k_categories",
    ) as HTMLSelectElement | null;
  }

  private getVersionSelector(): HTMLSelectElement | null {
    return document.getElementById(
      "version_selector",
    ) as HTMLSelectElement | null;
  }

  private getEnhancementSwitch(): HTMLInputElement | null {
    return document.querySelector<HTMLInputElement>("#enhance-query-switch");
  }

  private canonicalizeDefaultParameters(body: FormData): void {
    const topKSelector = this.getTopKSelector();
    const defaultTopK = this.getDefaultTopK();
    if (topKSelector) {
      if (defaultTopK && topKSelector.value === defaultTopK) {
        body.delete("top_k");
      } else {
        body.set("top_k", topKSelector.value);
      }
    }

    const versionSelector = this.getVersionSelector();
    const defaultVersion = this.getDefaultVersion();
    if (versionSelector) {
      if (defaultVersion && versionSelector.value === defaultVersion) {
        body.delete("version");
      } else {
        body.set("version", versionSelector.value);
      }
    }
  }

  private getProductDescriptionArea(): HTMLTextAreaElement | null {
    return document.getElementById(
      "product_description_area",
    ) as HTMLTextAreaElement | null;
  }

  private initializeQueryState(): void {
    const form = this.getClassifierForm();
    const productDescriptionArea = this.getProductDescriptionArea();

    if (!form || !productDescriptionArea) {
      return;
    }

    if (
      form.dataset["defaultExamplePrefill"] === "true" &&
      form.dataset["initialQueryPresent"] !== "true" &&
      productDescriptionArea.value.trim()
    ) {
      this.defaultExampleQuery = productDescriptionArea.value;
      this.activeQuery = productDescriptionArea.value;
    }
  }

  private normalizeQueryText(value: string): string {
    return value.replace(/\s+/g, " ").trim();
  }

  private getEffectiveQuery(): string {
    const productDescriptionArea = this.getProductDescriptionArea();
    const textareaValue = this.normalizeQueryText(
      productDescriptionArea?.value ?? "",
    );
    if (textareaValue) {
      return textareaValue;
    }

    return this.normalizeQueryText(
      this.activeQuery ?? this.defaultExampleQuery ?? "",
    );
  }

  private setupQueryStateTracking(): void {
    const productDescriptionArea = this.getProductDescriptionArea();

    if (!productDescriptionArea) {
      return;
    }

    productDescriptionArea.addEventListener(
      "input",
      () => {
        if (productDescriptionArea.value.trim()) {
          this.activeQuery = productDescriptionArea.value;
        } else {
          this.activeQuery = null;
        }

        this.defaultExampleQuery = null;
      },
      { signal: this.lifecycle.signal },
    );
  }

  private renderLoadingPlaceholder(): void {
    const resultsContainer = document.getElementById("results-container");
    if (!resultsContainer) {
      return;
    }

    const placeholder = document.createElement("section");
    placeholder.dataset["autoloadPlaceholder"] = "true";
    const text = document.createElement("p");
    text.className = "text-left text-gray-600";
    text.textContent = "Loading...";
    placeholder.appendChild(text);
    resultsContainer.replaceChildren(placeholder);
    this.ensureResultsSectionVisible();
  }

  private restoreVersionPreference(): AutoloadHistoryMode | null {
    const form = this.getClassifierForm();
    const versionSelector = this.getVersionSelector();
    if (!form || !versionSelector || !this.classifierType) {
      return null;
    }

    const initialQueryPresent = form.dataset["initialQueryPresent"] === "true";
    const resolution = resolveInitialVersion({
      historyRestored: this.historyRestored,
      initialQueryPresent,
      urlVersion: readUrlVersion(window.location.search),
      availableVersions: this.getAvailableVersions(versionSelector),
      renderedVersion: versionSelector.value,
      savedVersion: readSavedVersion(this.classifierType),
    });

    if (resolution.kind === "clear-stale-saved") {
      clearSavedVersion(this.classifierType);
      return null;
    }

    if (resolution.kind !== "apply-saved") {
      return null;
    }

    versionSelector.value = resolution.version;
    this.syncSelectState("version_selector");

    const autoloadAlreadyEnabled = form.dataset["autoloadEnabled"] === "true";
    const historyMode: AutoloadHistoryMode = initialQueryPresent
      ? "replace-with-response-url"
      : "keep-url";

    if (autoloadAlreadyEnabled) {
      return historyMode;
    }

    if (!this.getEffectiveQuery() || document.getElementById("paywall-warning")) {
      return null;
    }

    this.renderLoadingPlaceholder();
    return historyMode;
  }

  private triggerHtmxSubmit(form: HTMLFormElement): void {
    if (!window.htmx) {
      return;
    }
    const bypassNativeValidation =
      !form.noValidate && Boolean(this.getEffectiveQuery());
    if (bypassNativeValidation) {
      form.noValidate = true;
    }
    try {
      window.htmx.trigger(form, "submit");
    } finally {
      if (bypassNativeValidation) {
        form.noValidate = false;
      }
    }
  }

  private matchesAutoloadHistoryUpdate(
    detail: HtmxHistoryUpdateEvent["detail"],
    autoloadCtx: HtmxRequestContext,
  ): boolean {
    if (detail.response !== undefined || autoloadCtx.response !== undefined) {
      return detail.response === autoloadCtx.response;
    }
    if (detail.sourceElement !== undefined) {
      return detail.sourceElement === autoloadCtx.sourceElement;
    }
    return true;
  }

  private removeAutoloadPlaceholder(): void {
    document
      .getElementById("results-container")
      ?.querySelector("[data-autoload-placeholder]")
      ?.remove();
  }

  private cancelInitialResultsAutoload(): void {
    if (this.autoload.kind !== "pending" && this.autoload.kind !== "triggering") {
      return;
    }

    this.autoload = { kind: "done" };
    this.hideLoadingIndicator();
    this.removeAutoloadPlaceholder();
  }

  private submitInitialResultsAutoload(): void {
    const form = this.getClassifierForm();
    if (!form || this.autoload.kind !== "pending" || !window.htmx) {
      return;
    }

    const pendingTrigger: AutoloadState = {
      kind: "triggering",
      historyMode: this.autoload.historyMode,
    };
    this.autoload = pendingTrigger;
    queueMicrotask(() => {
      if (!this.lifecycle.signal.aborted && this.autoload === pendingTrigger) {
        this.cancelInitialResultsAutoload();
      }
    });
    try {
      this.triggerHtmxSubmit(form);
    } catch (error) {
      if (this.autoload === pendingTrigger) {
        this.cancelInitialResultsAutoload();
      }
      throw error;
    }
  }

  private setupInitialResultsAutoload(
    restoredVersionHistoryMode: AutoloadHistoryMode | null,
  ): void {
    const form = this.getClassifierForm();
    const historyMode: AutoloadHistoryMode | null =
      restoredVersionHistoryMode ??
      (form?.dataset["autoloadEnabled"] === "true" ? "keep-url" : null);
    if (!historyMode) {
      return;
    }

    const scheduleInitialResultsLoad = () => {
      if (this.autoload.kind !== "pending") {
        return;
      }

      this.schedule(() => this.submitInitialResultsAutoload(), 0);
    };

    this.autoload = { kind: "pending", historyMode };

    if (window.__authReady) {
      scheduleInitialResultsLoad();
      return;
    }

    this.showLoadingIndicator();

    const authTimeout = this.schedule(() => {
      this.hideLoadingIndicator();
    }, 10000); // 10 second fallback

    document.body.addEventListener(
      "htmx:authReady",
      () => {
        window.clearTimeout(authTimeout);
        scheduleInitialResultsLoad();
      },
      { once: true, signal: this.lifecycle.signal },
    );
  }

  private setupAuthReadySubmissionGate(): void {
    const form = this.getClassifierForm();
    if (!form) {
      return;
    }

    form.addEventListener(
      "submit",
      (event) => {
        if (event.isTrusted && this.autoload.kind === "triggering") {
          this.autoload = { kind: "done" };
        }
        if (window.__authReady) {
          return;
        }

        event.preventDefault();
        if (this.pendingAuthReadySubmission) {
          return;
        }

        this.cancelInitialResultsAutoload();
        this.pendingAuthReadySubmission = true;
        this.showLoadingIndicator();

        document.body.addEventListener(
          "htmx:authReady",
          () => {
            if (!this.pendingAuthReadySubmission) {
              return;
            }

            this.pendingAuthReadySubmission = false;
            this.triggerHtmxSubmit(form);
          },
          { once: true, signal: this.lifecycle.signal },
        );
      },
      { signal: this.lifecycle.signal },
    );
  }

  private ensureResultsSectionVisible(): void {
    const resultsContainer = document.getElementById("results-container");
    const resultsSection = document.getElementById("results-section");

    if (!resultsContainer || !resultsSection) {
      return;
    }

    if (resultsContainer.innerHTML.trim()) {
      resultsSection.classList.remove("hidden");
    }
  }

  private syncTextareaState(): void {
    const productDescriptionArea = this.getProductDescriptionArea();

    if (!productDescriptionArea) {
      return;
    }

    const wasFocused = document.activeElement === productDescriptionArea;
    const selectionStart = productDescriptionArea.selectionStart;
    const selectionEnd = productDescriptionArea.selectionEnd;
    const selectionDirection = productDescriptionArea.selectionDirection;
    const syncedValue =
      productDescriptionArea.value ||
      this.activeQuery ||
      this.defaultExampleQuery ||
      "";
    productDescriptionArea.defaultValue = syncedValue;
    productDescriptionArea.textContent = syncedValue;

    if (wasFocused) {
      productDescriptionArea.focus({ preventScroll: true });
      const maxSelection = productDescriptionArea.value.length;
      productDescriptionArea.setSelectionRange(
        Math.min(selectionStart, maxSelection),
        Math.min(selectionEnd, maxSelection),
        selectionDirection,
      );
    }
  }

  private syncSelectState(selectId: string): void {
    const select = document.getElementById(
      selectId,
    ) as HTMLSelectElement | null;

    if (!select) {
      return;
    }

    Array.from(select.options).forEach((option) => {
      const isSelected = option.selected;
      option.defaultSelected = isSelected;
      option.toggleAttribute("selected", isSelected);
    });
  }

  private syncHistoryState(): void {
    this.syncTextareaState();
    this.syncSelectState("version_selector");
    this.syncSelectState("show_top_k_categories");
    const enhancementSwitch = this.getEnhancementSwitch();
    if (enhancementSwitch) {
      enhancementSwitch.defaultChecked = enhancementSwitch.checked;
    }
    this.hideLoadingIndicator();
  }

  private animateScoreBars(root: ParentNode = document): void {
    const scoreBars = Array.from(
      root.querySelectorAll<HTMLElement>("[data-score-bar]"),
    );

    if (scoreBars.length === 0) {
      return;
    }

    scoreBars.forEach((bar) => {
      const rawScoreWidth = Number(bar.dataset["scoreWidth"] ?? "0");
      const scoreWidth = Number.isFinite(rawScoreWidth)
        ? Math.min(Math.max(rawScoreWidth, 0), 100)
        : 0;
      bar.style.width = `${scoreWidth}%`;
      // Stretch the gradient over the whole card, so the bar ends at the
      // shade its score reaches and only a 100% bar shows the darkest one.
      bar.style.backgroundSize =
        scoreWidth > 0
          ? `${Number((10000 / scoreWidth).toFixed(3))}% 100%`
          : "";
    });

    const prefersReducedMotion = window.matchMedia(
      "(prefers-reduced-motion: reduce)",
    ).matches;

    if (prefersReducedMotion) {
      scoreBars.forEach((bar) => {
        bar.classList.add("is-score-bar-visible");
      });
      return;
    }

    scoreBars.forEach((bar, index) => {
      bar.classList.remove("is-score-bar-visible");
      bar.style.setProperty(
        "--score-animation-delay",
        `${BASE_SCORE_BAR_DELAY_MS + Math.min(index * SCORE_BAR_STAGGER_MS, MAX_SCORE_BAR_STAGGER_MS)}ms`,
      );
    });

    requestAnimationFrame(() => {
      if (this.lifecycle.signal.aborted) return;
      requestAnimationFrame(() => {
        if (this.lifecycle.signal.aborted) return;
        scoreBars.forEach((bar) => {
          bar.classList.add("is-score-bar-visible");
        });
      });
    });
  }

  private handleResultsSwap(): void {
    this.ensureResultsSectionVisible();
    this.attachShareButtonListener();
    this.unsealResults();
  }

  // Server-rendered lock cards exist before Clerk loads, so opening them
  // runs again once auth is ready.
  private setupResultUnsealing(): void {
    this.unsealResults();
    document.body.addEventListener(
      "htmx:authReady",
      () => this.unsealResults(),
      { signal: this.lifecycle.signal },
    );
  }

  private unsealResults(): void {
    const resultsContainer = document.getElementById("results-container");
    if (resultsContainer) void unsealResults(resultsContainer);
  }

  private handleResultsSettle(): void {
    const resultsContainer = document.getElementById("results-container");
    if (resultsContainer) {
      this.animateScoreBars(resultsContainer);
    }
  }

  /**
   * Setup automatic form submission when Top K selector changes
   * Only submits if there's text in the description area
   */
  private setupTopKAutosubmit(): void {
    const topKSelector = document.getElementById(
      "show_top_k_categories",
    ) as HTMLSelectElement | null;
    const productDescriptionArea = this.getProductDescriptionArea();

    if (topKSelector && productDescriptionArea) {
      topKSelector.addEventListener(
        "change",
        () => {
          if (this.getEffectiveQuery()) {
            this.triggerFormSubmission();
          }
        },
        { signal: this.lifecycle.signal },
      );
    }
  }

  private setupVersionPersistence(): void {
    const versionSelector = this.getVersionSelector();
    if (!versionSelector || !this.classifierType) {
      return;
    }
    const classifierType = this.classifierType;

    versionSelector.addEventListener(
      "change",
      () => {
        if (this.autoload.kind === "in-flight") {
          this.autoload.ctx.request.abort?.();
          this.autoload = { kind: "done" };
          this.removeAutoloadPlaceholder();
        } else if (this.autoload.kind === "triggering") {
          this.cancelInitialResultsAutoload();
        }
        const action = decideVersionPersistence({
          selectedVersion: versionSelector.value,
          defaultVersion: this.getDefaultVersion(),
          availableVersions: this.getAvailableVersions(versionSelector),
        });
        if (action.kind === "save") {
          writeSavedVersion(classifierType, action.version);
        } else {
          clearSavedVersion(classifierType);
        }
      },
      { signal: this.lifecycle.signal },
    );
  }

  /**
   * Trigger form submission with visual feedback
   */
  private triggerFormSubmission(): void {
    const form = this.getClassifierForm();
    const submitBtn = form?.querySelector(
      'button[type="submit"]',
    ) as HTMLElement | null;

    if (form) {
      if (submitBtn) {
        submitBtn.classList.add("active", "scale-95");
        this.schedule(() => {
          submitBtn.classList.remove("active", "scale-95");
        }, 150);
      }
      this.triggerHtmxSubmit(form);
    }
  }

  private autoGrowTextarea(textarea: HTMLTextAreaElement): void {
    textarea.style.height = "auto";
    const computed = window.getComputedStyle(textarea);
    const borderY =
      (parseFloat(computed.borderTopWidth) || 0) +
      (parseFloat(computed.borderBottomWidth) || 0);
    const maxHeight = parseFloat(computed.maxHeight);
    const targetHeight = textarea.scrollHeight + borderY;
    if (targetHeight <= 0) {
      textarea.style.height = "";
      return;
    }
    textarea.style.height =
      Number.isFinite(maxHeight) && maxHeight > 0
        ? `${Math.min(targetHeight, maxHeight)}px`
        : `${targetHeight}px`;
  }

  private setupTextareaAutoGrow(): void {
    const textarea = this.getProductDescriptionArea();
    if (!textarea) {
      return;
    }
    if (
      typeof CSS !== "undefined" &&
      typeof CSS.supports === "function" &&
      CSS.supports("field-sizing", "content")
    ) {
      return;
    }

    const resize = (): void => {
      this.autoGrowTextarea(textarea);
    };

    if (textarea.value) {
      resize();
    }
    textarea.addEventListener("input", resize, {
      signal: this.lifecycle.signal,
    });
  }

  private setupAutoloadCancellationListeners(): void {
    const productDescriptionArea = this.getProductDescriptionArea();

    if (!productDescriptionArea) {
      return;
    }

    productDescriptionArea.addEventListener(
      "input",
      () => {
        if (
          this.autoload.kind === "pending" ||
          this.autoload.kind === "triggering"
        ) {
          this.cancelInitialResultsAutoload();
        }
      },
      { signal: this.lifecycle.signal },
    );
  }

  private renderRequestError(message: string): void {
    const resultsContainer = document.getElementById("results-container");
    if (!resultsContainer) {
      return;
    }

    const card = document.createElement("div");
    card.className = "bg-white border border-amber-200 rounded-lg p-6 shadow";
    card.setAttribute("role", "alert");

    const text = document.createElement("p");
    text.className = "text-gray-700";
    text.textContent = message;

    card.appendChild(text);
    resultsContainer.replaceChildren(card);
    this.ensureResultsSectionVisible();
  }

  private hasHtmlErrorBody(
    ctx: HtmxResponseErrorEvent["detail"]["ctx"],
  ): boolean {
    const contentType = ctx.response.headers?.get("content-type") ?? "";
    if (contentType.toLowerCase().includes("text/html")) {
      return true;
    }
    return Boolean(ctx.text?.trimStart().startsWith("<"));
  }

  private isNonTimeoutAbort(evt: HtmxErrorEvent): boolean {
    const error = evt.detail?.error;
    if (!error || typeof error !== "object") {
      return false;
    }
    const name = "name" in error ? String(error.name) : "";
    if (name !== "AbortError") {
      return false;
    }
    return evt.detail?.ctx?.request?.signal?.reason !== "timeout";
  }

  /**
   * Setup HTMX event listeners for response handling
   */
  private setupHTMXListeners(): void {
    document.body.addEventListener(
      "htmx:config:request",
      (evt: Event) => {
        const htmxEvent = evt as HtmxConfigRequestEvent;
        const form = this.getClassifierForm();

        if (!form || htmxEvent.detail.ctx.sourceElement !== form) {
          return;
        }

        const effectiveQuery = this.getEffectiveQuery();
        if (effectiveQuery) {
          htmxEvent.detail.ctx.request.body.set(
            "product_description",
            effectiveQuery,
          );
        }
        this.canonicalizeDefaultParameters(htmxEvent.detail.ctx.request.body);
        if (this.getEnhancementSwitch()?.checked) {
          htmxEvent.detail.ctx.request.body.set("enhance_query", "1");
        } else {
          htmxEvent.detail.ctx.request.body.delete("enhance_query");
        }
        if (this.autoload.kind !== "triggering") {
          return;
        }

        htmxEvent.detail.ctx.request.body.delete("track_usage");
        if (this.historyRestored) {
          htmxEvent.detail.ctx.request.body.set("push_url", "false");
        } else {
          htmxEvent.detail.ctx.request.body.delete("push_url");
        }
        this.autoload = {
          kind: "in-flight",
          ctx: htmxEvent.detail.ctx,
          historyMode: this.autoload.historyMode,
        };
      },
      { signal: this.lifecycle.signal },
    );

    document.body.addEventListener(
      "htmx:before:request",
      (evt: Event) => {
        const htmxEvent = evt as HtmxBeforeRequestEvent;
        const ctx = htmxEvent.detail.ctx;
        if (this.isResultsTarget(ctx.target)) {
          if (this.autoload.kind === "pending") {
            this.cancelInitialResultsAutoload();
          } else if (
            this.autoload.kind === "in-flight" &&
            ctx !== this.autoload.ctx
          ) {
            this.autoload = { kind: "done" };
          }
          this.activeResultsRequests.add(ctx);
          this.setResultsBusy(true);
          this.showLoadingIndicator();
        }
      },
      { signal: this.lifecycle.signal },
    );

    // Handle HTMX after request completes - fade out spinner smoothly
    document.body.addEventListener(
      "htmx:after:request",
      (evt: Event) => {
        const htmxEvent = evt as HtmxAfterRequestEvent;
        if (this.isResultsTarget(htmxEvent.detail.ctx.target)) {
          this.hideLoadingIndicator();
        }
      },
      { signal: this.lifecycle.signal },
    );

    document.body.addEventListener(
      "htmx:before:swap",
      (evt: Event) => {
        const htmxEvent = evt as HtmxBeforeSwapEvent;
        if (
          this.autoload.kind === "in-flight" &&
          htmxEvent.detail.ctx === this.autoload.ctx &&
          this.autoload.historyMode === "keep-url"
        ) {
          htmxEvent.detail.ctx.title = null;
        }
      },
      { signal: this.lifecycle.signal },
    );

    // Handle HTMX after swap for results visibility
    document.body.addEventListener(
      "htmx:after:swap",
      (evt: Event) => {
        const htmxEvent = evt as HtmxAfterSwapEvent;
        if (this.isResultsTarget(htmxEvent.detail.ctx.target)) {
          this.handleResultsSwap();
        }
      },
      { signal: this.lifecycle.signal },
    );

    // htmx 4 fires after:settle on the swapped target element (no ctx in detail)
    document.body.addEventListener(
      "htmx:after:settle",
      (evt: Event) => {
        if (this.isResultsTarget(evt.target)) {
          this.handleResultsSettle();
        }
      },
      { signal: this.lifecycle.signal },
    );

    // Handle HTTP error responses.
    // htmx 4 swaps HTML error fragments (such as 429/503 paywall/status cards)
    // automatically; for non-HTML 4xx/5xx responses, suppress raw JSON swaps
    // and render a readable error card instead.
    document.body.addEventListener(
      "htmx:response:error",
      (evt: Event) => {
        const htmxEvent = evt as HtmxResponseErrorEvent;
        const ctx = htmxEvent.detail?.ctx;
        if (!ctx || !this.isResultsTarget(ctx.target)) {
          return;
        }

        const status = ctx.response.status;
        this.hideLoadingIndicator();

        if (status === 429 || status === 503 || this.hasHtmlErrorBody(ctx)) {
          this.ensureResultsSectionVisible();
          return;
        }

        ctx.swap = "none";
        this.renderRequestError(
          "Could not load classification results. Please try again.",
        );
      },
      { signal: this.lifecycle.signal },
    );

    // Consolidated handler for request failures (network errors, timeouts)
    document.body.addEventListener(
      "htmx:error",
      (evt: Event) => {
        const htmxEvent = evt as HtmxErrorEvent;
        const ctx = htmxEvent.detail?.ctx;
        if (ctx && !this.isResultsTarget(ctx.target)) {
          return;
        }
        if (this.isNonTimeoutAbort(htmxEvent)) {
          return;
        }

        if (
          this.autoload.kind === "triggering" ||
          (this.autoload.kind === "in-flight" &&
            (!ctx || ctx === this.autoload.ctx))
        ) {
          this.autoload = { kind: "done" };
        }
        this.hideLoadingIndicator();

        const isTimeout = ctx?.request?.signal?.reason === "timeout";
        this.renderRequestError(
          isTimeout
            ? "The request timed out. Please try again."
            : "Network error. Check your connection and try again.",
        );
      },
      { signal: this.lifecycle.signal },
    );

    document.body.addEventListener(
      "htmx:finally:request",
      (evt: Event) => {
        const htmxEvent = evt as HtmxAfterRequestEvent;
        const ctx = htmxEvent.detail?.ctx;
        if (!ctx) {
          return;
        }
        if (this.autoload.kind === "in-flight" && ctx === this.autoload.ctx) {
          this.autoload = { kind: "done" };
        }
        const wasActive = this.activeResultsRequests.delete(ctx);
        if (!wasActive && !this.isResultsTarget(ctx.target)) {
          return;
        }
        if (this.activeResultsRequests.size === 0) {
          this.setResultsBusy(false);
          this.hideLoadingIndicator();
        }
      },
      { signal: this.lifecycle.signal },
    );

    document.addEventListener(
      "htmx:before:history:update",
      () => {
        this.syncHistoryState();
      },
      { signal: this.lifecycle.signal },
    );

    document.addEventListener(
      "htmx:before:history:update",
      (evt: Event) => {
        if (this.autoload.kind !== "in-flight") {
          return;
        }

        const htmxEvent = evt as HtmxHistoryUpdateEvent;
        if (!htmxEvent.detail?.history) {
          return;
        }
        if (
          !this.matchesAutoloadHistoryUpdate(htmxEvent.detail, this.autoload.ctx)
        ) {
          return;
        }

        htmxEvent.detail.history.type = "replace";
        if (this.autoload.historyMode === "keep-url") {
          htmxEvent.detail.history.path =
            window.location.pathname +
            window.location.search +
            window.location.hash;
        }
        this.autoload = { kind: "done" };
      },
      { signal: this.lifecycle.signal },
    );

    window.addEventListener(
      "pageshow",
      () => {
        this.activeResultsRequests.clear();
        this.setResultsBusy(false);
        this.hideLoadingIndicator();
      },
      { signal: this.lifecycle.signal },
    );

    window.addEventListener(
      "popstate",
      () => {
        const enhancementSwitch = this.getEnhancementSwitch();
        if (enhancementSwitch) {
          enhancementSwitch.checked =
            new URLSearchParams(window.location.search).get("enhance_query") ===
            "1";
        }
      },
      { signal: this.lifecycle.signal },
    );
  }

  /**
   * Attach click listener to the share button
   * Called after HTMX swaps in the results
   */
  private attachShareButtonListener(): void {
    const shareButton = document.getElementById("share-button");
    if (shareButton) {
      // Remove any existing listeners to avoid duplicates
      const newButton = shareButton.cloneNode(true) as HTMLElement;
      shareButton.parentNode?.replaceChild(newButton, shareButton);

      // Add the click listener
      newButton.addEventListener(
        "click",
        () => {
          this.copyShareableLink();
        },
        { signal: this.lifecycle.signal },
      );
    }
  }

  /**
   * Setup description toggle button functionality
   * Toggles the visibility of the description content
   */
  private setupDescriptionToggle(): void {
    const elements = this.getDescriptionToggleElements();
    if (!elements) return;

    if (!this.hasDescriptionText(elements.descriptionContent)) {
      this.hideDescriptionBlock(elements);
      return;
    }

    const learnMoreText = this.getDescriptionLearnMoreText(
      elements.toggleButton,
    );
    const isExpanded = this.isDescriptionExpanded(elements.toggleButton);
    this.applyDescriptionState(elements, isExpanded, learnMoreText);
    this.bindDescriptionToggle(elements, learnMoreText);
  }

  private getDescriptionToggleElements(): DescriptionToggleElements | null {
    const toggleButton = document.getElementById(
      "description-toggle",
    ) as HTMLButtonElement | null;
    const descriptionContent = document.getElementById(
      "description-content",
    ) as HTMLElement | null;
    const container = document.getElementById("description-container");

    if (!toggleButton || !descriptionContent || !container) return null;

    return { toggleButton, descriptionContent, container };
  }

  private hasDescriptionText(descriptionContent: HTMLElement): boolean {
    const text = descriptionContent.textContent ?? "";
    return Boolean(text.trim());
  }

  private hideDescriptionBlock({
    toggleButton,
    container,
  }: DescriptionToggleElements): void {
    toggleButton.style.display = "none";
    container.style.display = "none";
  }

  private getDescriptionLearnMoreText(toggleButton: HTMLButtonElement): string {
    const classifierType =
      toggleButton.getAttribute("data-classifier-type") || "";
    return classifierType ? `Learn more about ${classifierType}` : "Learn more";
  }

  private isDescriptionExpanded(toggleButton: HTMLButtonElement): boolean {
    return toggleButton.getAttribute("aria-expanded") === "true";
  }

  private bindDescriptionToggle(
    elements: DescriptionToggleElements,
    learnMoreText: string,
  ): void {
    elements.toggleButton.addEventListener(
      "click",
      () => {
        const newExpandedState = !this.isDescriptionExpanded(
          elements.toggleButton,
        );
        elements.toggleButton.setAttribute(
          "aria-expanded",
          String(newExpandedState),
        );
        this.applyDescriptionState(elements, newExpandedState, learnMoreText);
      },
      { signal: this.lifecycle.signal },
    );
  }

  private applyDescriptionState(
    { toggleButton, descriptionContent }: DescriptionToggleElements,
    isExpanded: boolean,
    learnMoreText: string,
  ): void {
    descriptionContent.style.display = isExpanded ? "block" : "none";
    descriptionContent.setAttribute("aria-hidden", String(!isExpanded));
    toggleButton.textContent = isExpanded ? "Show less" : learnMoreText;
    this.setClassifierLogosVisible(!isExpanded);
  }

  private setClassifierLogosVisible(visible: boolean): void {
    const logoElements = document.querySelectorAll(
      '[data-classifier-logo="true"]',
    ) as NodeListOf<HTMLElement>;
    logoElements.forEach((logo) => {
      logo.style.display = visible ? "" : "none";
    });
  }

  /**
   * Copy the current page URL to clipboard
   * Exposed globally for inline onclick handlers
   */
  public copyShareableLink(): void {
    ShareLink.copyShareableLink();
  }
}

let currentClassifierPage: {
  form: HTMLFormElement;
  page: ClassifierPage;
} | null = null;
window.__classifierHistoryAbort?.abort();
const classifierHistoryAbort = new AbortController();
window.__classifierHistoryAbort = classifierHistoryAbort;

function mountClassifierPage(historyRestored = false): void {
  const form = document.getElementById("classifier-form");
  if (currentClassifierPage?.form === form) return;
  currentClassifierPage?.page.dispose();
  currentClassifierPage =
    form instanceof HTMLFormElement
      ? { form, page: new ClassifierPage(form, historyRestored) }
      : null;
}

export function initClassifierPage(): void {
  mountClassifierPage();
}

document.addEventListener(
  "htmx:after:swap",
  (event) => {
    if (!(event instanceof CustomEvent)) return;
    const ctx: HtmxRequestContext = event.detail.ctx;
    if (
      ctx.target === document.body &&
      ctx.request.headers["HX-History-Restore-Request"] === "true"
    )
      mountClassifierPage(true);
  },
  { signal: classifierHistoryAbort.signal },
);

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initClassifierPage, {
    signal: classifierHistoryAbort.signal,
  });
} else {
  initClassifierPage();
}
