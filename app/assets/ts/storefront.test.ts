import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

async function flush(): Promise<void> {
  for (let i = 0; i < 6; i += 1) {
    await Promise.resolve();
  }
}

describe("storefront.ts", () => {
  beforeEach(() => {
    vi.resetModules();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("redirects to Polar checkout with slug and absolute return url", async () => {
    document.body.innerHTML = `
      <button
        type="button"
        data-mapping-buy-button
        data-mapping-slug="unspsc-to-cpv-mapping"
        data-return-url="/mapping/unspsc-to-cpv-mapping/"
      >
        Buy full file
      </button>
    `;

    window.__storefrontNavigate = vi.fn();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: true,
        json: async () => ({ url: "https://polar.example/checkout" }),
      })),
    );

    await import("./storefront");
    const button = document.querySelector(
      "[data-mapping-buy-button]",
    ) as HTMLButtonElement;

    button.click();
    await flush();

    expect(fetch).toHaveBeenCalledWith("/api/create-mapping-checkout", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: expect.any(AbortSignal),
      body: JSON.stringify({
        slug: "unspsc-to-cpv-mapping",
        return_url: `${window.location.origin}/mapping/unspsc-to-cpv-mapping/`,
      }),
    });
    expect(window.__storefrontNavigate).toHaveBeenCalledWith(
      "https://polar.example/checkout",
    );
  });

  it("shows an error state and restores the button after a failed checkout", async () => {
    vi.useFakeTimers();
    document.body.innerHTML = `
      <button
        type="button"
        data-mapping-buy-button
        data-mapping-slug="cpv-to-unspsc-mapping"
      >
        Buy with Polar
      </button>
    `;

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: false,
        json: async () => ({}),
      })),
    );

    await import("./storefront");
    const button = document.querySelector(
      "[data-mapping-buy-button]",
    ) as HTMLButtonElement;

    button.click();
    await flush();

    expect(button.textContent?.trim()).toBe("Error - Try again");

    vi.advanceTimersByTime(3000);

    expect(button.textContent?.trim()).toBe("Buy with Polar");
  });

  it("shows success banner and removes checkout params from the URL", async () => {
    const replaceStateSpy = vi.spyOn(window.history, "replaceState");
    window.history.replaceState(
      {},
      "",
      "/mapping/unspsc-to-cpv-mapping/?checkout=success&foo=bar",
    );
    document.body.innerHTML = `
      <div data-storefront-success class="hidden">Success banner</div>
    `;

    await import("./storefront");

    const banner = document.querySelector(
      "[data-storefront-success]",
    ) as HTMLElement;

    expect(banner.classList.contains("hidden")).toBe(false);
    expect(window.location.search).toBe("?foo=bar");
    expect(replaceStateSpy).toHaveBeenLastCalledWith(
      {},
      "",
      "/mapping/unspsc-to-cpv-mapping/?foo=bar",
    );
  });

  it("restores the buy button on bfcache pageshow after redirect and allows retrying", async () => {
    document.body.innerHTML = `
      <button
        type="button"
        data-mapping-buy-button
        data-mapping-slug="unspsc-to-cpv-mapping"
        data-return-url="/mapping/unspsc-to-cpv-mapping/"
      >
        Buy full file
      </button>
    `;

    window.__storefrontNavigate = vi.fn();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: true,
        json: async () => ({ url: "https://polar.example/checkout" }),
      })),
    );

    await import("./storefront");
    const button = document.querySelector(
      "[data-mapping-buy-button]",
    ) as HTMLButtonElement;

    button.click();
    await flush();

    expect(window.__storefrontNavigate).toHaveBeenCalledTimes(1);
    expect(button.disabled).toBe(true);
    expect(button.textContent?.trim()).toBe("Preparing...");

    window.dispatchEvent(
      new PageTransitionEvent("pagehide", { persisted: true }),
    );
    window.dispatchEvent(
      new PageTransitionEvent("pageshow", { persisted: true }),
    );

    expect(button.disabled).toBe(false);
    expect(button.textContent?.trim()).toBe("Buy full file");

    button.click();
    await flush();

    expect(fetch).toHaveBeenCalledTimes(2);
    expect(window.__storefrontNavigate).toHaveBeenCalledTimes(2);
  });

  it("aborts a stalled mapping checkout request after 30 seconds and recovers the button", async () => {
    vi.useFakeTimers();
    document.body.innerHTML = `
      <button
        type="button"
        data-mapping-buy-button
        data-mapping-slug="cpv-to-unspsc-mapping"
      >
        Buy with Polar
      </button>
    `;

    let capturedSignal: AbortSignal | undefined;
    vi.stubGlobal(
      "fetch",
      vi.fn((_url: string, init?: RequestInit) => {
        capturedSignal = init?.signal ?? undefined;
        return new Promise(() => {});
      }),
    );

    await import("./storefront");
    const button = document.querySelector(
      "[data-mapping-buy-button]",
    ) as HTMLButtonElement;

    button.click();
    expect(button.disabled).toBe(true);
    expect(button.textContent?.trim()).toBe("Preparing...");

    await vi.advanceTimersByTimeAsync(30000);

    expect(capturedSignal?.aborted).toBe(true);
    expect(button.disabled).toBe(false);
    expect(button.textContent?.trim()).toBe("Error - Try again");

    await vi.advanceTimersByTimeAsync(3000);

    expect(button.textContent?.trim()).toBe("Buy with Polar");
  });

  it("preserves the original button label when retrying during the error window", async () => {
    vi.useFakeTimers();
    document.body.innerHTML = `
      <button
        type="button"
        data-mapping-buy-button
        data-mapping-slug="cpv-to-unspsc-mapping"
      >
        Buy with Polar
      </button>
    `;

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: false,
        json: async () => ({}),
      })),
    );

    await import("./storefront");
    const button = document.querySelector(
      "[data-mapping-buy-button]",
    ) as HTMLButtonElement;

    button.click();
    await flush();
    expect(button.textContent?.trim()).toBe("Error - Try again");

    await vi.advanceTimersByTimeAsync(1000);
    button.click();
    await flush();
    expect(button.textContent?.trim()).toBe("Error - Try again");

    await vi.advanceTimersByTimeAsync(3000);
    expect(button.textContent?.trim()).toBe("Buy with Polar");
  });

  it("recovers the buy button to retry state if redirect throws", async () => {
    vi.useFakeTimers();
    document.body.innerHTML = `
      <button
        type="button"
        data-mapping-buy-button
        data-mapping-slug="cpv-to-unspsc-mapping"
      >
        Buy with Polar
      </button>
    `;

    window.__storefrontNavigate = vi.fn(() => {
      throw new DOMException("Invalid URL", "SyntaxError");
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: true,
        json: async () => ({ url: "http://[::1" }),
      })),
    );

    await import("./storefront");
    const button = document.querySelector(
      "[data-mapping-buy-button]",
    ) as HTMLButtonElement;

    button.click();
    await flush();

    expect(button.disabled).toBe(false);
    expect(button.textContent?.trim()).toBe("Error - Try again");

    await vi.advanceTimersByTimeAsync(3000);
    expect(button.textContent?.trim()).toBe("Buy with Polar");
  });
});
