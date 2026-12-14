import { describe, expect, it, vi } from "vitest";
import {
  clearSavedVersion,
  decideVersionPersistence,
  readSavedVersion,
  readUrlVersion,
  resolveClassifierType,
  resolveInitialVersion,
  writeSavedVersion,
} from "./version-preference";

describe("version-preference", () => {
  describe("readUrlVersion", () => {
    it("returns null when no version query parameter is present", () => {
      expect(readUrlVersion("")).toBeNull();
      expect(readUrlVersion("?top_k=30")).toBeNull();
    });

    it("returns the last value when duplicate version parameters are present", () => {
      expect(readUrlVersion("?version=NIC+2008&version=NIC+2025")).toBe(
        "NIC 2025",
      );
      expect(readUrlVersion("?version=invalid&version=NIC+2008")).toBe(
        "NIC 2008",
      );
      expect(readUrlVersion("?version=NIC+2008&version=invalid")).toBe(
        "invalid",
      );
    });
  });

  describe("resolveInitialVersion", () => {
    const availableVersions = ["NIC 2008", "NIC 2025"];

    it("keeps rendered version during history restore on query pages", () => {
      expect(
        resolveInitialVersion({
          historyRestored: true,
          initialQueryPresent: true,
          urlVersion: null,
          availableVersions,
          renderedVersion: "NIC 2008",
          savedVersion: "NIC 2025",
        }),
      ).toEqual({ kind: "keep-rendered" });
    });

    it("applies saved version during history restore on base pages without an explicit URL version", () => {
      expect(
        resolveInitialVersion({
          historyRestored: true,
          initialQueryPresent: false,
          urlVersion: null,
          availableVersions,
          renderedVersion: "NIC 2008",
          savedVersion: "NIC 2025",
        }),
      ).toEqual({ kind: "apply-saved", version: "NIC 2025" });

      expect(
        resolveInitialVersion({
          historyRestored: true,
          initialQueryPresent: false,
          urlVersion: "NIC 2008",
          availableVersions,
          renderedVersion: "NIC 2008",
          savedVersion: "NIC 2025",
        }),
      ).toEqual({ kind: "keep-rendered" });
    });

    it("keeps rendered version when URL specifies a valid version", () => {
      expect(
        resolveInitialVersion({
          historyRestored: false,
          initialQueryPresent: true,
          urlVersion: "NIC 2008",
          availableVersions,
          renderedVersion: "NIC 2008",
          savedVersion: "NIC 2025",
        }),
      ).toEqual({ kind: "keep-rendered" });

      expect(
        resolveInitialVersion({
          historyRestored: false,
          initialQueryPresent: true,
          urlVersion: "NIC 2025",
          availableVersions,
          renderedVersion: "NIC 2025",
          savedVersion: "NIC 2008",
        }),
      ).toEqual({ kind: "keep-rendered" });
    });

    it("falls back to saved version when URL version is unknown or empty", () => {
      expect(
        resolveInitialVersion({
          historyRestored: false,
          initialQueryPresent: false,
          urlVersion: "NIC 1998",
          availableVersions,
          renderedVersion: "NIC 2008",
          savedVersion: "NIC 2025",
        }),
      ).toEqual({ kind: "apply-saved", version: "NIC 2025" });

      expect(
        resolveInitialVersion({
          historyRestored: false,
          initialQueryPresent: false,
          urlVersion: "",
          availableVersions,
          renderedVersion: "NIC 2008",
          savedVersion: "NIC 2025",
        }),
      ).toEqual({ kind: "apply-saved", version: "NIC 2025" });
    });

    it("keeps rendered version when nothing is saved", () => {
      expect(
        resolveInitialVersion({
          historyRestored: false,
          initialQueryPresent: false,
          urlVersion: null,
          availableVersions,
          renderedVersion: "NIC 2008",
          savedVersion: null,
        }),
      ).toEqual({ kind: "keep-rendered" });

      expect(
        resolveInitialVersion({
          historyRestored: false,
          initialQueryPresent: false,
          urlVersion: null,
          availableVersions,
          renderedVersion: "NIC 2008",
          savedVersion: "",
        }),
      ).toEqual({ kind: "keep-rendered" });
    });

    it("clears stale saved versions that are no longer available", () => {
      expect(
        resolveInitialVersion({
          historyRestored: false,
          initialQueryPresent: false,
          urlVersion: null,
          availableVersions,
          renderedVersion: "NIC 2008",
          savedVersion: "NIC 2004",
        }),
      ).toEqual({ kind: "clear-stale-saved" });
    });

    it("keeps rendered version when saved version already matches", () => {
      expect(
        resolveInitialVersion({
          historyRestored: false,
          initialQueryPresent: false,
          urlVersion: null,
          availableVersions,
          renderedVersion: "NIC 2025",
          savedVersion: "NIC 2025",
        }),
      ).toEqual({ kind: "keep-rendered" });
    });

    it("applies saved version when valid and different from rendered", () => {
      expect(
        resolveInitialVersion({
          historyRestored: false,
          initialQueryPresent: false,
          urlVersion: null,
          availableVersions,
          renderedVersion: "NIC 2008",
          savedVersion: "NIC 2025",
        }),
      ).toEqual({ kind: "apply-saved", version: "NIC 2025" });
    });
  });

  describe("decideVersionPersistence", () => {
    const availableVersions = ["v1", "v2"];

    it("saves valid non-default versions", () => {
      expect(
        decideVersionPersistence({
          selectedVersion: "v2",
          defaultVersion: "v1",
          availableVersions,
        }),
      ).toEqual({ kind: "save", version: "v2" });
    });

    it("clears when switching back to the default version", () => {
      expect(
        decideVersionPersistence({
          selectedVersion: "v1",
          defaultVersion: "v1",
          availableVersions,
        }),
      ).toEqual({ kind: "clear" });
    });

    it("clears when selected version is empty or unknown", () => {
      expect(
        decideVersionPersistence({
          selectedVersion: "",
          defaultVersion: "v1",
          availableVersions,
        }),
      ).toEqual({ kind: "clear" });

      expect(
        decideVersionPersistence({
          selectedVersion: "v99",
          defaultVersion: "v1",
          availableVersions,
        }),
      ).toEqual({ kind: "clear" });
    });

    it("saves valid version when defaultVersion is null", () => {
      expect(
        decideVersionPersistence({
          selectedVersion: "v2",
          defaultVersion: null,
          availableVersions,
        }),
      ).toEqual({ kind: "save", version: "v2" });
    });
  });

  describe("resolveClassifierType", () => {
    it("prefers data-classifier-type and uppercases it", () => {
      const form = document.createElement("form");
      form.dataset["classifierType"] = " uk-sic ";
      form.setAttribute("hx-get", "/NAICS/fragment");

      expect(resolveClassifierType(form)).toBe("UK-SIC");
    });

    it("falls back to hx-get fragment path when data-classifier-type is absent", () => {
      const relativeForm = document.createElement("form");
      relativeForm.setAttribute("hx-get", "/nic/fragment");
      expect(resolveClassifierType(relativeForm)).toBe("NIC");

      const trailingSlashForm = document.createElement("form");
      trailingSlashForm.setAttribute("hx-get", "/uk-sic/fragment/");
      expect(resolveClassifierType(trailingSlashForm)).toBe("UK-SIC");

      const absoluteForm = document.createElement("form");
      absoluteForm.setAttribute(
        "hx-get",
        "https://classifast.com/ISIC/fragment?foo=bar",
      );
      expect(resolveClassifierType(absoluteForm)).toBe("ISIC");
    });

    it("returns null when classifier type cannot be resolved", () => {
      const emptyForm = document.createElement("form");
      expect(resolveClassifierType(emptyForm)).toBeNull();

      const unrelatedForm = document.createElement("form");
      unrelatedForm.setAttribute("hx-get", "/a/b/fragment");
      expect(resolveClassifierType(unrelatedForm)).toBeNull();

      const malformedForm = document.createElement("form");
      malformedForm.setAttribute("hx-get", "/%E0%A4%A/fragment");
      expect(resolveClassifierType(malformedForm)).toBeNull();
    });
  });

  describe("browser version storage", () => {
    it("reads, writes, and removes per-classifier keys", () => {
      writeSavedVersion("NIC", "NIC 2025");
      writeSavedVersion("ISIC", "ISIC Rev. 5");

      expect(window.localStorage.getItem("classifast:version:NIC")).toBe(
        "NIC 2025",
      );
      expect(readSavedVersion("NIC")).toBe("NIC 2025");
      expect(readSavedVersion("ISIC")).toBe("ISIC Rev. 5");
      expect(readSavedVersion("NAICS")).toBeNull();

      clearSavedVersion("NIC");
      expect(readSavedVersion("NIC")).toBeNull();
      expect(readSavedVersion("ISIC")).toBe("ISIC Rev. 5");
    });

    it("swallows localStorage method errors", () => {
      vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
        throw new DOMException("Blocked", "SecurityError");
      });
      vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
        throw new DOMException("Quota exceeded", "QuotaExceededError");
      });
      vi.spyOn(Storage.prototype, "removeItem").mockImplementation(() => {
        throw new DOMException("Blocked", "SecurityError");
      });

      expect(readSavedVersion("NIC")).toBeNull();
      expect(() => writeSavedVersion("NIC", "NIC 2025")).not.toThrow();
      expect(() => clearSavedVersion("NIC")).not.toThrow();
    });

    it("swallows errors when accessing window.localStorage itself throws", () => {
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
        expect(readSavedVersion("NIC")).toBeNull();
        expect(() => writeSavedVersion("NIC", "NIC 2025")).not.toThrow();
        expect(() => clearSavedVersion("NIC")).not.toThrow();
      } finally {
        if (descriptor) {
          Object.defineProperty(window, "localStorage", descriptor);
        }
      }
    });
  });
});
