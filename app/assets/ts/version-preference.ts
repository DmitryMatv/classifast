export interface VersionStorage {
  get(classifierType: string): string | null;
  set(classifierType: string, version: string): void;
  remove(classifierType: string): void;
}

export type InitialVersionResolution =
  | {
      kind: "keep-rendered";
      reason:
        | "history-restored"
        | "explicit-url"
        | "no-saved"
        | "matches-rendered";
    }
  | { kind: "apply-saved"; version: string }
  | { kind: "clear-stale-saved" };

export type VersionPersistenceAction =
  | { kind: "save"; version: string }
  | { kind: "clear" };

const VERSION_STORAGE_PREFIX = "classifast:version:";
const FRAGMENT_PATH_PATTERN = /^\/([^/]+)\/fragment\/?$/;

function storageKey(classifierType: string): string {
  return `${VERSION_STORAGE_PREFIX}${classifierType}`;
}

export function createBrowserVersionStorage(): VersionStorage {
  return {
    get(classifierType: string): string | null {
      try {
        return window.localStorage.getItem(storageKey(classifierType));
      } catch {
        return null;
      }
    },
    set(classifierType: string, version: string): void {
      try {
        window.localStorage.setItem(storageKey(classifierType), version);
      } catch {}
    },
    remove(classifierType: string): void {
      try {
        window.localStorage.removeItem(storageKey(classifierType));
      } catch {}
    },
  };
}

export function resolveInitialVersion(params: {
  historyRestored: boolean;
  urlVersion: string | null;
  availableVersions: readonly string[];
  renderedVersion: string;
  savedVersion: string | null;
}): InitialVersionResolution {
  if (params.historyRestored) {
    return { kind: "keep-rendered", reason: "history-restored" };
  }
  if (
    params.urlVersion !== null &&
    params.availableVersions.includes(params.urlVersion)
  ) {
    return { kind: "keep-rendered", reason: "explicit-url" };
  }
  if (!params.savedVersion) {
    return { kind: "keep-rendered", reason: "no-saved" };
  }
  if (!params.availableVersions.includes(params.savedVersion)) {
    return { kind: "clear-stale-saved" };
  }
  if (params.savedVersion === params.renderedVersion) {
    return { kind: "keep-rendered", reason: "matches-rendered" };
  }
  return { kind: "apply-saved", version: params.savedVersion };
}

export function decideVersionPersistence(params: {
  selectedVersion: string;
  defaultVersion: string | null;
  availableVersions: readonly string[];
}): VersionPersistenceAction {
  if (
    !params.selectedVersion ||
    !params.availableVersions.includes(params.selectedVersion) ||
    params.selectedVersion === params.defaultVersion
  ) {
    return { kind: "clear" };
  }
  return { kind: "save", version: params.selectedVersion };
}

export function resolveClassifierType(form: HTMLFormElement): string | null {
  const explicit = form.dataset["classifierType"]?.trim();
  if (explicit) {
    return explicit.toUpperCase();
  }

  const hxGet = form.getAttribute("hx-get")?.trim();
  if (!hxGet) {
    return null;
  }

  try {
    const pathname = new URL(hxGet, "http://localhost").pathname;
    const match = FRAGMENT_PATH_PATTERN.exec(pathname);
    const segment = match?.[1];
    if (!segment) {
      return null;
    }
    const decoded = decodeURIComponent(segment).trim();
    return decoded ? decoded.toUpperCase() : null;
  } catch {
    return null;
  }
}
