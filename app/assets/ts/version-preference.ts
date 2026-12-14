const VERSION_STORAGE_PREFIX = "classifast:version:";
const FRAGMENT_PATH_PATTERN = /^\/([^/]+)\/fragment\/?$/;
const BASE_PATH_PATTERN = /^\/([^/]+)\/?$/;

function storageKey(classifierType: string): string {
  return `${VERSION_STORAGE_PREFIX}${classifierType}`;
}

function readSavedVersion(
  classifierType: string,
): { ok: true; value: string | null } | { ok: false } {
  try {
    return {
      ok: true,
      value: window.localStorage.getItem(storageKey(classifierType)),
    };
  } catch {
    return { ok: false };
  }
}

function writeSavedVersion(classifierType: string, version: string): void {
  try {
    window.localStorage.setItem(storageKey(classifierType), version);
  } catch {}
}

function clearSavedVersion(classifierType: string): void {
  try {
    window.localStorage.removeItem(storageKey(classifierType));
  } catch {}
}

function resolveClassifierType(form: HTMLFormElement): string | null {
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
    const segment = FRAGMENT_PATH_PATTERN.exec(pathname)?.[1];
    if (!segment) {
      return null;
    }
    const decoded = decodeURIComponent(segment).trim();
    return decoded ? decoded.toUpperCase() : null;
  } catch {
    return null;
  }
}

function isBaseClassifierPath(
  pathname: string,
  classifierType: string,
): boolean {
  const segment = BASE_PATH_PATTERN.exec(pathname)?.[1];
  if (!segment) {
    return false;
  }
  try {
    return decodeURIComponent(segment).trim().toUpperCase() === classifierType;
  } catch {
    return false;
  }
}

function readUrlVersion(search: string): string | null {
  const values = new URLSearchParams(search).getAll("version");
  return values.length > 0 ? (values[values.length - 1] ?? null) : null;
}

export function restoreVersionPreference(
  form: HTMLFormElement,
  select: HTMLSelectElement,
  options?: { fromBfcache?: boolean },
): boolean {
  if (form.dataset["initialQueryPresent"] === "true") {
    return false;
  }

  const classifierType = resolveClassifierType(form);
  if (!classifierType) {
    return false;
  }

  if (
    options?.fromBfcache &&
    !isBaseClassifierPath(window.location.pathname, classifierType)
  ) {
    return false;
  }

  const availableVersions = Array.from(
    select.options,
    (option) => option.value,
  );
  const urlVersion = readUrlVersion(window.location.search);
  if (urlVersion !== null && availableVersions.includes(urlVersion)) {
    return false;
  }

  const saved = readSavedVersion(classifierType);
  if (!saved.ok) {
    return false;
  }

  let targetVersion: string | null = null;
  if (saved.value !== null) {
    if (availableVersions.includes(saved.value)) {
      targetVersion = saved.value;
    } else {
      clearSavedVersion(classifierType);
    }
  }

  if (targetVersion === null && options?.fromBfcache) {
    const defaultVersion =
      form.dataset["defaultVersion"] || availableVersions[0] || null;
    if (defaultVersion && availableVersions.includes(defaultVersion)) {
      targetVersion = defaultVersion;
    }
  }

  if (!targetVersion || targetVersion === select.value) {
    return false;
  }

  select.value = targetVersion;
  return true;
}

export function persistVersionPreference(
  form: HTMLFormElement,
  select: HTMLSelectElement,
): void {
  const classifierType = resolveClassifierType(form);
  if (!classifierType) {
    return;
  }

  const selectedVersion = select.value;
  const defaultVersion =
    form.dataset["defaultVersion"] || select.options[0]?.value || null;
  if (!selectedVersion || selectedVersion === defaultVersion) {
    clearSavedVersion(classifierType);
    return;
  }

  writeSavedVersion(classifierType, selectedVersion);
}
