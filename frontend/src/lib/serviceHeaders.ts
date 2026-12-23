export function isZrokUrl(rawUrl: string): boolean {
  try {
    return new URL(rawUrl).hostname.toLowerCase().endsWith(".zrok.io");
  } catch {
    return false;
  }
}

export function buildServiceHeaders(
  serviceUrl: string,
  accessKey: string,
  extra?: Record<string, string>,
): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  const cleanKey = accessKey.trim();
  if (cleanKey) headers["X-Demo-Key"] = cleanKey;
  if (isZrokUrl(serviceUrl)) headers["skip_zrok_interstitial"] = "true";
  return headers;
}
