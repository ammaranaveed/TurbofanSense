import { useCallback, useEffect, useRef, useState } from "react";

export const API_BASE = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
const cache = new Map();
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.status = status;
  }
}

export async function request(path, options = {}, { retries = 2, timeoutMs = 60000 } = {}) {
  for (let attempt = 0; ; attempt += 1) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(API_BASE + path, {
        ...options,
        signal: controller.signal,
        headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      });
      clearTimeout(timer);
      if (!response.ok) {
        let detail = response.statusText;
        try {
          const body = await response.json();
          detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
        } catch { /* keep status text */ }
        throw new ApiError(detail || "The request failed.", response.status);
      }
      return await response.json();
    } catch (error) {
      clearTimeout(timer);
      if (error instanceof ApiError) throw error;
      if (attempt >= retries) {
        throw new ApiError("Cannot reach the TurbofanSense API. It may be starting up, so please retry in a few seconds.");
      }
      await sleep(1200 * (attempt + 1)); // free servers can take a moment to wake up
    }
  }
}

export function get(path) {
  if (cache.has(path)) return Promise.resolve(cache.get(path));
  return request(path).then((data) => {
    cache.set(path, data);
    return data;
  });
}

export const prefetch = (path) => get(path).catch(() => {});

/** GET with caching. Pass null to skip. */
export function useApi(path) {
  const [state, setState] = useState(() => ({
    data: path && cache.has(path) ? cache.get(path) : null, error: null, loading: Boolean(path) && !cache.has(path),
  }));
  const [tick, setTick] = useState(0);
  useEffect(() => {
    if (!path) { setState({ data: null, error: null, loading: false }); return undefined; }
    if (cache.has(path)) { setState({ data: cache.get(path), error: null, loading: false }); return undefined; }
    let live = true;
    setState((s) => ({ data: s.data, error: null, loading: true }));
    get(path)
      .then((data) => live && setState({ data, error: null, loading: false }))
      .catch((error) => live && setState({ data: null, error, loading: false }));
    return () => { live = false; };
  }, [path, tick]);
  const reload = useCallback(() => { cache.delete(path); setTick((t) => t + 1); }, [path]);
  return { ...state, reload };
}

/** true when something has been loading for a while (cold start of a free server) */
export function useSlow(loading, ms = 5000) {
  const [slow, setSlow] = useState(false);
  const timer = useRef(null);
  useEffect(() => {
    if (!loading) { setSlow(false); return undefined; }
    timer.current = setTimeout(() => setSlow(true), ms);
    return () => clearTimeout(timer.current);
  }, [loading, ms]);
  return slow;
}
