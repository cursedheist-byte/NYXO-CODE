import { DependencyList, useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "./api";

export function usePolling<T>(
  loader: () => Promise<T>,
  intervalMs: number,
  deps: DependencyList = [],
  enabled = true,
) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const alive = useRef(true);

  const load = useCallback(async () => {
    try {
      const payload = await loader();
      if (alive.current) {
        setData(payload);
        setError(null);
      }
    } catch (caught) {
      if (alive.current) {
        setError(caught instanceof ApiError ? caught.message : String(caught));
      }
    } finally {
      if (alive.current) setLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);

  useEffect(() => {
    alive.current = true;
    setLoading(true);
    load();
    if (!enabled || intervalMs <= 0) {
      return () => {
        alive.current = false;
      };
    }
    const timer = window.setInterval(load, intervalMs);
    return () => {
      alive.current = false;
      window.clearInterval(timer);
    };
  }, [load, intervalMs, enabled]);

  return { data, error, loading, reload: load, setData };
}

export function useAsyncAction() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  const run = useCallback(async <T,>(action: () => Promise<T>, success?: string): Promise<T | null> => {
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const result = await action();
      if (success) setMessage(success);
      return result;
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : String(caught));
      return null;
    } finally {
      setBusy(false);
    }
  }, []);

  return { busy, error, message, run, setError, setMessage };
}
