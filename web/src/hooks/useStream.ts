/**
 * Subscribe to a FraudLens WebSocket topic.
 *
 * Three things this handles that a naive `new WebSocket()` in an effect does
 * not:
 *
 * 1. **Reconnection with backoff.** The stream is the whole point of the
 *    monitor page; a dropped socket that never retries leaves a dashboard
 *    silently frozen, which is worse than showing an error.
 * 2. **A bounded buffer.** Messages arrive faster than anyone reads them. Held
 *    in an unbounded array, an idle tab grows until the browser tab dies.
 * 3. **Render throttling.** At 150 messages/second, re-rendering per message
 *    pins the CPU and the UI stutters. Arrivals accumulate in a ref and flush
 *    to React state on an interval, so render frequency is decoupled from
 *    message frequency.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { websocketUrl } from "@/lib/api";
import type { StreamEnvelope } from "@/types/api";

export type ConnectionState = "connecting" | "open" | "closed" | "error";

interface Options {
  /** Maximum messages retained. Older ones are discarded. */
  bufferSize?: number;
  /** How often accumulated messages are flushed to React state, in ms. */
  flushIntervalMs?: number;
  enabled?: boolean;
}

interface StreamResult<T> {
  messages: T[];
  state: ConnectionState;
  /** Total received since mount, including those since discarded. */
  received: number;
  clear: () => void;
}

const MAX_BACKOFF_MS = 10_000;

export function useStream<T>(path: string, options: Options = {}): StreamResult<T> {
  const { bufferSize = 200, flushIntervalMs = 400, enabled = true } = options;

  const [messages, setMessages] = useState<T[]>([]);
  const [state, setState] = useState<ConnectionState>("connecting");
  const [received, setReceived] = useState(0);

  const pending = useRef<T[]>([]);
  const socket = useRef<WebSocket | null>(null);
  const retries = useRef(0);
  const reconnectTimer = useRef<number | null>(null);
  // Guards against a reconnect being scheduled after unmount, which would
  // otherwise resurrect a socket for a component that no longer exists.
  const disposed = useRef(false);

  const clear = useCallback(() => {
    pending.current = [];
    setMessages([]);
    setReceived(0);
  }, []);

  useEffect(() => {
    if (!enabled) return undefined;
    disposed.current = false;

    const connect = () => {
      if (disposed.current) return;
      setState("connecting");

      const ws = new WebSocket(websocketUrl(path));
      socket.current = ws;

      ws.onopen = () => {
        if (disposed.current) return;
        retries.current = 0;
        setState("open");
      };

      ws.onmessage = (event) => {
        try {
          const envelope = JSON.parse(event.data as string) as StreamEnvelope<T>;
          pending.current.push(envelope.payload);
          // Trim as we go rather than at flush time, so a burst between flushes
          // cannot spike memory.
          if (pending.current.length > bufferSize) {
            pending.current = pending.current.slice(-bufferSize);
          }
        } catch {
          // A malformed frame is not worth tearing the stream down for.
        }
      };

      ws.onerror = () => {
        if (!disposed.current) setState("error");
      };

      ws.onclose = () => {
        if (disposed.current) return;
        setState("closed");
        // Exponential backoff, capped. Without a cap a server down for an hour
        // produces a reconnect storm the moment it returns.
        const delay = Math.min(MAX_BACKOFF_MS, 500 * 2 ** retries.current);
        retries.current += 1;
        reconnectTimer.current = window.setTimeout(connect, delay);
      };
    };

    connect();

    const flush = window.setInterval(() => {
      if (pending.current.length === 0) return;
      const batch = pending.current;
      pending.current = [];
      setReceived((n) => n + batch.length);
      setMessages((current) => [...batch.reverse(), ...current].slice(0, bufferSize));
    }, flushIntervalMs);

    return () => {
      disposed.current = true;
      window.clearInterval(flush);
      if (reconnectTimer.current !== null) {
        window.clearTimeout(reconnectTimer.current);
      }
      socket.current?.close();
      socket.current = null;
    };
  }, [path, bufferSize, flushIntervalMs, enabled]);

  return { messages, state, received, clear };
}
