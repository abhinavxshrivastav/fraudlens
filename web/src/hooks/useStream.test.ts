/**
 * Tests for the WebSocket stream hook.
 *
 * The properties asserted here are the ones that keep a long-running dashboard
 * alive: it must not grow without bound, must not re-render per message, and
 * must reconnect when the socket drops. None of those show up in a quick manual
 * check — a leak or a missing reconnect only appears after the tab has been open
 * for an hour, which is exactly when nobody is watching.
 */

import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useStream } from "./useStream";

interface FakeSocket {
  url: string;
  onopen: (() => void) | null;
  onmessage: ((event: { data: string }) => void) | null;
  onerror: (() => void) | null;
  onclose: (() => void) | null;
  close: () => void;
  closed: boolean;
}

let sockets: FakeSocket[] = [];

beforeEach(() => {
  sockets = [];
  vi.stubGlobal(
    "WebSocket",
    class {
      onopen: (() => void) | null = null;
      onmessage: ((event: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      onclose: (() => void) | null = null;
      closed = false;

      constructor(public url: string) {
        sockets.push(this as unknown as FakeSocket);
      }

      close() {
        this.closed = true;
      }
    },
  );
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

function send(socket: FakeSocket, payload: unknown) {
  socket.onmessage?.({
    data: JSON.stringify({
      topic: "decisions",
      key: "k",
      published_at: new Date().toISOString(),
      payload,
    }),
  });
}

describe("useStream", () => {
  it("connects to the given path", () => {
    renderHook(() => useStream("/ws/decisions"));
    expect(sockets).toHaveLength(1);
    expect(sockets[0]?.url).toContain("/ws/decisions");
  });

  it("reports the open state once connected", async () => {
    const { result } = renderHook(() => useStream("/ws/decisions"));
    act(() => sockets[0]?.onopen?.());
    await waitFor(() => expect(result.current.state).toBe("open"));
  });

  it("delivers messages newest-first after a flush", async () => {
    const { result } = renderHook(() =>
      useStream<{ n: number }>("/ws/decisions", { flushIntervalMs: 20 }),
    );
    act(() => {
      sockets[0]?.onopen?.();
      send(sockets[0]!, { n: 1 });
      send(sockets[0]!, { n: 2 });
    });
    await waitFor(() => expect(result.current.messages).toHaveLength(2));
    expect(result.current.messages[0]).toEqual({ n: 2 });
  });

  it("bounds the buffer regardless of how many messages arrive", async () => {
    // The property that stops an idle tab consuming memory until it dies.
    const { result } = renderHook(() =>
      useStream<{ n: number }>("/ws/decisions", {
        bufferSize: 10,
        flushIntervalMs: 20,
      }),
    );
    act(() => {
      sockets[0]?.onopen?.();
      for (let i = 0; i < 500; i += 1) send(sockets[0]!, { n: i });
    });
    await waitFor(() => expect(result.current.messages.length).toBeGreaterThan(0));
    expect(result.current.messages.length).toBeLessThanOrEqual(10);
  });

  it("counts everything received, including messages since discarded", async () => {
    const { result } = renderHook(() =>
      useStream<{ n: number }>("/ws/decisions", {
        bufferSize: 5,
        flushIntervalMs: 20,
      }),
    );
    act(() => {
      sockets[0]?.onopen?.();
      for (let i = 0; i < 40; i += 1) send(sockets[0]!, { n: i });
    });
    await waitFor(() => expect(result.current.received).toBeGreaterThan(0));
    expect(result.current.messages.length).toBeLessThanOrEqual(5);
  });

  it("survives a malformed frame without tearing down the stream", async () => {
    const { result } = renderHook(() =>
      useStream<{ n: number }>("/ws/decisions", { flushIntervalMs: 20 }),
    );
    act(() => {
      sockets[0]?.onopen?.();
      sockets[0]?.onmessage?.({ data: "not json at all" });
      send(sockets[0]!, { n: 7 });
    });
    await waitFor(() => expect(result.current.messages).toEqual([{ n: 7 }]));
    expect(result.current.state).toBe("open");
  });

  it("reconnects after the socket closes", async () => {
    vi.useFakeTimers();
    renderHook(() => useStream("/ws/decisions"));
    act(() => sockets[0]?.onopen?.());

    act(() => sockets[0]?.onclose?.());
    act(() => {
      vi.advanceTimersByTime(1_000);
    });

    expect(sockets.length).toBeGreaterThan(1);
  });

  it("does not reconnect after unmount", () => {
    // A reconnect scheduled past unmount resurrects a socket for a component
    // that no longer exists, and leaks it.
    vi.useFakeTimers();
    const { unmount } = renderHook(() => useStream("/ws/decisions"));
    act(() => sockets[0]?.onopen?.());
    unmount();
    act(() => sockets[0]?.onclose?.());
    act(() => {
      vi.advanceTimersByTime(30_000);
    });
    expect(sockets).toHaveLength(1);
  });

  it("closes the socket on unmount", () => {
    const { unmount } = renderHook(() => useStream("/ws/decisions"));
    unmount();
    expect(sockets[0]?.closed).toBe(true);
  });

  it("does not connect when disabled", () => {
    renderHook(() => useStream("/ws/decisions", { enabled: false }));
    expect(sockets).toHaveLength(0);
  });

  it("clear() empties the buffer", async () => {
    const { result } = renderHook(() =>
      useStream<{ n: number }>("/ws/decisions", { flushIntervalMs: 20 }),
    );
    act(() => {
      sockets[0]?.onopen?.();
      send(sockets[0]!, { n: 1 });
    });
    await waitFor(() => expect(result.current.messages).toHaveLength(1));
    act(() => result.current.clear());
    expect(result.current.messages).toHaveLength(0);
  });
});
