import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { BandChip, BarRow, DriftBadge, Stat, StreamPill, cx, fmt } from "./ui";

describe("fmt", () => {
  it("formats currency in GBP", () => {
    expect(fmt.money(1234.5)).toBe("£1,234.50");
  });

  it("formats percentages", () => {
    expect(fmt.percent(0.00534)).toBe("0.53%");
    expect(fmt.percent(0.9581, 1)).toBe("95.8%");
  });

  it("groups large numbers", () => {
    expect(fmt.number(159301)).toBe("159,301");
  });

  it("renders relative time compactly", () => {
    const now = Date.now();
    expect(fmt.ago(new Date(now - 30_000).toISOString())).toMatch(/^\d+s ago$/);
    expect(fmt.ago(new Date(now - 300_000).toISOString())).toBe("5m ago");
    expect(fmt.ago(new Date(now - 7_200_000).toISOString())).toBe("2h ago");
  });

  it("never renders a negative age for a clock-skewed future timestamp", () => {
    // Server and browser clocks disagree; "-3s ago" looks like a bug to a user.
    const future = new Date(Date.now() + 60_000).toISOString();
    expect(fmt.ago(future)).toBe("0s ago");
  });
});

describe("cx", () => {
  it("drops falsy values", () => {
    expect(cx("a", false, null, undefined, "b")).toBe("a b");
  });
});

describe("BandChip", () => {
  it.each(["approve", "challenge", "review", "block"] as const)(
    "labels the %s band in text, not colour alone",
    (band) => {
      // Colour must never be the only carrier of meaning.
      render(<BandChip band={band} />);
      expect(screen.getByText(band)).toBeInTheDocument();
    },
  );
});

describe("DriftBadge", () => {
  it("renders the PSI status", () => {
    render(<DriftBadge status="significant" />);
    expect(screen.getByText("significant")).toBeInTheDocument();
  });

  it("expands the insufficient_data enum into readable text", () => {
    render(<DriftBadge status="insufficient_data" />);
    expect(screen.getByText("insufficient data")).toBeInTheDocument();
  });
});

describe("StreamPill", () => {
  it("shows 'live' when open rather than the raw state name", () => {
    render(<StreamPill state="open" />);
    expect(screen.getByText("live")).toBeInTheDocument();
  });

  it("shows the state name when not open", () => {
    render(<StreamPill state="connecting" />);
    expect(screen.getByText("connecting")).toBeInTheDocument();
  });
});

describe("Stat", () => {
  it("renders label, value and hint", () => {
    render(<Stat label="Precision" value="0.958" hint="of alerts, real fraud" />);
    expect(screen.getByText("Precision")).toBeInTheDocument();
    expect(screen.getByText("0.958")).toBeInTheDocument();
    expect(screen.getByText("of alerts, real fraud")).toBeInTheDocument();
  });
});

describe("BarRow", () => {
  it("does not divide by zero when the total is zero", () => {
    render(<BarRow label="approve" value={0} total={0} color="#fff" />);
    expect(screen.getByText("approve")).toBeInTheDocument();
  });
});
