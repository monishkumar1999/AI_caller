import { FormEvent, useEffect, useState } from "react";

interface TwilioStatus {
  configured: boolean;
  missing: string[];
  from_number: string;
  public_base_url: string;
}

interface PhoneCallRecord {
  id: string;
  call_sid: string;
  to_number: string;
  customer_name: string;
  purpose: string;
  status: string;
  transcript: string;
  created_at: string;
}

export function CallModal({
  open,
  onClose,
  provider,
  model,
  contextMode,
  voice,
}: {
  open: boolean;
  onClose: () => void;
  provider: string;
  model: string;
  contextMode: "low" | "high";
  voice: string;
}) {
  const [twilio, setTwilio] = useState<TwilioStatus | null>(null);
  const [calls, setCalls] = useState<PhoneCallRecord[]>([]);
  const [toNumber, setToNumber] = useState("");
  const [customerName, setCustomerName] = useState("");
  const [purpose, setPurpose] = useState("");
  const [callContextMode, setCallContextMode] = useState<"low" | "high">(contextMode);
  const [calling, setCalling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  useEffect(() => {
    setCallContextMode(contextMode);
  }, [contextMode]);

  const loadCalls = async () => {
    try {
      const res = await fetch("/api/calls");
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load calls");
      if (data.twilio) setTwilio(data.twilio);
      if (Array.isArray(data.calls)) setCalls(data.calls);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load call status");
    }
  };

  useEffect(() => {
    if (!open) return;
    void loadCalls();
    const timer = window.setInterval(() => {
      void loadCalls();
    }, 3000);
    return () => window.clearInterval(timer);
  }, [open]);

  const handleStartCall = async (e: FormEvent) => {
    e.preventDefault();
    if (!toNumber.trim() || calling) return;
    setCalling(true);
    setError(null);
    setSuccessMsg(null);
    try {
      const res = await fetch("/api/calls/outbound", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          to_number: toNumber.trim(),
          customer_name: customerName.trim(),
          purpose: purpose.trim(),
          provider,
          model,
          context_mode: callContextMode,
          voice,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to initiate call");
      setSuccessMsg(`Call initiated to ${toNumber.trim()} (${data.call?.status || "queued"})`);
      setToNumber("");
      setCustomerName("");
      setPurpose("");
      await loadCalls();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Call failed");
    } finally {
      setCalling(false);
    }
  };

  if (!open) return null;

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 60,
        background: "rgba(2, 6, 23, 0.72)",
        backdropFilter: "blur(8px)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: 20,
      }}
      onClick={onClose}
    >
      <div
        className="glass-card"
        style={{
          width: "100%",
          maxWidth: 760,
          maxHeight: "88vh",
          display: "flex",
          flexDirection: "column",
          gap: 14,
          padding: 20,
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
          <div>
            <h2 style={{ margin: 0, fontSize: 18, fontWeight: 700, color: "var(--text-primary)" }}>
              📞 Outbound AI Phone Call
            </h2>
            <p style={{ margin: "2px 0 0", fontSize: 12.5, color: "var(--text-secondary)" }}>
              Dial a real phone number via Twilio Voice + live LangGraph AI audio stream
            </p>
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            <button
              type="button"
              onClick={() => void loadCalls()}
              className="btn btn-ghost"
              style={{ padding: "7px 12px", fontSize: 12.5 }}
            >
              ↻ Refresh
            </button>
            <button
              type="button"
              onClick={onClose}
              className="btn btn-primary"
              style={{ padding: "7px 14px", fontSize: 12.5 }}
            >
              Close
            </button>
          </div>
        </div>

        {twilio && !twilio.configured && (
          <div
            style={{
              padding: "10px 14px",
              borderRadius: 10,
              background: "rgba(245, 158, 11, 0.12)",
              border: "1px solid rgba(245, 158, 11, 0.35)",
              color: "#fbbf24",
              fontSize: 12.5,
              lineHeight: 1.5,
            }}
          >
            <strong>Twilio Setup Required:</strong> Add{" "}
            <code>{twilio.missing.join(", ")}</code> in <code>ai-telecaller/.env</code> (and expose
            port <code>8000</code> with <code>ngrok http 8000</code> for{" "}
            <code>PUBLIC_BASE_URL</code>), then restart the backend.
          </div>
        )}

        {twilio?.configured && (
          <div
            style={{
              padding: "8px 12px",
              borderRadius: 10,
              background: "var(--success-bg)",
              border: "1px solid var(--success-border)",
              color: "var(--success-text)",
              fontSize: 12.5,
            }}
          >
            ✓ Ready to call from <strong>{twilio.from_number}</strong> via{" "}
            <code>{twilio.public_base_url}</code>
          </div>
        )}

        <form
          onSubmit={handleStartCall}
          style={{
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: 10,
            padding: 14,
            borderRadius: 12,
            background: "var(--bg-elevated)",
            border: "1px solid var(--border-subtle)",
          }}
        >
          <input
            type="tel"
            required
            placeholder="Phone Number (E.164, e.g. +919841700071)"
            value={toNumber}
            onChange={(e) => setToNumber(e.target.value)}
            className="field-control"
            style={{ padding: "8px 10px", fontSize: 13 }}
          />
          <input
            type="text"
            placeholder="Customer Name (optional)"
            value={customerName}
            onChange={(e) => setCustomerName(e.target.value)}
            className="field-control"
            style={{ padding: "8px 10px", fontSize: 13 }}
          />
          <input
            type="text"
            placeholder="Call Purpose (e.g. Follow up on 2 BHK / Demo booking)"
            value={purpose}
            onChange={(e) => setPurpose(e.target.value)}
            className="field-control"
            style={{ gridColumn: "1 / -1", padding: "8px 10px", fontSize: 13 }}
          />
          <div
            style={{
              gridColumn: "1 / -1",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              flexWrap: "wrap",
              gap: 10,
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12 }}>
              <span style={{ color: "var(--text-secondary)", fontWeight: 600 }}>Memory:</span>
              <div className="genui-tab-group">
                <button
                  type="button"
                  onClick={() => setCallContextMode("low")}
                  className={`genui-tab-btn ${callContextMode === "low" ? "active" : ""}`}
                >
                  Low Context (Fast)
                </button>
                <button
                  type="button"
                  onClick={() => setCallContextMode("high")}
                  className={`genui-tab-btn ${callContextMode === "high" ? "active" : ""}`}
                >
                  High Context (Deep)
                </button>
              </div>
            </div>
            <button
              type="submit"
              disabled={!toNumber.trim() || calling}
              className="btn btn-primary"
              style={{ padding: "8px 16px", fontSize: 13 }}
            >
              {calling ? "Dialing..." : "📞 Start Real Call"}
            </button>
          </div>
        </form>

        {error && (
          <div
            style={{
              padding: "8px 12px",
              borderRadius: 8,
              background: "var(--error-bg)",
              border: "1px solid var(--error-border)",
              color: "var(--error-text)",
              fontSize: 12.5,
            }}
          >
            {error}
          </div>
        )}
        {successMsg && (
          <div
            style={{
              padding: "8px 12px",
              borderRadius: 8,
              background: "var(--success-bg)",
              border: "1px solid var(--success-border)",
              color: "var(--success-text)",
              fontSize: 12.5,
            }}
          >
            {successMsg}
          </div>
        )}

        <div
          style={{
            flex: 1,
            overflow: "auto",
            borderRadius: 12,
            border: "1px solid var(--border-subtle)",
            background: "var(--bg-input)",
          }}
        >
          {calls.length === 0 ? (
            <div style={{ padding: 24, textAlign: "center", fontSize: 12.5, color: "var(--text-secondary)" }}>
              No outbound phone calls placed yet.
            </div>
          ) : (
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12.5 }}>
              <thead>
                <tr
                  style={{
                    textAlign: "left",
                    background: "var(--bg-elevated)",
                    borderBottom: "1px solid var(--border-subtle)",
                    color: "var(--text-muted)",
                    fontSize: 11,
                    textTransform: "uppercase",
                  }}
                >
                  <th style={{ padding: "9px 12px" }}>Time</th>
                  <th style={{ padding: "9px 12px" }}>Number</th>
                  <th style={{ padding: "9px 12px" }}>Customer</th>
                  <th style={{ padding: "9px 12px" }}>Status</th>
                  <th style={{ padding: "9px 12px" }}>Transcript</th>
                </tr>
              </thead>
              <tbody>
                {calls.map((c) => (
                  <tr key={c.id} style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                    <td style={{ padding: "9px 12px", whiteSpace: "nowrap", color: "var(--text-secondary)" }}>
                      {new Date(c.created_at).toLocaleString()}
                    </td>
                    <td style={{ padding: "9px 12px", fontWeight: 600 }}>{c.to_number}</td>
                    <td style={{ padding: "9px 12px" }}>{c.customer_name || "—"}</td>
                    <td style={{ padding: "9px 12px" }}>
                      <span className="genui-status-pill">{c.status}</span>
                    </td>
                    <td style={{ padding: "9px 12px", maxWidth: 260, whiteSpace: "pre-wrap" }}>
                      {c.transcript || "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
}
