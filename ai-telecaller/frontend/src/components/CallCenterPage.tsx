import { FormEvent, useEffect, useState } from "react";
import { CallDetailsPage, PhoneCallRecord } from "./CallDetailsPage";
import { PlivoUsage } from "./PlivoUsage";

interface TelephonyStatus {
  provider: string;
  configured: boolean;
  missing: string[];
  from_number: string;
  public_base_url: string;
}

interface SttOption {
  id: string;
  label: string;
}

interface CallCenterPageProps {
  provider: string;
  model: string;
  contextMode: "low" | "high";
  voiceOptions: SttOption[];
  voice: string;
  onVoiceChange: (voice: string) => void;
  sttOptions: SttOption[];
  sttProvider: string;
  onSttChange: (stt: string) => void;
  onBack: () => void;
}

const ACTIVE_STATUSES = new Set(["queued", "in-progress", "ringing", "dialing"]);
const SUCCESS_STATUSES = new Set(["completed", "success", "answered"]);
const FAILED_STATUSES = new Set(["failed", "no-answer", "busy", "cancelled", "rejected"]);

function statusClass(status: string): string {
  const key = status.toLowerCase();
  if (SUCCESS_STATUSES.has(key)) return "sent";
  if (ACTIVE_STATUSES.has(key)) return "pending";
  if (FAILED_STATUSES.has(key)) return "rejected";
  return "";
}

function statusLabel(status: string): string {
  return status.replace(/[-_]/g, " ");
}

function formatInr(amount: number): string {
  return "₹" + amount.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 4 });
}

function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
}

export function CallCenterPage({
  provider,
  model,
  contextMode,
  voiceOptions,
  voice,
  onVoiceChange,
  sttOptions,
  sttProvider,
  onSttChange,
  onBack,
}: CallCenterPageProps) {
  const [telephony, setTelephony] = useState<TelephonyStatus | null>(null);
  const carrier = telephony?.provider === "twilio" ? "Twilio" : telephony?.provider === "plivo" ? "Plivo" : "Telephony";
  const [calls, setCalls] = useState<PhoneCallRecord[]>([]);
  const [toNumber, setToNumber] = useState("");
  const [customerName, setCustomerName] = useState("");
  const [purpose, setPurpose] = useState("");
  const [callContextMode, setCallContextMode] = useState<"low" | "high">(contextMode);
  const [calling, setCalling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [refreshing, setRefreshing] = useState(false);
  const [showUsage, setShowUsage] = useState(false);
  const [selectedCall, setSelectedCall] = useState<PhoneCallRecord | null>(null);
  const [cuttingId, setCuttingId] = useState<string | null>(null);

  const handleCutCall = async (callId: string) => {
    setCuttingId(callId);
    setError(null);
    try {
      const res = await fetch(`/api/calls/${callId}/hangup`, { method: "POST" });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.detail || `Failed to cut call (${res.status})`);
      }
      setSuccessMsg("Call disconnected.");
      await loadCalls(true);
      setSelectedCall((prev) => (prev && prev.id === callId ? { ...prev, status: "completed" } : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to cut call.");
    } finally {
      setCuttingId(null);
    }
  };

  useEffect(() => {
    setCallContextMode(contextMode);
  }, [contextMode]);

  const loadCalls = async (quiet = false) => {
    if (!quiet) setRefreshing(true);
    try {
      const res = await fetch("/api/calls");
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load calls");
      if (data.telephony) setTelephony(data.telephony);
      if (Array.isArray(data.calls)) setCalls(data.calls);
      setError(null);
    } catch (err) {
      if (!quiet) {
        setError(err instanceof Error ? err.message : "Failed to load call status");
      }
    } finally {
      setRefreshing(false);
    }
  };

  useEffect(() => {
    void loadCalls(true);
    const timer = window.setInterval(() => {
      void loadCalls(true);
    }, 6000);
    return () => window.clearInterval(timer);
  }, []);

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
          stt_provider: sttProvider,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to initiate call");
      setSuccessMsg(`Call initiated to ${toNumber.trim()} (${data.call?.status || "queued"})`);
      setToNumber("");
      setCustomerName("");
      setPurpose("");
      await loadCalls(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Call failed");
    } finally {
      setCalling(false);
    }
  };

  const total = calls.length;
  const activeCount = calls.filter((c) => ACTIVE_STATUSES.has(c.status.toLowerCase())).length;
  const completedCount = calls.filter((c) => SUCCESS_STATUSES.has(c.status.toLowerCase())).length;
  const failedCount = calls.filter((c) => FAILED_STATUSES.has(c.status.toLowerCase())).length;

  const query = search.trim().toLowerCase();
  const filteredCalls = calls.filter((c) => {
    const matchesStatus =
      statusFilter === "all"
        ? true
        : statusFilter === "active"
          ? ACTIVE_STATUSES.has(c.status.toLowerCase())
          : statusFilter === "completed"
            ? SUCCESS_STATUSES.has(c.status.toLowerCase())
            : FAILED_STATUSES.has(c.status.toLowerCase());
    if (!matchesStatus) return false;
    if (!query) return true;
    return [c.customer_name, c.to_number, c.purpose, c.transcript, c.model]
      .join(" ")
      .toLowerCase()
      .includes(query);
  });

  const statsRow = [
    { label: "Total Calls", value: total, icon: "📞", tone: "rgba(99, 102, 241, 0.14)", color: "var(--accent)" },
    { label: "Active / Ringing", value: activeCount, icon: "🔔", tone: "rgba(245, 158, 11, 0.14)", color: "#f59e0b" },
    { label: "Completed", value: completedCount, icon: "✓", tone: "rgba(16, 185, 129, 0.14)", color: "#10b981" },
    { label: "Failed / No Answer", value: failedCount, icon: "✕", tone: "rgba(239, 68, 68, 0.14)", color: "#ef4444" },
  ];

  if (selectedCall) {
    return (
      <CallDetailsPage
        call={selectedCall}
        onBack={() => setSelectedCall(null)}
        onCutCall={handleCutCall}
        cutting={cuttingId === selectedCall.id}
      />
    );
  }

  return (
    <div className="call-page">
      <div className="call-header">
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <button type="button" onClick={onBack} className="btn btn-ghost" style={{ padding: "7px 12px", fontSize: 12.5 }}>
            ← Back to Chat
          </button>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div
            style={{
              width: 40,
              height: 40,
              borderRadius: 12,
              background: "linear-gradient(135deg, #10b981, #22c55e)",
              color: "#fff",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              fontSize: 19,
              boxShadow: "0 8px 18px rgba(16, 185, 129, 0.3)",
            }}
          >
            📞
          </div>
          <div>
            <h1 style={{ margin: 0, fontSize: 21, fontWeight: 800, color: "var(--text-primary)" }}>
              AI Call Center
            </h1>
            <p style={{ margin: "2px 0 0", fontSize: 12.5, color: "var(--text-secondary)" }}>
              AI phone calls — {carrier} Voice · LangGraph · Live Audio Stream
            </p>
          </div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          {telephony && (
            <span className={`genui-status-pill ${telephony.configured ? "sent" : "rejected"}`} style={{ fontSize: 11.5 }}>
              {telephony.configured
                ? `✓ ${carrier} Ready · ${telephony.from_number}`
                : `${carrier} Setup Required: ${telephony.missing.join(", ")}`}
            </span>
          )}
          {telephony?.provider === "plivo" && (
            <button type="button" className="btn btn-primary" aria-pressed={showUsage}
              onClick={() => setShowUsage(!showUsage)}>
              {showUsage ? "← Calls" : "Usage & costs"}
            </button>
          )}
          {!showUsage && <button
            type="button"
            onClick={() => void loadCalls()}
            className="btn btn-ghost"
            style={{ padding: "7px 12px", fontSize: 12.5 }}
          >
            {refreshing ? "…" : "↻ Refresh"}
          </button>}
        </div>
      </div>

      {showUsage ? <PlivoUsage /> : <div className="call-page-scroll">
        {telephony && !telephony.configured && (
          <div
            style={{
              padding: "11px 15px",
              borderRadius: 12,
              background: "rgba(245, 158, 11, 0.12)",
              border: "1px solid rgba(245, 158, 11, 0.35)",
              color: "#fbbf24",
              fontSize: 12.5,
              lineHeight: 1.5,
            }}
          >
            <strong>{carrier} Setup Required:</strong> Add <code>{telephony.missing.join(", ")}</code> in{" "}
            <code>ai-telecaller/.env</code>, configure the public webhook URLs in <code>TELEPHONY.md</code>, then restart the backend.
          </div>
        )}
{/* Stats row */}
        <div className="call-stats">
          {statsRow.map((s) => (
            <div key={s.label} className="call-stat-card">
              <div className="call-stat-icon" style={{ background: s.tone, color: s.color }}>
                {s.icon}
              </div>
              <div>
                <div style={{ fontSize: 12, color: "var(--text-muted)", fontWeight: 600 }}>
                  {s.label}
                </div>
                <div style={{ fontSize: 20, fontWeight: 800, color: "var(--text-primary)" }}>
                  {s.value}
                </div>
              </div>
            </div>
          ))}
        </div>

        {/* New call form */}
        <div className="call-form-card">
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <span style={{ fontSize: 15 }}>🆕</span>
            <span style={{ fontWeight: 800, fontSize: 14.5, color: "var(--text-primary)" }}>
              Start a New Outbound Call
            </span>
            <span style={{ fontSize: 11.5, color: "var(--text-muted)", fontWeight: 600 }}>
              Dial any E.164 number and let the AI handle the conversation
            </span>
          </div>

          <form
            onSubmit={handleStartCall}
            style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginTop: 12 }}
          >
            <input
              type="tel"
              required
              placeholder="Phone Number (E.164, e.g. +919841700071)"
              value={toNumber}
              onChange={(e) => setToNumber(e.target.value)}
              className="field-control"
              style={{ padding: "9px 11px", fontSize: 13 }}
            />
            <input
              type="text"
              placeholder="Customer Name (optional)"
              value={customerName}
              onChange={(e) => setCustomerName(e.target.value)}
              className="field-control"
              style={{ padding: "9px 11px", fontSize: 13 }}
            />
            <input
              type="text"
              placeholder="Call Purpose (e.g. Follow up on 2 BHK / Demo booking)"
              value={purpose}
              onChange={(e) => setPurpose(e.target.value)}
              className="field-control"
              style={{ gridColumn: "1 / -1", padding: "9px 11px", fontSize: 13 }}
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
                <span style={{ color: "var(--text-secondary)", fontWeight: 600, marginLeft: 8 }}>Voice:</span>
                <select
                  value={voice}
                  onChange={(e) => onVoiceChange(e.target.value)}
                  className="field-control"
                  style={{ width: "auto", minWidth: 210, padding: "5px 10px", fontSize: 12 }}
                >
                  {voiceOptions.length === 0 ? (
                    <option value={voice}>{voice}</option>
                  ) : (
                    voiceOptions.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        {opt.label}
                      </option>
                    ))
                  )}
                </select>
                <span style={{ color: "var(--text-secondary)", fontWeight: 600, marginLeft: 8 }}>STT:</span>
                <select
                  value={sttProvider}
                  onChange={(e) => onSttChange(e.target.value)}
                  className="field-control"
                  style={{ width: "auto", minWidth: 210, padding: "5px 10px", fontSize: 12 }}
                >
                  {sttOptions.length === 0 ? (
                    <option value="sarvam">Sarvam AI · Saaras v4</option>
                  ) : (
                    sttOptions.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        {opt.label}
                      </option>
                    ))
                  )}
                </select>
              </div>
              <button
                type="submit"
                disabled={!toNumber.trim() || calling}
                className="btn btn-primary"
                style={{ padding: "9px 18px", fontSize: 13, borderRadius: 999 }}
              >
                {calling ? "Dialing..." : "📞 Start Real Call"}
              </button>
            </div>
          </form>

          <div style={{ display: "flex", gap: 8, marginTop: 12, flexWrap: "wrap" }}>
            <span className="genui-status-pill" style={{ fontSize: 11 }}>
              Provider · {provider}
            </span>
            <span className="genui-status-pill" style={{ fontSize: 11 }}>
              Model · {model}
            </span>
            <span className="genui-status-pill" style={{ fontSize: 11 }}>
              Voice · {voice}
            </span>
            <span className="genui-status-pill" style={{ fontSize: 11 }}>
              STT · {sttProvider}
            </span>
            <span className="genui-status-pill" style={{ fontSize: 11 }}>
              Memory · {callContextMode === "low" ? "Low (Fast)" : "High (Deep)"}
            </span>
          </div>

          {error && (
            <div
              style={{
                marginTop: 10,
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
                marginTop: 10,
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
        </div>
{/* Call history data table */}
        <div className="call-history-card">
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 10,
              flexWrap: "wrap",
            }}
          >
            <div>
              <div style={{ fontWeight: 800, fontSize: 15, color: "var(--text-primary)" }}>
                🗂 Call History
              </div>
              <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 2 }}>
                {filteredCalls.length} of {total} calls · Total:{" "}
                <strong style={{ color: "var(--text-primary)" }}>
                  {formatInr(filteredCalls.reduce((sum, c) => sum + (c.cost?.total_inr ?? 0), 0))}
                </strong>{" "}
                (Plivo {formatInr(filteredCalls.reduce((sum, c) => sum + (c.cost?.plivo_inr ?? 0), 0))} · Sarvam{" "}
                {formatInr(filteredCalls.reduce((sum, c) => sum + (c.cost?.sarvam_inr ?? 0), 0))} · Tokens{" "}
                {filteredCalls.reduce((sum, c) => sum + (c.cost?.llm_tokens ?? 0), 0).toLocaleString("en-IN")})
              </div>
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              {["all", "active", "completed", "failed"].map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setStatusFilter(f)}
                  className={`genui-tab-btn ${statusFilter === f ? "active" : ""}`}
                  style={{ textTransform: "capitalize", fontSize: 11.5 }}
                >
                  {f}
                </button>
              ))}
            </div>
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="🔍 Search number, customer, purpose, transcript..."
              className="field-control"
              style={{ padding: "7px 10px", fontSize: 12.5, maxWidth: 300 }}
            />
          </div>

          {filteredCalls.length === 0 ? (
            <div style={{ padding: 26, textAlign: "center", fontSize: 12.5, color: "var(--text-secondary)" }}>
              No phone calls{query || statusFilter !== "all" ? " match your filters" : " placed yet"}.
            </div>
          ) : (
            <div
              style={{
                borderRadius: 14,
                border: "1px solid var(--border-subtle)",
                background: "var(--bg-input)",
                overflow: "auto",
              }}
            >
              <table className="call-table">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Customer</th>
                    <th>Number</th>
                    <th>Purpose</th>
                    <th>Model</th>
                    <th>Duration</th>
                    <th>Plivo (₹)</th>
                    <th>Tokens</th>
                    <th>Sarvam (₹)</th>
                    <th>Total (₹)</th>
                    <th>Status</th>
                    <th>Details</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredCalls.map((c) => (
                    <tr key={c.id} onClick={() => setSelectedCall(c)} style={{ cursor: "pointer" }}>
                      <td style={{ whiteSpace: "nowrap", color: "var(--text-secondary)" }}>
                        {new Date(c.created_at).toLocaleString()}
                      </td>
                      <td style={{ fontWeight: 600 }}>{c.customer_name || "—"}</td>
                      <td style={{ fontWeight: 600, color: "var(--accent)" }}>{c.to_number}</td>
                      <td
                        style={{
                          maxWidth: 190,
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                          whiteSpace: "nowrap",
                        }}
                      >
                        {c.purpose || "—"}
                      </td>
                      <td
                        style={{
                          maxWidth: 150,
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                          whiteSpace: "nowrap",
                          color: "var(--text-secondary)",
                          fontSize: 11.5,
                        }}
                      >
                        {c.model || "—"}
                      </td>
                      <td style={{ whiteSpace: "nowrap", fontSize: 12, color: "var(--text-secondary)" }}>
                        {formatDuration(c.cost?.duration_seconds ?? 0)}
                      </td>
                      <td style={{ whiteSpace: "nowrap", fontSize: 12 }}>
                        {formatInr(c.cost?.plivo_inr ?? 0)}
                        {c.cost?.plivo_source === "plivo_cdr" ? (
                          <span style={{ fontSize: 10, color: "var(--text-muted)", marginLeft: 4 }} title="Exact Plivo CDR">
                            CDR
                          </span>
                        ) : null}
                      </td>
                      <td style={{ whiteSpace: "nowrap", fontSize: 12, color: "var(--text-secondary)" }}>
                        {(c.cost?.llm_tokens ?? 0).toLocaleString("en-IN")}
                        {c.cost && c.cost.token_inr > 0 ? ` (${formatInr(c.cost.token_inr)})` : ""}
                      </td>
                      <td style={{ whiteSpace: "nowrap", fontSize: 12 }}>
                        {formatInr(c.cost?.sarvam_inr ?? 0)}
                      </td>
                      <td style={{ whiteSpace: "nowrap", fontWeight: 700, fontSize: 12.5, color: "var(--text-primary)" }}>
                        {formatInr(c.cost?.total_inr ?? 0)}
                      </td>
                      <td>
                        <span className={`genui-status-pill ${statusClass(c.status)}`}>
                          {statusLabel(c.status)}
                        </span>
                      </td>
                      <td style={{ whiteSpace: "nowrap" }}>
                        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                          {ACTIVE_STATUSES.has(c.status.toLowerCase()) || c.status.toLowerCase() === "initiated" ? (
                            <button
                              type="button"
                              disabled={cuttingId === c.id}
                              onClick={(e) => {
                                e.stopPropagation();
                                void handleCutCall(c.id);
                              }}
                              className="btn"
                              style={{
                                padding: "5px 10px",
                                fontSize: 11.5,
                                background: "rgba(239, 68, 68, 0.14)",
                                color: "#ef4444",
                                border: "1px solid rgba(239, 68, 68, 0.35)",
                              }}
                            >
                              {cuttingId === c.id ? "Cutting..." : "Cut Call"}
                            </button>
                          ) : null}
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              setSelectedCall(c);
                            }}
                            className="btn btn-secondary"
                            style={{ padding: "5px 10px", fontSize: 11.5 }}
                          >
                            View Details →
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>}
    </div>
  );
}
