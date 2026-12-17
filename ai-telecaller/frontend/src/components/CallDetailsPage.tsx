export interface CallCost {
  duration_seconds: number;
  plivo_inr: number;
  plivo_source?: string;
  koyal_chars: number;
  llm_tokens: number;
  token_inr: number;
  sarvam_seconds: number;
  sarvam_inr: number;
  total_inr: number;
}

export interface PhoneCallRecord {
  id: string;
  call_sid: string;
  to_number: string;
  customer_name: string;
  purpose: string;
  provider: string;
  model: string;
  context_mode: string;
  voice: string;
  stt_provider?: string;
  status: string;
  transcript: string;
  created_at: string;
  cost?: CallCost;
}

interface CallDetailsPageProps {
  call: PhoneCallRecord;
  onBack: () => void;
  onCutCall?: (callId: string) => void;
  cutting?: boolean;
}

function formatInr(amount: number): string {
  return "₹" + amount.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 4 });
}

function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
}

function statusClass(status: string): string {
  const key = status.toLowerCase();
  if (key === "completed" || key === "success" || key === "answered") return "sent";
  if (key === "queued" || key === "in-progress" || key === "ringing" || key === "dialing") return "pending";
  if (key === "failed" || key === "no-answer" || key === "busy" || key === "cancelled" || key === "rejected") return "rejected";
  return "";
}

function parseTranscriptLines(transcript: string): Array<{ speaker: "AI" | "Caller" | "System"; text: string }> {
  if (!transcript.trim()) return [];
  return transcript
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      if (line.startsWith("AI:")) return { speaker: "AI" as const, text: line.slice(3).trim() };
      if (line.startsWith("Caller:")) return { speaker: "Caller" as const, text: line.slice(7).trim() };
      return { speaker: "System" as const, text: line };
    });
}

export function CallDetailsPage({ call, onBack, onCutCall, cutting = false }: CallDetailsPageProps) {
  const cost = call.cost;
  const turns = parseTranscriptLines(call.transcript || "");
  const isActive = ["queued", "initiated", "in-progress", "ringing", "dialing"].includes(call.status.toLowerCase());

  return (
    <section className="chat-workspace" style={{ overflowY: "auto" }}>
      <header className="call-header">
        <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
          <button
            type="button"
            onClick={onBack}
            className="btn btn-secondary"
            style={{ padding: "6px 12px", fontSize: 12 }}
          >
            ← Back to Call History
          </button>
          <div>
            <div style={{ fontWeight: 800, fontSize: 17, color: "var(--text-primary)" }}>
              {call.customer_name ? `${call.customer_name} · ${call.to_number}` : call.to_number}
            </div>
            <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
              {new Date(call.created_at).toLocaleString()} · Call ID: {call.id}
            </div>
          </div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          {isActive && onCutCall ? (
            <button
              type="button"
              disabled={cutting}
              onClick={() => onCutCall(call.id)}
              className="btn"
              style={{
                padding: "6px 12px",
                fontSize: 12,
                background: "rgba(239, 68, 68, 0.14)",
                color: "#ef4444",
                border: "1px solid rgba(239, 68, 68, 0.35)",
              }}
            >
              {cutting ? "Cutting..." : "Cut Call"}
            </button>
          ) : null}
          <span className={`genui-status-pill ${statusClass(call.status)}`} style={{ textTransform: "capitalize" }}>
            {call.status.replace(/[-_]/g, " ")}
          </span>
        </div>
      </header>

      <div className="call-page-body">
        {/* Top Single-Call KPI Summary */}
        <div className="call-stats-grid">
          <div className="call-stat-card">
            <div className="call-stat-icon" style={{ background: "rgba(99,102,241,0.14)", color: "var(--accent)" }}>
              ₹
            </div>
            <div>
              <div style={{ fontSize: 11.5, color: "var(--text-muted)", fontWeight: 600 }}>Total Call Cost</div>
              <div style={{ fontSize: 22, fontWeight: 800, color: "var(--text-primary)" }}>
                {formatInr(cost?.total_inr ?? 0)}
              </div>
            </div>
          </div>
          <div className="call-stat-card">
            <div className="call-stat-icon" style={{ background: "rgba(16,185,129,0.14)", color: "#10b981" }}>
              ⏱
            </div>
            <div>
              <div style={{ fontSize: 11.5, color: "var(--text-muted)", fontWeight: 600 }}>Duration</div>
              <div style={{ fontSize: 22, fontWeight: 800, color: "var(--text-primary)" }}>
                {formatDuration(cost?.duration_seconds ?? 0)}
              </div>
            </div>
          </div>
          <div className="call-stat-card">
            <div className="call-stat-icon" style={{ background: "rgba(245,158,11,0.14)", color: "#f59e0b" }}>
              📞
            </div>
            <div>
              <div style={{ fontSize: 11.5, color: "var(--text-muted)", fontWeight: 600 }}>Plivo + Koyal</div>
              <div style={{ fontSize: 22, fontWeight: 800, color: "var(--text-primary)" }}>
                {formatInr(cost?.plivo_inr ?? 0)}
              </div>
            </div>
          </div>
          <div className="call-stat-card">
            <div className="call-stat-icon" style={{ background: "rgba(139,92,246,0.14)", color: "#8b5cf6" }}>
              🎙
            </div>
            <div>
              <div style={{ fontSize: 11.5, color: "var(--text-muted)", fontWeight: 600 }}>Sarvam STT</div>
              <div style={{ fontSize: 22, fontWeight: 800, color: "var(--text-primary)" }}>
                {formatInr(cost?.sarvam_inr ?? 0)}
              </div>
            </div>
          </div>
        </div>

        {/* Detailed Usage & Cost Breakdown */}
        <div className="call-history-card">
          <div style={{ fontWeight: 800, fontSize: 15, color: "var(--text-primary)" }}>
            📊 Detailed Single-Call Usage &amp; Cost Report
          </div>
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
                  <th>Service Component</th>
                  <th>Provider / Model</th>
                  <th>Usage Quantity</th>
                  <th>Billing Source</th>
                  <th>Cost (INR)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td style={{ fontWeight: 600 }}>Telephony &amp; Voice TTS</td>
                  <td style={{ color: "var(--text-secondary)" }}>Plivo · {call.voice || "default"}</td>
                  <td>
                    {formatDuration(cost?.duration_seconds ?? 0)} · {(cost?.koyal_chars ?? 0).toLocaleString("en-IN")} Koyal chars
                  </td>
                  <td>
                    <span className="genui-status-pill" style={{ fontSize: 11 }}>
                      {cost?.plivo_source === "plivo_cdr" ? "Plivo CDR (Exact)" : "Duration Estimate"}
                    </span>
                  </td>
                  <td style={{ fontWeight: 700 }}>{formatInr(cost?.plivo_inr ?? 0)}</td>
                </tr>
                <tr>
                  <td style={{ fontWeight: 600 }}>Speech-to-Text (STT)</td>
                  <td style={{ color: "var(--text-secondary)" }}>{call.stt_provider || "sarvam"}</td>
                  <td>{(cost?.sarvam_seconds ?? 0).toFixed(2)}s audio</td>
                  <td>
                    <span className="genui-status-pill" style={{ fontSize: 11 }}>Per-second STT</span>
                  </td>
                  <td style={{ fontWeight: 700 }}>{formatInr(cost?.sarvam_inr ?? 0)}</td>
                </tr>
                <tr>
                  <td style={{ fontWeight: 600 }}>LLM Reasoning &amp; Reply</td>
                  <td style={{ color: "var(--text-secondary)" }}>
                    {call.provider || "default"} {call.model ? `· ${call.model}` : ""} ({call.context_mode || "low"})
                  </td>
                  <td>{(cost?.llm_tokens ?? 0).toLocaleString("en-IN")} tokens</td>
                  <td>
                    <span className="genui-status-pill" style={{ fontSize: 11 }}>Token Estimate</span>
                  </td>
                  <td style={{ fontWeight: 700 }}>{formatInr(cost?.token_inr ?? 0)}</td>
                </tr>
                <tr>
                  <td colSpan={4} style={{ fontWeight: 800, textAlign: "right", color: "var(--text-primary)" }}>
                    Total Recorded Cost
                  </td>
                  <td style={{ fontWeight: 800, fontSize: 14, color: "var(--accent)" }}>
                    {formatInr(cost?.total_inr ?? 0)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginTop: 4 }}>
            <span className="genui-status-pill" style={{ fontSize: 11 }}>Purpose · {call.purpose || "—"}</span>
            <span className="genui-status-pill" style={{ fontSize: 11 }}>Call SID · {call.call_sid || "—"}</span>
            <span className="genui-status-pill" style={{ fontSize: 11 }}>Voice · {call.voice || "default"}</span>
            <span className="genui-status-pill" style={{ fontSize: 11 }}>STT · {call.stt_provider || "auto"}</span>
          </div>
        </div>

        {/* Full Transcript Section */}
        <div className="call-history-card">
          <div style={{ fontWeight: 800, fontSize: 15, color: "var(--text-primary)" }}>
            💬 Call Transcript ({turns.length} messages)
          </div>
          {turns.length === 0 ? (
            <div style={{ padding: 20, textAlign: "center", fontSize: 12.5, color: "var(--text-secondary)" }}>
              No transcript recorded for this call.
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {turns.map((turn, idx) => {
                const isAi = turn.speaker === "AI";
                return (
                  <div
                    key={idx}
                    style={{
                      alignSelf: isAi ? "flex-start" : turn.speaker === "Caller" ? "flex-end" : "stretch",
                      maxWidth: "82%",
                      padding: "10px 14px",
                      borderRadius: 12,
                      border: "1px solid var(--border-subtle)",
                      background: isAi ? "var(--bg-input)" : "rgba(99, 102, 241, 0.08)",
                    }}
                  >
                    <div
                      style={{
                        fontSize: 11,
                        fontWeight: 700,
                        marginBottom: 4,
                        color: isAi ? "var(--accent)" : "#10b981",
                      }}
                    >
                      {turn.speaker}
                    </div>
                    <div style={{ fontSize: 13, lineHeight: 1.55, color: "var(--text-primary)", whiteSpace: "pre-wrap" }}>
                      {turn.text}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
