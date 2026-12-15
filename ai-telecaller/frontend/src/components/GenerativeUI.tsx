import { useState } from "react";
import type { AppointmentRecord, AppointmentSummary } from "./AdminReportModal";

export interface EmailDraft {
  to: string;
  subject: string;
  body: string;
  threadId?: string;
  status: "pending" | "sending" | "sent" | "rejected" | "error";
  error?: string;
}

export interface UIBlock {
  component: "booking_card" | "knowledge_actions" | "admin_report";
  data?: {
    title?: string;
    defaultTopic?: string;
    sourcesCount?: number;
    summary?: AppointmentSummary;
    appointments?: AppointmentRecord[];
  };
}

export function GraphTraceBar({ nodes }: { nodes: string[] }) {
  if (!nodes || nodes.length === 0) return null;
  return (
    <div className="genui-trace" aria-label="LangGraph execution path">
      <span style={{ fontWeight: 700, color: "var(--accent-cyan)", fontSize: 10.5 }}>
        LANGGRAPH
      </span>
      {nodes.map((node, idx) => (
        <span key={`${node}-${idx}`} style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <span className="genui-trace-node">{node}</span>
          {idx < nodes.length - 1 && <span className="genui-trace-arrow">→</span>}
        </span>
      ))}
    </div>
  );
}

export function EmailPreviewCard({
  draft,
  onUpdate,
  onApprove,
  onReject,
}: {
  draft: EmailDraft;
  onUpdate: (patch: Partial<EmailDraft>) => void;
  onApprove: () => void;
  onReject: () => void;
}) {
  const [mode, setMode] = useState<"preview" | "edit">("preview");
  const isLocked = draft.status === "sent" || draft.status === "sending" || draft.status === "rejected";
  const initial = (draft.to.trim()[0] || "?").toUpperCase();

  const statusLabel =
    draft.status === "sent"
      ? "✓ Sent"
      : draft.status === "sending"
        ? "Sending..."
        : draft.status === "rejected"
          ? "Cancelled"
          : "Pending Approval";

  const statusClass =
    draft.status === "sent"
      ? "sent"
      : draft.status === "rejected"
        ? "rejected"
        : "pending";

  return (
    <div className="genui-card">
      <div className="genui-card-header">
        <div className="genui-card-title">
          <span>✉</span>
          <span>{draft.status === "sent" ? "Email Delivery Receipt" : "Email Preview & Approval"}</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          {!isLocked && (
            <div className="genui-tab-group" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={mode === "preview"}
                className={`genui-tab-btn ${mode === "preview" ? "active" : ""}`}
                onClick={() => setMode("preview")}
              >
                Preview
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === "edit"}
                className={`genui-tab-btn ${mode === "edit" ? "active" : ""}`}
                onClick={() => setMode("edit")}
              >
                Edit
              </button>
            </div>
          )}
          <span className={`genui-status-pill ${statusClass}`}>{statusLabel}</span>
        </div>
      </div>

      {mode === "preview" || isLocked ? (
        <div>
          <div className="genui-email-meta">
            <div className="genui-email-row">
              <span className="genui-email-label">From</span>
              <span style={{ color: "var(--text-secondary)", fontSize: 12 }}>
                AI Knowledge Studio Mailer (SMTP)
              </span>
            </div>
            <div className="genui-email-row">
              <span className="genui-email-label">To</span>
              <span className="genui-recipient-chip">
                <span
                  style={{
                    width: 18,
                    height: 18,
                    borderRadius: "50%",
                    background: "var(--accent)",
                    color: "#fff",
                    display: "inline-flex",
                    alignItems: "center",
                    justifyContent: "center",
                    fontSize: 10,
                    fontWeight: 700,
                  }}
                >
                  {initial}
                </span>
                {draft.to || "(no recipient)"}
              </span>
            </div>
            <div className="genui-email-row">
              <span className="genui-email-label">Subject</span>
              <strong style={{ color: "var(--text-primary)", fontSize: 13 }}>
                {draft.subject || "(no subject)"}
              </strong>
            </div>
          </div>

          <div className="genui-email-body-preview">{draft.body || "(empty body)"}</div>
        </div>
      ) : (
        <div style={{ padding: 14, display: "flex", flexDirection: "column", gap: 10 }}>
          <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <span className="genui-email-label">To</span>
            <input
              type="email"
              value={draft.to}
              onChange={(e) => onUpdate({ to: e.target.value })}
              className="field-control"
              style={{ padding: "8px 10px", fontSize: 13 }}
            />
          </label>
          <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <span className="genui-email-label">Subject</span>
            <input
              type="text"
              value={draft.subject}
              onChange={(e) => onUpdate({ subject: e.target.value })}
              className="field-control"
              style={{ padding: "8px 10px", fontSize: 13 }}
            />
          </label>
          <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <span className="genui-email-label">Body</span>
            <textarea
              rows={5}
              value={draft.body}
              onChange={(e) => onUpdate({ body: e.target.value })}
              className="field-control"
              style={{ padding: "8px 10px", fontSize: 13, resize: "vertical" }}
            />
          </label>
        </div>
      )}

      {draft.error && (
        <div
          style={{
            margin: "0 14px 10px",
            padding: "8px 10px",
            borderRadius: 8,
            background: "var(--error-bg)",
            border: "1px solid var(--error-border)",
            color: "var(--error-text)",
            fontSize: 12,
          }}
        >
          {draft.error}
        </div>
      )}

      <div className="genui-card-footer">
        {draft.status === "sent" ? (
          <span style={{ fontSize: 12.5, color: "var(--success-text)", fontWeight: 600 }}>
            ✓ Approved by human & delivered to {draft.to}
          </span>
        ) : draft.status === "rejected" ? (
          <span style={{ fontSize: 12.5, color: "var(--text-muted)" }}>
            Draft rejected. No email was sent.
          </span>
        ) : (
          <>
            <span style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
              HITL Guardrail: Email will only be sent after your approval.
            </span>
            <div style={{ display: "flex", gap: 8 }}>
              <button
                type="button"
                onClick={onReject}
                disabled={draft.status === "sending"}
                className="btn btn-ghost"
                style={{ padding: "7px 12px", fontSize: 12.5 }}
              >
                Reject
              </button>
              <button
                type="button"
                onClick={onApprove}
                disabled={draft.status === "sending" || !draft.to.trim()}
                className="btn btn-primary"
                style={{ padding: "7px 14px", fontSize: 12.5 }}
              >
                {draft.status === "sending" ? "Sending..." : "Approve & Send ✉"}
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

export function BookingFormCard({
  title,
  defaultTopic,
  conversationId,
  onSubmitToMail,
  onSaved,
  onOpenReport,
}: {
  title?: string;
  defaultTopic?: string;
  conversationId?: string | null;
  onSubmitToMail: (prompt: string) => void;
  onSaved?: (appt: AppointmentRecord) => void;
  onOpenReport?: () => void;
}) {
  const [name, setName] = useState("");
  const [contact, setContact] = useState("");
  const [preferredTime, setPreferredTime] = useState("");
  const [topic, setTopic] = useState(defaultTopic || "");
  const [submitted, setSubmitted] = useState(false);
  const [saving, setSaving] = useState(false);
  const [savedRecord, setSavedRecord] = useState<AppointmentRecord | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);

  const handleSaveAppointment = async () => {
    if (!name.trim() || !contact.trim() || saving || savedRecord) return;
    setSaving(true);
    setSaveError(null);
    try {
      const res = await fetch("/api/appointments", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          customer_name: name.trim(),
          contact: contact.trim(),
          preferred_time: preferredTime.trim(),
          topic: topic.trim() || "Demo / Callback",
          conversation_id: conversationId ?? undefined,
          source_message: defaultTopic || "",
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to save appointment");
      setSavedRecord(data.appointment);
      onSaved?.(data.appointment);
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : "Failed to save appointment");
    } finally {
      setSaving(false);
    }
  };

  const handleDraft = () => {
    if (!name.trim() || !contact.trim()) return;
    setSubmitted(true);
    const prompt = `Draft a demo/callback booking confirmation email to the team contact email from the knowledge base from ${name.trim()} (${contact.trim()}). Preferred time: ${preferredTime.trim() || "Flexible"}. Topic: ${topic.trim() || "Product Demo & Consultation"}.`;
    onSubmitToMail(prompt);
  };

  return (
    <div className="genui-card">
      <div className="genui-card-header">
        <div className="genui-card-title">
          <span>📅</span>
          <span>{title || "Quick Booking & Callback Form"}</span>
        </div>
        <span className={`genui-status-pill ${savedRecord ? "sent" : ""}`}>
          {savedRecord ? "✓ Saved to Admin Report" : submitted ? "Draft Requested" : "Interactive UI"}
        </span>
      </div>
      <div className="genui-booking-grid">
        <input
          type="text"
          placeholder="Your Name *"
          value={name}
          disabled={Boolean(savedRecord)}
          onChange={(e) => setName(e.target.value)}
          className="field-control"
          style={{ padding: "8px 10px", fontSize: 12.5 }}
        />
        <input
          type="text"
          placeholder="Phone or Email *"
          value={contact}
          disabled={Boolean(savedRecord)}
          onChange={(e) => setContact(e.target.value)}
          className="field-control"
          style={{ padding: "8px 10px", fontSize: 12.5 }}
        />
        <input
          type="text"
          placeholder="Preferred Date / Time"
          value={preferredTime}
          disabled={Boolean(savedRecord)}
          onChange={(e) => setPreferredTime(e.target.value)}
          className="field-control"
          style={{ padding: "8px 10px", fontSize: 12.5 }}
        />
        <input
          type="text"
          placeholder="Topic / Requirement"
          value={topic}
          disabled={Boolean(savedRecord)}
          onChange={(e) => setTopic(e.target.value)}
          className="field-control"
          style={{ padding: "8px 10px", fontSize: 12.5 }}
        />
      </div>
      {saveError && (
        <div
          style={{
            margin: "0 14px 10px",
            padding: "7px 10px",
            borderRadius: 8,
            background: "var(--error-bg)",
            border: "1px solid var(--error-border)",
            color: "var(--error-text)",
            fontSize: 12,
          }}
        >
          {saveError}
        </div>
      )}
      <div className="genui-card-footer">
        <span style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
          {savedRecord ? "Stored in PostgreSQL for Admin Review" : "Save to Admin Report or Draft Email"}
        </span>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          {savedRecord && onOpenReport && (
            <button
              type="button"
              onClick={onOpenReport}
              className="btn btn-ghost"
              style={{ padding: "7px 12px", fontSize: 12.5 }}
            >
              📋 View Admin Report
            </button>
          )}
          <button
            type="button"
            onClick={() => void handleSaveAppointment()}
            disabled={!name.trim() || !contact.trim() || saving || Boolean(savedRecord)}
            className="btn btn-primary"
            style={{ padding: "7px 14px", fontSize: 12.5 }}
          >
            {savedRecord ? "Saved ✓" : saving ? "Saving..." : "Save Appointment ✓"}
          </button>
          <button
            type="button"
            onClick={handleDraft}
            disabled={!name.trim() || !contact.trim() || submitted}
            className="btn btn-ghost"
            style={{ padding: "7px 12px", fontSize: 12.5 }}
          >
            {submitted ? "Drafted ✓" : "Draft Email →"}
          </button>
        </div>
      </div>
    </div>
  );
}

export function AppointmentSavedCard({
  appointment,
  onOpenReport,
}: {
  appointment: AppointmentRecord;
  onOpenReport: () => void;
}) {
  return (
    <div className="genui-card">
      <div className="genui-card-header">
        <div className="genui-card-title">
          <span>📅</span>
          <span>Appointment Stored</span>
        </div>
        <span className="genui-status-pill sent">✓ Saved for Admin</span>
      </div>
      <div className="genui-email-meta">
        <div className="genui-email-row">
          <span className="genui-email-label">Name</span>
          <strong style={{ color: "var(--text-primary)" }}>{appointment.customer_name}</strong>
        </div>
        <div className="genui-email-row">
          <span className="genui-email-label">Contact</span>
          <span>{appointment.contact}</span>
        </div>
        {appointment.preferred_time && (
          <div className="genui-email-row">
            <span className="genui-email-label">Time</span>
            <span>{appointment.preferred_time}</span>
          </div>
        )}
        {appointment.topic && (
          <div className="genui-email-row">
            <span className="genui-email-label">Topic</span>
            <span>{appointment.topic}</span>
          </div>
        )}
      </div>
      <div className="genui-card-footer">
        <span style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
          Status: {appointment.status}
        </span>
        <button
          type="button"
          onClick={onOpenReport}
          className="btn btn-primary"
          style={{ padding: "7px 14px", fontSize: 12.5 }}
        >
          📋 Open Admin Report →
        </button>
      </div>
    </div>
  );
}

export function KnowledgeActionsCard({
  onEmailSummary,
}: {
  onEmailSummary: () => void;
}) {
  return (
    <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: 10 }}>
      <button type="button" onClick={onEmailSummary} className="genui-pill-btn">
        <span>✉</span>
        <span>Email This Summary</span>
      </button>
    </div>
  );
}

export function AdminReportCard({
  initialSummary,
  initialAppointments,
  onExpandModal,
  onCountChange,
}: {
  initialSummary?: AppointmentSummary;
  initialAppointments?: AppointmentRecord[];
  onExpandModal: () => void;
  onCountChange?: (total: number) => void;
}) {
  const [summary, setSummary] = useState<AppointmentSummary>(
    initialSummary || { total: 0, pending: 0, confirmed: 0, completed: 0, cancelled: 0 }
  );
  const [appointments, setAppointments] = useState<AppointmentRecord[]>(initialAppointments || []);
  const [filter, setFilter] = useState<string>("all");
  const [refreshing, setRefreshing] = useState(false);

  const refresh = async () => {
    setRefreshing(true);
    try {
      const res = await fetch("/api/appointments");
      if (!res.ok) return;
      const data = await res.json();
      if (data.summary) {
        setSummary(data.summary);
        onCountChange?.(data.summary.total ?? 0);
      }
      if (Array.isArray(data.appointments)) {
        setAppointments(data.appointments);
      }
    } finally {
      setRefreshing(false);
    }
  };

  const updateStatus = async (id: string, status: AppointmentRecord["status"]) => {
    const res = await fetch(`/api/appointments/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status }),
    });
    if (res.ok) {
      await refresh();
    }
  };

  const visible =
    filter === "all" ? appointments : appointments.filter((item) => item.status === filter);

  return (
    <div className="genui-card">
      <div className="genui-card-header">
        <div className="genui-card-title">
          <span>📋</span>
          <span>Live Admin Appointment Report</span>
        </div>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <button
            type="button"
            onClick={() => void refresh()}
            disabled={refreshing}
            className="genui-tab-btn"
            style={{ border: "1px solid var(--border-subtle)" }}
          >
            {refreshing ? "..." : "↻ Refresh"}
          </button>
          <button
            type="button"
            onClick={onExpandModal}
            className="genui-tab-btn active"
          >
            Full View ↗
          </button>
        </div>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
          gap: 8,
          padding: "10px 14px",
          borderBottom: "1px solid var(--border-subtle)",
          background: "var(--bg-elevated)",
        }}
      >
        {[
          { label: "Total", value: summary.total, color: "var(--text-primary)" },
          { label: "Pending", value: summary.pending, color: "#fbbf24" },
          { label: "Confirmed", value: summary.confirmed, color: "#38bdf8" },
          { label: "Completed", value: summary.completed, color: "var(--success-text)" },
        ].map((kpi) => (
          <div
            key={kpi.label}
            style={{
              padding: "6px 10px",
              borderRadius: 10,
              background: "var(--bg-input)",
              border: "1px solid var(--border-subtle)",
            }}
          >
            <div style={{ fontSize: 10, color: "var(--text-muted)", fontWeight: 600 }}>{kpi.label}</div>
            <div style={{ fontSize: 16, fontWeight: 700, color: kpi.color }}>{kpi.value}</div>
          </div>
        ))}
      </div>

      <div style={{ padding: "8px 14px", borderBottom: "1px solid var(--border-subtle)" }}>
        <div className="genui-tab-group">
          {["all", "pending", "confirmed", "completed", "cancelled"].map((st) => (
            <button
              key={st}
              type="button"
              onClick={() => setFilter(st)}
              className={`genui-tab-btn ${filter === st ? "active" : ""}`}
              style={{ textTransform: "capitalize" }}
            >
              {st}
            </button>
          ))}
        </div>
      </div>

      <div style={{ maxHeight: 260, overflow: "auto", background: "var(--bg-input)" }}>
        {visible.length === 0 ? (
          <div style={{ padding: 18, textAlign: "center", fontSize: 12.5, color: "var(--text-secondary)" }}>
            No appointments in this view.
          </div>
        ) : (
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
            <thead>
              <tr
                style={{
                  textAlign: "left",
                  borderBottom: "1px solid var(--border-subtle)",
                  color: "var(--text-muted)",
                  fontSize: 10.5,
                  textTransform: "uppercase",
                }}
              >
                <th style={{ padding: "8px 12px" }}>Customer</th>
                <th style={{ padding: "8px 12px" }}>Contact</th>
                <th style={{ padding: "8px 12px" }}>Time</th>
                <th style={{ padding: "8px 12px" }}>Topic</th>
                <th style={{ padding: "8px 12px" }}>Status</th>
              </tr>
            </thead>
            <tbody>
              {visible.map((item) => (
                <tr key={item.id} style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                  <td style={{ padding: "8px 12px", fontWeight: 600, color: "var(--text-primary)" }}>
                    {item.customer_name}
                  </td>
                  <td style={{ padding: "8px 12px" }}>{item.contact}</td>
                  <td style={{ padding: "8px 12px" }}>{item.preferred_time || "—"}</td>
                  <td style={{ padding: "8px 12px", maxWidth: 180 }}>{item.topic || "—"}</td>
                  <td style={{ padding: "8px 12px" }}>
                    <select
                      value={item.status}
                      onChange={(e) =>
                        void updateStatus(item.id, e.target.value as AppointmentRecord["status"])
                      }
                      className="field-control"
                      style={{ padding: "3px 6px", fontSize: 11.5, width: "auto" }}
                    >
                      <option value="pending">Pending</option>
                      <option value="confirmed">Confirmed</option>
                      <option value="completed">Completed</option>
                      <option value="cancelled">Cancelled</option>
                    </select>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="genui-card-footer">
        <span style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
          Showing {visible.length} of {appointments.length} appointments
        </span>
        <a
          href="/api/appointments/export"
          download="appointments_report.csv"
          className="btn btn-ghost"
          style={{ padding: "6px 12px", fontSize: 12, textDecoration: "none" }}
        >
          ⬇ Export CSV
        </a>
      </div>
    </div>
  );
}
