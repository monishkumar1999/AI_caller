import { useEffect, useState } from "react";

export interface AppointmentRecord {
  id: string;
  conversation_id?: string | null;
  customer_name: string;
  contact: string;
  preferred_time: string;
  topic: string;
  source_message?: string;
  status: "pending" | "confirmed" | "completed" | "cancelled";
  created_at: string;
}

export interface AppointmentSummary {
  total: number;
  pending: number;
  confirmed: number;
  completed: number;
  cancelled: number;
}

export function AdminReportModal({
  open,
  onClose,
  onCountChange,
}: {
  open: boolean;
  onClose: () => void;
  onCountChange?: (total: number, pending: number) => void;
}) {
  const [appointments, setAppointments] = useState<AppointmentRecord[]>([]);
  const [summary, setSummary] = useState<AppointmentSummary>({
    total: 0,
    pending: 0,
    confirmed: 0,
    completed: 0,
    cancelled: 0,
  });
  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchReport = async (filterStatus = statusFilter) => {
    setLoading(true);
    setError(null);
    try {
      const qs = filterStatus !== "all" ? `?status=${encodeURIComponent(filterStatus)}` : "";
      const res = await fetch(`/api/appointments${qs}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load appointments");
      setAppointments(Array.isArray(data.appointments) ? data.appointments : []);
      if (data.summary) {
        setSummary(data.summary);
        onCountChange?.(data.summary.total ?? 0, data.summary.pending ?? 0);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load report");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (open) {
      void fetchReport(statusFilter);
    }
  }, [open, statusFilter]);

  const handleStatusChange = async (id: string, nextStatus: AppointmentRecord["status"]) => {
    try {
      const res = await fetch(`/api/appointments/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: nextStatus }),
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.detail || "Failed to update status");
      }
      await fetchReport(statusFilter);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Update failed");
    }
  };

  if (!open) return null;

  const filtered = appointments.filter((item) => {
    if (!search.trim()) return true;
    const q = search.trim().toLowerCase();
    return (
      item.customer_name.toLowerCase().includes(q) ||
      item.contact.toLowerCase().includes(q) ||
      item.topic.toLowerCase().includes(q) ||
      item.preferred_time.toLowerCase().includes(q)
    );
  });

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
          maxWidth: 980,
          maxHeight: "88vh",
          display: "flex",
          flexDirection: "column",
          gap: 14,
          padding: 20,
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
          <div>
            <h2 style={{ margin: 0, fontSize: 18, fontWeight: 700, color: "var(--text-primary)" }}>
              📋 Admin Appointment Report
            </h2>
            <p style={{ margin: "2px 0 0", fontSize: 12.5, color: "var(--text-secondary)" }}>
              All bookings captured from chat &amp; Generative UI forms (stored in PostgreSQL)
            </p>
          </div>
          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <a
              href={`/api/appointments/export${statusFilter !== "all" ? `?status=${encodeURIComponent(statusFilter)}` : ""}`}
              download="appointments_report.csv"
              className="btn btn-ghost"
              style={{ padding: "7px 12px", fontSize: 12.5, textDecoration: "none" }}
            >
              ⬇ Export CSV
            </a>
            <button
              type="button"
              onClick={() => void fetchReport(statusFilter)}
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

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(5, minmax(0, 1fr))",
            gap: 10,
          }}
        >
          {[
            { label: "Total", value: summary.total, color: "var(--text-primary)" },
            { label: "Pending", value: summary.pending, color: "#fbbf24" },
            { label: "Confirmed", value: summary.confirmed, color: "#38bdf8" },
            { label: "Completed", value: summary.completed, color: "var(--success-text)" },
            { label: "Cancelled", value: summary.cancelled, color: "var(--error-text)" },
          ].map((kpi) => (
            <div
              key={kpi.label}
              style={{
                padding: "10px 12px",
                borderRadius: 12,
                background: "var(--bg-elevated)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <div style={{ fontSize: 11, color: "var(--text-muted)", fontWeight: 600 }}>
                {kpi.label}
              </div>
              <div style={{ fontSize: 20, fontWeight: 700, color: kpi.color, marginTop: 2 }}>
                {kpi.value}
              </div>
            </div>
          ))}
        </div>

        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
          <div className="genui-tab-group">
            {["all", "pending", "confirmed", "completed", "cancelled"].map((st) => (
              <button
                key={st}
                type="button"
                className={`genui-tab-btn ${statusFilter === st ? "active" : ""}`}
                onClick={() => setStatusFilter(st)}
                style={{ textTransform: "capitalize" }}
              >
                {st}
              </button>
            ))}
          </div>
          <input
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search name, contact, topic..."
            className="field-control"
            style={{ width: 260, padding: "7px 10px", fontSize: 12.5 }}
          />
        </div>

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

        <div
          style={{
            flex: 1,
            overflow: "auto",
            borderRadius: 12,
            border: "1px solid var(--border-subtle)",
            background: "var(--bg-input)",
          }}
        >
          {loading ? (
            <div style={{ padding: 28, textAlign: "center", color: "var(--text-secondary)", fontSize: 13 }}>
              Loading appointments...
            </div>
          ) : filtered.length === 0 ? (
            <div style={{ padding: 28, textAlign: "center", color: "var(--text-secondary)", fontSize: 13 }}>
              No appointments found. Ask the AI to book an appointment or submit the booking form!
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
                    letterSpacing: "0.04em",
                  }}
                >
                  <th style={{ padding: "10px 12px" }}>Booked At</th>
                  <th style={{ padding: "10px 12px" }}>Customer</th>
                  <th style={{ padding: "10px 12px" }}>Contact</th>
                  <th style={{ padding: "10px 12px" }}>Preferred Time</th>
                  <th style={{ padding: "10px 12px" }}>Topic</th>
                  <th style={{ padding: "10px 12px" }}>Status</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((item) => (
                  <tr
                    key={item.id}
                    style={{ borderBottom: "1px solid var(--border-subtle)", color: "var(--text-body)" }}
                  >
                    <td style={{ padding: "10px 12px", whiteSpace: "nowrap", color: "var(--text-secondary)" }}>
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td style={{ padding: "10px 12px", fontWeight: 600, color: "var(--text-primary)" }}>
                      {item.customer_name}
                    </td>
                    <td style={{ padding: "10px 12px" }}>{item.contact}</td>
                    <td style={{ padding: "10px 12px" }}>{item.preferred_time || "—"}</td>
                    <td style={{ padding: "10px 12px", maxWidth: 260 }}>{item.topic || "—"}</td>
                    <td style={{ padding: "10px 12px" }}>
                      <select
                        value={item.status}
                        onChange={(e) =>
                          void handleStatusChange(item.id, e.target.value as AppointmentRecord["status"])
                        }
                        className="field-control"
                        style={{ padding: "4px 8px", fontSize: 12, width: "auto" }}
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
      </div>
    </div>
  );
}
