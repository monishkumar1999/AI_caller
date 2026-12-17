import { useEffect, useState } from "react";
import "./PlivoUsage.css";

interface Charge {
  date: string;
  product: string;
  label: string;
  type: string;
  country: string;
  direction: string;
  units: number;
  seconds: number | null;
  amount: number;
}

interface CallCostSummary {
  id: string;
  to_number: string;
  customer_name: string;
  provider: string;
  model: string;
  status: string;
  created_at: string;
  cost?: {
    duration_seconds: number;
    plivo_inr: number;
    koyal_chars: number;
    llm_tokens: number;
    token_inr: number;
    sarvam_seconds: number;
    sarvam_inr: number;
    total_inr: number;
  };
}

interface Report {
  start: string;
  end: string;
  currency: string;
  total: number;
  calls: number;
  voice_seconds: number;
  voice_amount: number;
  voice_per_minute: number | null;
  rows: Charge[];
  credits_usd: number | null;
  koyal: { requests: number; characters: number; audio_seconds: number; estimated_inr?: number } | null;
  retrieved_at: string;
}

const iso = (date: Date) => date.toISOString().slice(0, 10);
const count = (n: number) => n.toLocaleString("en-IN", { maximumFractionDigits: 2 });
const monthStart = (today: string) => today.slice(0, 8) + "01";
const duration = (seconds: number) => {
  const n = Math.round(seconds);
  return Math.floor(n / 60) + "m " + String(n % 60).padStart(2, "0") + "s";
};

function download(report: Report) {
  const speech = report.koyal;
  const records = [
    ["Plivo account usage", report.start, report.end, "UTC", report.currency],
    ["Retrieved", report.retrieved_at],
    ["Total spend", report.total], ["Calls", report.calls], ["Voice seconds", report.voice_seconds],
    ["Voice spend", report.voice_amount], ["Voice cost per minute", report.voice_per_minute],
    [], ["Date (UTC)", "Category", "Type", "Country", "Direction", "Units", "Seconds", "Amount", "Currency"],
    ...report.rows.map(r => [r.date, r.label, r.type, r.country, r.direction, r.units, r.seconds, r.amount, report.currency]),
    [], ["Account snapshot (outside date filter, do not add to total)"],
    ["Credits (USD)", report.credits_usd ?? "Unavailable"],
    ["Koyal requests", speech?.requests ?? "Unavailable"],
    ["Koyal billed characters", speech?.characters ?? "Unavailable"],
    ["Koyal audio seconds", speech?.audio_seconds ?? "Unavailable"],
    ["Koyal estimate (INR at 0.65 per 1000 characters)", speech?.estimated_inr ?? "Unavailable"],
  ];
  const csv = records.map(row => row.map(cell => {
    const value = String(cell ?? "");
    const prefix = typeof cell === "string" && /^\s*[=+@-]/.test(value) ? "'" : "";
    return '"' + prefix + value.replace(/"/g, '""') + '"';
  }).join(",")).join("\r\n");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob(["\ufeff", csv], { type: "text/csv;charset=utf-8" }));
  link.download = "plivo-usage-" + report.start + "-to-" + report.end + ".csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

export function PlivoUsage() {
  const today = iso(new Date());
  const [start, setStart] = useState(monthStart(today));
  const [end, setEnd] = useState(today);
  const [range, setRange] = useState({ start, end });
  const [data, setData] = useState<Report | null>(null);
  const [calls, setCalls] = useState<CallCostSummary[]>([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const controller = new AbortController();
    setError("");
    setLoading(true);
    setData(null);
    Promise.all([
      fetch("/api/plivo/usage?" + new URLSearchParams(range), { signal: controller.signal }).then(async response => {
        const result = await response.json();
        if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Could not load usage.");
        return result as Report;
      }),
      fetch("/api/calls", { signal: controller.signal })
        .then(r => (r.ok ? r.json() : { calls: [] }))
        .then(res => (Array.isArray(res.calls) ? (res.calls as CallCostSummary[]) : []))
        .catch(() => [] as CallCostSummary[]),
    ])
      .then(([reportData, callRows]) => {
        if (!controller.signal.aborted) {
          setData(reportData);
          setCalls(callRows);
        }
      })
      .catch(err => { if (!controller.signal.aborted) setError(err.message); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [range]);

  const format = new Intl.NumberFormat("en-IN", { style: "currency", currency: data?.currency || "INR" });
  const money = (amount: number) => format.format(amount);
  const precise = new Intl.NumberFormat("en-IN", { style: "currency", currency: data?.currency || "INR", maximumFractionDigits: 6 });
  const totals = new Map<string, number>();
  data?.rows.forEach(r => totals.set(r.label, (totals.get(r.label) || 0) + r.amount));
  const categories = Array.from(totals).sort((a, b) => b[1] - a[1]);
  const speech = data?.koyal;
  const unchanged = range.start === start && range.end === end;

  const totalAppCalls = calls.length;
  const totalAppDuration = calls.reduce((s, c) => s + (c.cost?.duration_seconds ?? 0), 0);
  const totalAppPlivo = calls.reduce((s, c) => s + (c.cost?.plivo_inr ?? 0), 0);
  const totalAppKoyalChars = calls.reduce((s, c) => s + (c.cost?.koyal_chars ?? 0), 0);
  const totalAppSarvamSec = calls.reduce((s, c) => s + (c.cost?.sarvam_seconds ?? 0), 0);
  const totalAppSarvamInr = calls.reduce((s, c) => s + (c.cost?.sarvam_inr ?? 0), 0);
  const totalAppTokens = calls.reduce((s, c) => s + (c.cost?.llm_tokens ?? 0), 0);
  const totalAppTokenInr = calls.reduce((s, c) => s + (c.cost?.token_inr ?? 0), 0);
  const totalAppInr = calls.reduce((s, c) => s + (c.cost?.total_inr ?? 0), 0);
  const inr = (v: number) => "₹" + v.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 4 });

  return (
    <div className="call-page-scroll">
      <section className="plivo-report" aria-label="All AI and Calling Usage">
        <div className="usage-line">
          <div>
            <h2>Complete Usage &amp; Cost Report</h2>
            <p>All recorded calls ({totalAppCalls} calls · {duration(totalAppDuration)}) across Plivo, Sarvam &amp; LLM</p>
          </div>
          <strong style={{ fontSize: 20, color: "var(--accent)" }}>{inr(totalAppInr)}</strong>
        </div>
        <div className="usage-metrics">
          <article><span>Plivo + Koyal</span><strong>{inr(totalAppPlivo)}</strong><p>{count(totalAppKoyalChars)} Koyal chars</p></article>
          <article><span>Sarvam STT</span><strong>{inr(totalAppSarvamInr)}</strong><p>{totalAppSarvamSec.toFixed(1)}s speech</p></article>
          <article><span>LLM Tokens</span><strong>{inr(totalAppTokenInr)}</strong><p>{count(totalAppTokens)} tokens</p></article>
          <article><span>Combined Total</span><strong>{inr(totalAppInr)}</strong><p>{totalAppCalls} calls recorded</p></article>
        </div>
      </section>

      <section className="plivo-report" aria-label="Plivo usage and costs">
        <div className="usage-line">
          <div>
            <h2>Plivo usage &amp; costs</h2>
            <p>Entire account · {range.start} to {range.end} · UTC</p>
          </div>
          <button type="button" className="btn btn-ghost" disabled={!data || loading} onClick={() => data && download(data)}>
            ↓ Download CSV
          </button>
        </div>
        <form className="usage-dates" onSubmit={e => { e.preventDefault(); setRange({ start, end }); }}>
          <label>From<input type="date" value={start} required max={today} onChange={e => setStart(e.target.value)} /></label>
          <label>Through<input type="date" value={end} required min={start} max={today} onChange={e => setEnd(e.target.value)} /></label>
          <button type="submit" className="btn btn-primary" disabled={loading}>{unchanged ? "Refresh report" : "Apply dates"}</button>
          {["Today", "Last 7 days", "This month"].map((title, i) =>
            <button key={title} type="button" className="btn btn-ghost" disabled={loading} onClick={() => {
              const from = [today, iso(new Date(Date.parse(today) - 6 * 86400000)), monthStart(today)][i];
              setStart(from); setEnd(today); setRange({ start: from, end: today });
            }}>{title}</button>
          )}
        </form>
        {loading && <p role="status">Loading Plivo account usage…</p>}
        {error && <div role="alert">{error}</div>}
        {data && <>
          <div className="usage-metrics">
            <article><span>Plivo spend</span><strong>{money(data.total)}</strong><p>All reported charges · {data.currency}</p></article>
            <article><span>Voice calls</span><strong>{count(data.calls)}</strong><p>{duration(data.voice_seconds)} of call time</p></article>
            <article><span>Calling charges</span><strong>{money(data.voice_amount)}</strong><p>Voice and SIP only</p></article>
            <article><span>Voice cost / min</span><strong>{data.voice_per_minute == null ? "—" : money(data.voice_per_minute)}</strong><p>Based on reported duration</p></article>
          </div>
          <div className="usage-panels">
            <article>
              <h3>Spend by category</h3>
              {!categories.length && <p>No charges for these dates.</p>}
              {categories.map(([label, amount]) => (
                <div className="usage-category" key={label}>
                  <div className="usage-line"><span>{label}</span><b>{money(amount)}</b></div>
                  <div className="usage-track"><i style={{ width: Math.max(0, Math.min(100, data.total ? amount / data.total * 100 : 0)) + "%" }} /></div>
                </div>
              ))}
            </article>
            <article>
              <div className="usage-line"><h3>Account snapshot</h3><span>Outside date filter</span></div>
              <dl>
                <div><dt>Cash credits (USD)</dt><dd>{data.credits_usd == null ? "Unavailable" : "$" + data.credits_usd.toFixed(2)}</dd></div>
                {speech ? <>
                  <div><dt>Koyal requests</dt><dd>{count(speech.requests)}</dd></div>
                  <div><dt>Billed characters</dt><dd>{count(speech.characters)}</dd></div>
                  <div><dt>Generated audio</dt><dd>{count(speech.audio_seconds)} sec</dd></div>
                  {speech.estimated_inr != null && <div><dt>Koyal estimate</dt><dd>{money(speech.estimated_inr)}</dd></div>}
                </> : <div><dt>Koyal usage</dt><dd>Unavailable</dd></div>}
              </dl>
              {speech?.estimated_inr != null && <p>At ₹0.65 per 1,000 characters. This estimate may overlap with reported charges and is excluded from the total.</p>}
            </article>
          </div>
          <article>
            <div className="usage-line"><h3>Daily charges</h3><span>Retrieved {new Date(data.retrieved_at).toLocaleString("en-IN")}</span></div>
            <div style={{ overflowX: "auto" }}>
              <table className="call-table">
                <thead><tr>{["Date (UTC)", "Category", "Route", "Direction", "Units", "Duration", "Amount"].map(h => <th key={h}>{h}</th>)}</tr></thead>
                <tbody>
                  {data.rows.map((r, i) => <tr key={i}>
                    <td>{r.date}</td><td>{r.label}</td><td>{[r.country, r.type.toUpperCase()].filter(Boolean).join(" · ") || "—"}</td>
                    <td>{r.direction || "—"}</td><td>{count(r.units)}</td>
                    <td>{r.seconds == null ? "—" : duration(r.seconds)}</td><td>{precise.format(r.amount)}</td>
                  </tr>)}
                  {!data.rows.length && <tr><td colSpan={7}>No activity reported for this period.</td></tr>}
                </tbody>
              </table>
            </div>
            <p>Units are calls for voice rows. Plivo groups fees and adjustments under its own labels. Recent activity may take time to appear.</p>
          </article>
        </>}
      </section>
    </div>
  );
}
