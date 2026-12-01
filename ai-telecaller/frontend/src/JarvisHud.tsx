import { useEffect, useRef, useState } from "react";
import { Lottie } from "lottie-react";
import jarvisCoreAnimation from "./lottie/jarvis-core.json";
import thinkingDotsAnimation from "./lottie/thinking-dots.json";

interface HudMessage {
  role: "user" | "assistant";
  content: string;
}

interface JarvisHudProps {
  providerLabel: string;
  model: string;
  recording: boolean;
  transcribing: boolean;
  sending: boolean;
  isSpeaking: boolean;
  stream: MediaStream | null;
  messages: HudMessage[];
  error: string | null;
  onToggleRecord: () => void;
  onStopSpeaking: () => void;
  onExit: () => void;
}

export function JarvisHud({
  providerLabel,
  model,
  recording,
  transcribing,
  sending,
  isSpeaking,
  stream,
  messages,
  error,
  onToggleRecord,
  onStopSpeaking,
  onExit,
}: JarvisHudProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [seconds, setSeconds] = useState(0);

  useEffect(() => {
    if (!recording) {
      setSeconds(0);
      return;
    }
    const id = window.setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => window.clearInterval(id);
  }, [recording]);

  // Real-time Web Audio API circular & wave visualizer
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let animId = 0;
    let audioCtx: AudioContext | null = null;
    let analyser: AnalyserNode | null = null;
    let dataArray: Uint8Array<ArrayBuffer> | null = null;

    if (recording && stream) {
      try {
        audioCtx = new AudioContext();
        const source = audioCtx.createMediaStreamSource(stream);
        analyser = audioCtx.createAnalyser();
        analyser.fftSize = 128;
        source.connect(analyser);
        dataArray = new Uint8Array(analyser.frequencyBinCount);
      } catch {
        analyser = null;
      }
    }

    let phase = 0;
    const draw = () => {
      phase += 0.04;
      const w = canvas.width;
      const h = canvas.height;
      const cx = w / 2;
      const cy = h / 2;
      ctx.clearRect(0, 0, w, h);

      if (analyser && dataArray) {
        analyser.getByteFrequencyData(dataArray);
      }

      const bars = 64;
      const baseRadius = 112;

      for (let i = 0; i < bars; i++) {
        const angle = (i / bars) * Math.PI * 2 - Math.PI / 2;
        let amp = 4;

        if (recording && dataArray) {
          const val = dataArray[i % dataArray.length] / 255;
          amp = 6 + val * 36;
        } else if (isSpeaking) {
          amp = 8 + Math.abs(Math.sin(phase * 2.2 + i * 0.35)) * 26;
        } else if (sending || transcribing) {
          amp = 5 + Math.abs(Math.sin(phase * 1.5 + i * 0.25)) * 12;
        } else {
          amp = 3 + Math.sin(phase + i * 0.2) * 2.5;
        }

        const x1 = cx + Math.cos(angle) * baseRadius;
        const y1 = cy + Math.sin(angle) * baseRadius;
        const x2 = cx + Math.cos(angle) * (baseRadius + amp);
        const y2 = cy + Math.sin(angle) * (baseRadius + amp);

        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.lineWidth = 2.5;
        ctx.lineCap = "round";
        ctx.strokeStyle = recording
          ? "rgba(248, 113, 113, 0.85)"
          : isSpeaking
            ? "rgba(56, 189, 248, 0.9)"
            : "rgba(34, 211, 238, 0.45)";
        ctx.stroke();
      }

      animId = requestAnimationFrame(draw);
    };

    animId = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(animId);
      if (audioCtx) void audioCtx.close();
    };
  }, [recording, isSpeaking, sending, transcribing, stream]);

  const statusText = recording
    ? `LISTENING (AUTO-SEND ON SILENCE) · 00:${seconds.toString().padStart(2, "0")}`
    : transcribing
      ? "TRANSCRIBING AUDIO"
      : sending
        ? "PROCESSING QUERY"
        : isSpeaking
          ? "SPEAKING RESPONSE"
          : "STANDBY · TAP CORE TO SPEAK";

  const latestUser = [...messages].reverse().find((m) => m.role === "user");
  const latestAssistant = [...messages].reverse().find((m) => m.role === "assistant");

  return (
    <div className="jarvis-overlay">
      <div className="jarvis-grid-bg" />

      <div className="jarvis-topbar">
        <div className="jarvis-badge">
          <span className={`jarvis-dot${recording ? " red" : ""}`} />
          <span className="jarvis-brand">J.A.R.V.I.S</span>
          <span className="jarvis-divider">|</span>
          <span className="jarvis-model">
            {providerLabel} · {model}
          </span>
        </div>

        <div style={{ display: "flex", gap: 10 }}>
          {isSpeaking && (
            <button
              type="button"
              onClick={onStopSpeaking}
              className="btn btn-ghost"
              style={{ borderColor: "rgba(56, 189, 248, 0.4)", color: "#bae6fd" }}
            >
              Mute Audio
            </button>
          )}
          <button
            type="button"
            onClick={onExit}
            className="btn btn-ghost"
            style={{ borderColor: "rgba(34, 211, 238, 0.35)", color: "#e0f2fe" }}
          >
            Exit HUD
          </button>
        </div>
      </div>

      <div className="jarvis-center">
        <div className="jarvis-stage">
          <canvas ref={canvasRef} width={340} height={340} className="jarvis-canvas" />
          <button
            type="button"
            onClick={onToggleRecord}
            disabled={sending || transcribing}
            className={`jarvis-core-btn${recording ? " listening" : isSpeaking ? " speaking" : ""}`}
            title={recording ? "Tap to send" : "Tap to speak"}
          >
            <Lottie src={jarvisCoreAnimation} autoplay loop style={{ width: 210, height: 210 }} />
            <div className="jarvis-core-label">
              {recording ? (
                "STOP"
              ) : sending ? (
                <div style={{ width: 42, height: 16 }}>
                  <Lottie src={thinkingDotsAnimation} autoplay loop style={{ width: "100%", height: "100%" }} />
                </div>
              ) : (
                "MIC"
              )}
            </div>
          </button>
        </div>

        <div className="jarvis-status-pill">{statusText}</div>
      </div>

      <div className="jarvis-hud-panel">
        {error && <div style={{ color: "#fca5a5", fontSize: 13, marginBottom: 8 }}>{error}</div>}
        {!latestUser && !latestAssistant ? (
          <div style={{ textAlign: "center", color: "#7dd3fc", fontSize: 13.5 }}>
            Tap the holographic core and speak naturally. Your uploaded knowledge base is active.
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 10, maxHeight: 170, overflowY: "auto" }}>
            {latestUser && (
              <div className="jarvis-line">
                <span className="jarvis-tag user">YOU</span>
                <span>{latestUser.content}</span>
              </div>
            )}
            {latestAssistant && (
              <div className="jarvis-line">
                <span className="jarvis-tag ai">JARVIS</span>
                <span>{latestAssistant.content || (sending ? "Synthesizing response..." : "")}</span>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
