import { useEffect, useRef, useState } from "react";
import { Lottie } from "lottie-react";
import { Avatar3DCanvas } from "./components/Avatar3DCanvas";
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
  ttsAnalyser?: AnalyserNode | null;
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
  ttsAnalyser,
  stream,
  messages,
  error,
  onToggleRecord,
  onStopSpeaking,
  onExit,
}: JarvisHudProps) {
  const ringCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [seconds, setSeconds] = useState(0);
  const [avatarMode, setAvatarMode] = useState<"avatar" | "orb">("avatar");

  useEffect(() => {
    if (!recording) {
      setSeconds(0);
      return;
    }
    const id = window.setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => window.clearInterval(id);
  }, [recording]);

  // Real-time Web Audio API circular spectrum visualizer
  useEffect(() => {
    const ringCanvas = ringCanvasRef.current;
    if (!ringCanvas) return;
    const ringCtx = ringCanvas.getContext("2d");
    if (!ringCtx) return;

    let animId = 0;
    let audioCtx: AudioContext | null = null;
    let micAnalyser: AnalyserNode | null = null;
    let micData: Uint8Array<ArrayBuffer> | null = null;
    let ttsData: Uint8Array<ArrayBuffer> | null = null;

    if (recording && stream) {
      try {
        audioCtx = new AudioContext();
        const source = audioCtx.createMediaStreamSource(stream);
        micAnalyser = audioCtx.createAnalyser();
        micAnalyser.fftSize = 128;
        source.connect(micAnalyser);
        micData = new Uint8Array(micAnalyser.frequencyBinCount);
      } catch {
        micAnalyser = null;
      }
    }

    if (ttsAnalyser) {
      ttsData = new Uint8Array(ttsAnalyser.frequencyBinCount);
    }

    let phase = 0;

    const draw = () => {
      phase += 0.045;

      if (micAnalyser && micData) {
        micAnalyser.getByteFrequencyData(micData);
      }
      if (isSpeaking && ttsAnalyser && ttsData) {
        ttsAnalyser.getByteFrequencyData(ttsData);
      }

      const w = ringCanvas.width;
      const h = ringCanvas.height;
      const cx = w / 2;
      const cy = h / 2;
      ringCtx.clearRect(0, 0, w, h);

      const bars = 64;
      const baseRadius = avatarMode === "avatar" ? 124 : 112;

      for (let i = 0; i < bars; i++) {
        const angle = (i / bars) * Math.PI * 2 - Math.PI / 2;
        let amp = 4;

        if (recording && micData) {
          const val = micData[i % micData.length] / 255;
          amp = 6 + val * 34;
        } else if (isSpeaking && ttsData) {
          const val = ttsData[i % ttsData.length] / 255;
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

        ringCtx.beginPath();
        ringCtx.moveTo(x1, y1);
        ringCtx.lineTo(x2, y2);
        ringCtx.lineWidth = 2.5;
        ringCtx.lineCap = "round";
        ringCtx.strokeStyle = recording
          ? "rgba(248, 113, 113, 0.85)"
          : isSpeaking
            ? "rgba(56, 189, 248, 0.92)"
            : "rgba(34, 211, 238, 0.45)";
        ringCtx.stroke();
      }

      animId = requestAnimationFrame(draw);
    };

    animId = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(animId);
      if (audioCtx) void audioCtx.close();
    };
  }, [recording, isSpeaking, sending, transcribing, stream, ttsAnalyser, avatarMode]);

  const statusText = recording
    ? `LISTENING (AUTO-SEND ON SILENCE) · 00:${seconds.toString().padStart(2, "0")}`
    : transcribing
      ? "TRANSCRIBING AUDIO"
      : sending
        ? "PROCESSING QUERY"
        : isSpeaking
          ? "SPEAKING RESPONSE"
          : "STANDBY · TAP PRESENTER TO SPEAK";

  const latestUser = [...messages].reverse().find((m) => m.role === "user");
  const latestAssistant = [...messages].reverse().find((m) => m.role === "assistant");

  return (
    <div className="jarvis-overlay">
      <div className="jarvis-grid-bg" />

      <div className="jarvis-topbar">
        <div className="jarvis-badge">
          <span className={`jarvis-dot${recording ? " red" : ""}`} />
          <span className="jarvis-brand">AI 3D PRESENTER</span>
          <span className="jarvis-divider">|</span>
          <span className="jarvis-model">
            {providerLabel} · {model}
          </span>
        </div>

        <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
          <div className="genui-tab-group" style={{ background: "rgba(8, 20, 38, 0.85)" }}>
            <button
              type="button"
              onClick={() => setAvatarMode("avatar")}
              className={`genui-tab-btn ${avatarMode === "avatar" ? "active" : ""}`}
            >
              👤 3D Avatar
            </button>
            <button
              type="button"
              onClick={() => setAvatarMode("orb")}
              className={`genui-tab-btn ${avatarMode === "orb" ? "active" : ""}`}
            >
              ✦ Orb
            </button>
          </div>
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
          <canvas ref={ringCanvasRef} width={340} height={340} className="jarvis-canvas" />
          <button
            type="button"
            onClick={onToggleRecord}
            disabled={sending || transcribing}
            className={`jarvis-core-btn${recording ? " listening" : isSpeaking ? " speaking" : ""}`}
            style={avatarMode === "avatar" ? { width: 236, height: 236 } : undefined}
            title={recording ? "Tap to send" : "Tap to speak"}
          >
            {avatarMode === "avatar" ? (
              <div
                style={{
                  position: "relative",
                  width: 224,
                  height: 224,
                  borderRadius: "50%",
                  overflow: "hidden",
                  border: recording
                    ? "2.5px solid rgba(248, 113, 113, 0.9)"
                    : isSpeaking
                      ? "2.5px solid rgba(56, 189, 248, 0.95)"
                      : "2px solid rgba(34, 211, 238, 0.45)",
                  boxShadow: isSpeaking
                    ? "0 0 36px rgba(56, 189, 248, 0.65), inset 0 0 24px rgba(14, 165, 233, 0.35)"
                    : "0 12px 40px rgba(0, 0, 0, 0.65)",
                  background: "#070d1c",
                }}
              >
                <Avatar3DCanvas
                  isSpeaking={isSpeaking}
                  isListening={recording}
                  isThinking={sending || transcribing}
                  ttsAnalyser={ttsAnalyser}
                />
                <div
                  style={{
                    position: "absolute",
                    bottom: 10,
                    left: "50%",
                    transform: "translateX(-50%)",
                    padding: "3px 10px",
                    borderRadius: 999,
                    background: "rgba(6, 13, 28, 0.82)",
                    border: "1px solid rgba(56, 189, 248, 0.35)",
                    color: recording ? "#fca5a5" : "#e0f2fe",
                    fontSize: 10,
                    fontWeight: 700,
                    letterSpacing: "0.1em",
                    whiteSpace: "nowrap",
                    pointerEvents: "none",
                  }}
                >
                  {recording
                    ? "● LISTENING"
                    : sending || transcribing
                      ? "THINKING..."
                      : isSpeaking
                        ? "SPEAKING"
                        : "TAP TO SPEAK"}
                </div>
              </div>
            ) : (
              <>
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
              </>
            )}
          </button>
        </div>

        <div className="jarvis-status-pill">{statusText}</div>
      </div>

      <div className="jarvis-hud-panel">
        {error && <div style={{ color: "#fca5a5", fontSize: 13, marginBottom: 8 }}>{error}</div>}
        {!latestUser && !latestAssistant ? (
          <div style={{ textAlign: "center", color: "#7dd3fc", fontSize: 13.5 }}>
            Tap the 3D presenter and speak naturally. Your uploaded knowledge base is active.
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
                <span className="jarvis-tag ai">AI</span>
                <span>{latestAssistant.content || (sending ? "Synthesizing response..." : "")}</span>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
