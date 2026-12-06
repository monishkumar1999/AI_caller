import { DragEvent, FormEvent, useEffect, useRef, useState } from "react";
import { Lottie } from "lottie-react";
import { JarvisHud } from "./JarvisHud";
import { AdminReportModal, AppointmentRecord } from "./components/AdminReportModal";
import { CallCenterPage } from "./components/CallCenterPage";
import {
  AdminReportCard,
  AppointmentSavedCard,
  BookingFormCard,
  EmailDraft,
  EmailPreviewCard,
  GraphTraceBar,
  KnowledgeActionsCard,
  UIBlock,
} from "./components/GenerativeUI";
import aiOrbAnimation from "./lottie/ai-orb.json";
import thinkingDotsAnimation from "./lottie/thinking-dots.json";
import voiceWaveAnimation from "./lottie/voice-wave.json";

interface UploadResult {
  filename: string;
  chunks: number;
}

interface ProviderInfo {
  id: string;
  label: string;
  default_model: string;
  models: string[];
  configured: boolean;
}

interface VoiceOption {
  id: string;
  label: string;
}

interface AgentOption {
  id: string;
  label: string;
  description: string;
}

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  sources?: string[];
  agentLabel?: string;
  graphTrace?: string[];
  uiBlock?: UIBlock;
  emailDraft?: EmailDraft;
  appointment?: AppointmentRecord;
}

interface ConversationSummary {
  id: string;
  title: string;
  provider: string;
  model: string;
  updated_at: string;
}

const STARTER_PROMPTS = [
  "Summarize Mic & Mac's key products and services.",
  "Draft an email to ramkumar@micandmac.net to book a demo.",
  "Book an appointment for me or show the admin report.",
];

function groupConversationsByDate(items: ConversationSummary[]) {
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const oneDay = 86400000;

  const groups: { label: string; items: ConversationSummary[] }[] = [
    { label: "Today", items: [] },
    { label: "Yesterday", items: [] },
    { label: "Previous 7 Days", items: [] },
    { label: "Older", items: [] },
  ];

  for (const item of items) {
    const ts = new Date(item.updated_at).getTime();
    if (ts >= startOfToday) {
      groups[0].items.push(item);
    } else if (ts >= startOfToday - oneDay) {
      groups[1].items.push(item);
    } else if (ts >= startOfToday - 7 * oneDay) {
      groups[2].items.push(item);
    } else {
      groups[3].items.push(item);
    }
  }
  return groups.filter((g) => g.items.length > 0);
}

function renderInline(text: string) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|https?:\/\/[^\s)]+)/g);
  return parts.map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={i}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code
          key={i}
          style={{
            background: "rgba(148, 163, 184, 0.16)",
            padding: "1px 5px",
            borderRadius: 4,
            fontSize: "0.9em",
          }}
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    if (/^https?:\/\//.test(part)) {
      return (
        <a
          key={i}
          href={part}
          target="_blank"
          rel="noreferrer"
          style={{ color: "var(--accent)", textDecoration: "underline" }}
        >
          {part}
        </a>
      );
    }
    return part;
  });
}

function FormattedMessage({ content }: { content: string }) {
  const lines = content.split("\n");
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      {lines.map((rawLine, idx) => {
        const line = rawLine.trim();
        if (!line) return <div key={idx} style={{ height: 4 }} />;
        const headingMatch = line.match(/^#{1,4}\s+(.*)$/);
        if (headingMatch) {
          return (
            <div key={idx} style={{ fontWeight: 700, fontSize: 14.5, marginTop: 4 }}>
              {renderInline(headingMatch[1])}
            </div>
          );
        }
        const bulletMatch = line.match(/^[-*•]\s+(.*)$/);
        if (bulletMatch) {
          return (
            <div key={idx} style={{ display: "flex", gap: 8, paddingLeft: 4 }}>
              <span style={{ color: "var(--accent)", fontWeight: 700 }}>•</span>
              <span>{renderInline(bulletMatch[1])}</span>
            </div>
          );
        }
        return <div key={idx}>{renderInline(line)}</div>;
      })}
    </div>
  );
}

export default function App() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState<UploadResult | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [providers, setProviders] = useState<ProviderInfo[]>([]);
  const [selectedProvider, setSelectedProvider] = useState("openrouter");
  const [selectedModel, setSelectedModel] = useState("nvidia/nemotron-3.5-lightning:free");
  const [voices, setVoices] = useState<VoiceOption[]>([]);
  const [selectedVoice, setSelectedVoice] = useState("en-IN-NeerjaNeural");
  const [agents, setAgents] = useState<AgentOption[]>([]);
  const [selectedAgent, setSelectedAgent] = useState("auto");

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [historySearch, setHistorySearch] = useState("");
  const [editingConvId, setEditingConvId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState("");
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);

  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [speakingIdx, setSpeakingIdx] = useState<number | null>(null);
  const [ttsAnalyser, setTtsAnalyser] = useState<AnalyserNode | null>(null);
  const [jarvisMode, setJarvisMode] = useState(false);
  const [adminReportOpen, setAdminReportOpen] = useState(false);
  const [activePage, setActivePage] = useState<"chat" | "calls">("chat");
  const [kbModalOpen, setKbModalOpen] = useState(false);
  const [settingsModalOpen, setSettingsModalOpen] = useState(false);
  const [heroInput, setHeroInput] = useState("");
  const [appointmentCount, setAppointmentCount] = useState(0);
  const [contextMode, setContextMode] = useState<"low" | "high">("low");
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    return localStorage.getItem("ui-theme") === "dark" ? "dark" : "light";
  });

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const audioPlayerRef = useRef<HTMLAudioElement | null>(null);
  const ttsAudioCtxRef = useRef<AudioContext | null>(null);
  const ttsAnalyserRef = useRef<AnalyserNode | null>(null);
  const vadTimerRef = useRef<number | null>(null);
  const vadAudioCtxRef = useRef<AudioContext | null>(null);
  const jarvisModeRef = useRef(false);
  const autoSpeakRef = useRef(false);
  const messagesRef = useRef<ChatMessage[]>([]);
  const conversationIdRef = useRef<string | null>(null);

  useEffect(() => {
    jarvisModeRef.current = jarvisMode;
  }, [jarvisMode]);

  useEffect(() => {
    autoSpeakRef.current = autoSpeak;
  }, [autoSpeak]);

  useEffect(() => {
    messagesRef.current = messages;
  }, [messages]);

  useEffect(() => {
    conversationIdRef.current = conversationId;
  }, [conversationId]);

  const loadConversations = async () => {
    try {
      const res = await fetch("/api/conversations");
      const data = await res.json();
      if (Array.isArray(data.conversations)) {
        setConversations(data.conversations);
      }
    } catch {
      // Ignore if backend is starting
    }
  };

  const loadAppointmentCount = async () => {
    try {
      const res = await fetch("/api/appointments");
      if (!res.ok) return;
      const data = await res.json();
      if (data.summary && typeof data.summary.total === "number") {
        setAppointmentCount(data.summary.total);
      }
    } catch {
      // Ignore if backend is starting
    }
  };

  useEffect(() => {
    void loadConversations();
    void loadAppointmentCount();
    fetch("/api/voices")
      .then((res) => res.json())
      .then((data) => {
        if (Array.isArray(data.voices)) {
          setVoices(data.voices);
          if (data.default_voice) setSelectedVoice(data.default_voice);
        }
      })
      .catch(() => {
        // Fallback to default Indian English voice
      });
    fetch("/api/agents")
      .then((res) => res.json())
      .then((data) => {
        if (Array.isArray(data.agents)) {
          setAgents(data.agents);
          if (data.default_agent) setSelectedAgent(data.default_agent);
        }
      })
      .catch(() => {
        // Fallback to auto router
      });
    fetch("/api/models")
      .then((res) => res.json())
      .then((data) => {
        if (Array.isArray(data.providers)) {
          setProviders(data.providers);
          const configuredDefault =
            data.providers.find((p: ProviderInfo) => p.id === data.default_provider && p.configured) ||
            data.providers.find((p: ProviderInfo) => p.configured && p.id !== "ollama") ||
            data.providers.find((p: ProviderInfo) => p.id === data.default_provider);
          if (configuredDefault) {
            setSelectedProvider(configuredDefault.id);
            setSelectedModel(configuredDefault.default_model);
          }
        }
      })
      .catch(() => {
        // Fallback to defaults if /api/models is unreachable during startup
      });
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("ui-theme", theme);
  }, [theme]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "n") {
        e.preventDefault();
        startNewChat();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    return () => {
      if (vadTimerRef.current) window.clearInterval(vadTimerRef.current);
      if (vadAudioCtxRef.current) void vadAudioCtxRef.current.close();
      audioPlayerRef.current?.pause();
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
        mediaRecorderRef.current.stop();
      }
    };
  }, []);

  const handleProviderChange = (providerId: string) => {
    setSelectedProvider(providerId);
    const match = providers.find((p) => p.id === providerId);
    if (match) {
      setSelectedModel(match.default_model);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) {
      setSelectedFile(dropped);
      setUploadError(null);
    }
  };

  const handleUpload = async () => {
    if (!selectedFile) return;
    setUploading(true);
    setUploadError(null);
    setUploadResult(null);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch("/api/upload", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Upload failed");
      }

      setUploadResult({ filename: data.filename, chunks: data.chunks });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Upload failed";
      setUploadError(msg);
    } finally {
      setUploading(false);
    }
  };

  const speakText = async (text: string, messageIndex: number) => {
    const cleanText = text.replace(/[*_`#>-]/g, " ").replace(/\s+/g, " ").trim();
    if (!cleanText) return;

    if (audioPlayerRef.current) {
      audioPlayerRef.current.pause();
      audioPlayerRef.current = null;
    }

    setSpeakingIdx(messageIndex);
    try {
      const response = await fetch("/api/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: cleanText, voice: selectedVoice }),
      });
      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || "TTS failed");
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audioPlayerRef.current = audio;

      if (ttsAudioCtxRef.current) {
        void ttsAudioCtxRef.current.close().catch(() => {});
        ttsAudioCtxRef.current = null;
        ttsAnalyserRef.current = null;
      }
      try {
        const audioCtx = new AudioContext();
        const source = audioCtx.createMediaElementSource(audio);
        const analyser = audioCtx.createAnalyser();
        analyser.fftSize = 128;
        source.connect(analyser);
        analyser.connect(audioCtx.destination);
        ttsAudioCtxRef.current = audioCtx;
        ttsAnalyserRef.current = analyser;
        setTtsAnalyser(analyser);
      } catch {
        ttsAnalyserRef.current = null;
        setTtsAnalyser(null);
      }

      const cleanupTtsAudio = () => {
        URL.revokeObjectURL(url);
        setTtsAnalyser(null);
        if (ttsAudioCtxRef.current) {
          void ttsAudioCtxRef.current.close().catch(() => {});
          ttsAudioCtxRef.current = null;
          ttsAnalyserRef.current = null;
        }
      };

      audio.onended = () => {
        cleanupTtsAudio();
        setSpeakingIdx((curr) => (curr === messageIndex ? null : curr));
        if (jarvisModeRef.current) {
          window.setTimeout(() => {
            if (jarvisModeRef.current && mediaRecorderRef.current?.state !== "recording") {
              void toggleRecording();
            }
          }, 300);
        }
      };
      audio.onerror = () => {
        cleanupTtsAudio();
        setSpeakingIdx((curr) => (curr === messageIndex ? null : curr));
      };
      await audio.play();
    } catch (err) {
      setSpeakingIdx(null);
      const msg = err instanceof Error ? err.message : "TTS failed";
      setChatError(msg);
    }
  };

  const copyText = async (text: string, idx: number) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedIdx(idx);
      window.setTimeout(() => setCopiedIdx((curr) => (curr === idx ? null : curr)), 1500);
    } catch {
      // Clipboard unavailable
    }
  };

  const startNewChat = () => {
    setConversationId(null);
    setMessages([]);
    setChatError(null);
    audioPlayerRef.current?.pause();
    setSpeakingIdx(null);
  };

  const openConversation = async (id: string) => {
    try {
      const res = await fetch(`/api/conversations/${id}`);
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to load conversation");
      }
      setConversationId(data.id);
      setMessages(Array.isArray(data.messages) ? data.messages : []);
      if (data.provider) setSelectedProvider(data.provider);
      if (data.model) setSelectedModel(data.model);
      setChatError(null);
    } catch (err) {
      setChatError(err instanceof Error ? err.message : "Failed to load conversation");
    }
  };

  const removeConversation = async (id: string) => {
    try {
      await fetch(`/api/conversations/${id}`, { method: "DELETE" });
      if (conversationId === id) {
        startNewChat();
      }
      await loadConversations();
    } catch {
      // Ignore delete error
    }
  };

  const commitRename = async (id: string) => {
    const clean = editingTitle.trim();
    setEditingConvId(null);
    if (!clean) return;
    try {
      await fetch(`/api/conversations/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: clean }),
      });
      await loadConversations();
    } catch {
      // Ignore rename error
    }
  };

  const sendMessage = async (rawText: string) => {
    const trimmed = rawText.trim();
    if (!trimmed || sending) return;

    const currentMessages = messagesRef.current;
    const priorHistory = currentMessages.map(({ role, content }) => ({ role, content }));
    const userMsg: ChatMessage = { role: "user", content: trimmed };
    const assistantPlaceholder: ChatMessage = { role: "assistant", content: "", sources: [] };
    const assistantIdx = currentMessages.length + 1;
    setMessages([...currentMessages, userMsg, assistantPlaceholder]);
    setInput("");
    setChatError(null);
    setSending(true);

    let fullReply = "";

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: trimmed,
          history: priorHistory,
          provider: selectedProvider,
          model: selectedModel,
          context_mode: contextMode,
          conversation_id: conversationIdRef.current,
          agent: selectedAgent,
        }),
      });

      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.detail || "Chat request failed");
      }

      if (!response.body) {
        throw new Error("Streaming response body is unavailable.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() ?? "";

        for (const rawEvent of events) {
          const dataLine = rawEvent.split("\n").find((line) => line.startsWith("data: "));
          if (!dataLine) continue;

          const payload = JSON.parse(dataLine.slice(6));
          if (payload.type === "sources") {
            if (payload.conversation_id) {
              setConversationId(payload.conversation_id);
            }
            setMessages((prev) => {
              const updated = [...prev];
              const last = updated[updated.length - 1];
              if (last?.role === "assistant") {
                updated[updated.length - 1] = {
                  ...last,
                  sources: Array.isArray(payload.sources) ? payload.sources : [],
                  agentLabel: payload.agent_label || undefined,
                };
              }
              return updated;
            });
          } else if (payload.type === "token") {
            const token = payload.token ?? "";
            fullReply += token;
            setMessages((prev) => {
              const updated = [...prev];
              const last = updated[updated.length - 1];
              if (last?.role === "assistant") {
                updated[updated.length - 1] = {
                  ...last,
                  content: last.content + token,
                };
              }
              return updated;
            });
          } else if (payload.type === "email_draft" && payload.draft) {
            setMessages((prev) => {
              const updated = [...prev];
              const last = updated[updated.length - 1];
              if (last?.role === "assistant") {
                updated[updated.length - 1] = {
                  ...last,
                  content: payload.clean_reply || last.content,
                  emailDraft: {
                    to: payload.draft.to ?? "",
                    subject: payload.draft.subject ?? "",
                    body: payload.draft.body ?? "",
                    threadId: payload.thread_id || undefined,
                    status: "pending",
                  },
                };
              }
              return updated;
            });
          } else if (payload.type === "graph_trace" && Array.isArray(payload.nodes)) {
            setMessages((prev) => {
              const updated = [...prev];
              const last = updated[updated.length - 1];
              if (last?.role === "assistant") {
                updated[updated.length - 1] = {
                  ...last,
                  graphTrace: payload.nodes,
                };
              }
              return updated;
            });
          } else if (payload.type === "ui_block" && payload.component) {
            setMessages((prev) => {
              const updated = [...prev];
              const last = updated[updated.length - 1];
              if (last?.role === "assistant") {
                updated[updated.length - 1] = {
                  ...last,
                  uiBlock: {
                    component: payload.component,
                    data: payload.data,
                  },
                };
              }
              return updated;
            });
          } else if (payload.type === "appointment_saved" && payload.appointment) {
            setAppointmentCount((c) => c + 1);
            setMessages((prev) => {
              const updated = [...prev];
              const last = updated[updated.length - 1];
              if (last?.role === "assistant") {
                updated[updated.length - 1] = {
                  ...last,
                  appointment: payload.appointment,
                };
              }
              return updated;
            });
          } else if (payload.type === "error") {
            throw new Error(payload.detail || "Chat streaming failed");
          }
        }
      }

      if ((autoSpeakRef.current || jarvisModeRef.current) && fullReply.trim()) {
        void speakText(fullReply, assistantIdx);
      } else if (jarvisModeRef.current) {
        window.setTimeout(() => {
          if (jarvisModeRef.current && mediaRecorderRef.current?.state !== "recording") {
            void toggleRecording();
          }
        }, 300);
      }
      void loadConversations();
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Chat request failed";
      setChatError(msg);
      setMessages((prev) => {
        const last = prev[prev.length - 1];
        if (last?.role === "assistant" && !last.content) {
          return prev.slice(0, -1);
        }
        return prev;
      });
    } finally {
      setSending(false);
    }
  };

  const updateEmailDraft = (idx: number, patch: Partial<EmailDraft>) => {
    setMessages((prev) => {
      const updated = [...prev];
      const target = updated[idx];
      if (target?.emailDraft) {
        updated[idx] = { ...target, emailDraft: { ...target.emailDraft, ...patch } };
      }
      return updated;
    });
  };

  const approveAndSendEmail = async (idx: number) => {
    const draft = messages[idx]?.emailDraft;
    if (!draft || draft.status === "sending" || draft.status === "sent") return;

    updateEmailDraft(idx, { status: "sending", error: undefined });
    try {
      const res = await fetch("/api/mail/send", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          to: draft.to,
          subject: draft.subject,
          body: draft.body,
          approved: true,
          thread_id: draft.threadId,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to send email");
      }
      updateEmailDraft(idx, { status: "sent" });
    } catch (err) {
      updateEmailDraft(idx, {
        status: "error",
        error: err instanceof Error ? err.message : "Failed to send email",
      });
    }
  };

  const rejectEmailDraft = async (idx: number) => {
    const draft = messages[idx]?.emailDraft;
    if (!draft || draft.status === "sending" || draft.status === "sent") return;
    updateEmailDraft(idx, { status: "rejected", error: undefined });
    if (draft.threadId) {
      void fetch("/api/mail/send", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          to: draft.to || "cancelled@local",
          subject: draft.subject || "Cancelled",
          body: draft.body || "Cancelled",
          approved: false,
          thread_id: draft.threadId,
        }),
      }).catch(() => {
        // Ignore network errors on cancel
      });
    }
  };

  const handleSend = async (e: FormEvent) => {
    e.preventDefault();
    await sendMessage(input);
  };

  const stopVadMonitor = () => {
    if (vadTimerRef.current !== null) {
      window.clearInterval(vadTimerRef.current);
      vadTimerRef.current = null;
    }
    if (vadAudioCtxRef.current) {
      void vadAudioCtxRef.current.close();
      vadAudioCtxRef.current = null;
    }
  };

  const toggleRecording = async () => {
    if (recording) {
      stopVadMonitor();
      mediaRecorderRef.current?.stop();
      return;
    }

    if (audioPlayerRef.current) {
      audioPlayerRef.current.pause();
      setSpeakingIdx(null);
    }

    setChatError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      micStreamRef.current = stream;
      const recorder = new MediaRecorder(stream);
      audioChunksRef.current = [];

      // Auto-stop after 1.3s of silence once speech is detected
      try {
        const audioCtx = new AudioContext();
        vadAudioCtxRef.current = audioCtx;
        const source = audioCtx.createMediaStreamSource(stream);
        const analyser = audioCtx.createAnalyser();
        analyser.fftSize = 512;
        source.connect(analyser);
        const samples = new Uint8Array(analyser.fftSize);
        let hasSpoken = false;
        let lastSpeechAt = Date.now();

        vadTimerRef.current = window.setInterval(() => {
          if (recorder.state !== "recording") return;
          analyser.getByteTimeDomainData(samples);
          let sum = 0;
          for (let i = 0; i < samples.length; i++) {
            const v = (samples[i] - 128) / 128;
            sum += v * v;
          }
          const rms = Math.sqrt(sum / samples.length);
          if (rms > 0.025) {
            hasSpoken = true;
            lastSpeechAt = Date.now();
          } else if (hasSpoken && Date.now() - lastSpeechAt > 1300) {
            stopVadMonitor();
            recorder.stop();
          }
        }, 100);
      } catch {
        // Fallback to manual stop if AudioContext is unavailable
      }

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      recorder.onstop = async () => {
        stopVadMonitor();
        setRecording(false);
        stream.getTracks().forEach((track) => track.stop());
        micStreamRef.current = null;

        const audioBlob = new Blob(audioChunksRef.current, { type: recorder.mimeType || "audio/webm" });
        if (audioBlob.size === 0) return;

        setTranscribing(true);
        try {
          const formData = new FormData();
          formData.append("audio", audioBlob, "recording.webm");
          const res = await fetch("/api/stt", { method: "POST", body: formData });
          const data = await res.json();
          if (!res.ok) {
            throw new Error(data.detail || "Speech recognition failed");
          }
          if (data.text?.trim()) {
            await sendMessage(data.text);
          } else if (jarvisModeRef.current) {
            void toggleRecording();
          } else {
            setChatError("No speech detected. Please try again.");
          }
        } catch (err) {
          const msg = err instanceof Error ? err.message : "Speech recognition failed";
          setChatError(msg);
        } finally {
          setTranscribing(false);
        }
      };

      mediaRecorderRef.current = recorder;
      recorder.start();
      setRecording(true);
    } catch (err) {
      stopVadMonitor();
      const msg = err instanceof Error ? err.message : "Microphone access denied";
      setChatError(msg);
    }
  };

  const currentProvider = providers.find((p) => p.id === selectedProvider);
  const filteredConversations = historySearch.trim()
    ? conversations.filter((c) =>
      c.title.toLowerCase().includes(historySearch.trim().toLowerCase())
    )
    : conversations;
  const groupedConversations = groupConversationsByDate(filteredConversations);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div style={{ display: "flex", flexDirection: "column", gap: 14, minHeight: 0, flex: 1 }}>
          {/* Brand Header */}
          <div style={{ display: "flex", alignItems: "center", gap: 10, padding: "4px 6px" }}>
            <div
              style={{
                width: 36,
                height: 36,
                borderRadius: 11,
                background: "linear-gradient(135deg, #4f46e5, #7c3aed)",
                color: "#fff",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                fontWeight: 800,
                fontSize: 17,
                boxShadow: "0 6px 16px rgba(79, 70, 229, 0.28)",
              }}
            >
              J
            </div>
            <div>
              <div style={{ fontSize: 16, fontWeight: 800, letterSpacing: "0.02em", color: "var(--text-primary)" }}>
                JARVIS
              </div>
              <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Your AI Assistant</div>
            </div>
          </div>

          {/* Primary Navigation */}
          <nav style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <button
              type="button"
              onClick={() => {
                setActivePage("chat");
                startNewChat();
              }}
              className={`j-nav-btn ${activePage === "chat" ? "active" : ""}`}
            >
              <span style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <span>💬</span>
                <span>New Chat</span>
              </span>
              <span className="j-kbd">Ctrl + N</span>
            </button>
            <button
              type="button"
              onClick={() => setActivePage("calls")}
              className={`j-nav-btn ${activePage === "calls" ? "active" : ""}`}
            >
              <span style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <span>📞</span>
                <span>Voice &amp; Call</span>
              </span>
            </button>
            <button type="button" onClick={() => setKbModalOpen(true)} className="j-nav-btn">
              <span style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <span>📖</span>
                <span>Knowledge Base</span>
              </span>
            </button>
            <button type="button" onClick={() => setAdminReportOpen(true)} className="j-nav-btn">
              <span style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <span>📊</span>
                <span>Admin Reports</span>
              </span>
              {appointmentCount > 0 && <span className="j-kbd">{appointmentCount}</span>}
            </button>
            <button type="button" onClick={() => setSettingsModalOpen(true)} className="j-nav-btn">
              <span style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <span>⚙</span>
                <span>Settings</span>
              </span>
            </button>
          </nav>

          {/* Recent Chats */}
          <div style={{ display: "flex", flexDirection: "column", gap: 6, flex: 1, minHeight: 110, overflow: "hidden", marginTop: 4 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "0 6px" }}>
              <span style={{ fontSize: 10.5, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.06em", color: "var(--text-muted)" }}>
                Recent Chats
              </span>
              <span style={{ fontSize: 10.5, color: "var(--text-muted)" }}>{conversations.length}</span>
            </div>
            <div style={{ flex: 1, overflowY: "auto", display: "flex", flexDirection: "column", gap: 3 }}>
              {groupedConversations.flatMap((g) => g.items).slice(0, 12).map((conv) => {
                const isActive = conv.id === conversationId;
                return (
                  <div
                    key={conv.id}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 4,
                      padding: "6px 8px",
                      borderRadius: 9,
                      background: isActive ? "rgba(99, 102, 241, 0.1)" : "transparent",
                    }}
                  >
                    <button
                      type="button"
                      onClick={() => void openConversation(conv.id)}
                      style={{
                        background: "transparent",
                        border: "none",
                        color: isActive ? "var(--accent)" : "var(--text-secondary)",
                        fontSize: 12,
                        textAlign: "left",
                        cursor: "pointer",
                        flex: 1,
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {conv.title}
                    </button>
                    <button
                      type="button"
                      onClick={() => void removeConversation(conv.id)}
                      title="Delete"
                      style={styles.convAction}
                    >
                      ×
                    </button>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* Bottom Stack Card & Profile */}
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="j-promo-card">
            <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 700, fontSize: 12.5 }}>
              <span>👑</span>
              <span>Powered by</span>
            </div>
            <div style={{ fontWeight: 800, fontSize: 13.5, marginTop: 2 }}>LangGraph + RAG</div>
            <div style={{ fontSize: 11, opacity: 0.8, marginTop: 3 }}>Smarter, Faster, Accurate.</div>
          </div>

          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              padding: "8px 8px 2px",
              borderTop: "1px solid var(--border-subtle)",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 9 }}>
              <div
                style={{
                  width: 32,
                  height: 32,
                  borderRadius: "50%",
                  background: "linear-gradient(135deg, #4f46e5, #6366f1)",
                  color: "#fff",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontWeight: 700,
                  fontSize: 13,
                }}
              >
                M
              </div>
              <div>
                <div style={{ fontSize: 12.5, fontWeight: 700, color: "var(--text-primary)" }}>
                 LogeahWari
                </div>
                <div style={{ fontSize: 10.5, color: "#10b981", fontWeight: 600 }}>● Pro User</div>
              </div>
            </div>
          </div>
        </div>
      </aside>

      {activePage === "calls" ? (
        <CallCenterPage
          provider={selectedProvider}
          model={selectedModel}
          contextMode={contextMode}
          voice={selectedVoice}
          onBack={() => setActivePage("chat")}
        />
      ) : (
        <section className="chat-workspace">
        <header style={styles.topBar}>
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 10,
              background: "var(--bg-input)",
              border: "1px solid var(--border-subtle)",
              borderRadius: 999,
              padding: "5px 14px",
              boxShadow: "0 4px 14px rgba(15, 23, 42, 0.04)",
              flexWrap: "wrap",
            }}
          >
            <span style={{ fontSize: 12, color: "var(--text-muted)", fontWeight: 600 }}>Model:</span>
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              disabled={sending}
              style={{
                border: "none",
                background: "transparent",
                color: "var(--text-primary)",
                fontWeight: 600,
                fontSize: 12.5,
                outline: "none",
                cursor: "pointer",
              }}
            >
              {(currentProvider?.models ?? [selectedModel]).map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
            <span style={{ color: "var(--border-subtle)" }}>|</span>
            <span style={{ fontSize: 12, color: "var(--text-muted)", fontWeight: 600 }}>Provider:</span>
            <select
              value={selectedProvider}
              onChange={(e) => handleProviderChange(e.target.value)}
              disabled={sending}
              style={{
                border: "none",
                background: "transparent",
                color: "var(--text-primary)",
                fontWeight: 600,
                fontSize: 12.5,
                outline: "none",
                cursor: "pointer",
              }}
            >
              {providers.length === 0 ? (
                <option value="openrouter">OpenRouter</option>
              ) : (
                providers.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))
              )}
            </select>
          </div>

          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <button
              type="button"
              onClick={() => {
                setAutoSpeak((v) => {
                  const next = !v;
                  if (!next) {
                    audioPlayerRef.current?.pause();
                    setSpeakingIdx(null);
                  }
                  return next;
                });
              }}
              className={`btn ${autoSpeak ? "btn-speaker-on" : "btn-ghost"}`}
              style={{ padding: "7px 11px", fontSize: 12.5, borderRadius: 999 }}
              title="Toggle Auto-Speak"
            >
              {autoSpeak ? "🔊" : "🔇"}
            </button>
            <button
              type="button"
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              className="btn btn-ghost"
              style={{ padding: "7px 11px", fontSize: 13, borderRadius: 999 }}
              title="Toggle Light/Dark Theme"
            >
              {theme === "dark" ? "☀" : "🌙"}
            </button>
            <button
              type="button"
              onClick={() => setActivePage("calls")}
              className="btn btn-primary"
              style={{
                padding: "8px 16px",
                fontSize: 13,
                borderRadius: 999,
                background: "linear-gradient(135deg, #3b5bfd, #4f46e5)",
              }}
            >
              📞 Real Call
            </button>
          </div>
        </header>

        <div className="messages-scroll">
          {messages.length === 0 ? (
            <div className="j-hero-wrap anim-card">
              <div className="j-hero-grid">
                <div>
                  <div style={{ fontSize: 22, fontWeight: 500, color: "var(--text-primary)" }}>
                    Welcome to
                  </div>
                  <h1 style={{ margin: "4px 0 10px", fontSize: 38, lineHeight: 1.15, fontWeight: 800 }}>
                    <span style={{ color: "var(--text-primary)" }}>JARVIS </span>
                    <span
                      style={{
                        background: "linear-gradient(90deg, #6366f1, #818cf8)",
                        WebkitBackgroundClip: "text",
                        WebkitTextFillColor: "transparent",
                      }}
                    >
                      AI Knowledge Studio
                    </span>
                  </h1>
                  <p style={{ margin: 0, color: "var(--text-secondary)", fontSize: 15 }}>
                    Ask anything, get instant and accurate answers
                  </p>

                  <form
                    onSubmit={(e) => {
                      e.preventDefault();
                      if (!heroInput.trim() || sending) return;
                      const q = heroInput;
                      setHeroInput("");
                      void sendMessage(q);
                    }}
                    className="j-hero-search"
                  >
                    <span style={{ fontSize: 16, color: "var(--accent)" }}>✦</span>
                    <input
                      type="text"
                      value={heroInput}
                      onChange={(e) => setHeroInput(e.target.value)}
                      placeholder="Start typing your question..."
                      style={{
                        flex: 1,
                        border: "none",
                        background: "transparent",
                        outline: "none",
                        color: "var(--text-primary)",
                        fontSize: 14,
                      }}
                    />
                    <button
                      type="submit"
                      disabled={!heroInput.trim() || sending}
                      style={{
                        width: 36,
                        height: 36,
                        borderRadius: "50%",
                        border: "none",
                        background: "linear-gradient(135deg, #3b5bfd, #4f46e5)",
                        color: "#fff",
                        fontSize: 16,
                        cursor: "pointer",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "center",
                      }}
                    >
                      →
                    </button>
                  </form>
                </div>

                <div style={{ display: "flex", justifyContent: "center" }}>
                  <img
                    src="/jarvis-mascot.jpg"
                    alt="JARVIS AI Assistant"
                    style={{
                      width: 265,
                      height: 210,
                      objectFit: "cover",
                      borderRadius: 24,
                      boxShadow: "0 18px 40px rgba(79, 70, 229, 0.16)",
                      border: "1px solid rgba(129, 140, 248, 0.25)",
                    }}
                  />
                </div>
              </div>

              <div className="j-action-grid">
                <button
                  type="button"
                  onClick={() => void sendMessage(STARTER_PROMPTS[0])}
                  className="j-action-card"
                >
                  <div className="j-icon-box" style={{ background: "linear-gradient(135deg, #2563eb, #3b82f6)" }}>
                    💬
                  </div>
                  <div style={{ display: "flex", alignItems: "flex-end", justifyContent: "space-between" }}>
                    <div>
                      <div style={{ fontWeight: 700, fontSize: 14, color: "var(--text-primary)" }}>Start a Chat</div>
                      <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>Ask anything</div>
                    </div>
                    <span style={{ color: "var(--text-muted)" }}>→</span>
                  </div>
                </button>

                <button
                  type="button"
                  onClick={() => setActivePage("calls")}
                  className="j-action-card"
                >
                  <div className="j-icon-box" style={{ background: "linear-gradient(135deg, #10b981, #22c55e)" }}>
                    📞
                  </div>
                  <div style={{ display: "flex", alignItems: "flex-end", justifyContent: "space-between" }}>
                    <div>
                      <div style={{ fontWeight: 700, fontSize: 14, color: "var(--text-primary)" }}>Make a Call</div>
                      <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>Talk with AI</div>
                    </div>
                    <span style={{ color: "var(--text-muted)" }}>→</span>
                  </div>
                </button>

                <button
                  type="button"
                  onClick={() => setAdminReportOpen(true)}
                  className="j-action-card"
                >
                  <div className="j-icon-box" style={{ background: "linear-gradient(135deg, #f59e0b, #f97316)" }}>
                    📊
                  </div>
                  <div style={{ display: "flex", alignItems: "flex-end", justifyContent: "space-between" }}>
                    <div>
                      <div style={{ fontWeight: 700, fontSize: 14, color: "var(--text-primary)" }}>View Reports</div>
                      <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>Check analytics</div>
                    </div>
                    <span style={{ color: "var(--text-muted)" }}>→</span>
                  </div>
                </button>

                <button
                  type="button"
                  onClick={() => setKbModalOpen(true)}
                  className="j-action-card"
                >
                  <div className="j-icon-box" style={{ background: "linear-gradient(135deg, #7c3aed, #8b5cf6)" }}>
                    📖
                  </div>
                  <div style={{ display: "flex", alignItems: "flex-end", justifyContent: "space-between" }}>
                    <div>
                      <div style={{ fontWeight: 700, fontSize: 14, color: "var(--text-primary)" }}>Explore Knowledge</div>
                      <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>Browse resources</div>
                    </div>
                    <span style={{ color: "var(--text-muted)" }}>→</span>
                  </div>
                </button>
              </div>
            </div>
          ) : (
            messages.map((msg, idx) => {
              const isUser = msg.role === "user";
              const isStreamingThis = sending && idx === messages.length - 1;
              return (
                <div
                  key={idx}
                  className="anim-msg"
                  style={{
                    display: "flex",
                    gap: 12,
                    alignItems: "flex-start",
                    justifyContent: isUser ? "flex-end" : "flex-start",
                  }}
                >
                  {!isUser && <div style={styles.aiAvatar}>✦</div>}
                  <div
                    style={{
                      ...styles.bubble,
                      ...(isUser ? styles.userBubble : styles.assistantBubble),
                    }}
                  >
                    {!isUser && msg.agentLabel && (
                      <div style={styles.agentBadge}>{msg.agentLabel}</div>
                    )}
                    {!isUser && msg.graphTrace && msg.graphTrace.length > 0 && (
                      <GraphTraceBar nodes={msg.graphTrace} />
                    )}
                    <div>
                      {msg.content ? (
                        isUser ? (
                          <div style={{ whiteSpace: "pre-wrap" }}>{msg.content}</div>
                        ) : (
                          <FormattedMessage content={msg.content} />
                        )
                      ) : isStreamingThis ? (
                        <div style={{ width: 48, height: 18 }}>
                          <Lottie src={thinkingDotsAnimation} autoplay loop style={{ width: "100%", height: "100%" }} />
                        </div>
                      ) : (
                        ""
                      )}
                    </div>

                    {!isUser && msg.emailDraft && (
                      <EmailPreviewCard
                        draft={msg.emailDraft}
                        onUpdate={(patch) => updateEmailDraft(idx, patch)}
                        onApprove={() => void approveAndSendEmail(idx)}
                        onReject={() => void rejectEmailDraft(idx)}
                      />
                    )}

                    {!isUser && msg.appointment && (
                      <AppointmentSavedCard
                        appointment={msg.appointment}
                        onOpenReport={() => setAdminReportOpen(true)}
                      />
                    )}

                    {!isUser && msg.uiBlock?.component === "booking_card" && (
                      <BookingFormCard
                        title={msg.uiBlock.data?.title}
                        defaultTopic={msg.uiBlock.data?.defaultTopic}
                        conversationId={conversationId}
                        onSubmitToMail={(prompt) => void sendMessage(prompt)}
                        onSaved={() => void loadAppointmentCount()}
                        onOpenReport={() => setAdminReportOpen(true)}
                      />
                    )}

                    {!isUser && msg.uiBlock?.component === "admin_report" && (
                      <AdminReportCard
                        initialSummary={msg.uiBlock.data?.summary}
                        initialAppointments={msg.uiBlock.data?.appointments}
                        onExpandModal={() => setAdminReportOpen(true)}
                        onCountChange={(total) => setAppointmentCount(total)}
                      />
                    )}

                    {!isUser && msg.uiBlock?.component === "knowledge_actions" && msg.content && !isStreamingThis && (
                      <KnowledgeActionsCard
                        onEmailSummary={() =>
                          void sendMessage(
                            `Draft an email to ramkumar@micandmac.net summarizing this:\n\n${msg.content.slice(0, 600)}`
                          )
                        }
                      />
                    )}

                    {!isUser && msg.content && !isStreamingThis && (
                      <div style={styles.actionRow}>
                        <button
                          type="button"
                          onClick={() => void speakText(msg.content, idx)}
                          style={styles.miniBtn}
                        >
                          {speakingIdx === idx ? (
                            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                              <Lottie
                                src={voiceWaveAnimation}
                                autoplay
                                loop
                                style={{ width: 26, height: 16 }}
                              />
                              Speaking...
                            </span>
                          ) : (
                            "🔊 Listen"
                          )}
                        </button>
                        <button
                          type="button"
                          onClick={() => void copyText(msg.content, idx)}
                          style={styles.miniBtn}
                        >
                          {copiedIdx === idx ? "✓ Copied" : "Copy"}
                        </button>
                      </div>
                    )}

                    {!isUser && msg.sources && msg.sources.length > 0 && (
                      <details style={styles.sourcesDetails}>
                        <summary style={styles.sourcesSummary}>
                          Retrieved {msg.sources.length} knowledge chunks
                        </summary>
                        <div style={styles.sourcesList}>
                          {msg.sources.map((src, sIdx) => (
                            <div key={sIdx} style={styles.sourceItem}>
                              {src}
                            </div>
                          ))}
                        </div>
                      </details>
                    )}
                  </div>
                </div>
              );
            })
          )}
          <div ref={messagesEndRef} />
        </div>

        <div style={{ padding: "12px 24px 18px" }}>
          {chatError && <div style={{ ...styles.errorBox, marginBottom: 10, marginTop: 0 }}>{chatError}</div>}
          <form
            onSubmit={handleSend}
            style={{
              display: "flex",
              alignItems: "center",
              gap: 10,
              background: "var(--bg-input)",
              border: "1px solid var(--border-subtle)",
              borderRadius: 999,
              padding: "6px 6px 6px 8px",
              boxShadow: "0 10px 28px rgba(15, 23, 42, 0.06)",
            }}
          >
            <button
              type="button"
              onClick={() => {
                jarvisModeRef.current = true;
                setJarvisMode(true);
                if (!recording && !sending && !transcribing) {
                  void toggleRecording();
                }
              }}
              disabled={sending || transcribing}
              title="3D Voice Speak Mode"
              style={{
                width: 38,
                height: 38,
                borderRadius: "50%",
                border: "none",
                background: recording ? "rgba(239, 68, 68, 0.16)" : "rgba(99, 102, 241, 0.14)",
                color: recording ? "#ef4444" : "var(--accent)",
                cursor: "pointer",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                fontSize: 16,
                flexShrink: 0,
              }}
            >
              {recording ? "■" : transcribing ? "…" : "🎙"}
            </button>
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={sending || recording || transcribing}
              placeholder="Ask a question about your documents..."
              className="field-control"
              style={{ flex: 1, background: "transparent", border: "none", fontSize: 14, padding: "6px 4px" }}
            />
            <button
              type="button"
              onClick={() => setKbModalOpen(true)}
              title="Upload Knowledge Base PDF"
              style={{
                background: "transparent",
                border: "none",
                color: "var(--text-muted)",
                cursor: "pointer",
                fontSize: 17,
                padding: "4px 6px",
              }}
            >
              📎
            </button>
            <button
              type="submit"
              disabled={!input.trim() || sending || recording || transcribing}
              className="btn btn-primary"
              style={{
                borderRadius: 999,
                padding: "9px 18px",
                background: "linear-gradient(135deg, #3b5bfd, #4f46e5)",
              }}
            >
              Send ✈
            </button>
          </form>
        </div>
        </section>
      )}

      {kbModalOpen && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            zIndex: 60,
            background: "rgba(2, 6, 23, 0.55)",
            backdropFilter: "blur(6px)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            padding: 20,
          }}
          onClick={() => setKbModalOpen(false)}
        >
          <div className="glass-card" style={{ width: "100%", maxWidth: 460 }} onClick={(e) => e.stopPropagation()}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
              <h3 style={{ margin: 0, fontSize: 16, fontWeight: 700 }}>📖 Knowledge Base (pgvector)</h3>
              <button type="button" onClick={() => setKbModalOpen(false)} className="btn btn-ghost" style={{ padding: "5px 10px", fontSize: 12 }}>
                Close
              </button>
            </div>
            <div
              className={`dropzone${dragging ? " dragging" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".txt,.pdf"
                style={{ display: "none" }}
                onChange={(e) => {
                  const chosen = e.target.files?.[0];
                  if (chosen) {
                    setSelectedFile(chosen);
                    setUploadError(null);
                  }
                }}
              />
              {selectedFile ? (
                <div>
                  <div style={{ fontWeight: 600, fontSize: 13 }}>{selectedFile.name}</div>
                  <div style={{ color: "var(--text-secondary)", fontSize: 12, marginTop: 4 }}>
                    {(selectedFile.size / 1024).toFixed(1)} KB · Click to change
                  </div>
                </div>
              ) : (
                <div>
                  <div style={{ fontWeight: 500, fontSize: 13 }}>Drop .txt or .pdf here</div>
                  <div style={{ color: "var(--text-muted)", fontSize: 12, marginTop: 4 }}>or click to browse</div>
                </div>
              )}
            </div>
            <button type="button" onClick={handleUpload} disabled={!selectedFile || uploading} className="btn btn-primary" style={{ width: "100%", marginTop: 12 }}>
              {uploading ? "Indexing..." : "Upload & Index"}
            </button>
            {uploadResult && (
              <div style={styles.successBox}>
                Indexed <strong>{uploadResult.filename}</strong> ({uploadResult.chunks} chunks)
              </div>
            )}
            {uploadError && <div style={styles.errorBox}>{uploadError}</div>}
          </div>
        </div>
      )}

      {settingsModalOpen && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            zIndex: 60,
            background: "rgba(2, 6, 23, 0.55)",
            backdropFilter: "blur(6px)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            padding: 20,
          }}
          onClick={() => setSettingsModalOpen(false)}
        >
          <div className="glass-card" style={{ width: "100%", maxWidth: 440, display: "flex", flexDirection: "column", gap: 12 }} onClick={(e) => e.stopPropagation()}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <h3 style={{ margin: 0, fontSize: 16, fontWeight: 700 }}>⚙ Studio Settings</h3>
              <button type="button" onClick={() => setSettingsModalOpen(false)} className="btn btn-ghost" style={{ padding: "5px 10px", fontSize: 12 }}>
                Done
              </button>
            </div>
            <div style={styles.fieldGroup}>
              <span style={styles.fieldLabel}>Context Memory</span>
              <div className="segmented">
                <button type="button" className={`seg-btn${contextMode === "low" ? " active" : ""}`} onClick={() => setContextMode("low")}>
                  Low (Fast)
                </button>
                <button type="button" className={`seg-btn${contextMode === "high" ? " active" : ""}`} onClick={() => setContextMode("high")}>
                  High (Deep)
                </button>
              </div>
            </div>
            <label style={styles.fieldGroup}>
              <span style={styles.fieldLabel}>Agent Mode</span>
              <select value={selectedAgent} onChange={(e) => setSelectedAgent(e.target.value)} disabled={sending} className="field-control">
                {agents.length === 0 ? (
                  <option value="auto">Auto (Multi-Agent Router)</option>
                ) : (
                  agents.map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.label}
                    </option>
                  ))
                )}
              </select>
            </label>
            <label style={styles.fieldGroup}>
              <span style={styles.fieldLabel}>Voice (Indian / Tamil / Open-Source)</span>
              <select value={selectedVoice} onChange={(e) => setSelectedVoice(e.target.value)} className="field-control">
                {voices.length === 0 ? (
                  <option value="en-IN-NeerjaNeural">Indian English · Neerja (Female)</option>
                ) : (
                  voices.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label}
                    </option>
                  ))
                )}
              </select>
            </label>
          </div>
        </div>
      )}

      <AdminReportModal
        open={adminReportOpen}
        onClose={() => setAdminReportOpen(false)}
        onCountChange={(total) => setAppointmentCount(total)}
      />

      {jarvisMode && (
        <JarvisHud
          providerLabel={currentProvider?.label ?? selectedProvider}
          model={selectedModel}
          recording={recording}
          transcribing={transcribing}
          sending={sending}
          isSpeaking={speakingIdx !== null}
          ttsAnalyser={ttsAnalyser}
          stream={micStreamRef.current}
          messages={messages}
          error={chatError}
          onToggleRecord={() => void toggleRecording()}
          onStopSpeaking={() => {
            audioPlayerRef.current?.pause();
            setSpeakingIdx(null);
          }}
          onExit={() => {
            jarvisModeRef.current = false;
            setJarvisMode(false);
            stopVadMonitor();
            if (recording) mediaRecorderRef.current?.stop();
            audioPlayerRef.current?.pause();
            setSpeakingIdx(null);
          }}
        />
      )}
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  brandCard: {
    display: "flex",
    alignItems: "center",
    gap: 12,
  },
  brandIcon: {
    width: 38,
    height: 38,
    borderRadius: 11,
    background: "linear-gradient(135deg, #6366f1, #06b6d4)",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    fontSize: 18,
    fontWeight: 700,
    color: "#ffffff",
    flexShrink: 0,
  },
  brandTitle: {
    fontSize: 15,
    fontWeight: 700,
    color: "var(--text-primary)",
  },
  brandSub: {
    fontSize: 11.5,
    color: "var(--text-secondary)",
    marginTop: 2,
  },
  sectionLabel: {
    fontSize: 11,
    fontWeight: 700,
    textTransform: "uppercase",
    letterSpacing: "0.06em",
    color: "var(--text-secondary)",
    marginBottom: 10,
  },
  fieldGroup: {
    display: "flex",
    flexDirection: "column",
    gap: 5,
  },
  fieldLabel: {
    fontSize: 12,
    color: "var(--text-body)",
  },
  segmentedWrap: {
    display: "flex",
    gap: 6,
  },
  savedHeader: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 8,
  },
  convList: {
    display: "flex",
    flexDirection: "column",
    gap: 10,
    flex: 1,
    overflowY: "auto",
    paddingRight: 2,
  },
  groupLabel: {
    fontSize: 10.5,
    fontWeight: 700,
    textTransform: "uppercase",
    letterSpacing: "0.05em",
    color: "var(--text-muted)",
    paddingLeft: 4,
  },
  convItem: {
    display: "flex",
    alignItems: "center",
    background: "var(--bg-chip)",
    border: "1px solid var(--border-subtle)",
    borderRadius: 10,
    padding: "6px 8px",
    gap: 4,
  },
  convBtn: {
    flex: 1,
    minWidth: 0,
    background: "transparent",
    border: "none",
    textAlign: "left",
    cursor: "pointer",
    padding: 0,
    display: "flex",
    flexDirection: "column",
    gap: 2,
    fontFamily: "inherit",
  },
  convTitle: {
    fontSize: 12.5,
    fontWeight: 500,
    color: "var(--text-primary)",
    whiteSpace: "nowrap",
    overflow: "hidden",
    textOverflow: "ellipsis",
  },
  convMeta: {
    fontSize: 10.5,
    color: "var(--text-muted)",
  },
  convAction: {
    background: "transparent",
    border: "none",
    color: "var(--text-muted)",
    cursor: "pointer",
    fontSize: 13.5,
    lineHeight: 1,
    padding: "3px 4px",
  },
  topBar: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    padding: "14px 20px",
    borderBottom: "1px solid var(--border-subtle)",
    gap: 12,
    flexWrap: "wrap",
  },
  modelPill: {
    display: "inline-flex",
    alignItems: "center",
    gap: 8,
    background: "var(--bg-pill)",
    border: "1px solid var(--border-subtle)",
    borderRadius: 999,
    padding: "6px 14px",
    fontSize: 13,
  },
  liveDot: {
    width: 8,
    height: 8,
    borderRadius: "50%",
    background: "#22c55e",
    boxShadow: "0 0 8px rgba(34, 197, 94, 0.75)",
  },
  emptyState: {
    margin: "auto",
    textAlign: "center",
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    padding: 24,
  },
  emptyIcon: {
    width: 52,
    height: 52,
    borderRadius: 16,
    background: "linear-gradient(135deg, rgba(99,102,241,0.2), rgba(6,182,212,0.16))",
    border: "1px solid rgba(99, 102, 241, 0.35)",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    fontSize: 22,
    color: "var(--accent)",
  },
  aiAvatar: {
    width: 30,
    height: 30,
    borderRadius: 9,
    background: "linear-gradient(135deg, #6366f1, #06b6d4)",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    fontSize: 13,
    color: "#ffffff",
    flexShrink: 0,
    marginTop: 2,
  },
  bubble: {
    maxWidth: "78%",
    padding: "12px 16px",
    borderRadius: 14,
    fontSize: 14,
    lineHeight: 1.55,
  },
  userBubble: {
    background: "linear-gradient(135deg, #4f46e5, #6366f1)",
    color: "#ffffff",
    borderBottomRightRadius: 4,
  },
  assistantBubble: {
    background: "var(--bg-assistant)",
    border: "1px solid var(--border-subtle)",
    color: "var(--text-primary)",
    borderTopLeftRadius: 4,
  },
  actionRow: {
    marginTop: 8,
    display: "flex",
    gap: 8,
  },
  agentBadge: {
    display: "inline-block",
    fontSize: 10.5,
    fontWeight: 700,
    letterSpacing: "0.04em",
    color: "var(--accent)",
    background: "rgba(99, 102, 241, 0.12)",
    border: "1px solid rgba(99, 102, 241, 0.25)",
    borderRadius: 999,
    padding: "2px 8px",
    marginBottom: 6,
  },
  mailCard: {
    marginTop: 12,
    padding: 12,
    borderRadius: 12,
    background: "var(--bg-source)",
    border: "1px solid var(--border-subtle)",
    display: "flex",
    flexDirection: "column",
    gap: 8,
  },
  mailHeader: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    fontSize: 12.5,
    fontWeight: 700,
    color: "var(--text-primary)",
  },
  miniBtn: {
    background: "var(--bg-mini-btn)",
    color: "var(--text-body)",
    border: "1px solid var(--border-subtle)",
    borderRadius: 6,
    padding: "3px 9px",
    fontSize: 11.5,
    cursor: "pointer",
    fontFamily: "inherit",
  },
  sourcesDetails: {
    marginTop: 10,
    borderTop: "1px solid var(--border-subtle)",
    paddingTop: 8,
  },
  sourcesSummary: {
    cursor: "pointer",
    fontSize: 12,
    color: "var(--text-secondary)",
  },
  sourcesList: {
    marginTop: 8,
    display: "flex",
    flexDirection: "column",
    gap: 6,
  },
  sourceItem: {
    fontSize: 12,
    color: "var(--text-body)",
    background: "var(--bg-source)",
    border: "1px solid var(--border-subtle)",
    padding: "8px 10px",
    borderRadius: 8,
    whiteSpace: "pre-wrap",
  },
  composerWrap: {
    padding: "12px 20px 18px",
    borderTop: "1px solid var(--border-subtle)",
    background: "var(--bg-composer-bar)",
  },
  composerForm: {
    display: "flex",
    alignItems: "center",
    gap: 10,
    background: "var(--bg-composer)",
    border: "1px solid var(--border-subtle)",
    borderRadius: 14,
    padding: "6px 8px",
  },
  successBox: {
    marginTop: 10,
    padding: "9px 11px",
    borderRadius: 10,
    background: "var(--success-bg)",
    border: "1px solid var(--success-border)",
    color: "var(--success-text)",
    fontSize: 12.5,
  },
  errorBox: {
    marginTop: 10,
    padding: "9px 11px",
    borderRadius: 10,
    background: "var(--error-bg)",
    border: "1px solid var(--error-border)",
    color: "var(--error-text)",
    fontSize: 12.5,
  },
};
