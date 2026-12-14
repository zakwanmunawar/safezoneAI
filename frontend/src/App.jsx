import React, { useState, useEffect, useRef } from 'react';
import {
  ShieldAlert,
  ArrowRight,
  ChevronLeft,
  Upload,
  Video,
  Volume2,
  VolumeX,
  Play,
  Pause,
  AlertTriangle,
  Database,
  Trash2
} from 'lucide-react';
import bgImage from './assets/cws_3.jpg';
import heroVideo from './assets/Electrical engineers.mp4';

const API_BASE = 'http://127.0.0.1:8000';
const WS_URL = 'ws://127.0.0.1:8000/ws/video';

export default function App() {
  const [currentPage, setCurrentPage] = useState('landing');
  const [mode, setMode] = useState('upload'); // 'upload' | 'webcam'
  const [wsConnected, setWsConnected] = useState(false);
  const [isTracking, setIsTracking] = useState(false);
  const [audioEnabled, setAudioEnabled] = useState(true);
  const [videoSrc, setVideoSrc] = useState(null);
  const [processedFrame, setProcessedFrame] = useState(null);

  const [metrics, setMetrics] = useState({
    violations_count: 0,
    danger_zone_breaches: 0,
    has_alert: false,
    latency_ms: 0,
    luma: 0
  });
  const [incidents, setIncidents] = useState([]);
  const [runtimeConfig, setRuntimeConfig] = useState({
    low_light_clahe: true,
    pose_fall_detection: true,
    blur_gate: true
  });
  const [configBusy, setConfigBusy] = useState(false);

  const wsRef = useRef(null);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const fileInputRef = useRef(null);
  const isBusyRef = useRef(false);
  const audioCtxRef = useRef(null);

  // Trigger short alert tone via Web Audio API
  const playAlertBeep = () => {
    if (!audioEnabled) return;
    try {
      if (!audioCtxRef.current) {
        audioCtxRef.current = new (window.AudioContext || window.webkitAudioContext)();
      }
      const ctx = audioCtxRef.current;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(880, ctx.currentTime);
      gain.gain.setValueAtTime(0.08, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.18);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.18);
    } catch {
      // Ignore browser autoplay audio restrictions until user interaction
    }
  };

  // Fetch SQLite incidents from FastAPI
  const fetchIncidents = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/incidents?limit=20`);
      if (res.ok) {
        const data = await res.json();
        setIncidents(data);
      }
    } catch (err) {
      console.error('Failed to fetch incidents:', err);
    }
  };

  const clearIncidents = async () => {
    try {
      await fetch(`${API_BASE}/api/incidents`, { method: 'DELETE' });
      setIncidents([]);
      setMetrics({ violations_count: 0, danger_zone_breaches: 0, has_alert: false, latency_ms: 0, luma: 0 });
    } catch (err) {
      console.error('Failed to clear incidents:', err);
    }
  };

  const fetchRuntimeConfig = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/config`);
      if (!res.ok) return;
      const data = await res.json();
      setRuntimeConfig({
        low_light_clahe: Boolean(data.low_light_clahe),
        pose_fall_detection: Boolean(data.pose_fall_detection),
        blur_gate: Boolean(data.blur_gate)
      });
    } catch (err) {
      console.error('Failed to load runtime config:', err);
    }
  };

  const setRuntimeConfigValue = async (key, value) => {
    if (configBusy) return;
    const next = { ...runtimeConfig, [key]: value };
    setRuntimeConfig(next);
    setConfigBusy(true);
    try {
      const res = await fetch(`${API_BASE}/api/config`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(next)
      });
      if (!res.ok) {
        throw new Error('Config update failed');
      }
      const saved = await res.json();
      setRuntimeConfig({
        low_light_clahe: Boolean(saved.low_light_clahe),
        pose_fall_detection: Boolean(saved.pose_fall_detection),
        blur_gate: Boolean(saved.blur_gate)
      });
    } catch (err) {
      console.error('Failed to update runtime config:', err);
      fetchRuntimeConfig();
    } finally {
      setConfigBusy(false);
    }
  };

  // Poll SQLite database while on the monitor screen
  useEffect(() => {
    if (currentPage !== 'monitor') return;
    fetchIncidents();
    fetchRuntimeConfig();
    const poll = setInterval(fetchIncidents, 2500);
    const cfgPoll = setInterval(fetchRuntimeConfig, 6000);
    return () => {
      clearInterval(poll);
      clearInterval(cfgPoll);
    };
  }, [currentPage]);

  // Manage WebSocket connection when entering/leaving monitor page
  useEffect(() => {
    if (currentPage !== 'monitor') return;

    const ws = new WebSocket(WS_URL);
    ws.binaryType = 'blob';
    wsRef.current = ws;

    ws.onopen = () => {
      setWsConnected(true);
      isBusyRef.current = false;
    };

    ws.onclose = () => {
      setWsConnected(false);
      isBusyRef.current = false;
    };

    ws.onerror = () => {
      setWsConnected(false);
      isBusyRef.current = false;
    };

    ws.onmessage = (event) => {
      if (typeof event.data === 'string') {
        try {
          const parsed = JSON.parse(event.data);
          setMetrics({
            violations_count: parsed.violations_count ?? 0,
            danger_zone_breaches: parsed.danger_zone_breaches ?? 0,
            has_alert: Boolean(parsed.has_alert),
            latency_ms: Number(parsed.latency_ms ?? 0),
            luma: Number(parsed.luma ?? 0)
          });
          if (parsed.has_alert) {
            playAlertBeep();
            fetchIncidents();
          }
        } catch (e) {
          console.error('Telemetry parse error:', e);
        }
      } else if (event.data instanceof Blob) {
        const url = URL.createObjectURL(event.data);
        setProcessedFrame((prev) => {
          if (prev) URL.revokeObjectURL(prev);
          return url;
        });
        isBusyRef.current = false;
      }
    };

    return () => {
      ws.close();
      wsRef.current = null;
    };
  }, [currentPage]);

  // Handle Webcam stream setup/teardown
  useEffect(() => {
    let stream = null;
    const setupSource = async () => {
      setIsTracking(false);
      setProcessedFrame(null);
      isBusyRef.current = false;

      if (mode === 'webcam' && currentPage === 'monitor') {
        try {
          stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 360 } });
          if (videoRef.current) {
            videoRef.current.srcObject = stream;
            await videoRef.current.play();
            setIsTracking(true);
          }
        } catch (err) {
          console.error('Webcam access error:', err);
        }
      } else if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
    };

    setupSource();
    return () => {
      if (stream) stream.getTracks().forEach((t) => t.stop());
    };
  }, [mode, currentPage]);

  // Frame capture & WebSocket streaming loop with backpressure lock
  useEffect(() => {
    if (!isTracking || currentPage !== 'monitor') return;

    const interval = setInterval(() => {
      const ws = wsRef.current;
      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (!ws || ws.readyState !== WebSocket.OPEN || !video || !canvas || isBusyRef.current) return;
      if (video.paused || video.ended || video.readyState < 2) return;

      const ctx = canvas.getContext('2d');
      canvas.width = 640;
      canvas.height = 360;
      ctx.drawImage(video, 0, 0, 640, 360);

      isBusyRef.current = true;
      canvas.toBlob(
        (blob) => {
          if (blob && ws.readyState === WebSocket.OPEN) {
            ws.send(blob);
          } else {
            isBusyRef.current = false;
          }
        },
        'image/jpeg',
        0.75
      );
    }, 40);

    return () => clearInterval(interval);
  }, [isTracking, currentPage]);

  const handleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (videoSrc) URL.revokeObjectURL(videoSrc);
    const url = URL.createObjectURL(file);
    setVideoSrc(url);
    setProcessedFrame(null);
    setIsTracking(false);
    isBusyRef.current = false;
  };

  const toggleTracking = async () => {
    const video = videoRef.current;
    if (!video) return;

    if (isTracking) {
      video.pause();
      setIsTracking(false);
    } else {
      try {
        await video.play();
        setIsTracking(true);
      } catch (err) {
        console.error('Playback error:', err);
      }
    }
  };

  const clearFile = () => {
    if (videoRef.current) {
      videoRef.current.pause();
    }
    if (videoSrc) URL.revokeObjectURL(videoSrc);
    setVideoSrc(null);
    setProcessedFrame(null);
    setIsTracking(false);
    isBusyRef.current = false;
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  return (
    <div className="min-h-screen bg-[#0a0f1c] text-slate-100 font-sans selection:bg-amber-500 selection:text-slate-950">
      {/* 1. LANDING PAGE - FULL-BRIGHTNESS HERO VIDEO */}
      {currentPage === 'landing' && (
        <div className="relative min-h-screen flex flex-col justify-between overflow-hidden">
          <video
            src={heroVideo}
            poster={bgImage}
            autoPlay
            loop
            muted
            playsInline
            className="absolute inset-0 w-full h-full object-cover object-center pointer-events-none"
          />

          <nav className="relative z-10 flex justify-between items-center px-8 py-6 max-w-7xl w-full mx-auto">
            <div className="flex items-center gap-3">
              <div className="p-2 border border-amber-500/40 rounded-xl text-amber-500 bg-slate-950/50 backdrop-blur-sm">
                <ShieldAlert size={26} />
              </div>
              <span className="text-xl font-bold tracking-wider drop-shadow-[0_2px_8px_rgba(0,0,0,0.8)]">
                SAFEZONE <span className="text-amber-500">AI</span>
              </span>
            </div>

            <button
              onClick={() => setCurrentPage('monitor')}
              className="flex items-center gap-2 bg-amber-500 hover:bg-amber-400 text-slate-950 font-semibold px-5 py-2.5 rounded-full transition shadow-lg"
            >
              Launch Platform <ArrowRight size={18} />
            </button>
          </nav>

          <main className="relative z-10 flex flex-col items-center text-center px-6 my-auto">
            <h1 className="text-5xl md:text-6xl font-extrabold tracking-tight max-w-4xl leading-tight drop-shadow-[0_4px_18px_rgba(0,0,0,0.9)]">
              Real-Time Vision Safety <br /> &amp; Hazard Detection
            </h1>
            <p className="mt-4 text-lg text-slate-100 max-w-xl drop-shadow-[0_2px_12px_rgba(0,0,0,0.95)]">
              Autonomous compliance powered by YOLOv8, ONNX Runtime, and ByteTrack.
            </p>
          </main>

          <footer className="relative z-10 text-center py-6 text-xs text-slate-200 drop-shadow-[0_2px_8px_rgba(0,0,0,0.9)]">
            SafeZone AI • Industrial Edge Vision &amp; Geofencing Telemetry
          </footer>
        </div>
      )}

      {/* 2. MONITOR DASHBOARD */}
      {currentPage === 'monitor' && (
        <div className="min-h-screen flex flex-col">
          {/* Top Header */}
          <header className="flex flex-wrap items-center justify-between gap-4 px-6 py-4 border-b border-slate-800/80 bg-[#0d1425]">
            <div className="flex items-center gap-4">
              <button
                onClick={() => {
                  setIsTracking(false);
                  setCurrentPage('landing');
                }}
                className="p-2 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-300 transition"
                title="Back to Home"
              >
                <ChevronLeft size={20} />
              </button>
              <div>
                <h1 className="text-lg font-bold tracking-tight">SafeZone AI Monitor</h1>
                <p className="text-xs font-mono text-slate-400">
                  Backend:{' '}
                  <span className={wsConnected ? 'text-emerald-400' : 'text-red-400'}>
                    • {wsConnected ? 'CONNECTED (Port 8000)' : 'DISCONNECTED'}
                  </span>
                </p>
              </div>
            </div>

            <div className="flex items-center gap-3">
              <button
                onClick={() => setAudioEnabled((prev) => !prev)}
                className="p-2.5 rounded-xl bg-slate-800/90 hover:bg-slate-700 text-amber-400 border border-slate-700 transition"
                title={audioEnabled ? 'Mute Alert Tone' : 'Unmute Alert Tone'}
              >
                {audioEnabled ? <Volume2 size={18} /> : <VolumeX size={18} />}
              </button>

              <div className="flex rounded-xl bg-slate-900 p-1 border border-slate-800">
                <button
                  onClick={() => setMode('upload')}
                  className={`px-4 py-1.5 rounded-lg text-sm font-semibold transition ${
                    mode === 'upload'
                      ? 'bg-amber-500 text-slate-950'
                      : 'text-slate-300 hover:text-white'
                  }`}
                >
                  Video Upload
                </button>
                <button
                  onClick={() => setMode('webcam')}
                  className={`px-4 py-1.5 rounded-lg text-sm font-semibold transition ${
                    mode === 'webcam'
                      ? 'bg-amber-500 text-slate-950'
                      : 'text-slate-300 hover:text-white'
                  }`}
                >
                  Webcam Live
                </button>
              </div>
            </div>
          </header>

          {/* Main Workspace Grid */}
          <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-6 p-6 max-w-[1600px] w-full mx-auto">
            {/* Left Video Stage (8 Cols) */}
            <div className="lg:col-span-8 flex flex-col justify-between rounded-2xl bg-[#0d1425] border border-slate-800/90 p-5 shadow-xl">
              <div className="flex items-center justify-between mb-4">
                <div className="flex items-center gap-2 text-xs font-mono text-slate-400">
                  {mode === 'upload' ? <Upload size={15} className="text-amber-400" /> : <Video size={15} className="text-amber-400" />}
                  <span>
                    {mode === 'upload'
                      ? 'Video File Inspection & ByteTrack'
                      : 'Live Camera Feed & ByteTrack'}
                  </span>
                </div>

                {metrics.has_alert && (
                  <span className="flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-red-500/20 text-red-400 border border-red-500/40 animate-pulse">
                    <AlertTriangle size={13} /> BREACH
                  </span>
                )}
              </div>

              {/* Video Viewport */}
              <div className="relative aspect-video w-full rounded-xl overflow-hidden bg-slate-950 border border-slate-800 flex items-center justify-center">
                {/* Hidden source video & capture canvas */}
                <video
                  ref={videoRef}
                  src={mode === 'upload' ? videoSrc || undefined : undefined}
                  loop
                  muted
                  playsInline
                  className={processedFrame ? 'hidden' : 'w-full h-full object-contain'}
                />
                <canvas ref={canvasRef} className="hidden" />

                {/* Annotated Stream Frame from Backend */}
                {processedFrame && (
                  <img
                    src={processedFrame}
                    alt="Processed Safety Stream"
                    className="w-full h-full object-contain"
                  />
                )}

                {/* Upload Dropzone Placeholder */}
                {mode === 'upload' && !videoSrc && (
                  <div
                    onClick={() => fileInputRef.current?.click()}
                    className="absolute inset-0 flex flex-col items-center justify-center cursor-pointer hover:bg-slate-900/60 transition p-6 text-center"
                  >
                    <div className="p-4 rounded-2xl bg-slate-900 border border-slate-700 text-amber-400 mb-3">
                      <Upload size={28} />
                    </div>
                    <p className="text-sm font-semibold text-slate-200">
                      Click to upload factory or site footage (.mp4, .avi, .mov)
                    </p>
                    <p className="text-xs text-slate-500 mt-1">
                      Streams frames via WebSocket to ONNX Runtime + ByteTrack
                    </p>
                  </div>
                )}

                <input
                  ref={fileInputRef}
                  type="file"
                  accept="video/*"
                  onChange={handleFileUpload}
                  className="hidden"
                />
              </div>

              {/* Bottom Controls */}
              <div className="flex items-center gap-3 mt-4">
                {mode === 'upload' && (
                  <button
                    onClick={clearFile}
                    disabled={!videoSrc}
                    className="px-4 py-3 rounded-xl bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-sm font-semibold text-slate-200 transition"
                  >
                    Clear File
                  </button>
                )}

                <button
                  onClick={toggleTracking}
                  disabled={mode === 'upload' && !videoSrc}
                  className="flex-1 flex items-center justify-center gap-2 py-3 rounded-xl bg-amber-500 hover:bg-amber-400 disabled:opacity-40 text-slate-950 font-bold text-sm transition shadow-lg"
                >
                  {isTracking ? (
                    <>
                      <Pause size={17} /> Pause Tracker
                    </>
                  ) : (
                    <>
                      <Play size={17} /> Engage Tracker
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* Right Telemetry & SQLite Database Sidebar (4 Cols) */}
            <div className="lg:col-span-4 flex flex-col justify-between rounded-2xl bg-[#0d1425] border border-slate-800/90 p-5 shadow-xl">
              <div>
                <h2 className="text-base font-bold tracking-tight mb-4">Telemetry Logs</h2>

                {/* Live Counters */}
                <div className="space-y-3">
                  <div className="flex items-center justify-between px-4 py-3.5 rounded-xl bg-[#0a0f1c] border border-slate-800">
                    <span className="text-xs font-medium text-slate-400">PPE Violations</span>
                    <span className="text-base font-bold font-mono text-amber-400">
                      {metrics.violations_count}
                    </span>
                  </div>

                  <div className="flex items-center justify-between px-4 py-3.5 rounded-xl bg-[#0a0f1c] border border-slate-800">
                    <span className="text-xs font-medium text-slate-400">Hazard Breaches</span>
                    <span className="text-base font-bold font-mono text-red-400">
                      {metrics.danger_zone_breaches}
                    </span>
                  </div>

                  <div className="flex items-center justify-between px-4 py-3.5 rounded-xl bg-[#0a0f1c] border border-slate-800">
                    <span className="text-xs font-medium text-slate-400">Pipeline Latency</span>
                    <span className="text-base font-bold font-mono text-cyan-300">
                      {metrics.latency_ms.toFixed(1)} ms
                    </span>
                  </div>

                  <div className="flex items-center justify-between px-4 py-3.5 rounded-xl bg-[#0a0f1c] border border-slate-800">
                    <span className="text-xs font-medium text-slate-400">Frame Luma</span>
                    <span className="text-base font-bold font-mono text-emerald-300">
                      {metrics.luma.toFixed(1)}
                    </span>
                  </div>
                </div>

                {/* Runtime Processing Switches */}
                <div className="mt-5 pt-4 border-t border-slate-800/80">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
                    Processing Toggles
                  </h3>

                  <div className="space-y-2.5">
                    <button
                      onClick={() => setRuntimeConfigValue('low_light_clahe', !runtimeConfig.low_light_clahe)}
                      disabled={configBusy}
                      className="w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl bg-[#0a0f1c] border border-slate-800 hover:border-amber-500/40 disabled:opacity-60 transition"
                    >
                      <span className="text-xs text-slate-300">Low-Light CLAHE</span>
                      <span className={`text-[11px] font-bold px-2.5 py-1 rounded-full ${runtimeConfig.low_light_clahe ? 'bg-emerald-500/20 text-emerald-300' : 'bg-slate-800 text-slate-400'}`}>
                        {runtimeConfig.low_light_clahe ? 'ON' : 'OFF'}
                      </span>
                    </button>

                    <button
                      onClick={() => setRuntimeConfigValue('pose_fall_detection', !runtimeConfig.pose_fall_detection)}
                      disabled={configBusy}
                      className="w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl bg-[#0a0f1c] border border-slate-800 hover:border-amber-500/40 disabled:opacity-60 transition"
                    >
                      <span className="text-xs text-slate-300">YOLO26-Pose Gating</span>
                      <span className={`text-[11px] font-bold px-2.5 py-1 rounded-full ${runtimeConfig.pose_fall_detection ? 'bg-emerald-500/20 text-emerald-300' : 'bg-slate-800 text-slate-400'}`}>
                        {runtimeConfig.pose_fall_detection ? 'ON' : 'OFF'}
                      </span>
                    </button>

                    <button
                      onClick={() => setRuntimeConfigValue('blur_gate', !runtimeConfig.blur_gate)}
                      disabled={configBusy}
                      className="w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl bg-[#0a0f1c] border border-slate-800 hover:border-amber-500/40 disabled:opacity-60 transition"
                    >
                      <span className="text-xs text-slate-300">Blur Gate</span>
                      <span className={`text-[11px] font-bold px-2.5 py-1 rounded-full ${runtimeConfig.blur_gate ? 'bg-emerald-500/20 text-emerald-300' : 'bg-slate-800 text-slate-400'}`}>
                        {runtimeConfig.blur_gate ? 'ON' : 'OFF'}
                      </span>
                    </button>
                  </div>
                </div>

                {/* Live SQLite Database Audit Log */}
                <div className="mt-5 pt-4 border-t border-slate-800/80">
                  <div className="flex items-center justify-between mb-3">
                    <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
                      <Database size={13} className="text-amber-400" />
                      <span>Incident Database ({incidents.length})</span>
                    </div>

                    {incidents.length > 0 && (
                      <button
                        onClick={clearIncidents}
                        className="flex items-center gap-1 text-[11px] px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-red-500/20 text-slate-300 hover:text-red-400 border border-slate-700 transition"
                      >
                        <Trash2 size={11} /> Clear
                      </button>
                    )}
                  </div>

                  <div className="space-y-2.5 max-h-[340px] overflow-y-auto pr-1">
                    {incidents.length === 0 ? (
                      <div className="rounded-xl bg-[#0a0f1c] border border-dashed border-slate-800 py-8 px-4 text-center">
                        <p className="text-xs text-slate-500">
                          No incidents logged in <span className="font-mono text-slate-400">safety_incidents.db</span> yet.
                        </p>
                      </div>
                    ) : (
                      incidents.map((item) => (
                        <div
                          key={item.id}
                          className="flex items-center gap-3 p-2.5 rounded-xl bg-[#0a0f1c] border border-slate-800/90 hover:border-red-500/40 transition"
                        >
                          <img
                            src={`${API_BASE}/${item.snapshot_path}`}
                            alt={item.violation_type}
                            className="w-12 h-12 rounded-lg object-cover border border-slate-700 shrink-0 bg-slate-900"
                            onError={(e) => {
                              e.currentTarget.style.display = 'none';
                            }}
                          />
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center justify-between gap-1.5">
                              <span className="text-xs font-semibold text-red-400 truncate">
                                {item.violation_type}
                              </span>
                              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-800 text-amber-400 shrink-0">
                                ID:{item.track_id}
                              </span>
                            </div>
                            <div className="flex items-center justify-between mt-1 text-[11px] text-slate-400">
                              <span>{(item.confidence * 100).toFixed(0)}% conf</span>
                              <span className="font-mono text-[10px] text-slate-500">
                                {item.timestamp?.split(' ')[1] || item.timestamp}
                              </span>
                            </div>
                          </div>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              </div>

              <div className="pt-4 mt-4 border-t border-slate-800/60 text-right">
                <span className="text-[11px] text-slate-500">
                  SafeZone AI • Dynamic Geofencing Active
                </span>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}