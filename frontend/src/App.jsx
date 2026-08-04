import React, { useState, useEffect, useRef, useMemo } from 'react';
import { 
  ShieldAlert, Upload, ArrowRight, HardHat, AlertTriangle, 
  FileVideo, ChevronLeft, Camera, Volume2, VolumeX, Pause, Play
} from 'lucide-react';
import bgImage from './assets/cws_3.jpg'; // <-- FOOLPROOF IMAGE IMPORT

export default function App() {
  const [currentPage, setCurrentPage] = useState('landing');
  const [activeMode, setActiveMode] = useState('upload');
  const [selectedFile, setSelectedFile] = useState(null);
  const [videoUrl, setVideoUrl] = useState('');
  const [isProcessing, setIsProcessing] = useState(false);
  const [soundEnabled, setSoundEnabled] = useState(true);
  
  const [wsConnected, setWsConnected] = useState(false);
  const [metrics, setMetrics] = useState({
    violations_count: 0,
    danger_zone_breaches: 0,
    has_alert: false,
    snapshot: null
  });

  const canvasRef = useRef(null);
  const uploadVideoRef = useRef(null);
  const liveVideoRef = useRef(null);
  const wsRef = useRef(null);
  const audioCtxRef = useRef(null);
  const isBusyRef = useRef(false);

  useEffect(() => {
    if (selectedFile) {
      const url = URL.createObjectURL(selectedFile);
      setVideoUrl(url);
      return () => URL.revokeObjectURL(url);
    } else {
      setVideoUrl('');
    }
  }, [selectedFile]);

  const triggerAlarm = () => {
    if (!soundEnabled) return;
    try {
      if (!audioCtxRef.current) {
        audioCtxRef.current = new (window.AudioContext || window.webkitAudioContext)();
      }
      const ctx = audioCtxRef.current;
      if (ctx.state === 'suspended') ctx.resume();
      
      const playBeep = (startTime) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'square';
        osc.frequency.setValueAtTime(750, startTime);
        gain.gain.setValueAtTime(0, startTime);
        gain.gain.linearRampToValueAtTime(0.15, startTime + 0.02);
        gain.gain.setValueAtTime(0.15, startTime + 0.15);
        gain.gain.linearRampToValueAtTime(0, startTime + 0.2);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(startTime);
        osc.stop(startTime + 0.2);
      };

      const now = ctx.currentTime;
      playBeep(now);
      playBeep(now + 0.25);
      playBeep(now + 0.5);

    } catch (e) {
      console.error("Audio playback error:", e);
    }
  };

  useEffect(() => {
    if (metrics.has_alert || metrics.danger_zone_breaches > 0) {
      triggerAlarm();
    }
  }, [metrics.danger_zone_breaches, metrics.has_alert]);

  useEffect(() => {
    if (currentPage === 'dashboard') {
      const ws = new WebSocket('ws://localhost:8000/ws/video');
      ws.binaryType = 'arraybuffer';
      wsRef.current = ws;

      ws.onopen = () => setWsConnected(true);

      ws.onmessage = (event) => {
        isBusyRef.current = false; 

        if (typeof event.data === 'string') {
          try {
            setMetrics(JSON.parse(event.data));
          } catch (e) {
            console.error("JSON parse error:", e);
          }
        } 
        else if (event.data instanceof ArrayBuffer) {
          const blob = new Blob([event.data], { type: 'image/jpeg' });
          const url = URL.createObjectURL(blob);
          const img = new Image();
          img.onload = () => {
            const canvas = canvasRef.current;
            if (canvas) {
              canvas.width = 640;
              canvas.height = 360;
              const ctx = canvas.getContext('2d');
              ctx.drawImage(img, 0, 0, 640, 360);
            }
            URL.revokeObjectURL(url);
          };
          img.src = url;
        }
      };

      ws.onclose = () => setWsConnected(false);
      return () => ws.close();
    }
  }, [currentPage]);

  useEffect(() => {
    if (activeMode === 'live' && isProcessing) {
      navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 360 } })
        .then((stream) => {
          if (liveVideoRef.current) {
            liveVideoRef.current.srcObject = stream;
            liveVideoRef.current.play();
          }
        })
        .catch(err => console.error("Webcam access denied:", err));
    } else {
      if (liveVideoRef.current && liveVideoRef.current.srcObject) {
        liveVideoRef.current.srcObject.getTracks().forEach(track => track.stop());
        liveVideoRef.current.srcObject = null;
      }
    }
  }, [activeMode, isProcessing]);

  useEffect(() => {
    let frameInterval;

    if (isProcessing) {
      const tempCanvas = document.createElement('canvas');
      tempCanvas.width = 640;
      tempCanvas.height = 360;
      const tempCtx = tempCanvas.getContext('2d');

      frameInterval = setInterval(() => {
        let sourceVideo = null;

        if (activeMode === 'upload' && uploadVideoRef.current) {
          sourceVideo = uploadVideoRef.current;
          
          if (sourceVideo.ended) {
            clearInterval(frameInterval);
            setIsProcessing(false);
            return;
          }
          if (sourceVideo.paused) {
            return;
          }
          
        } else if (activeMode === 'live' && liveVideoRef.current) {
          sourceVideo = liveVideoRef.current;
        }

        if (sourceVideo && sourceVideo.readyState >= 2 && sourceVideo.videoWidth > 0 && wsRef.current?.readyState === WebSocket.OPEN && !isBusyRef.current) {
          isBusyRef.current = true; 

          tempCtx.drawImage(sourceVideo, 0, 0, 640, 360);
          tempCanvas.toBlob((blob) => {
            if (blob && wsRef.current?.readyState === WebSocket.OPEN) {
              wsRef.current.send(blob);
            } else {
              isBusyRef.current = false;
            }
          }, 'image/jpeg', 0.6);
        }
      }, 50); 
    }

    return () => {
      if (frameInterval) clearInterval(frameInterval);
    };
  }, [isProcessing, activeMode]);

  return (
    <div className="min-h-screen bg-[#0a0f1c] text-slate-100 font-sans selection:bg-amber-500 selection:text-black overflow-hidden relative">
      
      {/* 1. LANDING PAGE - WITH BACKGROUND IMAGE */}
      {currentPage === 'landing' && (
        <div className="relative min-h-screen flex flex-col justify-between">
          
          {/* BACKGROUND IMAGE LAYER USING IMPORTED FILE */}
          <div 
            className="absolute inset-0 bg-cover bg-center bg-no-repeat opacity-40 scale-105"
            style={{ backgroundImage: `url(${bgImage})` }}
          />
          <div className="absolute inset-0 bg-gradient-to-t from-[#0a0f1c] via-[#0a0f1c]/80 to-amber-950/30" />

          <nav className="relative z-10 flex justify-between items-center px-8 py-6 max-w-7xl mx-auto w-full">
            <div className="flex items-center gap-3">
              <div className="p-2 border border-amber-500/40 rounded-xl text-amber-500">
                <ShieldAlert size={26} />
              </div>
              <span className="text-xl font-bold tracking-wider text-white">SAFEZONE <span className="text-amber-500">AI</span></span>
            </div>
            <button 
              onClick={() => setCurrentPage('dashboard')}
              className="px-6 py-2.5 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-sm transition flex items-center gap-2"
            >
              Launch Platform <ArrowRight size={16} />
            </button>
          </nav>
          <main className="relative z-10 max-w-4xl mx-auto px-6 text-center my-auto py-16">
            <h1 className="text-5xl md:text-7xl font-extrabold text-white mb-6 leading-tight">Real-Time Vision Safety <br/> & Hazard Detection</h1>
            <p className="text-slate-300 text-lg md:text-xl max-w-2xl mx-auto font-light">Autonomous compliance powered by YOLOv8 and ByteTrack.</p>
          </main>
          <footer className="relative z-10 py-6" />
        </div>
      )}

      {/* 2. DASHBOARD */}
      {currentPage === 'dashboard' && (
        <div className="min-h-screen flex flex-col p-6 max-w-7xl mx-auto relative z-10">
          <header className="flex justify-between items-center pb-6 border-b border-slate-800/50">
            <div className="flex items-center gap-4">
              <button 
                onClick={() => { setCurrentPage('landing'); setIsProcessing(false); }} 
                className="p-2 bg-slate-900 border border-slate-800 rounded-xl text-slate-400 hover:text-white"
              >
                <ChevronLeft size={20} />
              </button>
              <div>
                <h1 className="text-xl font-bold text-white">SafeZone AI Monitor</h1>
                <p className="text-xs font-mono">
                  Backend: {wsConnected ? <span className="text-emerald-400">● CONNECTED (Port 8000)</span> : <span className="text-rose-500">● DISCONNECTED</span>}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-3">
              <button 
                onClick={() => setSoundEnabled(!soundEnabled)} 
                className={`p-2 rounded-xl border ${soundEnabled ? 'bg-amber-500/10 border-amber-500/30 text-amber-500' : 'bg-slate-900 border-slate-800 text-slate-500'}`}
              >
                {soundEnabled ? <Volume2 size={18} /> : <VolumeX size={18} />}
              </button>
              <div className="flex bg-slate-900 border border-slate-800 p-1 rounded-xl">
                <button 
                  onClick={() => { setActiveMode('upload'); setIsProcessing(false); }} 
                  className={`px-4 py-1.5 text-xs font-bold rounded-lg ${activeMode === 'upload' ? 'bg-amber-500 text-slate-950' : 'text-slate-400 hover:text-white'}`}
                >
                  Video Upload
                </button>
                <button 
                  onClick={() => { setActiveMode('live'); setIsProcessing(false); }} 
                  className={`px-4 py-1.5 text-xs font-bold rounded-lg ${activeMode === 'live' ? 'bg-amber-500 text-slate-950' : 'text-slate-400 hover:text-white'}`}
                >
                  Webcam Live
                </button>
              </div>
            </div>
          </header>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 my-6">
            
            {/* LEFT: VISION RENDERER */}
            <div className="lg:col-span-2 bg-slate-900/80 border border-slate-800/80 rounded-3xl p-6 flex flex-col justify-between">
              <div className="flex justify-between items-center mb-4">
                <span className="text-xs font-mono text-slate-400 flex items-center gap-2">
                  {activeMode === 'live' ? <Camera size={16} className="text-amber-500" /> : <Upload size={16} className="text-amber-500" />}
                  {activeMode === 'live' ? "Live Webcam Feed & ByteTrack" : "Video File Inspection & ByteTrack"}
                </span>
                {(metrics.has_alert || metrics.danger_zone_breaches > 0) && (
                  <span className="px-3 py-1 bg-rose-500/20 border border-rose-500/40 text-rose-400 text-xs font-bold rounded-full animate-pulse flex items-center gap-1.5">
                    <AlertTriangle size={14} /> BREACH
                  </span>
                )}
              </div>

              {activeMode === 'upload' && !selectedFile ? (
                <label className="border-2 border-dashed border-slate-700 hover:border-amber-500/50 rounded-2xl p-16 flex flex-col items-center justify-center cursor-pointer my-auto transition bg-slate-950/50">
                  <div className="w-16 h-16 rounded-2xl bg-amber-500/10 border border-amber-500/20 flex items-center justify-center text-amber-500 mb-4"><FileVideo size={32} /></div>
                  <p className="text-white font-semibold mb-1 text-sm">Select Video File</p>
                  <input type="file" accept="video/*" onChange={(e) => { if (e.target.files[0]) setSelectedFile(e.target.files[0]); }} className="hidden" />
                </label>
              ) : (
                <>
                  <div className="relative w-full aspect-video bg-black rounded-2xl overflow-hidden border border-slate-800 shadow-2xl flex items-center justify-center">
                    
                    {/* VISIBLE RAW VIDEO LAYER */}
                    {activeMode === 'upload' && videoUrl && (
                      <video 
                        ref={uploadVideoRef}
                        src={videoUrl} 
                        className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                        style={{ zIndex: 1, opacity: 0.01 }}
                        crossOrigin="anonymous"
                        playsInline muted loop
                      />
                    )}

                    {activeMode === 'live' && (
                      <video 
                        ref={liveVideoRef}
                        className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                        style={{ zIndex: 1, opacity: 0.01 }}
                        playsInline muted
                      />
                    )}

                    {/* OVERLAY CANVAS LAYER */}
                    <canvas ref={canvasRef} className="absolute inset-0 w-full h-full object-contain z-10" />
                  </div>

                  <div className="mt-4 flex gap-4">
                    {activeMode === 'upload' && (
                      <button onClick={() => { setSelectedFile(null); setIsProcessing(false); }} className="px-6 py-3 text-sm font-bold text-slate-400 bg-slate-950 border border-slate-800 rounded-xl hover:text-white transition">
                        Clear File
                      </button>
                    )}
                    <button 
                      onClick={() => {
                        if (isProcessing) {
                          if (activeMode === 'upload') uploadVideoRef.current?.pause();
                          setIsProcessing(false);
                        } else {
                          if (activeMode === 'upload') uploadVideoRef.current?.play();
                          setIsProcessing(true);
                        }
                      }}
                      className="flex-1 py-3 bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-sm rounded-xl transition flex items-center justify-center gap-2 shadow-lg shadow-amber-500/10"
                    >
                      {isProcessing ? <Pause size={18} /> : <Play size={18} />}
                      {isProcessing ? 'Pause Tracker' : 'Engage Tracker'}
                    </button>
                  </div>
                </>
              )}
            </div>

            {/* RIGHT: LOGS */}
            <div className="bg-slate-900/80 border border-slate-800/80 rounded-3xl p-6 flex flex-col justify-between">
              <div>
                <h3 className="text-base font-bold text-white mb-4">Telemetry Logs</h3>
                <div className="space-y-3">
                  <div className="p-3.5 bg-slate-950 border border-slate-800 rounded-xl flex justify-between items-center">
                    <span className="text-xs text-slate-400">PPE Violations</span>
                    <span className="text-lg font-bold text-amber-400">{metrics.violations_count}</span>
                  </div>
                  <div className={`p-3.5 bg-slate-950 border rounded-xl flex justify-between items-center transition ${metrics.danger_zone_breaches > 0 ? 'border-rose-500/50 bg-rose-950/20' : 'border-slate-800'}`}>
                    <span className="text-xs text-slate-400">Hazard Breaches</span>
                    <span className={`text-lg font-bold ${metrics.danger_zone_breaches > 0 ? 'text-rose-400 animate-pulse' : 'text-slate-300'}`}>{metrics.danger_zone_breaches}</span>
                  </div>
                </div>

                {metrics.snapshot && (
                  <div className="mt-6 border border-rose-500/30 bg-rose-950/20 p-3.5 rounded-2xl">
                    <p className="text-[11px] font-bold text-rose-400 uppercase tracking-wider mb-2 flex items-center gap-1.5"><AlertTriangle size={12} /> Active Breach Snapshot</p>
                    <img src={`data:image/jpeg;base64,${metrics.snapshot}`} alt="Breach" className="w-full h-32 object-cover rounded-xl border border-rose-500/40 shadow-lg" />
                  </div>
                )}
              </div>
              <div className="text-xs text-slate-500 text-center mt-6">SafeZone AI • Dynamic Geofencing Active</div>
            </div>

          </div>
        </div>
      )}
    </div>
  );
}