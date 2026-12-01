"""
EmoSense AI — live webcam panel (Streamlit components v2)

The browser grabs a webcam frame, sends it to Python with setTriggerValue,
Python analyzes it (engine.py) and sends the result back as `data`.
Works the same on a PC (localhost) and online (https), including iPad and phone.
"""
import hashlib

import streamlit as st

LIVE_HTML = """
<div class="es-root">
  <div class="es-grid">
    <div class="es-left">
      <div id="video-wrap">
        <video id="video" autoplay playsinline muted></video>
        <div id="ar">🙂</div>
        <div id="placeholder">
          <div style="font-size:40px;">📷</div>
          <button class="pill" id="start-btn">Enable camera</button>
          <div id="cam-msg"></div>
        </div>
        <div id="overlay">
          <div class="label">Emotion</div>
          <span id="emo-emoji">🙂</span>
          <div id="emo-name">—</div>
          <div id="emo-conf"></div>
        </div>
        <div id="status"><span id="dot-s"></span><span id="status-text">Starting…</span></div>
        <div id="explain">
          <img id="explain-img" alt="AI heatmap"/>
          <div id="explain-wait"><div class="spinner"></div><div>Explaining…<br>covering 64 small parts of your face one by one<br>to see which ones the AI depends on (5–20 s)</div></div>
          <div id="explain-cap"></div>
          <button id="explain-close">✕ Back to live</button>
        </div>
      </div>
      <div id="controls">
        <button class="ctl on" id="ar-btn">🎭 AR: beside face</button>
        <button class="ctl" id="explain-btn">🔬 Explain</button>
        <button class="ctl" id="save-btn">📌 Save moment</button>
        <button class="ctl" id="stop-btn">⏹ Stop</button>
      </div>
      <div id="bars"></div>
      <div id="hint"></div>
    </div>

    <div class="es-right">
      <div class="card">
        <div class="card-title">Emotion map · valence × arousal</div>
        <svg id="map" viewBox="0 0 400 370">
          <circle cx="200" cy="185" r="150" fill="none" stroke="rgba(255,255,255,0.16)" stroke-dasharray="3 5"/>
          <line x1="44" y1="185" x2="356" y2="185" stroke="rgba(255,255,255,0.16)"/>
          <line x1="200" y1="29" x2="200" y2="341" stroke="rgba(255,255,255,0.16)"/>
          <text x="200" y="20" fill="#b3acd6" font-size="11" text-anchor="middle">Excited</text>
          <text x="200" y="362" fill="#b3acd6" font-size="11" text-anchor="middle">Calm</text>
          <text x="52" y="201" fill="#b3acd6" font-size="11">Unpleasant</text>
          <text x="348" y="201" fill="#b3acd6" font-size="11" text-anchor="end">Pleasant</text>
          <text x="318" y="62" fill="rgba(255,255,255,0.30)" font-size="11" text-anchor="middle">Joyful</text>
          <text x="82" y="62" fill="rgba(255,255,255,0.30)" font-size="11" text-anchor="middle">Tense</text>
          <text x="82" y="318" fill="rgba(255,255,255,0.30)" font-size="11" text-anchor="middle">Down</text>
          <text x="318" y="318" fill="rgba(255,255,255,0.30)" font-size="11" text-anchor="middle">Relaxed</text>
          <g id="anchors"></g>
          <g id="trail"></g>
          <g id="dot" style="transform:translate(200px,185px); opacity:0.25;">
            <circle id="dot-halo" r="18" fill="#f5f5f7" opacity="0.22"/>
            <circle id="dot-core" r="9" fill="#f5f5f7" stroke="#000" stroke-width="2"/>
          </g>
        </svg>
        <div id="zone">Waiting for camera…</div>
        <div id="dims">
          <div class="dim"><div class="k">Valence</div><div class="v" id="d-v">—</div></div>
          <div class="dim"><div class="k">Arousal</div><div class="v" id="d-a">—</div></div>
          <div class="dim"><div class="k">Dominance</div><div class="v" id="d-d">—</div></div>
        </div>
      </div>

      <div class="card" id="journey">
        <div id="j-head">
          <div class="card-title" style="margin:0;" id="j-title">🧭 Mood journey · ready</div>
          <div id="j-meta">0:00 · 0 points</div>
        </div>
        <svg id="spark" viewBox="0 0 372 96" preserveAspectRatio="none">
          <line x1="0" y1="48" x2="372" y2="48" stroke="rgba(255,255,255,0.16)"/>
          <polyline id="j-v" fill="none" stroke="#FFD23F" stroke-width="2" points=""/>
          <polyline id="j-a" fill="none" stroke="#3D8BFF" stroke-width="2" points=""/>
        </svg>
        <div class="legend"><span style="background:#FFD23F"></span>Valence<span style="background:#3D8BFF"></span>Arousal
          · full report on the 🧭 Mood Journey page</div>
      </div>
    </div>
  </div>
  <canvas id="canvas"></canvas>
</div>
"""

LIVE_CSS = """
* { margin:0; padding:0; box-sizing:border-box; }
.es-root { font-family:'Nunito', system-ui, sans-serif; color:#f6f3ff; }
.es-grid { display:flex; flex-wrap:wrap; gap:24px; align-items:flex-start; }
.es-left { flex:1 1 420px; max-width:540px; min-width:260px; }
.es-right { flex:1 1 340px; max-width:420px; min-width:260px; }
#video-wrap { position:relative; width:100%; aspect-ratio:4/3; border-radius:26px; overflow:hidden;
  background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.12); }
video { width:100%; height:100%; object-fit:cover; display:block; transform:scaleX(-1); }
#placeholder { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center;
  gap:16px; color:#b3acd6; font-size:14px; text-align:center; padding:20px; z-index:6; background:rgba(20,16,52,0.92); }
#cam-msg { max-width:320px; }
.pill { background:linear-gradient(135deg,#FF9F1C,#FF4D5E 50%,#A66BFF); color:#fff; border:none; border-radius:999px;
  padding:13px 30px; font-size:16px; font-weight:800; cursor:pointer; font-family:'Nunito',sans-serif;
  box-shadow:0 8px 24px rgba(255,77,94,0.3); }
#ar { position:absolute; display:none; text-align:center; pointer-events:none; z-index:2;
  transition: left .35s ease, top .35s ease, width .35s ease, height .35s ease, font-size .35s ease; }
#overlay { position:absolute; top:12px; left:12px; background:rgba(14,11,38,0.72); border:1px solid rgba(255,255,255,0.14);
  border-radius:18px; padding:10px 16px; min-width:130px; display:none; z-index:3; }
#overlay .label { font-size:10px; font-weight:800; color:#b3acd6; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:4px; }
#emo-emoji { font-size:32px; line-height:1; display:block; }
#emo-name { font-family:'Fredoka',sans-serif; font-size:21px; font-weight:600; letter-spacing:-0.02em; margin-top:4px; }
#emo-conf { font-size:12px; color:#b3acd6; margin-top:2px; }
#status { position:absolute; bottom:10px; right:12px; font-size:11px; color:#d1d1d6; background:rgba(0,0,0,0.55);
  padding:4px 10px; border-radius:999px; display:none; z-index:3; max-width:calc(100% - 24px); }
#dot-s { display:inline-block; width:7px; height:7px; border-radius:50%; background:#ff9f0a; margin-right:6px; vertical-align:middle; }
.live #dot-s { background:#30d158; animation:pulse 1.4s infinite; }
.offline #dot-s { background:#ff453a; }
@keyframes pulse { 0%,100%{opacity:1;} 50%{opacity:0.3;} }
#explain { position:absolute; inset:0; display:none; z-index:5; background:#000; }
#explain img { width:100%; height:100%; object-fit:cover; transform:scaleX(-1); display:block; }
#explain-wait { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center;
  gap:10px; color:#d1d1d6; font-size:14px; text-align:center; padding:24px; }
#explain-cap { position:absolute; left:10px; right:10px; bottom:10px; background:rgba(14,11,38,0.85);
  border:1px solid rgba(255,255,255,0.12); border-radius:14px; padding:10px 12px; font-size:12px; color:#d1d1d6; display:none; }
#explain-cap b { color:#fff; }
#explain-close { position:absolute; top:10px; right:10px; background:rgba(0,0,0,0.7); color:#fff;
  border:1px solid rgba(255,255,255,0.25); border-radius:980px; padding:6px 14px; font-size:12px; cursor:pointer; }
.spinner { width:28px; height:28px; border:3px solid rgba(255,255,255,0.15); border-top-color:#FFD23F; border-radius:50%;
  animation:spin 0.9s linear infinite; }
@keyframes spin { to { transform:rotate(360deg); } }
#controls { display:none; gap:8px; margin-top:12px; flex-wrap:wrap; }
.ctl { background:rgba(255,255,255,0.07); color:#f6f3ff; border:1px solid rgba(255,255,255,0.14); border-radius:999px;
  padding:9px 15px; font-size:13px; font-weight:700; cursor:pointer; font-family:'Nunito',sans-serif; }
.ctl:hover { background:rgba(255,255,255,0.13); }
.ctl.on { border-color:#FFD23F; color:#FFD23F; }
#bars { margin-top:16px; }
.bar-row { display:flex; align-items:center; gap:10px; margin-bottom:9px; }
.bar-label { font-size:12.5px; font-weight:700; color:#b3acd6; width:64px; text-align:right; }
.bar-track { flex:1; height:8px; background:rgba(255,255,255,0.08); border-radius:999px; overflow:hidden; }
.bar-fill { height:100%; width:0%; border-radius:999px; transition:width 0.4s ease; }
.bar-val { font-size:11.5px; color:#b3acd6; width:42px; }
#hint { color:#b3acd6; font-size:13px; margin-top:8px; min-height:18px; }
.card { background:rgba(255,255,255,0.055); border:1px solid rgba(255,255,255,0.11); border-radius:26px; padding:16px; }
.card-title { font-size:11px; font-weight:800; color:#b3acd6; text-transform:uppercase; letter-spacing:0.08em; margin:2px 4px 4px; }
#map { width:100%; height:auto; display:block; }
#zone { font-family:'Fredoka',sans-serif; font-size:24px; font-weight:600; letter-spacing:-0.02em; margin:4px 4px 8px; }
#dims { display:flex; gap:10px; margin:0 4px; }
.dim { flex:1; background:rgba(255,255,255,0.07); border-radius:14px; padding:8px 10px; }
.dim .k { font-size:11px; font-weight:700; color:#b3acd6; }
.dim .v { font-family:'Fredoka',sans-serif; font-size:19px; font-weight:600; margin-top:2px; font-variant-numeric:tabular-nums; }
#dot { transition: transform 0.5s ease, opacity 0.3s; }
#journey { margin-top:14px; }
#j-head { display:flex; justify-content:space-between; align-items:baseline; margin:0 4px 6px; gap:8px; }
#j-meta { font-size:11px; color:#b3acd6; font-variant-numeric:tabular-nums; white-space:nowrap; }
#spark { width:100%; height:96px; display:block; }
.legend { font-size:11px; color:#b3acd6; margin:4px 4px 0; }
.legend span { display:inline-block; width:10px; height:3px; border-radius:2px; vertical-align:middle; margin:0 4px 0 10px; }
canvas { display:none; }
"""

LIVE_JS = r"""
const LABEL = { happy:[9,4,"start"], surprise:[0,-10,"middle"], angry:[0,-10,"middle"],
                fear:[-9,4,"end"], disgust:[-9,4,"end"], sad:[-9,4,"end"], neutral:[9,15,"start"] };
const X = v => 200 + v * 150, Y = a => 185 - a * 150;
const sign = n => (n >= 0 ? "+" : "−") + Math.abs(n).toFixed(2);
const mmss = s => Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");

function init(root, data) {
  const $ = id => root.querySelector("#" + id);
  const S = { $, root, running:false, pending:null, seq:Date.now(), firstFrame:true, last:null, trail:[],
              arMode:"beside", session:null, jStart:0, jPoints:[], explainPending:null, savePending:null,
              EMO: data.emo || {}, send:null };

  $("bars").innerHTML = Object.keys(S.EMO).map(k =>
    `<div class="bar-row"><div class="bar-label">${k[0].toUpperCase()+k.slice(1)}</div>
     <div class="bar-track"><div class="bar-fill" id="b-${k}" style="background:${S.EMO[k].c}"></div></div>
     <div class="bar-val" id="v-${k}">0%</div></div>`).join("");
  $("anchors").innerHTML = Object.entries(data.pad || {}).map(([k, p]) => {
    const [dx, dy, anc] = LABEL[k] || [8, 4, "start"];
    const x = X(p[0]), y = Y(p[1]), c = (S.EMO[k] || {}).c || "#fff";
    return `<circle cx="${x}" cy="${y}" r="4" fill="${c}" opacity="0.55"/>
            <text x="${x+dx}" y="${y+dy}" fill="#b3acd6" font-size="11" text-anchor="${anc}">${k}</text>`;
  }).join("");

  $("start-btn").addEventListener("click", () => startCam(S));
  $("stop-btn").addEventListener("click", () => stopCam(S, "Camera stopped. Your mood journey was saved."));
  $("ar-btn").addEventListener("click", () => cycleAR(S));
  $("explain-btn").addEventListener("click", () => explainNow(S));
  $("explain-close").addEventListener("click", () => closeExplain(S));
  $("save-btn").addEventListener("click", () => saveMoment(S));
  window.addEventListener("resize", () => { if (S.last && S.last.ok) placeAR(S, S.last.face, emoOf(S, S.last.dominant).e); });
  return S;
}

const emoOf = (S, d) => S.EMO[d] || {e:"🙂", c:"#f6f3ff"};

function setStatus(S, text, cls) {
  const st = S.$("status");
  st.style.display = "block"; st.className = cls || ""; S.$("status-text").textContent = text;
}

async function startCam(S) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    S.$("cam-msg").textContent = "This browser can't open the camera here. Use the https:// link in Safari or Chrome.";
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({video:{facingMode:"user", width:{ideal:640}, height:{ideal:480}}, audio:false});
    S.stream = stream;
    const v = S.$("video"); v.srcObject = stream; try { await v.play(); } catch (e) {}
    S.$("cam-msg").textContent = "";
    S.$("placeholder").style.display = "none";
    S.$("overlay").style.display = "block";
    S.$("controls").style.display = "flex";
    S.$("j-title").textContent = "🧭 Mood journey · recording";
    setStatus(S, "Warming up the AI model…");
    S.$("zone").textContent = "Warming up…";
    S.$("hint").textContent = "First result can take 10–30 seconds while the AI model loads.";
    S.session = String(Date.now()); S.jStart = performance.now(); S.jPoints = []; drawJourney(S);
    S.running = true; S.pending = null; S.firstFrame = true;
    loop(S);
  } catch (e) {
    S.$("cam-msg").textContent = "Camera blocked or in use. Allow camera access for this site (or close other apps using it), then try again.";
  }
}

function stopCam(S, msg) {
  S.running = false; S.pending = null;
  if (S.stream) S.stream.getTracks().forEach(t => t.stop());
  S.stream = null; S.$("video").srcObject = null;
  ["overlay", "controls", "ar", "status", "explain"].forEach(id => S.$(id).style.display = "none");
  S.$("placeholder").style.display = "flex";
  S.$("cam-msg").textContent = msg || "";
  S.$("j-title").textContent = "🧭 Mood journey · saved";
  S.$("zone").textContent = "Camera off"; S.$("zone").style.color = "#b3acd6";
  S.$("dot").style.opacity = 0.25;
}

function grabFrame(S) {
  const v = S.$("video"), c = S.$("canvas");
  c.width = 480; c.height = Math.round(480 * v.videoHeight / v.videoWidth);
  c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.85);
}

function loop(S) {
  if (!S.running || S.pending || S.explainPending) return;
  if (!S.$("video").videoWidth) { setTimeout(() => loop(S), 300); return; }
  const id = ++S.seq;
  S.pending = id; S.sentAt = performance.now();
  S.send("frame", {id, image: grabFrame(S), session: S.session});
  clearTimeout(S.timer);
  S.timer = setTimeout(() => {           // no answer: try again
    if (S.pending === id) { S.pending = null; setStatus(S, "Still waiting for the AI…", "offline"); loop(S); }
  }, 60000);
}

function moveDot(S, v, a, color) {
  const x = X(v), y = Y(a);
  S.trail.push([x, y, color]); if (S.trail.length > 14) S.trail.shift();
  S.$("trail").innerHTML = S.trail.slice(0, -1).map(([tx, ty, tc], i) =>
    `<circle cx="${tx}" cy="${ty}" r="3.5" fill="${tc}" opacity="${(0.08 + 0.45 * i / S.trail.length).toFixed(2)}"/>`).join("");
  S.$("dot").style.transform = `translate(${x}px, ${y}px)`;
  S.$("dot").style.opacity = 1;
  S.$("dot-core").setAttribute("fill", color); S.$("dot-halo").setAttribute("fill", color);
}

function cycleAR(S) {
  const order = ["beside", "above", "face", "off"];
  S.arMode = order[(order.indexOf(S.arMode) + 1) % order.length];
  S.$("ar-btn").textContent = "🎭 AR: " + ({beside:"beside face", above:"above head", face:"on face", off:"off"})[S.arMode];
  S.$("ar-btn").classList.toggle("on", S.arMode !== "off");
  if (S.arMode === "off") S.$("ar").style.display = "none";
  else if (S.last && S.last.ok) placeAR(S, S.last.face, emoOf(S, S.last.dominant).e);
}

function placeAR(S, face, emoji) {
  const el = S.$("ar");
  if (!S.running || S.arMode === "off" || !face || !face.w) { el.style.display = "none"; return; }
  const v = S.$("video"), wrap = S.$("video-wrap");
  const vw = v.videoWidth, vh = v.videoHeight, W = wrap.clientWidth, H = wrap.clientHeight;
  if (!vw || !W) return;
  const s = Math.max(W / vw, H / vh), dw = vw * s, dh = vh * s;      // object-fit: cover
  const ox = (W - dw) / 2, oy = (H - dh) / 2;
  const fw = face.w * dw, fh = face.h * dh;
  const fx = W - (ox + face.x * dw + fw), fy = oy + face.y * dh;     // mirrored like a selfie
  const cx = fx + fw / 2, cy = fy + fh / 2;
  let size, top, left;
  if (S.arMode === "face") {                  // covers the face
    size = Math.max(fw, fh) * 1.25; top = cy - size / 2; left = cx - size / 2;
  } else if (S.arMode === "above") {          // floats above the head
    size = fw * 0.62; top = Math.max(fy - size * 1.02, 4); left = cx - size / 2;
  } else {                                    // beside: upper corner next to the face
    size = Math.max(fw * 0.6, 40);
    left = fx + fw - size * 0.1;
    if (left + size > W - 4) left = fx - size * 0.9;      // no room on the right: use the left side
    left = Math.min(Math.max(left, 4), W - size - 4);
    top = Math.max(fy - size * 0.35, 4);
  }
  el.textContent = emoji; el.style.display = "block";
  el.style.width = size + "px"; el.style.height = size + "px";
  el.style.fontSize = (size * 0.86) + "px"; el.style.lineHeight = size + "px";
  el.style.left = left + "px"; el.style.top = top + "px";
}

function drawJourney(S) {
  const n = S.jPoints.length;
  S.$("j-meta").textContent = mmss(n ? S.jPoints[n - 1].t : 0) + " · " + n + " point" + (n === 1 ? "" : "s");
  const pts = S.jPoints.slice(-180);
  if (pts.length < 2) { S.$("j-v").setAttribute("points", ""); S.$("j-a").setAttribute("points", ""); return; }
  const t0 = pts[0].t, span = Math.max(pts[pts.length - 1].t - t0, 1);
  const line = key => pts.map(p => `${((p.t - t0) / span * 368 + 2).toFixed(1)},${(48 - p[key] * 44).toFixed(1)}`).join(" ");
  S.$("j-v").setAttribute("points", line("v")); S.$("j-a").setAttribute("points", line("a"));
}

function showResult(S, r) {
  const ms = Math.round(performance.now() - S.sentAt);
  if (S.firstFrame) { S.firstFrame = false; S.$("hint").textContent = ""; }
  if (r.ok) {
    S.last = r;
    setStatus(S, "Live · " + ms + " ms", "live");
    S.$("hint").textContent = "";
    const d = r.dominant, m = emoOf(S, d);
    S.$("emo-emoji").textContent = m.e;
    S.$("emo-name").textContent = d[0].toUpperCase() + d.slice(1);
    S.$("emo-name").style.color = m.c;
    S.$("emo-conf").textContent = (r.scores[d] || 0).toFixed(1) + "% confident";
    for (const k of Object.keys(S.EMO)) {
      const v = r.scores[k] || 0;
      const b = S.$("b-" + k), t = S.$("v-" + k);
      if (b) b.style.width = v + "%";
      if (t) t.textContent = v.toFixed(1) + "%";
    }
    const dm = r.dims;
    moveDot(S, dm.valence, dm.arousal, m.c);
    S.$("zone").textContent = dm.zone; S.$("zone").style.color = m.c;
    S.$("d-v").textContent = sign(dm.valence); S.$("d-a").textContent = sign(dm.arousal); S.$("d-d").textContent = sign(dm.dominance);
    placeAR(S, r.face, m.e);
    S.jPoints.push({t: (performance.now() - S.jStart) / 1000, v: dm.valence, a: dm.arousal});
    drawJourney(S);
  } else if (r.reason === "no_face") {
    setStatus(S, "Live · looking for a face", "live");
    S.$("emo-emoji").textContent = "🔍"; S.$("emo-name").textContent = "No face";
    S.$("emo-name").style.color = "#b3acd6"; S.$("emo-conf").textContent = "";
    S.$("dot").style.opacity = 0.25; S.$("ar").style.display = "none";
    S.$("zone").textContent = "No face"; S.$("zone").style.color = "#b3acd6";
    S.$("hint").textContent = "Face the camera with good lighting on your face.";
  } else {
    setStatus(S, "AI error — see details below", "offline");
    S.$("hint").textContent = r.error || "Something went wrong analyzing this frame.";
  }
}

function explainNow(S) {
  if (!S.running || !S.$("video").videoWidth || S.explainPending) return;
  const id = ++S.seq;
  S.explainPending = id;
  S.$("explain").style.display = "block"; S.$("explain-img").style.display = "none";
  S.$("explain-cap").style.display = "none"; S.$("explain-wait").style.display = "flex";
  S.send("explain", {id, image: grabFrame(S)});
}

function showExplain(S, ex) {
  S.$("explain-wait").style.display = "none";
  const cap = S.$("explain-cap");
  if (!ex.ok) {
    cap.innerHTML = ex.reason === "no_face" ? "No face found in that frame — look at the camera and try again."
                                            : "Couldn't explain: " + (ex.error || "unknown error");
    cap.style.display = "block"; return;
  }
  S.$("explain-img").src = ex.image; S.$("explain-img").style.display = "block";
  const zones = Object.entries(ex.zones).sort((a, b) => b[1] - a[1]);
  const t = ex.target, em = emoOf(S, t).e, name = em + " " + t[0].toUpperCase() + t.slice(1);
  const lead = ex.max_drop < 1
    ? `Covering any single part barely changed <b>${name}</b> — the AI is using the whole face.<br>`
    : `To decide <b>${name}</b>, the AI relied most on the <b>${zones[0][0].toLowerCase()}</b>.<br>`;
  cap.innerHTML = lead + zones.map(([z, p]) => `${z} <b>${p.toFixed(0)}%</b>`).join(" · ") +
    `<br><span style="color:#b3acd6">Red = covering this part changes the answer most.</span>`;
  cap.style.display = "block";
}

function closeExplain(S) { S.$("explain").style.display = "none"; }

function saveMoment(S) {
  const btn = S.$("save-btn");
  if (!S.last || !S.last.ok) { btn.textContent = "Wait for a result first"; setTimeout(() => btn.textContent = "📌 Save moment", 1500); return; }
  const id = ++S.seq; S.savePending = id;
  S.send("save", {id, dominant: S.last.dominant, scores: S.last.scores});
}

export default function (component) {
  const { data, setTriggerValue, parentElement } = component;
  const root = parentElement.querySelector(".es-root");
  if (!root) return;
  let S = root.__es;
  if (!S) S = root.__es = init(root, data || {});
  S.send = setTriggerValue;
  const d = data || {};

  const r = d.result;
  if (r && S.pending && r.id === S.pending) {
    S.pending = null; clearTimeout(S.timer);
    if (S.running) { showResult(S, r); setTimeout(() => loop(S), 350); }
  }
  const ex = d.explain;
  if (ex && S.explainPending && ex.id === S.explainPending) {
    S.explainPending = null; showExplain(S, ex); if (S.running) setTimeout(() => loop(S), 350);
  }
  const sv = d.saved;
  if (sv && S.savePending && sv.id === S.savePending) {
    S.savePending = null;
    const btn = S.$("save-btn");
    btn.textContent = sv.ok ? "✓ Saved to History" : "Couldn't save";
    setTimeout(() => btn.textContent = "📌 Save moment", 1500);
  }

  return () => {   // runs when the panel is removed: release the camera
    setTimeout(() => { if (!root.isConnected) stopCam(S); }, 0);
  };
}
"""


# Changes whenever the panel's code changes, so an updated app never reuses an old copy
_VERSION = hashlib.md5((LIVE_HTML + LIVE_CSS + LIVE_JS).encode("utf-8")).hexdigest()[:10]


@st.cache_resource
def _register(version: str):
    return st.components.v2.component("emosense_live", html=LIVE_HTML, css=LIVE_CSS, js=LIVE_JS)


def live_panel(*, key: str, data: dict, on_frame, on_explain, on_save):
    """Mount the live webcam panel."""
    return _register(_VERSION)(key=key, data=data, on_frame_change=on_frame,
                               on_explain_change=on_explain, on_save_change=on_save)
