const $ = (selector) => document.querySelector(selector);
const pages = ["enrollment", "attendance", "uniform", "students", "settings", "audit"];
// The six classes the uniform model knows, with the short label used in the
// compliance table's chips. The database column is the first name plus "_status".
const UNIFORM_ITEMS = [
  ["uniform_shirt", "shirt"], ["uniform_pants", "pants"], ["black_shoes", "shoes"],
  ["tie", "tie"], ["college_logo_badge", "badge"], ["department_year_badge", "dept"],
];
// The same six classes with the long label the uniform model sends for a detection
// it found. Without this map the rows for items it did not find fall back to the
// raw class name and the checklist reads "uniform pants" beside "Uniform shirt".
const UNIFORM_LABELS = {
  uniform_shirt: "Uniform shirt", uniform_pants: "Uniform trousers", black_shoes: "Black shoes",
  tie: "Tie", college_logo_badge: "College logo badge", department_year_badge: "Department / year badge",
};

/* ------------------------------------------------------------------ helpers */

async function api(url, options = {}) {
  const response = await fetch(url, { credentials: "same-origin", ...options });
  const contentType = response.headers.get("content-type") || "";
  const body = contentType.includes("application/json") ? await response.json() : await response.text();
  if (!response.ok) {
    const detail = body && body.detail;
    const message = Array.isArray(detail)
      ? detail.map((item) => (Array.isArray(item.loc) ? `${item.loc.slice(1).join(" ")}: ${item.msg}` : item.msg)).join("; ")
      : typeof detail === "string" ? detail : typeof body === "string" ? body : `Request failed (${response.status})`;
    throw new Error(message);
  }
  return body;
}

function toast(message, bad = false) {
  const el = $("#toast");
  if (!el) return;
  el.textContent = message;
  el.className = `toast show${bad ? " bad" : ""}`;
  clearTimeout(el._timer);
  el._timer = setTimeout(() => { el.className = "toast"; }, 4200);
}

function speak(message) {
  if (!("speechSynthesis" in window) || !message) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(message);
  utterance.rate = 1.02;
  utterance.pitch = 1;
  window.speechSynthesis.speak(utterance);
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;" }[char]));
}

function statusLabel(value) {
  return String(value || "").replaceAll("_", " ");
}

// A reader of the console works in clock time, but the log stores UTC, so the
// server needs the browser's offset to turn "today" into the right hours.
const tzOffset = () => new Date().getTimezoneOffset();

const TIME_WORDS = { en: { today: "Today", yesterday: "Yesterday" } };

function clockTime(value) {
  // The log stores "YYYY-MM-DD HH:MM:SS" with no zone, which Safari refuses to
  // read as UTC, so the trailing Z is added rather than trusting Date.parse.
  const stamp = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}/.test(value) ? `${value.replace(" ", "T")}Z` : value;
  const date = new Date(stamp);
  if (Number.isNaN(date.getTime())) return { time: String(value ?? ""), day: "" };
  const today = new Date();
  const day = date.toDateString() === today.toDateString() ? TIME_WORDS.en.today
    : new Date(today.getTime() - 864e5).toDateString() === date.toDateString() ? TIME_WORDS.en.yesterday
      : date.toLocaleDateString(undefined, { day: "2-digit", month: "short", year: "numeric" });
  return { day, time: date.toLocaleTimeString(undefined, { hour12: false }) };
}

// Both ends of the log's date range are printed the same way, or "between Oct 16
// and 01:02:17" reads like a typographical mistake rather than a time span.
function logStamp(value) {
  const stamp = clockTime(value);
  return `${stamp.day} ${stamp.time}`.trim();
}

/* ------------------------------------------------------------------- theme */

const THEME_ICONS = {
  light: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20.5 14.6A8.6 8.6 0 1 1 9.9 3.6a7.2 7.2 0 0 0 10.6 11Z"/></svg>`,
  dark: `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4.1"/><path d="M12 2.6v2.1M12 19.3v2.1M4.5 12H2.4M21.6 12h-2.1M6.7 6.7 5.2 5.2M18.8 18.8l-1.5-1.5M6.7 17.3l-1.5 1.5M18.8 5.2l-1.5 1.5"/></svg>`,
};

function paintThemeButton() {
  const button = $("#theme-toggle");
  if (!button) return;
  const theme = document.documentElement.dataset.theme;
  button.innerHTML = THEME_ICONS[theme] || THEME_ICONS.dark;
  button.title = theme === "light" ? "Switch to dark mode" : "Switch to light mode";
  button.setAttribute("aria-label", button.title);
}

function initThemeToggle() {
  const button = $("#theme-toggle");
  if (!button) return;
  button.onclick = () => { toggleTheme(); paintThemeButton(); };
  paintThemeButton();
  // Two windows on the kiosk and the dashboard should not drift apart.
  window.addEventListener("storage", (event) => {
    if (event.key === THEME_KEY && event.newValue) { applyTheme(event.newValue); paintThemeButton(); }
  });
}

async function sendDailyMail(studentPk, day, button) {
  // Re-queues and sends immediately, so the administrator sees the verdict now.
  if (button) button.disabled = true;
  try {
    await api("/api/email/send", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ student_pk: studentPk, date: day || "" }) });
    const report = await api("/api/email/flush", { method: "POST" });
    if (report.skipped === "login") { toast("Queued. The mail server would not accept the saved password; it will retry by itself. Check Settings -> Email if it keeps failing.", true); }
    else if (report.skipped) { toast(`Queued but not sent (${report.skipped})${report.reason ? `: ${report.reason}` : ""}.`, true); }
    else if (report.failed) { toast(`Queued. ${report.sent} sent, ${report.failed} failed — see the outbox.`, true); }
    else { toast(`E-mailed ${day || "today"}.`); }
  } catch (error) {
    toast(error.message, true);
  } finally {
    if (button) button.disabled = false;
  }
}

/* ------------------------------------------------------- live camera engine */
/*
 * getUserMedia frames are downscaled in the browser, pushed over a WebSocket,
 * and the server replies with boxes in normalised coordinates. The reply is
 * painted on a canvas layered over the video, so the boxes track the preview
 * instead of appearing only after a snapshot round trip.
 */
class LiveCamera {
  constructor({ video, canvas, mode = "kiosk", onResult, onStatus, fps = 15, maxEdge = 640 }) {
    Object.assign(this, { video, canvas, mode, onResult, onStatus, fps, maxEdge });
    this.stream = null;
    this.socket = null;
    this.timer = null;
    this.inFlight = false;
    this.inFlightSince = 0;
    this.roundTrip = 0;
    this.work = document.createElement("canvas");
    this.context = this.work.getContext("2d", { alpha: false });
    this.overlay = canvas ? canvas.getContext("2d") : null;
    this.uniformEnabled = true;
  }

  get active() { return !!this.stream; }

  async start() {
    if (this.stream) return;
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    this.video.srcObject = this.stream;
    await this.video.play().catch(() => {});
    this.openSocket();
    this.timer = setInterval(() => this.push(), Math.round(1000 / this.fps));
    this.setStatus("Live — looking for a face");
  }

  openSocket() {
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    this.socket = new WebSocket(`${scheme}://${location.host}/ws/live?mode=${this.mode}`);
    this.socket.onopen = () => { this.inFlight = false; this.setStatus("Live — analysing frames"); };
    this.socket.onclose = () => { if (this.stream) setTimeout(() => this.openSocket(), 1200); };
    this.socket.onerror = () => this.setStatus("Connection to the local engine failed");
    this.socket.onmessage = (event) => this.handleResult(JSON.parse(event.data));
  }

  push() {
    if (!this.stream || !this.socket || this.socket.readyState !== WebSocket.OPEN) return;
    // One frame in flight. Sending faster than the engine answers is what makes
    // the boxes trail further and further behind the video, so the next frame
    // waits for the current answer instead of queueing up.
    if (this.inFlight && performance.now() - this.inFlightSince < 3000) return;
    const vw = this.video.videoWidth, vh = this.video.videoHeight;
    if (!vw) return;
    const scale = Math.min(1, this.maxEdge / Math.max(vw, vh));
    this.work.width = Math.round(vw * scale);
    this.work.height = Math.round(vh * scale);
    this.context.drawImage(this.video, 0, 0, this.work.width, this.work.height);
    this.inFlight = true;
    this.inFlightSince = performance.now();
    this.work.toBlob((blob) => {
      if (blob && this.socket && this.socket.readyState === WebSocket.OPEN) this.socket.send(blob);
      else this.inFlight = false;
    }, "image/jpeg", 0.6);
  }

  handleResult(result) {
    // Only one frame can be outstanding, so any answer ends the wait. The frame
    // number is not compared: it restarts from one on every socket.
    if (this.inFlight) {
      this.inFlight = false;
      this.roundTrip = Math.round(performance.now() - this.inFlightSince);
    }
    if (this.canvas) this.draw(result);
    if (this.onResult) this.onResult(result);
  }

  draw(result) {
    const canvas = this.canvas, video = this.video;
    const w = video.videoWidth || canvas.clientWidth || canvas.width;
    const h = video.videoHeight || canvas.clientHeight || canvas.height;
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const ctx = this.overlay;
    ctx.clearRect(0, 0, w, h);
    // The preview is a mirror of the student, so boxes are flipped here rather
    // than with a CSS transform — that would reverse the caption text as well.
    const mirror = (x1, x2) => [w - x2, x2 - x1];

    for (const face of result.faces || []) {
      const [nx1, ny1, nx2, ny2] = face.normalized;
      const [x1, bw] = mirror(nx1 * w, nx2 * w);
      const y1 = ny1 * h, bh = (ny2 - ny1) * h;
      const known = face.state === "matched";
      const color = known ? "#3ddc84" : "#34a3ff";
      ctx.lineWidth = Math.max(2, w / 420);
      ctx.strokeStyle = color;
      ctx.strokeRect(x1, y1, bw, bh);
      const name = known ? `${face.match.full_name}` : (face.state === "low_quality" ? "blurry" : "unknown face");
      const caption = `${name}  ${(face.match ? face.match.similarity : face.score).toFixed(2)}`;
      this.tag(ctx, caption, x1, y1, color, w);
    }

    // With a session open the lock is the truth: an item once confirmed keeps its
    // box for the rest of the session, so what is settled stays on screen while the
    // student turns to show what is missing. Without one, this frame is everything.
    const session = result.session;
    if (session && session.locked && Object.keys(session.boxes || {}).length) {
      this.lockedBoxes(ctx, session, w, h, mirror);
    } else {
      for (const item of (result.uniform && result.uniform.items) || []) {
        const [nx1, ny1, nx2, ny2] = item.normalized;
        const [x1, bw] = mirror(nx1 * w, nx2 * w);
        const rgb = item.color || [255, 255, 255];
        ctx.lineWidth = Math.max(2, w / 500);
        ctx.strokeStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
        ctx.strokeRect(x1, ny1 * h, bw, (ny2 - ny1) * h);
        // A wrong-colour item keeps its box but is captioned with what it actually is.
        this.tag(ctx, item.note || `${item.label} ${item.score.toFixed(2)}`, x1, ny1 * h,
                 `rgb(${rgb.join(",")})`, w);
      }
    }

    // Clothing the detector found in the room but not on this student: dashed,
    // grey, and never counted.
    for (const item of (result.uniform && result.uniform.unworn) || []) {
      const [nx1, ny1, nx2, ny2] = item.normalized;
      const [x1, bw] = mirror(nx1 * w, nx2 * w);
      const rgb = item.color || [165, 165, 165];
      ctx.lineWidth = Math.max(1, w / 700);
      ctx.setLineDash([9, 7]);
      ctx.strokeStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
      ctx.strokeRect(x1, ny1 * h, bw, (ny2 - ny1) * h);
      ctx.setLineDash([]);
      this.tag(ctx, `${item.label} not worn`, x1, ny1 * h, `rgb(${rgb.join(",")})`, w);
    }
  }

  lockedBoxes(ctx, session, w, h, mirror) {
    const stamp = String.fromCharCode(0x2713); // a tick, not an emoji
    for (const item of Object.values(session.boxes || {})) {
      const [nx1, ny1, nx2, ny2] = item.box;
      const [x1, bw] = mirror(nx1 * w, nx2 * w);
      const rgb = item.color || [255, 255, 255];
      const color = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
      // Remembered from an earlier frame: same box, softer line, so it reads as
      // "settled" rather than "the camera is looking at it right now".
      const remembered = Number(item.age) > 1.2;
      ctx.lineWidth = Math.max(2, w / 460);
      ctx.setLineDash(remembered ? [12, 9] : []);
      ctx.strokeStyle = color;
      ctx.strokeRect(x1, ny1 * h, bw, (ny2 - ny1) * h);
      ctx.setLineDash([]);
      ctx.globalAlpha = remembered ? 0.75 : 1;
      const caption = item.status === "wrong_colour"
        ? `! ${item.note || `${item.label} wrong colour`}`
        : item.status === "present"
          ? `${stamp} ${item.label}${remembered ? "" : " locked"}`
          : `${item.label} - looking again`;
      this.tag(ctx, caption, x1, ny1 * h, color, w);
      ctx.globalAlpha = 1;
    }
  }

  tag(ctx, text, x, y, color, width) {
    ctx.font = `${Math.max(13, width / 46)}px system-ui, sans-serif`;
    const metrics = ctx.measureText(text);
    const pad = 5;
    const chipWidth = metrics.width + pad * 2;
    const left = Math.max(0, Math.min(x, width - chipWidth));
    const top = Math.max(0, y - metrics.actualBoundingBoxAscent - pad * 2 - 4);
    ctx.fillStyle = "rgba(8,12,18,0.82)";
    ctx.fillRect(left, top, chipWidth, metrics.actualBoundingBoxAscent + pad * 2);
    ctx.fillStyle = color;
    ctx.fillText(text, left + pad, top + metrics.actualBoundingBoxAscent + pad - 2);
  }

  setStatus(text) { if (this.onStatus) this.onStatus(text); }

  stop() {
    clearInterval(this.timer);
    this.timer = null;
    this.inFlight = false;
    this.roundTrip = 0;
    if (this.socket) { this.socket.onclose = null; this.socket.close(); this.socket = null; }
    if (this.stream) { this.stream.getTracks().forEach((track) => track.stop()); this.stream = null; }
    if (this.video) this.video.srcObject = null;
    if (this.overlay && this.canvas) this.overlay.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }
}

/* --------------------------------------------------------------- kiosk page */
/*
 * Verification is a sequence, not a snapshot: a face opens it, the uniform items
 * tick off as the camera confirms them, and the card only says "complete" when the
 * engine's own verdict does. Frames arrive several times a second, so the card is
 * rebuilt on transitions - re-rendering every frame would restart each animation
 * and the ticks would flicker instead of stacking up.
 */
let kiosk = null;

const ACK_MS = 1500;   // the beat where the card only says "recognised"
const LISTEN_MS = 6000; // after this the card names what it is still waiting to see

const flow = { key: "", name: "", first: "", started: 0, ticked: {}, spoken: new Set() };

function resetFlow() {
  Object.assign(flow, { key: "", name: "", first: "", started: 0, ticked: {} });
  flow.spoken.clear();
}

function say(text) {
  // One student should hear a line once, not once per frame.
  if (!text || flow.spoken.has(text)) return;
  flow.spoken.add(text);
  speak(text);
}

function chime(high = false) {
  let ctx = chime.context;
  if (!ctx) {
    if (!window.AudioContext) return;
    try { ctx = chime.context = new AudioContext(); } catch { return; }
  }
  const note = ctx.createOscillator();
  const volume = ctx.createGain();
  note.type = "sine";
  note.frequency.setValueAtTime(high ? 1046 : 659, ctx.currentTime);
  volume.gain.setValueAtTime(0.0001, ctx.currentTime);
  volume.gain.exponentialRampToValueAtTime(0.06, ctx.currentTime + 0.02);
  volume.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.3);
  note.connect(volume).connect(ctx.destination);
  note.start();
  note.stop(ctx.currentTime + 0.32);
}

function uniformRows(uniform, required) {
  const labels = {};
  const colours = {};
  for (const item of [...(uniform.items || []), ...(uniform.unworn || [])]) {
    labels[item.class] = item.label;
    if (item.colour) colours[item.class] = `${item.colour.colour}, not ${item.expected_colour}`;
  }
  const notWorn = new Set(uniform.not_worn || []);
  const rows = [];
  for (const name of Object.keys(uniform.statuses || {})) {
    const label = labels[name] || UNIFORM_LABELS[name] || statusLabel(name);
    const state = uniform.statuses[name];
    if (state === "present") {
      // The model score reads better as a percentage than as the raw 0.871 the API sends.
      const score = Number((uniform.confidence || {})[name] || 0);
      rows.push({ name, cls: "ok", label, note: `${Math.round(score * 100)}%` });
    } else if (state === "wrong_colour") {
      rows.push({ name, cls: "bad", label, note: colours[name] || "wrong colour" });
    } else if (notWorn.has(label)) {
      rows.push({ name, cls: "bad", label, note: "worn? not seen on you" });
    } else if (required.includes(name)) {
      rows.push({ name, cls: "warn", label, note: "not seen yet" });
    } else {
      rows.push({ name, cls: "", label, note: "out of frame" });
    }
  }
  return rows;
}

function paintItems(rows, previous) {
  const items = $("#result-items");
  if (!items) return;
  const signature = rows.map((row) => `${row.name}:${row.cls}:${row.note}`).join("|");
  if (signature === items.dataset.signature) return;
  items.dataset.signature = signature;
  items.innerHTML = rows.map((row) => {
    const fresh = row.cls === "ok" && !previous[row.name];
    return `<li class="${row.cls}${fresh ? " just" : ""}">
      <span>${escapeHtml(statusLabel(row.label))}</span>
      ${row.cls === "ok" ? '<i class="tick" aria-hidden="true"></i>' : ""}
      <b>${escapeHtml(row.note)}</b></li>`;
  }).join("");
}

function showPrompt(text, aloud) {
  const el = $("#result-prompt");
  if (!el) return;
  const value = String(text || "");
  el.hidden = !value;
  if (!value || el.textContent === value) return;
  el.textContent = value;
  if (aloud) say(value);
}

// How much of the uniform the camera has confirmed, as a bar under the name: a
// student who can see the fill moving waits instead of turning away.
function paintProgress(bar, done, total) {
  if (!bar) return;
  const fill = bar.firstElementChild;
  if (!total) { bar.hidden = true; fill.style.width = "0%"; return; }
  bar.hidden = false;
  fill.style.width = `${Math.round((Math.max(0, done) / total) * 100)}%`;
}

function setProgress(done, total) { paintProgress($("#result-progress"), done, total); }

function sessionRows(session) {
  const rows = [];
  for (const name of session.required) {
    const label = session.labels[name] || UNIFORM_LABELS[name] || statusLabel(name);
    const state = session.statuses[name];
    if (state === "present") {
      // The model score reads better as a percentage than as the raw 0.871 the API sends.
      const score = Number(session.confidence[name] || 0);
      rows.push({ name, cls: "ok", label, note: score ? `${Math.round(score * 100)}%` : "seen" });
    } else if (state === "wrong_colour") {
      rows.push({ name, cls: "bad", label,
        note: (session.colour_notes || {})[name] || "not the uniform colour" });
    } else if ((session.not_worn || []).includes(label)) {
      rows.push({ name, cls: "bad", label, note: "seen in the room, not on you" });
    } else {
      rows.push({ name, cls: "warn", label, note: "waiting to see it" });
    }
  }
  return rows;
}

function mailNote(session) {
  const mail = session.mail || {};
  if (mail.queued) return "The record has been sent to the student's e-mail.";
  if (mail.reason === "disabled") return "";
  if (mail.reason === "no_valid_address") return "No e-mail address is on file for this student.";
  if (mail.reason === "already_sent") return "Today's e-mail has already gone out.";
  return "";
}

function renderSessionCard(card, session, clock) {
  const eyebrow = $("#result-eyebrow"), title = $("#result-title"), detail = $("#result-detail");
  const student = session.student;
  if (flow.key !== String(student.row_id)) {
    resetFlow();
    Object.assign(flow, { key: String(student.row_id), name: student.full_name,
      first: student.first_name, started: clock });
    card.classList.add("pop");
    if (!session.final) say(`Detecting uniform of ${flow.first}`);
  }

  const rows = sessionRows(session);
  for (const row of rows) {
    if (row.cls !== "ok" || flow.ticked[row.name]) continue;
    flow.ticked[row.name] = clock;
    chime();
    // The opening line gets the first couple of seconds to itself; after that each
    // item is named as it lands, which is what the ticking feels like.
    if (session.elapsed_ms > 2500) say(statusLabel(row.label));
  }
  paintItems(rows, flow.ticked);

  title.textContent = flow.name;
  const total = session.required.length, seen = session.seen.length;
  setProgress(seen, total);
  const stillNeeded = session.pending.map((name) => session.labels[name] || statusLabel(name));
  const send = mailNote(session);

  if (session.phase === "complete") {
    card.classList.add("good");
    eyebrow.textContent = "COMPLETE";
    detail.textContent = `Attendance recorded and the whole uniform verified. ${send}`.trim();
    chime(true);
    say(`Verification complete. Thank you ${flow.first}.`);
  } else if (session.phase === "non_uniform") {
    card.classList.add("bad");
    eyebrow.textContent = "NOT IN UNIFORM";
    detail.textContent = `${(session.colour_issues || []).join("; ")}. Attendance recorded. ${send}`.trim();
    say(`${(session.colour_issues || [])[0] || "That is not the uniform colour"}. Attendance recorded.`);
  } else if (session.final) {
    card.classList.add("warn");
    eyebrow.textContent = "RECORDED";
    detail.textContent = `Seen ${seen} of ${total}. Not seen: ${stillNeeded.join(", ") || "nothing"}. `
      + (session.mail && session.mail.queued ? "Attendance saved and e-mailed." : "Attendance saved.")
      + ` ${send}`.trim();
    say(`Finished. ${seen} of ${total} uniform items seen. Attendance recorded for ${flow.first}.`);
  } else if (session.elapsed_ms < ACK_MS) {
    card.classList.add("scanning");
    eyebrow.textContent = "STUDENT RECOGNISED";
    detail.textContent = `Hello ${flow.first}. Now checking your uniform.`;
  } else {
    card.classList.add("scanning");
    eyebrow.textContent = `DETECTING UNIFORM OF ${flow.first.toUpperCase()}`;
    detail.textContent = session.elapsed_ms > LISTEN_MS
      ? `Still needed: ${stillNeeded.join(", ")}.`
      : `Match ${session.similarity.toFixed(2)} · ${seen} of ${total} items seen.`;
  }
  // The prompt is the "show this now" line; the opening beat is left to the greeting.
  showPrompt(session.final ? "" : session.hint, session.elapsed_ms > ACK_MS);
}

function renderKioskResult(result) {
  const card = $("#result-card");
  if (!card) return;
  const clock = performance.now();
  const faces = result.faces || [];
  const uniform = result.uniform || {};
  const required = uniform.required || Object.keys(uniform.statuses || {});
  const eyebrow = $("#result-eyebrow"), title = $("#result-title"), detail = $("#result-detail");
  const session = result.session;

  // "pop" drives a 0.42s title animation and frames arrive several times a second, so
  // it has to outlive its own window instead of being stripped on every render.
  card.classList.remove("good", "bad", "warn", "scanning");
  if (clock - flow.started > ACK_MS) card.classList.remove("pop");

  if (session && session.locked) {
    renderSessionCard(card, session, clock);
    setStageVerified(session.final);
    showTimings(result);
    return;
  }

  if (flow.key) resetFlow();
  showPrompt("");
  const match = (faces.find((face) => face.state === "matched") || {}).match || null;

  if (!match) {
    card.classList.add("scanning");
    const hunt = faces.some((face) => face.origin === "hunt");
    title.textContent = { matched: "Recognised", no_face: "Looking for a face", multiple_faces: "More than one face",
      low_quality: "Image too blurry", unknown: "Not recognised", engine_unavailable: "Engine unavailable",
      needs_reenrollment: "Re-enrolment needed" }[result.status] || "Scanning";
    detail.textContent = result.message || "";
    eyebrow.textContent = faces.length ? "FACE SEEN" : "STAND INSIDE THE GUIDE";
    if (faces.length) {
      say(result.status === "low_quality" ? "Hold still" : hunt ? "Step closer to the camera" : "Face not recognised");
    }
    const rows = faces.length ? uniformRows(uniform, required) : [];
    paintItems(rows, {});
    setProgress(rows.filter((row) => row.cls === "ok").length, rows.length);
    setStageVerified(false);
    showTimings(result);
    return;
  }

  // Without a session - uniform checking off, or no uniform model installed - there is
  // nothing to accumulate, so one matched frame is the whole verdict.
  const attendance = result.attendance || {};
  card.classList.add(attendance.result === "unknown" ? "bad" : "good");
  eyebrow.textContent = "ATTENDANCE MARKED";
  title.textContent = match.full_name || "";
  detail.textContent = `${attendance.message || "Attendance recorded."} ${mailNote({ mail: result.mail })}`.trim();
  if (attendance.result === "present") {
    chime(true);
    say(`${String(match.full_name || "").split(" ")[0]}, attendance marked.`);
  }
  const rows = uniformRows(uniform, required);
  paintItems(rows, {});
  setProgress(rows.filter((row) => row.cls === "ok").length, rows.length);
  setStageVerified(true);
  showTimings(result);
}

function setStageVerified(done) {
  const stage = $("#kiosk-stage");
  if (stage) stage.classList.toggle("verified", !!done);
}

function showTimings(result) {
  const fps = $("#public-fps");
  if (fps && result.timings) {
    const delay = kiosk && kiosk.roundTrip ? ` / ${kiosk.roundTrip} ms live` : "";
    fps.textContent = `${result.timings.total_ms} ms engine${delay}`;
  }
}

async function initPublicPage() {
  const video = $("#camera-video"), canvas = $("#overlay");
  kiosk = new LiveCamera({ video, canvas, mode: "kiosk", onResult: renderKioskResult,
    onStatus: (text) => { const hint = $("#stage-hint"); if (hint) hint.textContent = text; } });

  $("#start-camera").onclick = async () => {
    try {
      await kiosk.start();
      $("#start-camera").disabled = true;
      $("#stop-camera").disabled = false;
      $("#recognize").disabled = false;
      $("#kiosk-stage").classList.add("live");
    } catch (error) {
      $("#stage-hint").textContent = "Camera permission is required for attendance.";
      toast(error.message, true);
    }
  };
  $("#stop-camera").onclick = () => {
    kiosk.stop();
    $("#start-camera").disabled = false;
    $("#stop-camera").disabled = true;
    $("#recognize").disabled = true;
    $("#kiosk-stage").classList.remove("live", "verified");
    $("#stage-hint").textContent = "Camera is off";
    setProgress(0, 0);
    resetFlow();
  };
  $("#recognize").onclick = () => kiosk.push();
  $("#uniform-live").onchange = (event) => {
    if (kiosk.socket && kiosk.socket.readyState === WebSocket.OPEN) {
      kiosk.socket.send(JSON.stringify({ type: "config", uniform: event.target.checked }));
    }
  };

  try {
    const status = await api("/api/status");
    const badge = $("#public-engine-badge");
    badge.textContent = status.recognition_available ? "local engine ready" : "ML engine not installed";
    badge.classList.toggle("bad", !status.recognition_available);
  } catch {
    $("#public-engine-badge").textContent = "status unavailable";
  }
}

/* -------------------------------------------------------------- login page */

/* The picker, the new-database box and the file browse all sit on this page on
   purpose: losing the password of the database that is open locks that file, not
   the system, so the way back in has to be reachable before signing in. */
function paintDatabases(files, chosen) {
  const select = $("#database");
  if (!select) return;
  select.innerHTML = files.map((file) =>
    `<option value="${escapeHtml(file.name)}"${file.filename === chosen ? " selected" : ""}>`
    + `${escapeHtml(file.name)}${file.filename === chosen ? " (active)" : ""}</option>`).join("");
}

async function loadDatabases(chosen) {
  const select = $("#database");
  if (!select) return;
  try {
    const listing = await api("/api/data/databases/public");
    paintDatabases(listing.files, chosen || listing.active);
  } catch {
    select.innerHTML = '<option value="">attendance (default)</option>';
  }
}

function dbToolMessage(text) {
  const box = $("#db-tool-message");
  if (!box) return;
  box.textContent = text;
  box.hidden = !text;
}

async function initLoginPage() {
  const form = $("#login-form");
  if (!form) return;
  await loadDatabases();

  const create = $("#create-db");
  if (create) create.onclick = async () => {
    const name = $("#new-db-name").value.trim();
    if (!name) { dbToolMessage("Type a name for the new database first."); return; }
    create.disabled = true;
    try {
      const result = await api("/api/auth/databases", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }) });
      $("#password").value = "";
      await loadDatabases(result.active);
      dbToolMessage(`Database "${result.name}" is now open and empty. Sign in as admin with the password `
        + `${result.password}, which is also written to a note in the database folder. Keep that note - `
        + "a password cannot be recovered from the file afterwards.");
    } catch (error) { dbToolMessage(error.message); }
    finally { create.disabled = false; }
  };

  const addFile = $("#import-db");
  if (addFile) addFile.onclick = async () => {
    const file = $("#db-file").files[0];
    if (!file) { dbToolMessage("Choose the database file first."); return; }
    addFile.disabled = true;
    dbToolMessage(`Reading ${file.name}...`);
    try {
      const body = new FormData();
      body.append("file", file);
      const result = await api("/api/auth/databases/import", { method: "POST", body });
      await loadDatabases(result.filename);
      dbToolMessage(`${result.name} (${result.size_display}) is in the folder and selected above. `
        + "Sign in with the administrator password set on the computer that made it - this page cannot "
        + "read a password out of the file.");
    } catch (error) { dbToolMessage(error.message); }
    finally { addFile.disabled = false; }
  };

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const errorBox = $("#login-error");
    errorBox.textContent = "";
    const select = $("#database");
    const button = form.querySelector("button[type=submit]");
    button.disabled = true;
    try {
      await api("/api/auth/login", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: $("#username").value, password: $("#password").value,
          database: select ? select.value : null }) });
      window.location.href = "/dashboard";
    } catch (error) {
      errorBox.textContent = error.message;
      button.disabled = false;
    }
  });
}

/* ------------------------------------------------------------ dashboard UI */

/* Below 980px the CSS turns the rail into an off-canvas drawer, which needs a way
   in and several ways out: the scrim, the cross, Escape, or picking a page. */
const DRAWER_MAX = 980;

function setNav(open) {
  document.body.classList.toggle("nav-open", !!open);
  const scrim = $("#nav-scrim");
  if (scrim) scrim.hidden = !open;
}

function initNavDrawer() {
  const toggle = $("#nav-toggle");
  if (toggle) toggle.onclick = () => setNav(!document.body.classList.contains("nav-open"));
  const close = $("#nav-close");
  if (close) close.onclick = () => setNav(false);
  const scrim = $("#nav-scrim");
  if (scrim) scrim.onclick = () => setNav(false);
  document.addEventListener("keydown", (event) => { if (event.key === "Escape") setNav(false); });
  // Widening past the breakpoint must not leave an open drawer on the icon rail
  // that nobody opened.
  window.addEventListener("resize", () => { if (window.innerWidth > DRAWER_MAX) setNav(false); });
}

function showApp(me) {
  $("#public-view") && ($("#public-view").hidden = true);
  $("#app-view").hidden = false;
  $("#user-label").textContent = me.username;
  const avatar = $("#user-avatar");
  if (avatar) avatar.textContent = String(me.username || "?").charAt(0).toUpperCase();
  const databaseBadge = $("#database-badge");
  if (databaseBadge) databaseBadge.textContent = `database · ${me.database || "attendance"}`;
  api("/api/status").then((status) => {
    const badge = $("#engine-badge");
    badge.textContent = status.recognition_available
      ? (status.uniform_available ? "face + uniform engines ready" : "face engine ready · uniform off")
      : "ML engine not installed";
    badge.classList.toggle("bad", !status.recognition_available);
    const build = $("#build-label");
    if (build) build.textContent = `${status.product} ${status.version}`;
  }).catch(() => { $("#engine-badge").textContent = "status unavailable"; });

  initNavDrawer();
  setPage("enrollment");

  document.querySelectorAll(".nav-item[data-page]").forEach((item) => item.addEventListener("click", () => {
    setPage(item.dataset.page);
    setNav(false);
  }));
  // The kiosk is meant for the classroom machine, so it opens beside the console
  // instead of replacing it.
  $("#kiosk-link").onclick = () => window.open("/", "_blank", "noopener");
  $("#logout").onclick = async () => {
    await api("/api/auth/logout", { method: "POST" });
    window.location.href = "/login";
  };
}

function setPage(name) {
  pages.forEach((page) => { const el = $(`#page-${page}`); if (el) el.hidden = page !== name; });
  document.querySelectorAll(".nav-item[data-page]").forEach((item) => item.classList.toggle("active", item.dataset.page === name));
  // The console scrolls inside its content column, so a new page starts at its top
  // instead of wherever the previous one left the reader.
  const content = $(".content");
  if (content) content.scrollTop = 0;
  window.scrollTo(0, 0);
  const loaders = { enrollment: renderEnrollment, attendance: loadAttendance, uniform: loadUniformRecords,
    students: loadStudents, settings: loadSettings, audit: loadAudit };
  (loaders[name] || (() => {}))();
}

/* ------------------------------------------------------------- enrollment */

let enrollmentCamera = null;

async function renderEnrollment() {
  const page = $("#page-enrollment");
  page.innerHTML = `
    <header class="page-head"><div><p class="eyebrow">STUDENT SETUP</p><h2>Enrollment</h2>
      <p class="muted">Five poses per student. The camera shows a live box so you can confirm framing before capturing.</p></div></header>
    <div class="grid-two">
      <div class="card"><h3>Create student</h3>
        <form id="student-form" class="form-grid" novalidate>
          <label>Student ID<input id="student-id" required></label>
          <label>Full name<input id="student-name" required></label>
          <label>Department<input id="student-dept"></label>
          <label>Email<input id="student-email" type="email"></label>
          <div class="form-actions"><button class="primary">Add student</button></div>
        </form><p id="student-form-error" class="error"></p></div>
      <div class="card"><h3>How a capture goes</h3>
        <ul class="steps">
          <li><b>1</b><span>Enter the ID and name, then pick the student in the queue below.</span></li>
          <li><b>2</b><span>Hold one face inside the frame - the box turns green when the engine locks on.</span></li>
          <li><b>3</b><span>Capture <strong>center</strong>, then left, right, up and down. The bar shows how far you are.</span></li>
          <li><b>4</b><span>Five poses make the student matchable; extra accuracy samples only sharpen a borderline face.</span></li>
        </ul></div>
    </div>
    <div id="enrollment-list" class="stack"></div>`;

  $("#student-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const payload = { student_id: $("#student-id").value.trim(), full_name: $("#student-name").value.trim(),
      department: $("#student-dept").value.trim(), email: $("#student-email").value.trim() };
    const error = $("#student-form-error");
    if (!payload.student_id || payload.full_name.length < 2) {
      error.textContent = "Student ID and a full name of at least two characters are required."; return;
    }
    try {
      await api("/api/students", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      $("#student-form").reset(); error.textContent = "";
      await loadEnrollmentList(); toast("Student created.");
    } catch (failure) { error.textContent = failure.message; toast(failure.message, true); }
  });

  await loadEnrollmentList();
}

async function loadEnrollmentList() {
  const target = $("#enrollment-list");
  if (!target) return;
  try {
    const students = await api("/api/students");
    const groups = [
      { title: "Needs re-enrolment", filter: (s) => s.needs_reenrollment,
        note: "Created with the previous face engine. One fresh five-pose capture per student.",
        action: "Re-enroll", cls: "enroll-btn" },
      { title: "Needs enrollment", filter: (s) => !s.needs_reenrollment && s.sample_count === 0,
        note: "No face poses saved yet.", action: "Enroll", cls: "enroll-btn" },
      { title: "Improve accuracy", filter: (s) => !s.needs_reenrollment && s.sample_count > 0 && s.sample_count < 5,
        note: "Add the remaining poses for a stronger match.", action: "Add poses", cls: "enroll-btn" },
      { title: "Enrolled students", filter: (s) => !s.needs_reenrollment && s.sample_count >= 5,
        note: "All five standard poses are saved.", action: "Add accuracy sample", cls: "accuracy-btn" },
    ];
    target.innerHTML = groups.map((group) => {
      const items = students.filter(group.filter);
      if (!items.length) return "";
      return `<section class="card enrollment-group">
        <div class="page-head"><div><p class="eyebrow">QUEUE</p><h3>${group.title}</h3><p class="muted">${group.note}</p></div>
        <span class="badge">${items.length}</span></div>
        <div class="table-wrap"><table class="data-table"><thead><tr><th>Student</th><th>Department</th><th>Poses</th><th>Action</th></tr></thead>
        <tbody>${items.map((student) => `<tr>
          <td class="name-cell" data-label="Student"><strong>${escapeHtml(student.full_name)}</strong><small>${escapeHtml(student.student_id)}</small></td>
          <td data-label="Department">${escapeHtml(student.department || "—")}</td><td data-label="Poses">${student.sample_count}/5</td>
          <td class="actions" data-label="Action"><button class="secondary ${group.cls}" data-id="${student.id}" type="button">${group.action}</button></td>
        </tr>`).join("")}</tbody></table></div></section>`;
    }).join("") || '<div class="empty">No students yet.</div>';

    target.querySelectorAll(".enroll-btn").forEach((button) => {
      button.onclick = () => {
        const student = students.find((item) => item.id === Number(button.dataset.id));
        startEnrollment(student, button.dataset.id);
      };
    });
    target.querySelectorAll(".accuracy-btn").forEach((button) => {
      button.onclick = () => startEnrollment({ full_name: "accuracy sample" }, button.dataset.id, true);
    });
  } catch (error) {
    target.innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
  }
}

async function startEnrollment(student, studentPk, accuracyMode = false) {
  const target = $("#enrollment-list");
  const poses = ["center", "left", "right", "up", "down"];
  const missing = accuracyMode ? ["accuracy"] : poses.filter((pose) => !(student.sample_poses || []).includes(pose));
  let index = 0;

  target.innerHTML = `<div class="card enrollment-camera">
    <div class="page-head"><div><p class="eyebrow">${accuracyMode ? "EXTRA SAMPLE" : "FIVE-POSE CAPTURE"}</p>
      <h3>${escapeHtml(student.full_name || "")}</h3>
      <p id="enrollment-message" class="muted">Allow camera access. Keep one face inside the box.</p></div>
      <button id="cancel-enrollment" class="secondary" type="button">Cancel</button></div>
    <div class="stage"><video id="enrollment-video" autoplay playsinline muted></video><canvas id="enrollment-overlay"></canvas>
      <div class="brackets" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
      <div id="enrollment-hint" class="stage-hint">Starting camera…</div></div>
    <div class="progress" id="enrollment-progress-bar" hidden><i></i></div>
    <div class="capture-row"><button id="capture-enrollment" class="primary" type="button" disabled>
      ${accuracyMode ? "Capture accuracy sample" : `Capture ${missing[0] || "center"} pose`}</button></div>
    <p id="enrollment-progress" class="sample-status"></p></div>`;

  const video = $("#enrollment-video"), captureButton = $("#capture-enrollment");
  enrollmentCamera = new LiveCamera({ video, canvas: $("#enrollment-overlay"), mode: "preview",
    onStatus: (text) => { const hint = $("#enrollment-hint"); if (hint) hint.textContent = text; },
    onResult: (result) => {
      const message = $("#enrollment-message");
      if (!message) return;
      const count = (result.faces || []).length;
      message.textContent = count === 1 ? "One face in frame — good to capture."
        : count === 0 ? "No face detected yet." : `${count} faces detected — only one person should be in frame.`;
    } });
  const updateProgress = () => {
    const remaining = missing.slice(index);
    $("#enrollment-progress").innerHTML = accuracyMode
      ? '<span class="muted">Extra samples strengthen a borderline match.</span>'
      : `Pose ${index + 1} of ${missing.length}: ${missing[index] || "done"} `
        + remaining.map((pose) => `<span class="it ${pose === missing[index] ? "warn" : ""}">${escapeHtml(pose)}</span>`).join("");
    paintProgress($("#enrollment-progress-bar"), index, missing.length);
  };
  updateProgress();

  try { await enrollmentCamera.start(); captureButton.disabled = false; }
  catch (error) { $("#enrollment-message").textContent = "Camera permission is required for enrollment."; toast(error.message, true); }

  $("#cancel-enrollment").onclick = () => { enrollmentCamera.stop(); enrollmentCamera = null; loadEnrollmentList(); };

  captureButton.onclick = async () => {
    if (!video.videoWidth) return;
    captureButton.disabled = true;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.95));
    const form = new FormData();
    form.append("image", blob, `${missing[index] || "accuracy"}.jpg`);
    form.append("pose", accuracyMode ? "accuracy" : missing[index]);
    try {
      const result = await api(`/api/students/${studentPk}/enroll`, { method: "POST", body: form });
      $("#enrollment-message").textContent = result.message;
      if (accuracyMode) { captureButton.disabled = false; return; }
      index += 1;
      if (index >= missing.length) {
        enrollmentCamera.stop(); enrollmentCamera = null;
        toast("Enrollment complete."); loadEnrollmentList(); return;
      }
      captureButton.textContent = `Capture ${missing[index]} pose`;
      updateProgress();
      captureButton.disabled = false;
    } catch (error) {
      toast(error.message, true);
      $("#enrollment-message").textContent = error.message;
      captureButton.disabled = false;
    }
  };
}

/* -------------------------------------------------------------- students */

async function loadStudents() {
  const page = $("#page-students");
  try {
    const [students, archived] = await Promise.all([api("/api/students"), api("/api/students/archived")]);
    const needsPoses = students.filter((student) => student.sample_count < 5).length;
    const needsMail = students.filter((student) => !student.email).length;
    page.innerHTML = `
      <header class="page-head"><div><p class="eyebrow">ACTIVE RECORDS</p><h2>Students</h2>
        <p class="muted">Every enrolled student, their face samples and the address their report goes to.</p></div></header>
      <div class="stat-grid">
        <div class="stat"><b>${students.length}</b><span>Active</span></div>
        <div class="stat"><b>${needsPoses}</b><span>Short of poses</span></div>
        <div class="stat"><b>${needsMail}</b><span>No e-mail address</span></div>
        <div class="stat"><b>${archived.length}</b><span>Archived</span></div>
      </div>
      <div class="card"><div class="table-wrap"><table class="data-table">
        <thead><tr><th>Name</th><th>ID</th><th>Department</th><th>Samples</th><th>Engine</th><th>E-mail</th><th>Action</th></tr></thead>
        <tbody>${students.length ? students.map((student) => `<tr>
          <td class="name-cell" data-label="Name"><button class="text-button profile-btn" data-id="${student.id}">${escapeHtml(student.full_name)}</button></td>
          <td data-label="ID">${escapeHtml(student.student_id)}</td><td data-label="Department">${escapeHtml(student.department || "—")}</td>
          <td data-label="Samples">${student.sample_count}/5</td>
          <td data-label="Engine">${student.needs_reenrollment ? '<span class="badge bad">re-enrol</span>' : '<span class="badge ok">current</span>'}</td>
          <td data-label="E-mail">${student.email ? escapeHtml(student.email) : '<span class="badge">not set</span>'}</td>
          <td class="actions" data-label="Action"><button class="secondary edit-student-btn" data-id="${student.id}">Edit</button>
              ${student.email ? `<button class="secondary mail-btn" data-id="${student.id}">Send today</button>` : ""}
              <button class="danger archive-btn" data-id="${student.id}">Archive</button></td></tr>`).join("")
        : '<tr><td colspan="7" class="empty">No active students.</td></tr>'}</tbody></table></div></div>
      <div class="card"><h3>Archived students</h3><div class="table-wrap">
        <table class="data-table"><thead><tr><th>Name</th><th>ID</th><th>Archived</th><th>Action</th></tr></thead><tbody>
        ${archived.length ? archived.map((student) => { const at = student.archived_at ? clockTime(student.archived_at) : null; return `<tr><td class="name-cell" data-label="Name">${escapeHtml(student.full_name)}</td>
          <td data-label="ID">${escapeHtml(student.student_id)}</td><td class="time-cell" data-label="Archived">${at ? `${escapeHtml(at.time)}<small>${escapeHtml(at.day)}</small>` : "—"}</td>
          <td class="actions" data-label="Action"><button class="secondary restore-btn" data-id="${student.id}">Restore</button>
              <button class="danger permanent-delete-btn" data-id="${student.id}">Delete permanently</button></td></tr>`; }).join("")
        : '<tr><td colspan="4" class="empty">No archived students.</td></tr>'}</tbody></table></div></div>`;

    page.querySelectorAll(".edit-student-btn").forEach((button) => {
      button.onclick = () => openStudentEditor(students.find((item) => item.id === Number(button.dataset.id)), loadStudents);
    });
    page.querySelectorAll(".profile-btn").forEach((button) => { button.onclick = () => loadStudentProfile(Number(button.dataset.id)); });
    page.querySelectorAll(".mail-btn").forEach((button) => {
      button.onclick = () => sendDailyMail(Number(button.dataset.id), "", button);
    });
    page.querySelectorAll(".archive-btn").forEach((button) => {
      button.onclick = async () => { await api(`/api/students/${button.dataset.id}`, { method: "DELETE" }); toast("Student archived."); loadStudents(); };
    });
    page.querySelectorAll(".restore-btn").forEach((button) => {
      button.onclick = async () => { await api(`/api/students/${button.dataset.id}/restore`, { method: "POST" }); toast("Student restored."); loadStudents(); };
    });
    page.querySelectorAll(".permanent-delete-btn").forEach((button) => {
      button.onclick = async () => {
        if (!confirm("Permanently delete this archived student and their attendance history?")) return;
        await api(`/api/students/${button.dataset.id}/permanent`, { method: "DELETE" });
        toast("Student permanently deleted."); loadStudents();
      };
    });
  } catch (error) { page.innerHTML = `<div class="card"><p class="error">${escapeHtml(error.message)}</p></div>`; }
}

function openStudentEditor(student, onSaved) {
  const existing = $("#student-editor");
  if (existing) existing.remove();
  const editor = document.createElement("div");
  editor.id = "student-editor";
  editor.className = "card";
  editor.innerHTML = `<h3>Edit student</h3><form id="edit-student-form" class="form-grid">
    <label>Student ID<input id="edit-student-id" value="${escapeHtml(student.student_id)}" required></label>
    <label>Full name<input id="edit-student-name" value="${escapeHtml(student.full_name)}" required></label>
    <label>Department<input id="edit-student-dept" value="${escapeHtml(student.department)}"></label>
    <label>Email<input id="edit-student-email" type="email" value="${escapeHtml(student.email)}"></label>
    <div class="form-actions"><button class="primary">Save changes</button>
      <button id="cancel-edit" class="secondary" type="button">Cancel</button></div>
    <p id="edit-student-error" class="error"></p></form>`;
  const page = $("#page-students");
  page.insertBefore(editor, page.querySelector(".card"));
  $("#cancel-edit").onclick = () => editor.remove();
  $("#edit-student-form").onsubmit = async (event) => {
    event.preventDefault();
    try {
      await api(`/api/students/${student.id}`, { method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ student_id: $("#edit-student-id").value, full_name: $("#edit-student-name").value,
          department: $("#edit-student-dept").value, email: $("#edit-student-email").value }) });
      editor.remove(); toast("Student updated."); onSaved();
    } catch (error) { $("#edit-student-error").textContent = error.message; }
  };
}

async function loadStudentProfile(studentPk) {
  const page = $("#page-students");
  try {
    const profile = await api(`/api/students/${studentPk}/profile`);
    const poseChips = profile.sample_poses.length
      ? profile.sample_poses.map((pose) => `<span class="it ok">${escapeHtml(pose)}</span>`).join("")
      : '<span class="badge bad">no poses captured</span>';
    page.innerHTML = `
      <header class="page-head"><div><p class="eyebrow">STUDENT PROFILE</p><h2>${escapeHtml(profile.full_name)}</h2>
        <p class="muted">${escapeHtml(profile.student_id)} · ${escapeHtml(profile.department || "No department")}</p></div>
        <div class="page-actions"><button id="back-students" class="secondary">← All students</button></div></header>
      <div class="grid-two">
        <div class="card"><h3>Identity</h3><dl class="facts">
          <div><dt>E-mail</dt><dd>${profile.email ? escapeHtml(profile.email) : '<span class="badge bad">not set</span>'}</dd></div>
          <div><dt>Status</dt><dd>${profile.active ? '<span class="badge ok">active</span>' : '<span class="badge">archived</span>'}</dd></div>
          <div><dt>Enrolled</dt><dd>${profile.enrolled_at ? escapeHtml(clockTime(profile.enrolled_at).day) : "Not complete"}</dd></div>
        </dl></div>
        <div class="card"><h3>Face samples</h3><dl class="facts">
          <div><dt>Standard poses</dt><dd>${profile.sample_poses.length}/5</dd></div>
          <div><dt>Extra accuracy samples</dt><dd>${profile.accuracy_samples}</dd></div>
        </dl>
        <p class="sample-status">${poseChips}</p>
          ${profile.needs_reenrollment ? '<p class="warning">This student still holds legacy face data and will not be matched until re-enrolled.</p>' : ""}</div>
      </div>
      <div class="card"><h3>Attendance history</h3><div class="table-wrap">
        <table class="data-table"><thead><tr><th>Day</th><th>Marked at</th><th>Similarity</th>${profile.email ? "<th>E-mail</th>" : ""}</tr></thead><tbody>
        ${profile.attendance.length ? profile.attendance.map((row) => { const at = clockTime(row.first_seen_at); return `<tr><td data-label="Day">${escapeHtml(at.day)}</td>
          <td class="time-cell" data-label="Marked at">${escapeHtml(at.time)}</td><td data-label="Similarity">${Number(row.confidence).toFixed(3)}</td>
          ${profile.email ? `<td class="actions" data-label="E-mail"><button class="secondary day-mail-btn" data-day="${escapeHtml(row.attendance_date)}">Send</button></td>` : ""}</tr>`; }).join("")
        : `<tr><td colspan="${profile.email ? 4 : 3}" class="empty">No attendance records.</td></tr>`}</tbody></table></div>
        <div class="table-foot"><p class="muted">${profile.attendance.length ? `${profile.attendance.length} day(s) marked. "Send" re-sends that day's report now.` : "Attendance is marked once per student per day."}</p></div></div>
      <div class="card"><h3>Uniform history</h3><div class="table-wrap">
        <table class="data-table"><thead><tr><th>Checked</th><th>Shirt</th><th>Pants</th><th>Shoes</th><th>Overall</th><th>Coverage</th></tr></thead><tbody>
        ${profile.uniform_records.length ? profile.uniform_records.map((row) => { const at = clockTime(row.event_time); const tone = (state) => state === "present" ? "ok" : state === "wrong_colour" ? "bad" : "warn"; return `<tr><td class="time-cell" data-label="Checked">${escapeHtml(at.time)}<small>${escapeHtml(at.day)}</small></td>
          <td data-label="Shirt"><span class="it ${tone(row.uniform_shirt_status)}">${escapeHtml(statusLabel(row.uniform_shirt_status))}</span></td>
          <td data-label="Pants"><span class="it ${tone(row.uniform_pants_status)}">${escapeHtml(statusLabel(row.uniform_pants_status))}</span></td>
          <td data-label="Shoes"><span class="it ${tone(row.black_shoes_status)}">${escapeHtml(statusLabel(row.black_shoes_status))}</span></td>
          <td data-label="Overall"><span class="it ${row.overall_status === "complete" ? "ok" : "bad"}">${escapeHtml(statusLabel(row.overall_status))}</span></td>
          <td data-label="Coverage">${escapeHtml(row.coverage || "—")}</td></tr>`; }).join("")
        : '<tr><td colspan="6" class="empty">No uniform records.</td></tr>'}</tbody></table></div></div>`;
    $("#back-students").onclick = loadStudents;
    page.querySelectorAll(".day-mail-btn").forEach((button) => {
      button.onclick = () => sendDailyMail(studentPk, button.dataset.day, button);
    });
  } catch (error) { page.innerHTML = `<div class="card"><p class="error">${escapeHtml(error.message)}</p></div>`; }
}

/* ------------------------------------------------------------ attendance */

async function loadAttendance() {
  const page = $("#page-attendance");
  try {
    const rows = await api("/api/attendance");
    const today = rows.filter((row) => clockTime(row.first_seen_at).day === "Today").length;
    page.innerHTML = `
      <header class="page-head"><div><p class="eyebrow">RECORDS</p><h2>Attendance</h2>
        <p class="muted">Every student the kiosk has marked, newest first, in this computer's time zone.</p></div>
        <div class="page-actions">
          <a class="anchor-button secondary" href="/api/export/attendance.xlsx?tz_offset=${tzOffset()}">Export report</a>
          <a class="anchor-button text-link" href="/api/export/attendance.csv?tz_offset=${tzOffset()}">or plain CSV</a>
          <button class="danger" id="delete-today-attendance">Delete today's attendance</button></div></header>
      <div class="stat-grid">
        <div class="stat"><b>${rows.length}</b><span>Records held</span></div>
        <div class="stat"><b>${today}</b><span>Marked today</span></div>
        <div class="stat"><b>${new Set(rows.map((row) => row.department || "—")).size}</b><span>Departments</span></div>
      </div>
      <div class="card"><div class="table-wrap"><table class="data-table">
        <thead><tr><th>Marked</th><th>Student</th><th>Department</th><th>Similarity</th></tr></thead>
        <tbody>${rows.length ? rows.map((row) => { const at = clockTime(row.first_seen_at); return `<tr>
          <td class="time-cell" data-label="Marked">${escapeHtml(at.time)}<small>${escapeHtml(at.day)}</small></td>
          <td class="actor-cell" data-label="Student">${escapeHtml(row.full_name)}<small>${escapeHtml(row.student_id)}</small></td>
          <td data-label="Department">${escapeHtml(row.department || "—")}</td>
          <td data-label="Similarity">${Number(row.confidence || 0).toFixed(3)}</td></tr>`; }).join("")
        : '<tr><td colspan="4" class="empty">No attendance recorded yet.</td></tr>'}</tbody></table></div></div>
      <div class="table-foot"><p class="muted">${rows.length ? `Showing ${rows.length} record(s), newest first, in this computer's time zone.` : "Attendance is marked once per student per day."}</p></div>`;
    $("#delete-today-attendance").addEventListener("click", async () => {
      if (!confirm("Delete all attendance records for today? This cannot be undone.")) return;
      const result = await api("/api/attendance/today", { method: "DELETE" });
      toast(`${result.removed} record(s) deleted.`);
      loadAttendance();
    });
  } catch (error) { page.innerHTML = `<div class="card"><p class="error">${escapeHtml(error.message)}</p></div>`; }
}

/* --------------------------------------------------------------- uniform */

async function loadUniformRecords() {
  const page = $("#page-uniform");
  try {
    const [rows, status] = await Promise.all([api("/api/uniform-records"), api("/api/status")]);
    const counts = rows.reduce((summary, row) => {
      summary[row.overall_status] = (summary[row.overall_status] || 0) + 1; return summary;
    }, {});
    page.innerHTML = `
      <header class="page-head"><div><p class="eyebrow">COMPLIANCE</p><h2>Uniform compliance</h2>
        <p class="muted">Model: ${escapeHtml(status.uniform_available ? status.engines.uniform : "unavailable")}
        ${status.uniform_available ? "" : " — " + escapeHtml(status.uniform_error || "")}</p></div>
        <div class="page-actions"><a class="secondary anchor-button" href="/api/export/uniform.xlsx?tz_offset=${tzOffset()}">Export report</a>
        <a class="anchor-button text-link" href="/api/export/uniform.csv?tz_offset=${tzOffset()}">or plain CSV</a></div></header>
      <div class="stat-grid">
        ${Object.entries(counts).map(([name, count]) => `<div class="stat"><b>${count}</b><span>${escapeHtml(statusLabel(name))}</span></div>`).join("")
        || '<div class="stat"><b>0</b><span>No checks yet</span></div>'}
      </div>
      <div class="grid-two">
        <div class="card"><h3>Test the detector on a photo</h3>
          <p class="muted">Upload a full-body photo to see the boxes the model produces and the annotated result.</p>
          <input type="file" id="uniform-test-file" accept="image/*">
          <div id="uniform-test-result"></div></div>
        <div class="card"><h3>How a record is judged</h3>
          <dl class="facts">
            <div><dt>Present</dt><dd>seen on the student, right colour</dd></div>
            <div><dt>Wrong colour</dt><dd>garment found, not the uniform shade</dd></div>
            <div><dt>Not worn</dt><dd>seen in the room, not on the student</dd></div>
            <div><dt>Coverage</dt><dd>how much of the body the camera saw</dd></div>
          </dl></div>
      </div>
      <div class="card"><h3>Checks on record</h3><div class="table-wrap"><table class="data-table uniform-table">
        <thead><tr><th>Checked</th><th>Student</th><th>Items</th><th>Overall</th><th>Reason</th><th>Evidence</th></tr></thead><tbody>
        ${rows.length ? rows.map((row) => { const at = clockTime(row.event_time);
          const chips = UNIFORM_ITEMS.map(([key, short]) => { const state = row[`${key}_status`];
            const tone = state === "present" ? "ok" : state === "wrong_colour" ? "bad" : "warn";
            return `<span class="it ${tone}" title="${escapeHtml(short)}: ${escapeHtml(statusLabel(state))}">${escapeHtml(short)}</span>`; }).join("");
          const reason = row.failure_reason || "";
          return `<tr>
          <td class="time-cell" data-label="Checked">${escapeHtml(at.time)}<small>${escapeHtml(at.day)}</small></td>
          <td class="actor-cell" data-label="Student">${escapeHtml(row.full_name)}<small>${escapeHtml(row.student_id)}</small></td>
          <td class="item-cell" data-label="Items">${chips}</td>
          <td class="${row.overall_status === "complete" ? "ok" : row.overall_status === "colour_violation" ? "bad" : "warn"}" data-label="Overall">
            ${escapeHtml(statusLabel(row.overall_status))}<small>${escapeHtml(statusLabel(row.coverage))}</small></td>
          <td class="detail-cell" data-label="Reason" title="${escapeHtml(reason)}">${escapeHtml(reason.length > 74 ? `${reason.slice(0, 74)}…` : reason || "—")}</td>
          <td data-label="Evidence">${row.evidence_image_path ? `<a href="/${escapeHtml(row.evidence_image_path)}" target="_blank">photo</a>` : "—"}</td>
        </tr>`; }).join("") : '<tr><td colspan="6" class="empty">No uniform records yet.</td></tr>'}
        </tbody></table></div>
        <div class="table-foot"><p class="muted">Hover an item chip to read its full verdict; the reason column holds the rest.</p></div></div>`;

    $("#uniform-test-file").onchange = async (event) => {
      const file = event.target.files[0];
      if (!file) return;
      const form = new FormData();
      form.append("image", file);
      const box = $("#uniform-test-result");
      box.innerHTML = '<p class="muted">Analysing…</p>';
      try {
        const result = await api("/api/uniform/check?annotate=true", { method: "POST", body: form });
        const issues = (result.colour_issues || []).map((text) => `<li class="bad"><span>${escapeHtml(text)}</span><b></b></li>`).join("");
        const missing = (result.missing || []).map((text) => `<li class="warn"><span>not seen: ${escapeHtml(text)}</span><b></b></li>`).join("");
        const unworn = (result.not_worn || []).map((text) => `<li class="bad"><span>in the room, not worn: ${escapeHtml(text)}</span><b></b></li>`).join("");
        box.innerHTML = `<p class="muted">Overall: <b>${escapeHtml(statusLabel(result.overall_status))}</b> ·
          coverage: ${escapeHtml(statusLabel(result.coverage))} · items worn: ${(result.items || []).length}
          · items seen but not worn: ${(result.unworn || []).length}</p>
          ${(issues || missing || unworn) ? `<ul class="check-list">${issues}${unworn}${missing}</ul>` : '<p class="ok">All required items present in the right colours.</p>'}
          ${result.annotated_base64 ? `<img class="annotated" src="${result.annotated_base64}" alt="Annotated uniform check">` : ""}`;
      } catch (error) { box.innerHTML = `<p class="error">${escapeHtml(error.message)}</p>`; }
    };
  } catch (error) { page.innerHTML = `<div class="card"><p class="error">${escapeHtml(error.message)}</p></div>`; }
}

/* -------------------------------------------------------------- settings */

async function loadSettings() {
  const page = $("#page-settings");
  try {
    const [settings, dbs, diagnostics, email] = await Promise.all([
      api("/api/settings"), api("/api/data/databases"), api("/api/diagnostics"), api("/api/email")]);
    page.innerHTML = `
      <header class="page-head"><div><p class="eyebrow">SYSTEM</p><h2>Settings</h2>
        <p class="muted">Everything the kiosk and the engines read while they run. Saving takes effect from the next frame.</p></div></header>
      <div class="card"><h3>Recognition</h3>
        <form id="settings-form" class="form-grid">
          <label>Match threshold (cosine similarity, ${settings.threshold_range[0]}–${settings.threshold_range[1]})
            <input id="threshold" type="number" step="0.01" min="${settings.threshold_range[0]}" max="${settings.threshold_range[1]}" value="${settings.recognition_threshold}"></label>
          <label>Session minutes<input id="session-minutes" type="number" min="15" max="480" value="${settings.session_minutes}"></label>
          <label>Kiosk session length, seconds<input id="kiosk-session-seconds" type="number" min="10" max="180" value="${settings.kiosk_session_seconds ?? 30}"></label>
          <label>Hold the student for, seconds<input id="kiosk-hold-seconds" type="number" min="1" max="20" value="${settings.kiosk_session_hold_seconds ?? 4}"></label>
          <label>Show the result for, seconds<input id="kiosk-reset-seconds" type="number" min="1" max="20" value="${settings.kiosk_session_reset_seconds ?? 3}"></label>
          <div class="form-actions"><button class="primary">Save settings</button></div>
        </form>
        <p class="hint">Higher values are stricter. Engine: ${escapeHtml(settings.engine)} ·
          students needing re-enrolment: ${diagnostics.needs_reenrollment}</p>
        <p class="hint">The kiosk locks onto one student and fills their uniform checklist frame by
          frame. It stops when every item has been seen, when the student has been out of shot for the
          hold time, or when the session length runs out - whichever comes first - and then saves and
          sends what it gathered before looking for the next student.</p>
        <p id="settings-message" class="muted"></p></div>

      <div class="grid-two">
        <div class="card"><h3>Uniform detection</h3>
          <label class="switch-row"><input type="checkbox" id="uniform-evidence-enabled" ${settings.uniform_evidence_enabled ? "checked" : ""}>
            <span>Save an annotated evidence photo with boxes - one per student per day, kept encrypted inside the database</span></label>
          <label class="switch-row"><input type="checkbox" id="uniform-live-enabled" ${settings.live_uniform_enabled ? "checked" : ""}>
            <span>Run uniform checks during live scanning (turn off for more frames per second)</span></label>
          <div class="form-actions">
            <button id="save-uniform-settings" class="secondary">Save uniform settings</button>
            <button id="delete-uniform-evidence" class="danger">Delete evidence now</button></div>
          <p id="uniform-settings-message" class="muted"></p></div>

        <div class="card"><h3>Engine health</h3>
          <dl class="facts">
            <div><dt>Face engine</dt><dd><span class="badge ${diagnostics.recognition_available ? "ok" : "bad"}">${diagnostics.recognition_available ? "ready" : "not loaded"}</span></dd></div>
            <div><dt>Uniform engine</dt><dd><span class="badge ${diagnostics.uniform.available ? "ok" : "bad"}">${diagnostics.uniform.available ? "ready" : "unavailable"}</span></dd></div>
          </dl>
          ${diagnostics.uniform.error ? `<p class="hint">${escapeHtml(diagnostics.uniform.error)}</p>` : ""}
          ${diagnostics.recommendations.length
            ? `<ul class="check-list">${diagnostics.recommendations.map((text) => `<li class="hint"><span>${escapeHtml(text)}</span><b></b></li>`).join("")}</ul>`
            : `<p class="ok">No action needed.</p>`}
        </div>
      </div>

      <div class="card" id="email-card"></div>

      <div class="grid-two">
        <div class="card"><h3>Database management</h3>
          <div class="form-grid"><label>Database name<input id="db-name" value="${escapeHtml(dbs.active.replace(/\.db$/i, ""))}"></label>
            <div class="form-actions">
              <button id="create-db" class="secondary">Create DB</button>
              <button id="rename-db" class="secondary">Rename DB</button>
              <button id="backup-db" class="secondary">Backup DB</button></div></div>
          <div class="form-grid"><label>Add an existing database<input id="db-file" type="file" accept=".db,application/octet-stream"></label>
            <div class="form-actions"><button id="import-db" class="secondary">Add from file and open it</button></div></div>
          <p class="hint">A database forwarded from another laptop - over WhatsApp, e-mail or a pen
            drive - is chosen here, checked, and opened. Its students, attendance, uniform
            records and settings come across with it; nothing already in this folder is touched.</p>
          <p class="hint">Active database: ${escapeHtml(dbs.active)}</p>
          <div id="database-list" class="table-wrap"></div></div>

        <div class="card"><h3>Security</h3>
          <form id="password-form" class="stack">
            <label>Current password<input id="current-password" type="password" autocomplete="current-password"></label>
            <label>New password<input id="new-password" type="password" autocomplete="new-password"></label>
            <div class="form-actions"><button class="primary">Change password</button></div></form>
          <p id="password-message" class="muted"></p></div>
      </div>`;

    $("#database-list").innerHTML = `<table class="data-table"><thead><tr><th>Name</th><th>Size</th><th>Action</th></tr></thead>
      <tbody>${dbs.files.map((db) => { const inUse = db.filename === dbs.active; return `<tr><td class="name-cell" data-label="Name">${escapeHtml(db.name)}${inUse ? '<span class="badge ok">active</span>' : ""}</td>
        <td data-label="Size">${escapeHtml(db.size_display)}</td>
        <td class="actions" data-label="Action">${inUse ? '<span class="muted">in use</span>' : `<button class="secondary select-db" data-name="${escapeHtml(db.name)}">Use</button>`}</td></tr>`; }).join("")}</tbody></table>`;

    document.querySelectorAll(".select-db").forEach((button) => {
      button.onclick = async () => {
        await api("/api/data/databases/select", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: button.dataset.name }) });
        window.location.reload();
      };
    });
    $("#settings-form").addEventListener("submit", async (event) => {
      event.preventDefault();
      try {
        await api("/api/settings", { method: "PUT", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ recognition_threshold: Number($("#threshold").value),
                                 session_minutes: Number($("#session-minutes").value),
                                 kiosk_session_seconds: Number($("#kiosk-session-seconds").value),
                                 kiosk_session_hold_seconds: Number($("#kiosk-hold-seconds").value),
                                 kiosk_session_reset_seconds: Number($("#kiosk-reset-seconds").value) }) });
        $("#settings-message").textContent = "Settings saved. The kiosk uses them from the next frame.";
      } catch (error) { $("#settings-message").textContent = error.message; }
    });
    $("#password-form").addEventListener("submit", async (event) => {
      event.preventDefault();
      try {
        await api("/api/auth/change-password", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ current_password: $("#current-password").value, new_password: $("#new-password").value }) });
        $("#password-form").reset(); $("#password-message").textContent = "Password updated.";
      } catch (error) { $("#password-message").textContent = error.message; }
    });
    const databaseAction = (url, extra) => async () => {
      const name = $("#db-name").value.trim();
      if (!name) { toast("Enter a database name.", true); return; }
      try { await api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }) }); window.location.reload(); }
      catch (error) { toast(error.message, true); }
    };
    $("#create-db").onclick = databaseAction("/api/data/databases");
    $("#rename-db").onclick = databaseAction("/api/data/databases/rename");
    $("#backup-db").onclick = async () => {
      const response = await fetch("/api/data/backup", { credentials: "same-origin" });
      const blob = await response.blob();
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = (response.headers.get("content-disposition") || "").split("filename=")[1] || "attendance_backup.db";
      link.click();
      URL.revokeObjectURL(link.href);
      toast("Database backup downloaded.");
    };
    $("#import-db").onclick = async () => {
      const file = $("#db-file").files[0];
      if (!file) { toast("Choose the database file first.", true); return; }
      const body = new FormData();
      body.append("file", file);
      toast(`Reading ${file.name}...`);
      try {
        const result = await api("/api/data/databases/import", { method: "POST", body });
        toast(`Added ${result.active}. The console now shows its records.`);
        window.location.reload();
      } catch (error) { toast(error.message, true); }
    };
    $("#save-uniform-settings").onclick = async () => {
      try {
        await api("/api/uniform/settings", { method: "PUT", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ evidence_enabled: $("#uniform-evidence-enabled").checked,
                                 live_uniform_enabled: $("#uniform-live-enabled").checked }) });
        $("#uniform-settings-message").textContent = "Uniform settings saved.";
      } catch (error) { $("#uniform-settings-message").textContent = error.message; }
    };
    $("#delete-uniform-evidence").onclick = async () => {
      if (!confirm("Delete all saved uniform evidence images?")) return;
      const result = await api("/api/uniform/evidence", { method: "DELETE" });
      $("#uniform-settings-message").textContent = `${result.removed} evidence image(s) deleted.`;
    };
    renderEmailCard(email);
  } catch (error) { page.innerHTML = `<div class="card"><p class="error">${escapeHtml(error.message)}</p></div>`; }
}

/* ------------------------------------------------------- email notifications */

function emailPurpose(purpose) {
  // `daily_attendance#140824` is one visit's own message, which is what the
  // every-visit choice files; the operator reads the time, not the key.
  const [kind, at] = String(purpose || "").split("#");
  const name = { daily_attendance: "Daily attendance", connection_test: "Connection test" }[kind] || kind;
  if (!at || at.length < 6) return name;
  return `${name} · ${[at.slice(0, 2), at.slice(2, 4), at.slice(4, 6)].join(":")}`;
}

function emailOutboxHtml(rows) {
  if (!rows.length) return '<p class="empty">Nothing has been queued yet.</p>';
  const badge = (status) => `<span class="badge ${status === "sent" ? "ok" : status === "failed" ? "bad" : ""}">${escapeHtml(status)}</span>`;
  return `<table class="data-table"><thead><tr><th>Date</th><th>Student</th><th>To</th><th>Status</th>
    <th>Tries</th><th>Detail</th><th></th></tr></thead><tbody>${rows.map((row) => `<tr>
      <td class="time-cell" data-label="Date">${escapeHtml(row.send_date)}<small>${escapeHtml(emailPurpose(row.purpose))}</small></td>
      <td class="actor-cell" data-label="Student">${escapeHtml(row.full_name || "Sample")}<small>${escapeHtml(row.roll || emailPurpose(row.purpose))}</small></td>
      <td data-label="To">${escapeHtml(row.to_address)}</td><td data-label="Status">${badge(row.status)}</td>
      <td data-label="Tries">${row.attempts}</td>
      <td class="detail-cell" data-label="Detail">${escapeHtml(row.last_error || (row.sent_at ? `sent ${clockTime(row.sent_at).time}` : "")) || "—"}</td>
      <td class="actions" data-label="">${["failed", "sending"].includes(row.status)
        ? `<button class="secondary retry-email" data-id="${row.id}" type="button">Retry</button>` : ""}</td>
    </tr>`).join("")}</tbody></table>`;
}

function renderEmailCard(data) {
  const card = $("#email-card");
  if (!card) return;
  const mail = data.status;
  const counts = mail.counts || {};
  const value = (text) => escapeHtml(text ?? "");
  card.innerHTML = `
    <h3>Email (SMTP) — how alerts are sent</h3>
    <p class="muted">Use an app password (for example a Gmail App Password). Stored only on this
      machine, encrypted in this project's database with the same key as the face templates, and
      never sent back to the browser - leave the password field blank to keep the one on file.
      Google revokes app passwords on its own: if one that used to work starts being refused,
      create a new one at myaccount.google.com/apppasswords and save it here.</p>
    <form id="email-connection-form" class="form-grid">
      <label>SMTP host<input id="smtp-host" value="${value(mail.host)}" placeholder="smtp.gmail.com" autocomplete="off"></label>
      <label>Port<input id="smtp-port" type="number" min="1" max="65535" step="1" value="${mail.port}"></label>
      <label>Username<input id="smtp-user" value="${value(mail.username)}" placeholder="you@gmail.com" autocomplete="off"></label>
      <label>From address<input id="email-from" value="${value(mail.from_address)}" placeholder="you@gmail.com" autocomplete="off"></label>
      <label>Password / App password<input id="smtp-password" type="password" autocomplete="new-password"
        placeholder="${mail.password_set ? "(unchanged)" : "not set yet"}"></label>
      <label class="switch-row"><input type="checkbox" id="smtp-starttls" ${mail.starttls ? "checked" : ""}>
        <span>Use STARTTLS (port 587)</span></label>
      <div class="form-actions">
        <button class="primary" type="submit">Save Email Settings</button>
        <span id="email-connection-message" class="muted"></span>
      </div>
    </form>
    <p class="muted connection-line">
      <span>Password: <b>${mail.password_set
        ? `set · ${mail.password_source === "stored" ? "stored on this machine" : "from .env"}`
        : "not set"}</b></span>
      <span>Security: <b>${value(mail.security)}</b></span>
      <span>Sender name: <b>${value(mail.from_name)}</b></span>
      <span>Subject prefix: <b>${value(mail.subject_prefix || "none")}</b></span>
      <span>Support address: <b>${value(mail.support_address || "not set")}</b></span>
    </p>
    ${mail.configured ? "" : '<p class="warning">Fill in the mail server and sender address above, '
      + "or set FRS_SMTP_HOST and FRS_EMAIL_FROM in .env, then save.</p>"}

    <h3 class="section-title">Send a test email</h3>
    <form id="email-test-form" class="form-grid">
      <label>Test recipient<input id="email-test-address" type="email" placeholder="someone@example.com" required></label>
      <div class="form-actions">
        <button class="secondary" type="submit">Send Test</button>
        <span id="email-message" class="muted"></span>
      </div>
    </form>

    <h3 class="section-title">Delivery</h3>
    <p class="muted">One message per student, queued when their uniform check closes and sent by
      a background worker. A student only ever receives their own data. How often that happens is
      the choice below. A message the mail server will not take is retried ${mail.max_attempts}
      times and then shown as failed - to find which step is refusing it, run
      <code>scripts\\check_email_setup.py</code> in this folder.</p>
    <label class="switch-row"><input type="checkbox" id="email-enabled" ${mail.enabled ? "checked" : ""}>
      <span>Send the e-mail automatically</span></label>
    <label>How often is a student mailed?
      <select id="email-frequency">
        <option value="daily" ${mail.frequency === "every_visit" ? "" : "selected"}>Once a day - from their first visit</option>
        <option value="every_visit" ${mail.frequency === "every_visit" ? "selected" : ""}>Every visit - each time the kiosk recognises them</option>
      </select></label>
    <label class="switch-row"><input type="checkbox" id="email-evidence" ${mail.attach_evidence ? "checked" : ""}>
      <span>Attach the annotated uniform photo</span></label>
    <div class="stat-grid">
      <div class="stat"><b>${counts.queued || 0}</b><span>Waiting</span></div>
      <div class="stat"><b>${counts.sending || 0}</b><span>In flight</span></div>
      <div class="stat"><b>${counts.sent || 0}</b><span>Sent</span></div>
      <div class="stat"><b>${counts.failed || 0}</b><span>Failed</span></div>
    </div>
    <p class="hint">Retries stop after ${mail.max_attempts} tries · students with an e-mail address on file: ${mail.students_with_address}.</p>
    <div class="form-actions">
      <button id="save-email" class="secondary" type="button">Save delivery settings</button>
      <button id="flush-email" class="secondary" type="button">Send everything queued</button>
    </div>
    <div class="table-wrap">${emailOutboxHtml(data.outbox)}</div>`;

  const note = (text, bad) => {
    const box = $("#email-message");
    if (box) box.textContent = text;
    if (bad) toast(text, true);
  };
  const connected = (text) => { $("#email-connection-message").textContent = text; };
  $("#email-connection-form").onsubmit = async (event) => {
    event.preventDefault();
    const payload = {
      smtp_host: $("#smtp-host").value.trim(),
      smtp_port: Number($("#smtp-port").value),
      use_starttls: $("#smtp-starttls").checked,
      smtp_user: $("#smtp-user").value.trim(),
      email_from: $("#email-from").value.trim(),
      smtp_password: $("#smtp-password").value,
    };
    if (!payload.smtp_host) { connected("Enter a mail server name."); return; }
    if (!Number.isInteger(payload.smtp_port) || payload.smtp_port < 1 || payload.smtp_port > 65535) {
      connected("The port must be a number between 1 and 65535."); return;
    }
    connected("Saving…");
    try {
      await api("/api/email/connection", { method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload) });
      await renderEmailCard(await api("/api/email"));
      connected(payload.smtp_password ? "Mail settings saved, password stored." : "Mail settings saved.");
    } catch (error) { connected(error.message); toast(error.message, true); }
  };
  $("#save-email").onclick = async () => {
    try {
      await api("/api/email/settings", { method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: $("#email-enabled").checked,
                               attach_evidence: $("#email-evidence").checked,
                               frequency: $("#email-frequency").value }) });
      await renderEmailCard(await api("/api/email"));
      note("Delivery settings saved.");
    } catch (error) { note(error.message, true); }
  };
  $("#flush-email").onclick = async () => {
    note("Sending…");
    try {
      const report = await api("/api/email/flush", { method: "POST" });
      await renderEmailCard(await api("/api/email"));
      const message = report.skipped
        ? `Nothing sent (${report.skipped})${report.reason ? `: ${report.reason}` : ""}.`
          + (report.waiting ? ` ${report.waiting} kept their place and will try again.` : "")
        : `${report.sent} sent, ${report.failed} failed.`;
      note(message + (report.hint ? ` ${report.hint}` : ""));
    } catch (error) { note(error.message, true); }
  };
  $("#email-test-form").onsubmit = async (event) => {
    event.preventDefault();
    const address = $("#email-test-address").value.trim();
    note(`Sending a sample to ${address}…`);
    try {
      await api("/api/email/test", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ address }) });
      note(`Sample sent to ${address}. Check that inbox, including the spam folder.`);
    } catch (error) { note(error.message, true); }
  };
  card.querySelectorAll(".retry-email").forEach((button) => {
    button.onclick = async () => {
      try {
        await api(`/api/email/outbox/${button.dataset.id}/retry`, { method: "POST" });
        await renderEmailCard(await api("/api/email"));
        note("Message re-queued.");
      } catch (error) { note(error.message, true); }
    };
  });
}

/* ------------------------------------------------------------------ logs */
/*
 * The operator's question is always specific - "what happened to this student
 * today", "who changed the threshold", "why was that face refused" - so the page
 * filters on the server and pages the answer instead of loading a thousand rows
 * and hoping the eye finds it.
 */

const LOG_GROUPS = { attendance: "Attendance", students: "Students", "sign-in": "Sign-in",
                     data: "Databases", settings: "Settings", email: "E-mail", system: "System" };

const logState = { category: "", action: "", actor: "", q: "", since: "", until: "", limit: 60, offset: 0 };
let logTimer = null;

function readable(action) {
  const text = statusLabel(action);
  return text ? text.charAt(0).toUpperCase() + text.slice(1) : "—";
}

function localDate(daysAgo = 0) {
  const day = new Date(Date.now() - daysAgo * 864e5);
  return `${day.getFullYear()}-${String(day.getMonth() + 1).padStart(2, "0")}-${String(day.getDate()).padStart(2, "0")}`;
}

function logParams(limit, offset) {
  const params = new URLSearchParams({ tz_offset: String(tzOffset()), limit: String(limit), offset: String(offset) });
  for (const key of ["category", "action", "actor", "q", "since", "until"]) {
    if (logState[key]) params.set(key, logState[key]);
  }
  return params;
}

function renderLogShell() {
  const page = $("#page-audit");
  page.innerHTML = `
    <header class="page-head">
      <div><p class="eyebrow">OPERATIONS</p><h2>Logs</h2>
        <p class="muted">Every camera attempt and every console action, in one searchable record.</p></div>
      <div class="page-actions">
        <a class="secondary anchor-button" id="log-export" href="/api/export/audit.xlsx">Export what I see</a>
        <a class="anchor-button text-link" id="log-export-csv" href="/api/export/audit.csv">or plain CSV</a>
      </div>
    </header>
    <div class="card">
      <div class="log-bar">
        <label>Search<span class="log-search"><input id="log-q" type="search" autocomplete="off"
          placeholder="student id, name, database, or any word in the record"></span></label>
        <div class="form-actions">
          <button class="chip" id="log-today" type="button">Today</button>
          <button class="chip" id="log-week" type="button">Last 7 days</button>
          <button class="text-button" id="log-clear" type="button">Clear filters</button>
        </div>
      </div>
      <div class="chips" id="log-chips"></div>
      <div class="log-filters">
        <label>Action<select id="log-action"></select></label>
        <label>Who<select id="log-actor"></select></label>
        <label>From<input id="log-since" type="date"></label>
        <label>To<input id="log-until" type="date"></label>
        <label>Rows<select id="log-limit">
          <option>30</option><option selected>60</option><option>120</option><option>250</option>
        </select></label>
      </div>
      <p class="log-meta" id="log-meta"></p>
    </div>
    <div class="card">
      <div class="table-wrap" id="log-rows"></div>
      <div class="log-meta" id="log-pager"></div>
    </div>`;

  $("#log-q").value = logState.q;
  $("#log-since").value = logState.since;
  $("#log-until").value = logState.until;
  $("#log-limit").value = String(logState.limit);

  $("#log-q").addEventListener("input", (event) => {
    clearTimeout(logTimer);
    logTimer = setTimeout(() => { logState.q = event.target.value.trim(); logState.offset = 0; refreshLog(); }, 320);
  });
  $("#log-today").onclick = () => { logState.since = logState.until = localDate(); logState.offset = 0; syncDateInputs(); refreshLog(); };
  $("#log-week").onclick = () => { logState.since = localDate(6); logState.until = localDate(); logState.offset = 0; syncDateInputs(); refreshLog(); };
  $("#log-clear").onclick = () => {
    Object.assign(logState, { category: "", action: "", actor: "", q: "", since: "", until: "", offset: 0 });
    $("#log-q").value = ""; syncDateInputs(); renderLogShell(); refreshLog();
  };
  for (const key of ["action", "actor"]) {
    $(`#log-${key}`).addEventListener("change", (event) => { logState[key] = event.target.value; logState.offset = 0; refreshLog(); });
  }
  for (const key of ["since", "until"]) {
    $(`#log-${key}`).addEventListener("change", (event) => { logState[key] = event.target.value; logState.offset = 0; refreshLog(); });
  }
  $("#log-limit").addEventListener("change", (event) => { logState.limit = Number(event.target.value); logState.offset = 0; refreshLog(); });
}

function syncDateInputs() {
  $("#log-since").value = logState.since;
  $("#log-until").value = logState.until;
}

function paintLogChips(facets) {
  const counts = {};
  for (const item of facets.categories) counts[item.category] = item.count;
  const entries = [["", "All", facets.total], ...Object.keys(LOG_GROUPS).map((key) => [key, LOG_GROUPS[key], counts[key] || 0])];
  $("#log-chips").innerHTML = entries
    .filter(([, , count]) => count || logState.category === "")
    .map(([key, label, count]) => `<button type="button" class="chip${logState.category === key ? " active" : ""}"
      data-category="${key}">${label} <small>${count}</small></button>`).join("");
  $("#log-chips").querySelectorAll(".chip").forEach((chip) => {
    chip.onclick = () => {
      logState.category = chip.dataset.category;
      logState.action = "";
      logState.offset = 0;
      paintLogChips(facets);
      paintLogSelects(facets);
      refreshLog();
    };
  });
}

function paintLogSelects(facets) {
  const shown = facets.actions.filter((item) => !logState.category || item.category === logState.category);
  const grouped = {};
  for (const item of shown) (grouped[item.category] = grouped[item.category] || []).push(item);
  $("#log-action").innerHTML = '<option value="">Any action</option>'
    + Object.keys(grouped).sort().map((key) => `<optgroup label="${LOG_GROUPS[key] || key}">`
      + grouped[key].map((item) => `<option value="${escapeHtml(item.action)}"${item.action === logState.action ? " selected" : ""}>`
        + `${escapeHtml(readable(item.action))} (${item.count})</option>`).join("") + "</optgroup>").join("");
  $("#log-actor").innerHTML = '<option value="">Anyone</option>'
    + facets.actors.map((item) => `<option value="${escapeHtml(item.actor)}"${item.actor === logState.actor ? " selected" : ""}>`
      + `${escapeHtml(item.actor)} (${item.count})</option>`).join("");
}

function logTableHtml(rows) {
  if (!rows.length) return '<p class="empty">Nothing matches those filters.</p>';
  return `<table class="data-table"><thead><tr><th>When</th><th>Where</th><th>What</th><th>Who</th>
    <th>Detail</th><th>Score</th></tr></thead><tbody>${rows.map((row) => {
      const at = clockTime(row.at);
      return `<tr><td class="time-cell" data-label="When">${escapeHtml(at.time)}<small>${escapeHtml(at.day)}</small></td>
        <td data-label="Where"><span class="source-tag ${row.source === "camera" ? "camera" : ""}">${row.source === "camera" ? "Kiosk" : "Console"}</span></td>
        <td data-label="What">${escapeHtml(readable(row.action))}</td>
        <td class="actor-cell" data-label="Who">${escapeHtml(row.actor || "—")}</td>
        <td class="detail-cell" data-label="Detail">${escapeHtml(row.detail || "—")}</td>
        <td data-label="Score">${row.confidence == null ? "—" : Number(row.confidence).toFixed(3)}</td></tr>`;
    }).join("")}</tbody></table>`;
}

async function refreshLog() {
  const page = $("#page-audit");
  if (!page || !$("#log-rows")) return;
  try {
    const data = await api(`/api/audit?${logParams(logState.limit, logState.offset).toString()}`);
    paintLogChips(data.facets);
    paintLogSelects(data.facets);
    $("#log-rows").innerHTML = logTableHtml(data.rows);
    const from = data.total ? data.offset + 1 : 0;
    $("#log-meta").innerHTML = data.facets.last_at
      ? `<span>Recorded between <b>${escapeHtml(logStamp(data.facets.first_at))}</b> and
         <b>${escapeHtml(logStamp(data.facets.last_at))}</b> local time.</span>`
      : "<span>Nothing has been recorded yet.</span>";
    $("#log-pager").innerHTML = `
      <span>${from}–${Math.min(data.offset + data.rows.length, data.total)} of ${data.total}</span>
      <div class="form-actions">
        <button class="secondary" id="log-prev" type="button" ${data.offset ? "" : "disabled"}>Newer</button>
        <button class="secondary" id="log-next" type="button"
          ${data.offset + data.rows.length >= data.total ? "disabled" : ""}>Older</button>
      </div>`;
    const logFilters = logParams(20000, 0).toString();
    $("#log-export").href = `/api/export/audit.xlsx?${logFilters}`;
    $("#log-export-csv").href = `/api/export/audit.csv?${logFilters}`;
    $("#log-prev").onclick = () => { logState.offset = Math.max(0, logState.offset - logState.limit); refreshLog(); };
    $("#log-next").onclick = () => { logState.offset += logState.limit; refreshLog(); };
  } catch (error) {
    $("#log-rows").innerHTML = `<p class="error">${escapeHtml(error.message)}</p>`;
  }
}

async function loadAudit() {
  renderLogShell();
  await refreshLog();
}

/* ------------------------------------------------------------------- boot */

async function boot() {
  initThemeToggle();
  if ($("#public-view")) await initPublicPage();
  if ($("#login-form")) await initLoginPage();
  if ($("#app-view")) {
    try { showApp(await api("/api/auth/me")); }
    catch { window.location.href = "/login"; }
  }
}

boot();
