"use strict";

/* Timbre — frontend application */
(() => {
  const $ = (id) => document.getElementById(id);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const VIDEO_EXTS = new Set(["mp4", "mov", "mkv", "webm", "avi", "m4v", "mpg", "mpeg", "ts", "flv"]);
  const STAGE_ORDER = ["queued", "preparing", "transcribing", "chunking", "indexing", "ready"];
  const STAGE_LABELS = {
    queued: "Queued",
    preparing: "Preparing",
    transcribing: "Transcribing",
    chunking: "Chunking",
    indexing: "Indexing",
    ready: "Ready",
  };

  const state = {
    config: null,
    health: null,
    library: [],
    media: null,
    segments: [],
    messages: [],
    waveform: null,
    pollTimer: null,
    libraryTimer: null,
    uploadXhr: null,
    uploading: false,
    stream: null,
    streaming: false,
    autoSeek: true,
    activeSegment: -1,
    objectUrl: null,
    waveformProgress: 0,
    lastTop: null,
    homeScroll: 0,
  };

  const els = {
    engineDot: $("engine-dot"),
    engineText: $("engine-status-text"),
    libraryCount: $("library-count"),
    libraryBtn: $("library-btn"),
    newUploadBtn: $("new-upload-btn"),
    homeView: $("home-view"),
    workspaceView: $("workspace-view"),
    dropzone: $("dropzone"),
    fileInput: $("file-input"),
    uploadProgress: $("upload-progress"),
    uploadFilename: $("upload-filename"),
    uploadPercent: $("upload-percent"),
    uploadBar: $("upload-bar"),
    uploadStatus: $("upload-status"),
    libraryGrid: $("library-grid"),
    libraryEmpty: $("library-empty"),
    libraryMeta: $("library-meta"),
    footer: $("footer"),
    backBtn: $("back-btn"),
    mediaTitle: $("media-title"),
    mediaMeta: $("media-meta"),
    mediaStatus: $("media-status"),
    deleteMediaBtn: $("delete-media-btn"),
    mediaFrame: $("media-frame"),
    videoPlayer: $("video-player"),
    audioPlayer: $("audio-player"),
    audioStage: $("audio-stage"),
    audioTitle: $("audio-title"),
    audioSubtitle: $("audio-subtitle"),
    waveform: $("waveform"),
    audioPlay: $("audio-play"),
    audioCurrent: $("audio-current"),
    audioTrack: $("audio-track"),
    audioProgress: $("audio-progress"),
    audioTotal: $("audio-total"),
    processingStage: $("processing-stage"),
    processingKicker: $("processing-kicker"),
    processingTitle: $("processing-title"),
    processingBarMain: $("processing-bar-main"),
    processingMessageMain: $("processing-message-main"),
    stepper: $("stepper"),
    mediaError: $("media-error"),
    mediaErrorText: $("media-error-text"),
    retryBtn: $("retry-btn"),
    seekFlash: $("seek-flash"),
    seekFlashTime: $("seek-flash-time"),
    stagePulse: $("stage-pulse"),
    stageStateText: $("stage-state-text"),
    stageTiming: $("stage-timing"),
    transcriptToggle: $("transcript-toggle"),
    processingInline: $("processing-inline"),
    processingBar: $("processing-bar"),
    processingMessage: $("processing-message"),
    segmentCount: $("segment-count"),
    transcriptList: $("transcript-list"),
    chatScroll: $("chat-scroll"),
    chatEmpty: $("chat-empty"),
    suggestions: $("suggestions"),
    chatMessages: $("chat-messages"),
    chatForm: $("chat-form"),
    chatInput: $("chat-input"),
    sendBtn: $("send-btn"),
    autoSeekToggle: $("autoseek-toggle"),
    clearChat: $("clear-chat"),
    composerHintText: $("composer-hint-text"),
    toasts: $("toasts"),
  };

  /* ------------------------------------------------------------------ */
  /* Utilities                                                          */
  /* ------------------------------------------------------------------ */

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function escapeAttr(value) {
    return escapeHtml(value).replace(/`/g, "&#96;");
  }

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  function formatTimestamp(seconds) {
    const total = Math.max(0, Math.floor(Number(seconds) || 0));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  function formatDuration(seconds) {
    const value = Number(seconds);
    if (!Number.isFinite(value) || value <= 0) return "—";
    const total = Math.round(value);
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
    if (m > 0) return `${m}m ${String(s).padStart(2, "0")}s`;
    return `${s}s`;
  }

  function formatBytes(bytes) {
    const value = Number(bytes);
    if (!Number.isFinite(value) || value <= 0) return "—";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let index = 0;
    let size = value;
    while (size >= 1024 && index < units.length - 1) {
      size /= 1024;
      index += 1;
    }
    return `${size >= 100 || index === 0 ? Math.round(size) : size.toFixed(1)} ${units[index]}`;
  }

  function formatRelative(iso) {
    if (!iso) return "—";
    const date = new Date(iso.endsWith("Z") ? iso : `${iso}Z`);
    if (Number.isNaN(date.getTime())) return "—";
    const diff = (Date.now() - date.getTime()) / 1000;
    if (diff < 60) return "just now";
    if (diff < 3600) return `${Math.floor(diff / 60)} min ago`;
    if (diff < 86400) return `${Math.floor(diff / 3600)} hr ago`;
    if (diff < 604800) return `${Math.floor(diff / 86400)} d ago`;
    return date.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  }

  function extensionOf(name) {
    const index = String(name || "").lastIndexOf(".");
    return index >= 0 ? name.slice(index + 1).toLowerCase() : "";
  }

  function isVideoMedia(media) {
    if (!media) return false;
    if (media.media_type === "video") return true;
    if (media.media_type === "audio") return false;
    return VIDEO_EXTS.has(extensionOf(media.filename));
  }

  function titleOf(filename) {
    const name = String(filename || "Recording");
    const dot = name.lastIndexOf(".");
    const base = dot > 0 ? name.slice(0, dot) : name;
    return base.replace(/[_-]+/g, " ").replace(/\s+/g, " ").trim() || name;
  }

  function hashString(value) {
    let hash = 2166136261;
    for (let i = 0; i < value.length; i += 1) {
      hash ^= value.charCodeAt(i);
      hash = Math.imul(hash, 16777619);
    }
    return hash >>> 0;
  }

  function seededBars(seed, count) {
    let value = hashString(seed) || 1;
    const bars = [];
    for (let i = 0; i < count; i += 1) {
      value = (Math.imul(value, 1664525) + 1013904223) >>> 0;
      const unit = (value % 1000) / 1000;
      const envelope = Math.sin((Math.PI * (i + 1)) / (count + 1));
      bars.push(Math.round(16 + unit * 64 * (0.4 + envelope * 0.6)));
    }
    return bars;
  }

  function debounce(fn, wait) {
    let timer = null;
    return (...args) => {
      clearTimeout(timer);
      timer = setTimeout(() => fn(...args), wait);
    };
  }

  function statusLabel(media) {
    if (!media) return "Ready";
    if (media.status === "ready") return "Ready";
    if (media.status === "error") return "Failed";
    return STAGE_LABELS[media.stage] || "Processing";
  }

  /* ------------------------------------------------------------------ */
  /* API                                                                */
  /* ------------------------------------------------------------------ */

  async function api(path, options = {}) {
    const response = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    let payload = null;
    const text = await response.text();
    if (text) {
      try {
        payload = JSON.parse(text);
      } catch {
        payload = { detail: text.slice(0, 400) };
      }
    }
    if (!response.ok) {
      const message =
        (payload && (payload.detail || payload.message)) ||
        `Request failed (${response.status})`;
      throw new Error(typeof message === "string" ? message : JSON.stringify(message));
    }
    return payload;
  }

  function toast(message, kind = "info", timeout = 4200) {
    const icons = { info: "i-spark", success: "i-shield", error: "i-alert" };
    const node = document.createElement("div");
    node.className = `toast${kind === "error" ? " is-error" : kind === "success" ? " is-success" : ""}`;
    node.innerHTML = `
      <svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#${icons[kind] || icons.info}"></use></svg>
      <span>${escapeHtml(message)}</span>`;
    els.toasts.appendChild(node);
    setTimeout(() => {
      node.style.opacity = "0";
      node.style.transform = "translateY(6px)";
      node.style.transition = "opacity .2s ease, transform .2s ease";
      setTimeout(() => node.remove(), 240);
    }, timeout);
  }

  /* ------------------------------------------------------------------ */
  /* Engine status / config                                             */
  /* ------------------------------------------------------------------ */

  async function loadHealth() {
    try {
      const health = await api("/api/health");
      state.health = health;
      renderHealth();
    } catch {
      els.engineDot.className = "status-dot is-error";
      els.engineText.textContent = "Engine offline";
    }
  }

  function renderHealth() {
    const health = state.health;
    if (!health) return;
    const problems = [];
    if (!health.cohere) problems.push("Cohere key");
    if (!health.gemini) problems.push("Gemini key");
    if (!health.asr_ready) problems.push("ASR model");

    els.engineDot.className = "status-dot";
    if (problems.length) {
      els.engineDot.classList.add("is-warn");
      els.engineText.textContent = `${problems.join(" · ")} not ready`;
      els.engineText.title = "Some services are not configured. Check the README and .env.";
    } else {
      els.engineText.textContent = health.asr_model ? `Engine ready · ${health.asr_model}` : "Engine ready";
      els.engineText.title = `Embeddings: ${health.embedding_model || "—"}\nAnswers: ${health.gemini_model || "—"}`;
    }
  }

  async function loadConfig() {
    try {
      state.config = await api("/api/config");
    } catch {
      state.config = { max_upload_mb: 2048 };
    }
  }

  /* ------------------------------------------------------------------ */
  /* Routing                                                            */
  /* ------------------------------------------------------------------ */

  function route() {
    const hash = location.hash || "#/";
    const match = hash.match(/^#\/m\/([a-zA-Z0-9_-]+)/);
    if (match) {
      openWorkspace(match[1]);
    } else {
      showHome();
    }
  }

  function navigate(hash) {
    if (location.hash === hash) route();
    else location.hash = hash;
  }

  function showHome() {
    closeStream();
    stopPolling();
    state.media = null;
    state.segments = [];
    state.messages = [];
    document.body.classList.remove("workspace");
    els.workspaceView.hidden = true;
    els.homeView.hidden = false;
    els.footer.hidden = false;
    els.libraryCount.textContent = String(state.library.length);
    loadLibrary();
    requestAnimationFrame(() => window.scrollTo({ top: state.homeScroll || 0, behavior: "auto" }));
  }

  /* ------------------------------------------------------------------ */
  /* Library                                                            */
  /* ------------------------------------------------------------------ */

  async function loadLibrary({ quiet = false } = {}) {
    try {
      const data = await api("/api/media");
      state.library = data.items || [];
      renderLibrary();
      els.libraryCount.textContent = String(state.library.length);
      scheduleLibraryRefresh();
    } catch (error) {
      if (!quiet) toast(`Could not load library: ${error.message}`, "error");
    }
  }

  function scheduleLibraryRefresh() {
    clearTimeout(state.libraryTimer);
    const busy = state.library.some((item) => item.status === "queued" || item.status === "processing");
    if (busy && !els.homeView.hidden) {
      state.libraryTimer = setTimeout(() => loadLibrary({ quiet: true }), 3500);
    }
  }

  function renderLibrary() {
    const items = state.library;
    els.libraryEmpty.hidden = items.length > 0;
    els.libraryGrid.innerHTML = "";

    const totalSeconds = items.reduce((sum, item) => sum + (Number(item.duration) || 0), 0);
    els.libraryMeta.textContent = items.length
      ? `${items.length} recording${items.length === 1 ? "" : "s"} · ${formatDuration(totalSeconds)} of audio`
      : "Empty";

    const fragment = document.createDocumentFragment();
    for (const media of items) {
      fragment.appendChild(mediaCard(media));
    }
    els.libraryGrid.appendChild(fragment);
  }

  function mediaCard(media) {
    const type = isVideoMedia(media) ? "video" : "audio";
    const card = document.createElement("article");
    card.className = "media-card";
    card.dataset.type = type;
    card.dataset.id = media.id;
    card.tabIndex = 0;
    card.setAttribute("role", "button");
    card.setAttribute("aria-label", `Open ${media.filename}`);

    const bars = seededBars(media.id, 42);
    const barsHtml = bars
      .map((height) => `<i style="height:${height}%"></i>`)
      .join("");
    const processing = media.status === "queued" || media.status === "processing";
    const progress = clamp(Number(media.progress) || 0, 0, 100);

    card.innerHTML = `
      <div class="media-thumb">
        <span class="thumb-icon">
          <svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#${type === "video" ? "i-film" : "i-wave"}"></use></svg>
        </span>
        <span class="thumb-status">
          <span class="status-pill status-${escapeAttr(media.status || "ready")}">${escapeHtml(statusLabel(media))}</span>
        </span>
        <div class="thumb-bars" aria-hidden="true">${barsHtml}</div>
      </div>
      <div class="media-card-body">
        <h3 class="media-card-title" title="${escapeAttr(media.filename)}">${escapeHtml(titleOf(media.filename))}</h3>
        <div class="media-card-meta">
          <span>${formatDuration(media.duration)}</span>
          <span class="dot"></span>
          <span>${escapeHtml((media.language || (type === "video" ? "video" : "audio")).toUpperCase())}</span>
          <span class="dot"></span>
          <span>${formatRelative(media.created_at)}</span>
        </div>
        ${processing ? `<div class="card-progress"><span style="width:${progress}%"></span></div>` : ""}
      </div>
      <button class="card-delete" type="button" title="Delete recording" aria-label="Delete ${escapeAttr(media.filename)}">
        <svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#i-trash"></use></svg>
      </button>`;

    card.addEventListener("click", (event) => {
      if (event.target.closest(".card-delete")) return;
      state.homeScroll = window.scrollY;
      navigate(`#/m/${media.id}`);
    });
    card.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        state.homeScroll = window.scrollY;
        navigate(`#/m/${media.id}`);
      }
    });
    card.querySelector(".card-delete").addEventListener("click", async (event) => {
      event.stopPropagation();
      await deleteMedia(media, { fromCard: true });
    });
    return card;
  }

  async function deleteMedia(media, { fromCard = false } = {}) {
    const name = titleOf(media.filename);
    if (!window.confirm(`Delete “${name}”? Its transcript and conversation will be removed too.`)) {
      return false;
    }
    try {
      await api(`/api/media/${media.id}`, { method: "DELETE" });
      state.library = state.library.filter((item) => item.id !== media.id);
      renderLibrary();
      els.libraryCount.textContent = String(state.library.length);
      toast("Recording deleted.", "success");
      if (!fromCard) navigate("#/");
      return true;
    } catch (error) {
      toast(error.message, "error");
      return false;
    }
  }

  /* ------------------------------------------------------------------ */
  /* Upload                                                             */
  /* ------------------------------------------------------------------ */

  function openFilePicker() {
    if (state.uploading) return;
    els.fileInput.click();
  }

  function setUploadVisible(visible) {
    els.uploadProgress.hidden = !visible;
  }

  function uploadFile(file) {
    if (!file || state.uploading) return;
    const maxMb = Number(state.config?.max_upload_mb) || 2048;
    if (file.size > maxMb * 1024 * 1024) {
      toast(`That file is larger than the ${maxMb} MB limit.`, "error");
      return;
    }
    if (file.size === 0) {
      toast("That file is empty.", "error");
      return;
    }

    state.uploading = true;
    setUploadVisible(true);
    els.uploadFilename.textContent = file.name;
    els.uploadPercent.textContent = "0%";
    els.uploadBar.style.width = "0%";
    els.uploadStatus.textContent = "Sending to the studio…";

    const form = new FormData();
    form.append("file", file, file.name);

    const xhr = new XMLHttpRequest();
    state.uploadXhr = xhr;
    xhr.open("POST", "/api/media");
    xhr.responseType = "json";

    xhr.upload.onprogress = (event) => {
      if (!event.lengthComputable) return;
      const percent = clamp((event.loaded / event.total) * 100, 0, 100);
      els.uploadPercent.textContent = `${Math.round(percent)}%`;
      els.uploadBar.style.width = `${percent}%`;
      if (percent >= 99.5) els.uploadStatus.textContent = "Upload complete. Preparing…";
      else els.uploadStatus.textContent = `${formatBytes(event.loaded)} of ${formatBytes(event.total)}`;
    };

    xhr.onerror = () => {
      state.uploading = false;
      state.uploadXhr = null;
      els.uploadStatus.textContent = "Upload failed. Check your connection and try again.";
      toast("Upload failed. Check your connection and try again.", "error");
    };

    xhr.onabort = () => {
      state.uploading = false;
      state.uploadXhr = null;
      setUploadVisible(false);
    };

    xhr.onload = () => {
      state.uploading = false;
      state.uploadXhr = null;
      const payload = xhr.response;
      if (xhr.status >= 200 && xhr.status < 300 && payload && payload.id) {
        els.uploadBar.style.width = "100%";
        els.uploadPercent.textContent = "100%";
        els.uploadStatus.textContent = "Queued. Opening the studio…";
        state.homeScroll = window.scrollY;
        loadLibrary({ quiet: true });
        setTimeout(() => {
          setUploadVisible(false);
          navigate(`#/m/${payload.id}`);
        }, 420);
      } else {
        const detail = (payload && (payload.detail || payload.message)) || `Upload failed (${xhr.status}).`;
        els.uploadStatus.textContent = String(detail);
        toast(String(detail), "error");
      }
    };

    xhr.send(form);
  }

  function setupDropzone() {
    const zone = els.dropzone;
    zone.addEventListener("click", openFilePicker);
    zone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        openFilePicker();
      }
    });
    els.fileInput.addEventListener("change", () => {
      const file = els.fileInput.files?.[0];
      els.fileInput.value = "";
      if (file) uploadFile(file);
    });

    let dragDepth = 0;
    const activate = () => zone.classList.add("is-dragging");
    const deactivate = () => zone.classList.remove("is-dragging");

    ["dragenter", "dragover", "dragleave", "drop"].forEach((name) => {
      window.addEventListener(name, (event) => event.preventDefault());
    });
    zone.addEventListener("dragenter", (event) => {
      event.preventDefault();
      dragDepth += 1;
      activate();
    });
    zone.addEventListener("dragleave", () => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (!dragDepth) deactivate();
    });
    zone.addEventListener("drop", (event) => {
      event.preventDefault();
      dragDepth = 0;
      deactivate();
      const file = event.dataTransfer?.files?.[0];
      if (file) uploadFile(file);
    });
  }

  /* ------------------------------------------------------------------ */
  /* Workspace                                                          */
  /* ------------------------------------------------------------------ */

  async function openWorkspace(mediaId) {
    closeStream();
    stopPolling();
    if (state.media?.id !== mediaId) {
      state.segments = [];
      state.messages = [];
      state.waveform = null;
      state.activeSegment = -1;
      state.lastTop = null;
    }
    state.media = null;
    document.body.classList.add("workspace");
    els.homeView.hidden = true;
    els.workspaceView.hidden = false;
    els.footer.hidden = true;
    window.scrollTo({ top: 0, behavior: "auto" });
    resetWorkspace();
    await loadMedia(mediaId, { initial: true });
  }

  function resetWorkspace() {
    els.mediaTitle.textContent = "Loading recording…";
    els.mediaMeta.innerHTML = "";
    els.mediaStatus.className = "status-pill status-queued";
    els.mediaStatus.textContent = "Loading";
    els.deleteMediaBtn.disabled = true;
    els.videoPlayer.hidden = true;
    els.videoPlayer.removeAttribute("src");
    els.videoPlayer.load();
    els.audioPlayer.pause();
    els.audioPlayer.removeAttribute("src");
    els.audioPlayer.load();
    els.audioStage.hidden = true;
    els.audioStage.classList.remove("is-playing");
    els.processingStage.hidden = true;
    els.mediaError.hidden = true;
    els.transcriptList.innerHTML = "";
    els.transcriptList.classList.add("is-empty");
    els.segmentCount.textContent = "";
    els.chatMessages.innerHTML = "";
    els.chatEmpty.hidden = false;
    setChatEnabled(false);
    els.chatInput.value = "";
    els.chatInput.style.height = "";
    els.stageStateText.textContent = "Loading";
    els.stagePulse.className = "pulse-dot is-processing";
    els.stageTiming.textContent = "";
    els.processingInline.hidden = true;
    els.seekFlash.hidden = true;
    els.transcriptToggle.textContent = "Hide transcript";
    els.transcriptList.classList.remove("is-collapsed");
  }

  async function loadMedia(mediaId, { initial = false, quiet = false } = {}) {
    try {
      const media = await api(`/api/media/${mediaId}`);
      const previous = state.media;
      state.media = media;
      renderMedia(media, { initial });

      if (media.status === "ready") {
        stopPolling();
        if (initial || !state.segments.length) {
          await loadTranscript(mediaId);
          await loadMessages(mediaId);
        }
        if (!state.waveform && !isVideoMedia(media)) {
          loadWaveform(mediaId);
        }
        if (previous && (previous.status === "queued" || previous.status === "processing")) {
          toast("Recording ready. Ask it anything.", "success");
        }
      } else if (media.status === "error") {
        stopPolling();
        renderMediaError(media);
      } else {
        startPolling(mediaId);
      }
    } catch (error) {
      stopPolling();
      if (!quiet) {
        toast(error.message, "error");
        if (initial) navigate("#/");
      }
    }
  }

  function startPolling(mediaId) {
    stopPolling();
    state.pollTimer = setTimeout(async function tick() {
      if (!state.media || state.media.id !== mediaId || els.workspaceView.hidden) return;
      await loadMedia(mediaId, { quiet: true });
    }, 1500);
  }

  function stopPolling() {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }

  function renderMedia(media, { initial = false } = {}) {
    const type = isVideoMedia(media) ? "video" : "audio";
    els.mediaTitle.textContent = titleOf(media.filename);
    els.mediaTitle.title = media.filename;

    const meta = [];
    if (media.duration) meta.push(formatDuration(media.duration));
    if (media.language) meta.push(`<span class="lang">${escapeHtml(media.language)}</span>`);
    if (media.size_bytes) meta.push(formatBytes(media.size_bytes));
    if (media.chunk_count) meta.push(`${media.chunk_count} passages`);
    if (media.asr_model) meta.push(escapeHtml(media.asr_model));
    meta.push(type);
    els.mediaMeta.innerHTML = meta
      .map((item) => (item.startsWith("<span") ? item : `<span>${item}</span>`))
      .join('<span class="dot"></span>');

    els.mediaStatus.className = `status-pill status-${media.status || "processing"}`;
    els.mediaStatus.textContent = statusLabel(media);
    els.deleteMediaBtn.disabled = media.status === "queued" || media.status === "processing";

    const processing = media.status === "queued" || media.status === "processing";
    els.processingStage.hidden = !processing;
    els.mediaError.hidden = true;
    els.processingInline.hidden = !processing;

    if (processing) {
      els.videoPlayer.hidden = true;
      els.audioStage.hidden = true;
      els.videoPlayer.pause();
      els.audioPlayer.pause();
      els.stagePulse.className = "pulse-dot is-processing";
      els.stageStateText.textContent = STAGE_LABELS[media.stage] || "Processing";
      els.stageTiming.textContent = `${Math.round(Number(media.progress) || 0)}%`;
      setChatEnabled(false);
      renderProcessing(media);
      return;
    }

    if (media.status === "error") {
      els.processingStage.hidden = true;
      els.processingInline.hidden = true;
      els.videoPlayer.hidden = true;
      els.audioStage.hidden = true;
      els.stagePulse.className = "pulse-dot is-error";
      els.stageStateText.textContent = "Processing failed";
      els.stageTiming.textContent = "";
      setChatEnabled(false);
      renderMediaError(media);
      return;
    }

    els.processingStage.hidden = true;
    els.processingInline.hidden = true;
    els.stagePulse.className = "pulse-dot";
    els.stageStateText.textContent = "Ready";
    els.stageTiming.textContent = media.duration ? formatDuration(media.duration) : "";
    setChatEnabled(true);

    if (type === "video") {
      els.audioStage.hidden = true;
      els.videoPlayer.hidden = false;
      if (initial || !els.videoPlayer.src || els.videoPlayer.dataset.mediaId !== media.id) {
        setupVideo(media);
      }
    } else {
      els.videoPlayer.hidden = true;
      els.videoPlayer.pause();
      els.audioStage.hidden = false;
      els.audioTitle.textContent = titleOf(media.filename);
      els.audioSubtitle.textContent = [
        media.language ? media.language.toUpperCase() : null,
        media.duration ? formatDuration(media.duration) : null,
        media.chunk_count ? `${media.chunk_count} passages` : null,
      ]
        .filter(Boolean)
        .join(" · ");
      if (initial || !els.audioPlayer.src || els.audioPlayer.dataset.mediaId !== media.id) {
        setupAudio(media);
      }
    }
  }

  function renderProcessing(media) {
    const progress = clamp(Number(media.progress) || 0, 0, 100);
    const stage = media.stage || "queued";
    const titles = {
      queued: "Queued for the studio…",
      preparing: "Extracting the audio…",
      transcribing: "Listening for every word…",
      chunking: "Finding the natural breaks…",
      indexing: "Building the search index…",
    };
    const messages = {
      queued: "Waiting for a free worker.",
      preparing: "Separating speech from silence and preparing playback.",
      transcribing: "Egyptian Arabic and English, with timestamps for every phrase.",
      chunking: "Cutting at pauses so each passage stays coherent.",
      indexing: "Embedding passages and building the keyword index.",
    };

    els.processingKicker.textContent = progress > 0 ? `${Math.round(progress)}% complete` : "Preparing your recording";
    els.processingTitle.textContent = titles[stage] || "Working on your recording…";
    els.processingBarMain.style.width = `${progress}%`;
    els.processingMessageMain.textContent = media.message || messages[stage] || "Working…";
    els.processingBar.style.width = `${progress}%`;
    els.processingMessage.textContent = media.message || messages[stage] || "Working…";

    const activeIndex = STAGE_ORDER.indexOf(stage);
    $$(".stepper span", els.stepper).forEach((node) => {
      const nodeStage = node.dataset.stage;
      const index = STAGE_ORDER.indexOf(nodeStage);
      node.classList.toggle("is-done", index > -1 && index < activeIndex);
      node.classList.toggle("is-active", nodeStage === stage);
    });
  }

  function renderMediaError(media) {
    els.mediaError.hidden = false;
    els.mediaErrorText.textContent =
      media.error || "Something went wrong while preparing this recording.";
    els.retryBtn.disabled = false;
    els.chatEmpty.hidden = false;
    setChatEnabled(false);
  }

  /* ------------------------------------------------------------------ */
  /* Playback                                                           */
  /* ------------------------------------------------------------------ */

  function player() {
    return isVideoMedia(state.media) ? els.videoPlayer : els.audioPlayer;
  }

  function setupVideo(media) {
    const video = els.videoPlayer;
    video.dataset.mediaId = media.id;
    video.poster = media.poster_url || "";
    video.src = media.playback_url;
    video.load();
    video.onloadedmetadata = () => {
      els.stageTiming.textContent = formatDuration(video.duration);
    };
    video.ontimeupdate = onTimeUpdate;
    video.onplay = () => {
      els.stageStateText.textContent = "Playing";
    };
    video.onpause = () => {
      if (state.media?.status === "ready") els.stageStateText.textContent = "Ready";
    };
    video.onended = () => {
      if (state.media?.status === "ready") els.stageStateText.textContent = "Ready";
    };
    video.onerror = () => {
      if (video.error) toast("The video could not be loaded for playback.", "error");
    };
  }

  function setupAudio(media) {
    const audio = els.audioPlayer;
    audio.dataset.mediaId = media.id;
    audio.src = media.playback_url;
    audio.load();
    audio.ontimeupdate = () => {
      onTimeUpdate();
      updateAudioProgress();
    };
    audio.onloadedmetadata = () => {
      els.audioTotal.textContent = formatTimestamp(audio.duration);
      els.stageTiming.textContent = formatDuration(audio.duration);
      drawWaveform(state.waveformProgress);
    };
    audio.onplay = () => {
      els.audioStage.classList.add("is-playing");
      els.stageStateText.textContent = "Playing";
    };
    audio.onpause = () => {
      els.audioStage.classList.remove("is-playing");
      if (state.media?.status === "ready") els.stageStateText.textContent = "Ready";
    };
    audio.onended = () => {
      els.audioStage.classList.remove("is-playing");
      if (state.media?.status === "ready") els.stageStateText.textContent = "Ready";
    };
    audio.onerror = () => {
      if (audio.error) toast("The audio could not be loaded for playback.", "error");
    };
    els.audioTotal.textContent = formatTimestamp(media.duration || 0);
    els.audioCurrent.textContent = "00:00";
    els.audioProgress.style.width = "0%";
  }

  function updateAudioProgress() {
    const audio = els.audioPlayer;
    const duration = Number.isFinite(audio.duration) ? audio.duration : Number(state.media?.duration) || 0;
    const ratio = duration > 0 ? clamp(audio.currentTime / duration, 0, 1) : 0;
    els.audioProgress.style.width = `${ratio * 100}%`;
    els.audioCurrent.textContent = formatTimestamp(audio.currentTime);
    els.audioTrack.setAttribute("aria-valuenow", String(Math.round(ratio * 100)));
    state.waveformProgress = ratio;
    if (!isVideoMedia(state.media)) drawWaveform(ratio);
  }

  function onTimeUpdate() {
    const current = player().currentTime || 0;
    if (els.audioStage.hidden === false && state.media && !isVideoMedia(state.media)) {
      els.audioCurrent.textContent = formatTimestamp(current);
    }
    updateActiveSegment(current);
  }

  function toggleAudio() {
    const audio = els.audioPlayer;
    if (audio.paused) {
      audio.play().catch(() => toast("Playback could not start.", "error"));
    } else {
      audio.pause();
    }
  }

  function seekTo(seconds, { play = false, flash = true } = {}) {
    const media = state.media;
    if (!media || media.status !== "ready") return;
    const target = clamp(Number(seconds) || 0, 0, Math.max(0, (Number(media.duration) || 0) - 0.05));
    const active = player();
    const apply = () => {
      try {
        active.currentTime = target;
      } catch {
        /* metadata may not be ready yet */
      }
    };
    if (active.readyState < 1) {
      active.addEventListener("loadedmetadata", apply, { once: true });
    } else {
      apply();
    }
    if (play) {
      active.play().catch(() => {});
    }
    if (flash) {
      els.seekFlash.hidden = false;
      els.seekFlashTime.textContent = formatTimestamp(target);
      els.seekFlash.style.animation = "none";
      void els.seekFlash.offsetWidth;
      els.seekFlash.style.animation = "";
      clearTimeout(seekTo.timer);
      seekTo.timer = setTimeout(() => {
        els.seekFlash.hidden = true;
      }, 2600);
    }
    updateActiveSegment(target);
    const index = segmentIndexAt(target);
    if (index >= 0) {
      const node = els.transcriptList.querySelector(`[data-index="${index}"]`);
      if (node) node.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }

  function segmentIndexAt(seconds) {
    const segments = state.segments;
    let low = 0;
    let high = segments.length - 1;
    let found = -1;
    while (low <= high) {
      const mid = (low + high) >> 1;
      const segment = segments[mid];
      if (seconds < Number(segment.start)) high = mid - 1;
      else if (seconds > Number(segment.end)) low = mid + 1;
      else {
        found = mid;
        break;
      }
    }
    if (found === -1 && segments.length) {
      // Between two segments: keep the previous one highlighted.
      for (let i = segments.length - 1; i >= 0; i -= 1) {
        if (Number(segments[i].start) <= seconds) return i;
      }
    }
    return found;
  }

  function updateActiveSegment(seconds) {
    if (!state.segments.length) return;
    const index = segmentIndexAt(seconds);
    if (index === state.activeSegment) return;
    state.activeSegment = index;
    const nodes = els.transcriptList.querySelectorAll(".segment");
    nodes.forEach((node, nodeIndex) => {
      node.classList.toggle("is-active", nodeIndex === index);
    });
    if (index >= 0) {
      const node = nodes[index];
      if (node && !els.transcriptList.classList.contains("is-collapsed")) {
        const listRect = els.transcriptList.getBoundingClientRect();
        const nodeRect = node.getBoundingClientRect();
        const outside = nodeRect.top < listRect.top + 8 || nodeRect.bottom > listRect.bottom - 8;
        if (outside) node.scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
    }
  }

  /* ------------------------------------------------------------------ */
  /* Waveform                                                           */
  /* ------------------------------------------------------------------ */

  async function loadWaveform(mediaId) {
    try {
      const data = await api(`/api/media/${mediaId}/waveform`);
      state.waveform = Array.isArray(data.peaks) ? data.peaks : [];
      drawWaveform(state.waveformProgress);
    } catch {
      state.waveform = [];
    }
  }

  function drawWaveform(progress = 0) {
    const canvas = els.waveform;
    if (!canvas || canvas.offsetParent === null) return;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    const gap = 2;
    const targetBars = Math.max(24, Math.floor(rect.width / 3));
    const source = state.waveform && state.waveform.length
      ? state.waveform
      : seededBars(String(state.media?.id || "wave"), targetBars).map((value) => value / 100);
    const count = Math.min(source.length, targetBars);
    const step = source.length / count;
    const barWidth = Math.max(1, (rect.width - gap * (count - 1)) / count);
    const middle = rect.height / 2;
    const playedX = rect.width * clamp(progress, 0, 1);

    for (let i = 0; i < count; i += 1) {
      const from = Math.floor(i * step);
      const to = Math.max(from + 1, Math.floor((i + 1) * step));
      let amplitude = 0;
      for (let index = from; index < to && index < source.length; index += 1) {
        amplitude = Math.max(amplitude, Number(source[index]) || 0);
      }
      amplitude = clamp(amplitude, 0, 1);
      const height = Math.max(2, amplitude * (rect.height - 10));
      const x = i * (barWidth + gap);
      const played = x <= playedX;
      const gradient = ctx.createLinearGradient(0, middle - height / 2, 0, middle + height / 2);
      if (played) {
        gradient.addColorStop(0, "rgba(244, 205, 141, 0.95)");
        gradient.addColorStop(1, "rgba(231, 185, 120, 0.55)");
      } else {
        gradient.addColorStop(0, "rgba(243, 239, 230, 0.34)");
        gradient.addColorStop(1, "rgba(243, 239, 230, 0.09)");
      }
      ctx.fillStyle = gradient;
      const y = middle - height / 2;
      const radius = Math.min(barWidth / 2, 1.5);
      ctx.beginPath();
      ctx.roundRect(x, y, barWidth, height, radius);
      ctx.fill();
    }
  }

  const redrawWaveform = debounce(() => drawWaveform(state.waveformProgress), 120);

  /* ------------------------------------------------------------------ */
  /* Transcript                                                         */
  /* ------------------------------------------------------------------ */

  async function loadTranscript(mediaId) {
    try {
      const media = await api(`/api/media/${mediaId}`);
      state.segments = Array.isArray(media.segments) ? media.segments : [];
      renderTranscript();
    } catch (error) {
      toast(`Could not load transcript: ${error.message}`, "error");
    }
  }

  function renderTranscript() {
    const list = els.transcriptList;
    list.innerHTML = "";
    els.segmentCount.textContent = state.segments.length
      ? `${state.segments.length} segments`
      : "";
    list.classList.toggle("is-empty", state.segments.length === 0);
    state.activeSegment = -1;

    if (!state.segments.length) return;
    const fragment = document.createDocumentFragment();
    state.segments.forEach((segment, index) => {
      const node = document.createElement("button");
      node.type = "button";
      node.className = "segment";
      node.dataset.index = String(index);
      node.innerHTML = `
        <span class="segment-time">${formatTimestamp(segment.start)}</span>
        <span class="segment-text" dir="auto">${escapeHtml(segment.text)}</span>`;
      node.addEventListener("click", () => {
        seekTo(Number(segment.start), { play: false });
      });
      fragment.appendChild(node);
    });
    list.appendChild(fragment);
  }

  /* ------------------------------------------------------------------ */
  /* Chat                                                               */
  /* ------------------------------------------------------------------ */

  function setChatEnabled(enabled) {
    els.chatInput.disabled = !enabled;
    els.sendBtn.disabled = !enabled && !state.streaming;
    if (!enabled) {
      els.composerHintText.textContent = state.media?.status === "error"
        ? "This recording failed to process."
        : "Available once the recording is ready.";
    } else {
      els.composerHintText.textContent = "Answers are limited to this recording.";
    }
  }

  function setStreaming(value) {
    state.streaming = value;
    els.chatForm.classList.toggle("is-streaming", value);
    els.sendBtn.setAttribute("aria-label", value ? "Stop answer" : "Send question");
    if (value) {
      els.sendBtn.disabled = false;
      els.composerHintText.textContent = "Timbre is answering… click stop to cancel.";
    } else {
      els.sendBtn.disabled = !(state.media && state.media.status === "ready");
      els.composerHintText.textContent = "Answers are limited to this recording.";
    }
  }

  function closeStream() {
    if (state.stream) {
      try {
        state.stream.abort();
      } catch {
        /* already closed */
      }
      state.stream = null;
    }
    if (state.streaming) setStreaming(false);
  }

  async function loadMessages(mediaId) {
    try {
      const data = await api(`/api/media/${mediaId}/messages`);
      state.messages = Array.isArray(data.items) ? data.items : [];
      renderMessages();
    } catch (error) {
      toast(`Could not load conversation: ${error.message}`, "error");
    }
  }

  function renderMessages() {
    els.chatMessages.innerHTML = "";
    els.chatEmpty.hidden = state.messages.length > 0;
    state.messages.forEach((message) => appendMessageNode(message));
    scrollChat(true);
  }

  function appendMessageNode(message) {
    const node = message.role === "user" ? userMessageNode(message) : assistantMessageNode(message);
    els.chatMessages.appendChild(node);
    return node;
  }

  function userMessageNode(message) {
    const node = document.createElement("div");
    node.className = "msg msg-user";
    node.innerHTML = `<div class="bubble" dir="auto">${escapeHtml(message.content).replace(/\n/g, "<br>")}</div>`;
    return node;
  }

  function assistantMessageNode(message) {
    const node = document.createElement("div");
    node.className = "msg msg-assistant";
    node.innerHTML = `
      <div class="assistant-head">
        <span class="assistant-dot" aria-hidden="true"></span>
        <span class="assistant-name">Timbre</span>
      </div>
      <div class="assistant-content" dir="auto"></div>
      <div class="assistant-sources" hidden></div>
      <div class="assistant-meta" hidden></div>
      <div class="chat-error" hidden></div>`;
    const content = node.querySelector(".assistant-content");
    content.innerHTML = renderMarkdown(message.content || "");
    if (!message.content) content.innerHTML = '<span class="typing" aria-label="Thinking"><i></i><i></i><i></i></span>';
    renderSources(node, message.sources || []);
    renderAssistantMeta(node, {
      sources: message.sources || [],
      top: message.top_start != null ? { start: message.top_start, end: message.top_end } : null,
      pending: Boolean(message.pending),
    });
    return node;
  }

  function renderSources(node, sources) {
    const container = node.querySelector(".assistant-sources");
    if (!container) return;
    if (!sources || !sources.length) {
      container.hidden = true;
      container.innerHTML = "";
      return;
    }
    const chips = sources.slice(0, 4).map((source, index) => {
      const start = Number(source.start) || 0;
      const score = Number(source.rerank_score ?? source.hybrid_score ?? 0);
      const scoreLabel = score > 0 ? `${Math.round(clamp(score, 0, 1) * 100)}%` : `#${index + 1}`;
      const title = String(source.text || "").slice(0, 240);
      return `<button type="button" class="source-chip" data-time="${start}" title="${escapeAttr(title)}">
        <b>${formatTimestamp(start)}</b><span>${scoreLabel}</span>
      </button>`;
    });
    container.innerHTML = `<span class="sources-label">Sources</span>${chips.join("")}`;
    container.hidden = false;
  }

  function renderAssistantMeta(node, { sources = [], top = null, timings = null, rerankUsed = false, pending = false } = {}) {
    const container = node.querySelector(".assistant-meta");
    if (!container) return;
    const parts = [];
    if (sources.length) parts.push(`${sources.length} source${sources.length === 1 ? "" : "s"}`);
    if (rerankUsed) parts.push("reranked");
    if (timings) {
      if (timings.retrieval_ms) parts.push(`search ${Math.round(timings.retrieval_ms)} ms`);
      if (timings.generation_ms) parts.push(`answer ${(timings.generation_ms / 1000).toFixed(1)} s`);
    } else if (top && top.start != null) {
      parts.push(`top source ${formatTimestamp(top.start)}`);
    }
    if (pending) parts.push("thinking");
    if (!parts.length) {
      container.hidden = true;
      return;
    }
    container.innerHTML = parts.map((part) => `<span>${escapeHtml(part)}</span>`).join('<span class="dot"></span>');
    container.hidden = false;
  }

  function renderMarkdown(text) {
    const escaped = escapeHtml(text || "").replace(/\r\n/g, "\n");
    const lines = escaped.split("\n");
    const blocks = [];
    let list = null;

    const inline = (value) => {
      let html = value
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?]|$)/g, "$1<em>$2</em>");
      html = html.replace(
        /\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?/g,
        (match, stamp) => `<button type="button" class="ts-inline" data-time="${timestampToSeconds(stamp)}">${stamp}</button>`
      );
      return html;
    };

    const flushList = () => {
      if (list) {
        blocks.push(`<ul>${list.map((item) => `<li>${inline(item)}</li>`).join("")}</ul>`);
        list = null;
      }
    };

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        flushList();
        continue;
      }
      const bullet = line.match(/^[-•]\s+(.*)$/);
      if (bullet) {
        if (!list) list = [];
        list.push(bullet[1]);
        continue;
      }
      const numbered = line.match(/^\d+[.)]\s+(.*)$/);
      if (numbered) {
        if (!list) list = [];
        list.push(numbered[1]);
        continue;
      }
      flushList();
      const heading = line.match(/^#{1,4}\s+(.*)$/);
      if (heading) {
        blocks.push(`<h4>${inline(heading[1])}</h4>`);
        continue;
      }
      blocks.push(`<p>${inline(line)}</p>`);
    }
    flushList();
    return blocks.join("") || "";
  }

  function timestampToSeconds(stamp) {
    const parts = String(stamp).split(":").map((value) => Number(value) || 0);
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    return parts[0] * 60 + parts[1];
  }

  function isNearBottom() {
    const el = els.chatScroll;
    return el.scrollHeight - el.scrollTop - el.clientHeight < 140;
  }

  function scrollChat(force = false) {
    if (force || isNearBottom()) {
      els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
    }
  }

  function resizeComposer() {
    const input = els.chatInput;
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 128)}px`;
  }

  async function sendQuestion(rawQuestion) {
    const question = String(rawQuestion || "").trim();
    const media = state.media;
    if (!question || !media || media.status !== "ready" || state.streaming) return;

    els.chatInput.value = "";
    resizeComposer();
    els.chatEmpty.hidden = true;

    const userMessage = { role: "user", content: question, created_at: new Date().toISOString() };
    state.messages.push(userMessage);
    appendMessageNode(userMessage);

    const assistant = {
      role: "assistant",
      content: "",
      sources: [],
      top: null,
      timings: null,
      rerankUsed: false,
      pending: true,
    };
    state.messages.push(assistant);
    const node = appendMessageNode(assistant);
    const contentNode = node.querySelector(".assistant-content");
    const errorNode = node.querySelector(".chat-error");
    let receivedAny = false;

    scrollChat(true);
    setStreaming(true);
    const controller = new AbortController();
    state.stream = controller;

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ media_id: media.id, question }),
        signal: controller.signal,
      });

      if (!response.ok || !response.body) {
        let detail = `Request failed (${response.status})`;
        try {
          const payload = await response.json();
          if (payload?.detail) detail = payload.detail;
        } catch {
          /* ignore */
        }
        throw new Error(detail);
      }

      await readEventStream(response, (event, data) => {
        if (event === "meta") {
          assistant.sources = Array.isArray(data.sources) ? data.sources : [];
          assistant.top = data.top || null;
          assistant.timings = data.timings || null;
          assistant.rerankUsed = Boolean(data.rerank_used);
          renderSources(node, assistant.sources);
          renderAssistantMeta(node, {
            sources: assistant.sources,
            top: assistant.top,
            timings: assistant.timings,
            rerankUsed: assistant.rerankUsed,
            pending: true,
          });
          if (state.autoSeek && assistant.top && assistant.top.start != null) {
            seekTo(Number(assistant.top.start), { flash: true });
          }
        } else if (event === "token") {
          if (!receivedAny) {
            receivedAny = true;
            contentNode.innerHTML = "";
            renderAssistantMeta(node, {
              sources: assistant.sources,
              top: assistant.top,
              timings: assistant.timings,
              rerankUsed: assistant.rerankUsed,
              pending: false,
            });
          }
          assistant.content += data.text || "";
          contentNode.innerHTML = renderMarkdown(assistant.content);
          scrollChat();
        } else if (event === "error") {
          errorNode.textContent = data.message || "The answer could not be completed.";
          errorNode.hidden = false;
          scrollChat();
        } else if (event === "done") {
          if (!receivedAny && data.answer) {
            receivedAny = true;
            contentNode.innerHTML = "";
            assistant.content = data.answer;
            contentNode.innerHTML = renderMarkdown(assistant.content);
          }
          assistant.timings = data.timings || assistant.timings;
          if (data.error) {
            errorNode.textContent = data.error;
            errorNode.hidden = false;
          }
        }
      });
    } catch (error) {
      if (error.name !== "AbortError") {
        errorNode.textContent = error.message || "Something went wrong.";
        errorNode.hidden = false;
        if (!receivedAny) {
          contentNode.innerHTML = '<p class="muted">No answer was returned.</p>';
        }
        scrollChat();
      }
    } finally {
      if (state.stream === controller) state.stream = null;
      assistant.pending = false;
      if (!assistant.content && !receivedAny) {
        contentNode.innerHTML = errorNode.hidden
          ? '<p class="muted">The answer was stopped.</p>'
          : "";
      } else {
        contentNode.innerHTML = renderMarkdown(assistant.content);
      }
      renderAssistantMeta(node, {
        sources: assistant.sources,
        top: assistant.top,
        timings: assistant.timings,
        rerankUsed: assistant.rerankUsed,
        pending: false,
      });
      setStreaming(false);
      scrollChat();
    }
  }

  async function readEventStream(response, onEvent) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary = buffer.indexOf("\n\n");
      while (boundary >= 0) {
        const block = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        let event = "message";
        const dataLines = [];
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
        }
        if (dataLines.length) {
          let data = {};
          try {
            data = JSON.parse(dataLines.join("\n"));
          } catch {
            data = {};
          }
          onEvent(event, data);
        }
        boundary = buffer.indexOf("\n\n");
      }
    }
  }

  async function clearConversation() {
    if (!state.media) return;
    if (state.streaming) closeStream();
    try {
      await api(`/api/media/${state.media.id}/messages`, { method: "DELETE" });
      state.messages = [];
      renderMessages();
      els.chatEmpty.hidden = false;
      els.chatInput.focus();
    } catch (error) {
      toast(error.message, "error");
    }
  }

  /* ------------------------------------------------------------------ */
  /* Actions                                                            */
  /* ------------------------------------------------------------------ */

  async function retryCurrentMedia() {
    if (!state.media) return;
    const mediaId = state.media.id;
    els.retryBtn.disabled = true;
    try {
      await api(`/api/media/${mediaId}/retry`, { method: "POST" });
      state.segments = [];
      state.messages = [];
      state.waveform = null;
      resetWorkspace();
      await loadMedia(mediaId, { initial: true });
    } catch (error) {
      els.retryBtn.disabled = false;
      toast(error.message, "error");
    }
  }

  function toggleTranscript() {
    const collapsed = els.transcriptList.classList.toggle("is-collapsed");
    els.transcriptToggle.textContent = collapsed ? "Show transcript" : "Hide transcript";
  }

  /* ------------------------------------------------------------------ */
  /* Events                                                             */
  /* ------------------------------------------------------------------ */

  function bindEvents() {
    window.addEventListener("hashchange", route);
    window.addEventListener("resize", redrawWaveform);

    $("brand-link").addEventListener("click", (event) => {
      event.preventDefault();
      navigate("#/");
    });

    els.libraryBtn.addEventListener("click", () => {
      if (location.hash === "#/" || location.hash === "") {
        document.querySelector(".library-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
      } else {
        navigate("#/");
        setTimeout(() => {
          document.querySelector(".library-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
        }, 220);
      }
    });

    els.newUploadBtn.addEventListener("click", () => {
      if (location.hash === "#/" || location.hash === "") {
        openFilePicker();
      } else {
        navigate("#/");
        setTimeout(openFilePicker, 260);
      }
    });

    els.backBtn.addEventListener("click", () => navigate("#/"));

    els.deleteMediaBtn.addEventListener("click", async () => {
      if (!state.media) return;
      const deleted = await deleteMedia(state.media);
      if (deleted) navigate("#/");
    });

    els.retryBtn.addEventListener("click", retryCurrentMedia);
    els.transcriptToggle.addEventListener("click", toggleTranscript);

    els.autoSeekToggle.addEventListener("change", () => {
      state.autoSeek = els.autoSeekToggle.checked;
      try {
        localStorage.setItem("timbre.autoSeek", state.autoSeek ? "1" : "0");
      } catch {
        /* private mode */
      }
      toast(state.autoSeek ? "Auto-seek is on." : "Auto-seek is off.", "info", 2200);
    });

    els.audioPlay.addEventListener("click", toggleAudio);

    els.audioTrack.addEventListener("click", (event) => {
      const audio = els.audioPlayer;
      const duration = Number.isFinite(audio.duration) ? audio.duration : Number(state.media?.duration) || 0;
      if (!duration) return;
      const rect = els.audioTrack.getBoundingClientRect();
      const ratio = clamp((event.clientX - rect.left) / rect.width, 0, 1);
      audio.currentTime = ratio * duration;
      updateAudioProgress();
    });

    els.audioTrack.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      event.preventDefault();
      const delta = event.key === "ArrowRight" ? 5 : -5;
      const audio = els.audioPlayer;
      audio.currentTime = clamp((audio.currentTime || 0) + delta, 0, audio.duration || 0);
      updateAudioProgress();
    });

    els.waveform.addEventListener("click", (event) => {
      const audio = els.audioPlayer;
      const duration = Number.isFinite(audio.duration) ? audio.duration : Number(state.media?.duration) || 0;
      if (!duration) return;
      const rect = els.waveform.getBoundingClientRect();
      const ratio = clamp((event.clientX - rect.left) / rect.width, 0, 1);
      audio.currentTime = ratio * duration;
      updateAudioProgress();
    });

    els.chatForm.addEventListener("submit", (event) => {
      event.preventDefault();
      if (state.streaming) {
        closeStream();
        return;
      }
      sendQuestion(els.chatInput.value);
    });

    els.chatInput.addEventListener("input", resizeComposer);
    els.chatInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (!state.streaming) sendQuestion(els.chatInput.value);
      }
    });

    els.suggestions.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-suggestion]");
      if (!button || state.streaming) return;
      els.chatInput.value = button.dataset.suggestion || button.textContent.trim();
      resizeComposer();
      sendQuestion(els.chatInput.value);
    });

    els.clearChat.addEventListener("click", clearConversation);

    els.chatMessages.addEventListener("click", (event) => {
      const timestamp = event.target.closest("[data-time]");
      if (!timestamp) return;
      const seconds = Number(timestamp.dataset.time);
      if (Number.isFinite(seconds)) seekTo(seconds, { flash: true });
    });

    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && state.media && !els.workspaceView.hidden) {
        if (state.media.status === "queued" || state.media.status === "processing") {
          loadMedia(state.media.id, { quiet: true });
        }
      }
    });

    window.addEventListener("beforeunload", () => {
      closeStream();
      stopPolling();
    });
  }

  /* ------------------------------------------------------------------ */
  /* Init                                                               */
  /* ------------------------------------------------------------------ */

  async function init() {
    try {
      const saved = localStorage.getItem("timbre.autoSeek");
      if (saved === "0") {
        state.autoSeek = false;
        els.autoSeekToggle.checked = false;
      }
    } catch {
      /* private mode */
    }

    setupDropzone();
    bindEvents();
    await Promise.all([loadHealth(), loadConfig(), loadLibrary()]);
    route();
    setInterval(loadHealth, 90000);
  }

  init();
})();
