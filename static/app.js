/**
 * ReForm — E-Waste AI Triage Frontend Controller
 * Vanilla JavaScript (No external framework dependencies)
 */

document.addEventListener("DOMContentLoaded", () => {
  // ── State ────────────────────────────────────────────────────────────────
  const state = {
    facingMode1: "environment",
    facingMode2: "environment",
    stream1: null,
    stream2: null,
    file1: null,
    file2: null,
    step1Data: null,
    step2Data: null,
    activeView1: "overlay", // "overlay" or "original"
    serverOk: false,
    forceDevice: localStorage.getItem("reform.forceDevice") === "1",
    recyclers: null,        // { meta, recyclers }
    userLocation: null,     // { lat, lon } — kept in memory only
  };

  // ── DOM References ───────────────────────────────────────────────────────
  const refModal = document.getElementById("refModal");
  const btnHelpModal = document.getElementById("btnHelpModal");
  const btnCloseModal = document.getElementById("btnCloseModal");
  const loadingOverlay = document.getElementById("loadingOverlay");
  const loadingTitle = document.getElementById("loadingTitle");
  const loadingSubtitle = document.getElementById("loadingSubtitle");
  const toast = document.getElementById("toast");
  const statusLabel = document.getElementById("statusLabel");
  const statusPulse = document.getElementById("statusPulse");
  const btnInstallPwa = document.getElementById("btnInstallPwa");

  // Step 1 Elements
  const video1 = document.getElementById("video1");
  const canvas1 = document.getElementById("canvas1");
  const btnSnap1 = document.getElementById("btnSnap1");
  const btnSwitchCam1 = document.getElementById("btnSwitchCam1");
  const btnStartCam1 = document.getElementById("btnStartCam1");
  const camFallback1 = document.getElementById("camFallback1");
  const scannerLaser1 = document.getElementById("scannerLaser1");
  const dropzone1 = document.getElementById("dropzone1");
  const fileInput1 = document.getElementById("fileInput1");
  const dropPrompt1 = document.getElementById("dropPrompt1");
  const dropPreview1 = document.getElementById("dropPreview1");
  const previewImg1 = document.getElementById("previewImg1");
  const btnRemoveFile1 = document.getElementById("btnRemoveFile1");
  const btnAnalyzeUpload1 = document.getElementById("btnAnalyzeUpload1");

  // Step 1 Results
  const step1Results = document.getElementById("step1Results");
  const s0MaterialLabel = document.getElementById("s0MaterialLabel");
  const s0ConfBar = document.getElementById("s0ConfBar");
  const s0ConfValue = document.getElementById("s0ConfValue");
  const gradcamImg1 = document.getElementById("gradcamImg1");
  const nonplasticPanel = document.getElementById("nonplasticPanel");
  const plasticPanel = document.getElementById("plasticPanel");
  const batteryWarningBox = document.getElementById("batteryWarningBox");
  const batteryWarningText = document.getElementById("batteryWarningText");
  const npRecoveryRoute = document.getElementById("npRecoveryRoute");
  const npRecoveryDetail = document.getElementById("npRecoveryDetail");
  const npRecyclableNote = document.getElementById("npRecyclableNote");
  const npHazardsList = document.getElementById("npHazardsList");
  const npHandlingList = document.getElementById("npHandlingList");
  const npRegulationNote = document.getElementById("npRegulationNote");

  const s1ItemLabel = document.getElementById("s1ItemLabel");
  const s1ConfBar = document.getElementById("s1ConfBar");
  const s1ConfValue = document.getElementById("s1ConfValue");
  const bfrRiskBanner = document.getElementById("bfrRiskBanner");
  const bfrTitle = document.getElementById("bfrTitle");
  const bfrDescription = document.getElementById("bfrDescription");
  const estimatedPolymerCode = document.getElementById("estimatedPolymerCode");
  const plasticHandlingList = document.getElementById("plasticHandlingList");
  const plasticReuseList = document.getElementById("plasticReuseList");
  const plasticRegulationNote = document.getElementById("plasticRegulationNote");

  // Step 2 Elements
  const video2 = document.getElementById("video2");
  const canvas2 = document.getElementById("canvas2");
  const btnSnap2 = document.getElementById("btnSnap2");
  const btnSwitchCam2 = document.getElementById("btnSwitchCam2");
  const btnStartCam2 = document.getElementById("btnStartCam2");
  const camFallback2 = document.getElementById("camFallback2");
  const scannerLaser2 = document.getElementById("scannerLaser2");
  const dropzone2 = document.getElementById("dropzone2");
  const fileInput2 = document.getElementById("fileInput2");
  const dropPrompt2 = document.getElementById("dropPrompt2");
  const dropPreview2 = document.getElementById("dropPreview2");
  const previewImg2 = document.getElementById("previewImg2");
  const btnRemoveFile2 = document.getElementById("btnRemoveFile2");
  const btnAnalyzeUpload2 = document.getElementById("btnAnalyzeUpload2");

  // Step 2 Results
  const step2Results = document.getElementById("step2Results");
  const ocrResinCode = document.getElementById("ocrResinCode");
  const ocrConfidenceScore = document.getElementById("ocrConfidenceScore");
  const cvPreprocessedImg = document.getElementById("cvPreprocessedImg");
  const rawOcrTags = document.getElementById("rawOcrTags");
  const polymerPropertiesText = document.getElementById("polymerPropertiesText");

  // Quality, engine, recyclers, impact
  const toggleOnDevice = document.getElementById("toggleOnDevice");
  const engineBadge = document.getElementById("engineBadge");
  const qualityRejectBox = document.getElementById("qualityRejectBox");
  const qualityRejectList = document.getElementById("qualityRejectList");
  const qualityWarnBox = document.getElementById("qualityWarnBox");
  const qualityWarnList = document.getElementById("qualityWarnList");
  const explainCaption = document.querySelector(".explain-caption");
  const btnNearMe = document.getElementById("btnNearMe");
  const recyclerState = document.getElementById("recyclerState");
  const recyclerList = document.getElementById("recyclerList");
  const recyclerSource = document.getElementById("recyclerSource");
  const recyclerMaterialNote = document.getElementById("recyclerMaterialNote");

  const escapeHtml = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // ── Toast Utility ────────────────────────────────────────────────────────
  function showToast(msg, duration = 3500) {
    toast.textContent = msg;
    toast.classList.remove("hidden");
    setTimeout(() => {
      toast.classList.add("hidden");
    }, duration);
  }

  // ── Loading Overlay Utility ──────────────────────────────────────────────
  function showLoading(title, subtitle) {
    loadingTitle.textContent = title || "Analyzing…";
    loadingSubtitle.textContent = subtitle || "Processing image through neural pipeline";
    loadingOverlay.classList.remove("hidden");
  }

  function hideLoading() {
    loadingOverlay.classList.add("hidden");
  }

  // ── Check API Health ─────────────────────────────────────────────────────
  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      const data = res.ok ? await res.json() : null;
      state.serverOk = !!(data && data.stage0_loaded && data.stage1_loaded);
    } catch {
      state.serverOk = false;
    }
    updateStatus();
  }

  function useDevice() {
    return state.forceDevice || !navigator.onLine || !state.serverOk;
  }

  function updateStatus() {
    const deviceReady = window.ReformOnDevice && ReformOnDevice.isReady();
    let label, offline = false;
    if (useDevice()) {
      label = deviceReady ? "On-device AI ready" : "Loading on-device AI…";
      offline = !navigator.onLine;
    } else {
      label = "Server AI online";
    }
    statusLabel.textContent = label;
    statusLabel.style.color = "";
    statusPulse?.classList.toggle("offline", offline);
  }

  if (toggleOnDevice) {
    toggleOnDevice.checked = state.forceDevice;
    toggleOnDevice.addEventListener("change", () => {
      state.forceDevice = toggleOnDevice.checked;
      localStorage.setItem("reform.forceDevice", state.forceDevice ? "1" : "0");
      updateStatus();
      showToast(state.forceDevice
        ? "On-device mode: photos are analysed on this device and never uploaded."
        : "Server mode: adds Grad-CAM heatmaps.");
    });
  }

  checkHealth();
  // Download the on-device models in the background so they are ready (and cached) before they're needed.
  if (window.ReformOnDevice) {
    ReformOnDevice.init().then(updateStatus).catch((err) => console.warn("[On-device] not available:", err));
  }

  // ── Tab Switching ────────────────────────────────────────────────────────
  document.querySelectorAll(".step-card").forEach((card) => {
    const tabBtns = card.querySelectorAll(".tab-btn");
    tabBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        tabBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const tabTarget = btn.getAttribute("data-tab");

        if (tabTarget === "cam1") {
          document.getElementById("paneCam1").classList.add("active");
          document.getElementById("paneUpload1").classList.remove("active");
          startCamera1();
        } else if (tabTarget === "upload1") {
          document.getElementById("paneUpload1").classList.add("active");
          document.getElementById("paneCam1").classList.remove("active");
          stopCamera1();
        } else if (tabTarget === "cam2") {
          document.getElementById("paneCam2").classList.add("active");
          document.getElementById("paneUpload2").classList.remove("active");
          startCamera2();
        } else if (tabTarget === "upload2") {
          document.getElementById("paneUpload2").classList.add("active");
          document.getElementById("paneCam2").classList.remove("active");
          stopCamera2();
        }
      });
    });
  });

  // ── Camera 1 Setup ───────────────────────────────────────────────────────
  async function startCamera1() {
    stopCamera1();
    try {
      state.stream1 = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: state.facingMode1, width: { ideal: 1280 } },
      });
      video1.srcObject = state.stream1;
      camFallback1.classList.remove("active");
    } catch (err) {
      console.warn("Camera 1 access error:", err);
      camFallback1.classList.add("active");
    }
  }

  function stopCamera1() {
    if (state.stream1) {
      state.stream1.getTracks().forEach((track) => track.stop());
      state.stream1 = null;
    }
  }

  btnStartCam1?.addEventListener("click", startCamera1);
  btnSwitchCam1?.addEventListener("click", () => {
    state.facingMode1 = state.facingMode1 === "environment" ? "user" : "environment";
    startCamera1();
  });

  // ── Camera 2 Setup ───────────────────────────────────────────────────────
  async function startCamera2() {
    stopCamera2();
    try {
      state.stream2 = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: state.facingMode2, width: { ideal: 1280 } },
      });
      video2.srcObject = state.stream2;
      camFallback2.classList.remove("active");
    } catch (err) {
      console.warn("Camera 2 access error:", err);
      camFallback2.classList.add("active");
    }
  }

  function stopCamera2() {
    if (state.stream2) {
      state.stream2.getTracks().forEach((track) => track.stop());
      state.stream2 = null;
    }
  }

  btnStartCam2?.addEventListener("click", startCamera2);
  btnSwitchCam2?.addEventListener("click", () => {
    state.facingMode2 = state.facingMode2 === "environment" ? "user" : "environment";
    startCamera2();
  });

  // Initialize camera 1 on page load
  startCamera1();

  // ── Drag & Drop File Uploads ─────────────────────────────────────────────
  function setupDropzone(dropzone, fileInput, promptEl, previewEl, imgEl, removeBtn, analyzeBtn, stateFileKey) {
    dropzone.addEventListener("click", (e) => {
      if (e.target !== removeBtn && !removeBtn.contains(e.target)) {
        fileInput.click();
      }
    });

    fileInput.addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (file) handleFile(file);
    });

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });

    dropzone.addEventListener("dragleave", () => {
      dropzone.classList.remove("dragover");
    });

    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      const file = e.dataTransfer.files[0];
      if (file && file.type.startsWith("image/")) {
        handleFile(file);
      }
    });

    removeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      state[stateFileKey] = null;
      fileInput.value = "";
      previewEl.classList.add("hidden");
      promptEl.classList.remove("hidden");
      analyzeBtn.disabled = true;
    });

    function handleFile(file) {
      state[stateFileKey] = file;
      const reader = new FileReader();
      reader.onload = (e) => {
        imgEl.src = e.target.result;
        promptEl.classList.add("hidden");
        previewEl.classList.remove("hidden");
        analyzeBtn.disabled = false;
      };
      reader.readAsDataURL(file);
    }
  }

  setupDropzone(dropzone1, fileInput1, dropPrompt1, dropPreview1, previewImg1, btnRemoveFile1, btnAnalyzeUpload1, "file1");
  setupDropzone(dropzone2, fileInput2, dropPrompt2, dropPreview2, previewImg2, btnRemoveFile2, btnAnalyzeUpload2, "file2");

  // ── Step 1 Inference Execution ───────────────────────────────────────────
  btnSnap1.addEventListener("click", () => {
    if (!video1.videoWidth) {
      showToast("Camera not ready. Wait a moment or upload a photo.");
      return;
    }
    canvas1.width = video1.videoWidth;
    canvas1.height = video1.videoHeight;
    const ctx = canvas1.getContext("2d");
    ctx.drawImage(video1, 0, 0, canvas1.width, canvas1.height);
    const dataUrl = canvas1.toDataURL("image/jpeg", 0.92);
    runStep1Analysis({ image_data: dataUrl, source: canvas1 });
  });

  btnAnalyzeUpload1.addEventListener("click", () => {
    if (!state.file1) return;
    runStep1Analysis({ file: state.file1, source: previewImg1 });
  });

  async function classifyOnDevice(source) {
    if (!window.ReformOnDevice) throw new Error("On-device AI is not available in this browser.");
    return ReformOnDevice.classify(source);
  }

  async function classifyOnServer(payload) {
    const formData = new FormData();
    if (payload.file) formData.append("file", payload.file);
    else if (payload.image_data) formData.append("image_data", payload.image_data);
    let res;
    try {
      res = await fetch("/api/step1-classify", { method: "POST", body: formData });
    } catch (err) {
      // Network failure (server down, no connection). Without a service worker this is a TypeError, not a 503.
      throw Object.assign(new Error("offline"), { offline: true });
    }
    if (res.status === 503) throw Object.assign(new Error("offline"), { offline: true });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Server error");
    }
    return res.json();
  }

  async function runStep1Analysis(payload) {
    const onDevice = useDevice();
    showLoading("Identifying the item",
      onDevice ? "Running on this device. The photo is not uploaded." : "Checking material and item type…");
    scannerLaser1.classList.add("scanning");

    try {
      let data;
      if (onDevice) {
        data = await classifyOnDevice(payload.source);
      } else {
        try {
          data = await classifyOnServer(payload);
        } catch (err) {
          if (!err.offline) throw err;
          // Server unreachable: fall back to the on-device models.
          state.serverOk = false;
          updateStatus();
          data = await classifyOnDevice(payload.source);
        }
      }
      state.step1Data = data;
      renderStep1Results(data);
    } catch (err) {
      showToast(`Analysis failed: ${err.message}`);
    } finally {
      hideLoading();
      scannerLaser1.classList.remove("scanning");
    }
  }

  function renderQuality(data) {
    const issues = (data.quality && data.quality.issues) || [];
    if (data.rejected) {
      qualityRejectList.innerHTML = issues.map((i) => `<li>${escapeHtml(i.message)}</li>`).join("");
      qualityRejectBox.classList.remove("hidden");
      step1Results.classList.add("hidden");
      qualityRejectBox.scrollIntoView({ behavior: "smooth", block: "center" });
      return false;
    }
    qualityRejectBox.classList.add("hidden");
    qualityWarnList.innerHTML = issues.map((i) => `<li>${escapeHtml(i.message)}</li>`).join("");
    qualityWarnBox.classList.toggle("hidden", issues.length === 0);
    return true;
  }

  function renderStep1Results(data) {
    if (!renderQuality(data)) return;
    step1Results.classList.remove("hidden");

    engineBadge.innerHTML = data.engine === "device"
      ? '<i class="fa-solid fa-mobile-screen"></i> Analysed on this device · photo not uploaded'
      : '<i class="fa-solid fa-server"></i> Analysed on the ReForm server';

    // Stage 0 Display
    const s0 = data.stage0;
    s0MaterialLabel.textContent = s0.label.replace("_", " ");
    const s0Pct = (s0.confidence * 100).toFixed(1);
    s0ConfValue.textContent = `${s0Pct}%`;
    s0ConfBar.style.width = `${s0Pct}%`;

    // Explainability Image
    state.activeView1 = "overlay";
    updateGradcamView();

    // Check if below threshold
    if (data.below_threshold) {
      showToast(`Not sure (${s0Pct}% < 70%). Retake the photo with the item filling the frame.`);
    }

    // Material routing
    if (!data.is_plastic) {
      plasticPanel.classList.add("hidden");
      nonplasticPanel.classList.remove("hidden");
      renderNonplasticDetails(data.nonplastic_route);
    } else {
      nonplasticPanel.classList.add("hidden");
      plasticPanel.classList.remove("hidden");
      renderPlasticDetails(data.stage1);
    }

    renderRecyclers();
    Impact.record(scanEvent(data));
  }

  function scanEvent(data) {
    const material = data.stage0.label;
    const s1 = data.stage1;
    const bfr = s1 ? (s1.bfr_risk || "").toLowerCase() : null;
    return {
      event: "scan",
      material,
      item: s1 ? s1.effective_item : null,
      hazardous: ["battery", "PCB"].includes(material) || bfr === "high" || bfr === "very high",
      bfr_risk: bfr,
      on_device: data.engine === "device",
    };
  }

  function updateGradcamView() {
    if (!state.step1Data) return;
    const overlay = state.step1Data.stage1?.gradcam_overlay || state.step1Data.stage0.gradcam_overlay;
    if (state.activeView1 === "overlay" && overlay) {
      gradcamImg1.src = overlay;
      explainCaption.textContent = "The heatmap shows which parts of the photo the model relied on.";
    } else {
      gradcamImg1.src = state.step1Data.original_preview;
      explainCaption.textContent = overlay ? "Original photo."
        : "Heatmaps are generated by the server; on-device results show the original photo.";
    }
  }

  // Grad-CAM View Toggle Buttons
  document.querySelectorAll(".view-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".view-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.activeView1 = btn.getAttribute("data-view");
      updateGradcamView();
    });
  });

  function renderNonplasticDetails(route) {
    if (!route) return;
    if (route.safety_warning) {
      batteryWarningBox.classList.remove("hidden");
      batteryWarningText.textContent = route.safety_warning;
    } else {
      batteryWarningBox.classList.add("hidden");
    }

    npRecoveryRoute.textContent = route.recovery_route;
    npRecoveryDetail.textContent = route.recovery_detail || "";
    npRecyclableNote.textContent = route.recyclable_note;

    npHazardsList.innerHTML = route.hazards.map((h) => `<li>${h}</li>`).join("");
    npHandlingList.innerHTML = route.handling_rules.map((r) => `<li>${r}</li>`).join("");
    npRegulationNote.textContent = `📋 Regulation Note: ${route.regulation_note}`;
  }

  function renderPlasticDetails(stage1) {
    if (!stage1) return;

    s1ItemLabel.textContent = stage1.label.replace("_", " ").toUpperCase();
    const s1Pct = (stage1.confidence * 100).toFixed(1);
    s1ConfValue.textContent = `${s1Pct}%`;
    s1ConfBar.style.width = `${s1Pct}%`;

    // BFR Risk Banner
    const risk = (stage1.bfr_risk || "unknown").toLowerCase();
    bfrRiskBanner.className = `bfr-banner bfr-risk-${risk}`;
    bfrTitle.textContent = `Brominated Flame Retardants (BFR): ${risk.toUpperCase()} RISK`;

    if (risk === "high" || risk === "very high") {
      bfrDescription.textContent = "High probability of halogenated flame retardants. Strictly avoid burning or heat processing. Direct to licensed recyclers equipped with thermal desorption.";
    } else if (risk === "medium") {
      bfrDescription.textContent = "Moderate BFR presence typical in internal housings. Use protective gloves during dismantling.";
    } else {
      bfrDescription.textContent = "Low expected BFR presence. Suitable for clean mechanical recycling and granulation.";
    }

    // Estimated polymer
    estimatedPolymerCode.textContent = stage1.typical_plastic;

    // Handling & Reuse
    plasticHandlingList.innerHTML = stage1.handling_rules.map((r) => `<li>${r}</li>`).join("");
    plasticReuseList.innerHTML = stage1.reuse_options.map((opt) => `<li>${opt}</li>`).join("");
    plasticRegulationNote.textContent = `📋 Regulation Note: ${stage1.regulation_note}`;
  }

  // ── Step 2 OCR Execution ─────────────────────────────────────────────────
  btnSnap2.addEventListener("click", () => {
    if (!video2.videoWidth) {
      showToast("Camera not ready. Wait a moment or upload a photo.");
      return;
    }
    canvas2.width = video2.videoWidth;
    canvas2.height = video2.videoHeight;
    const ctx = canvas2.getContext("2d");
    ctx.drawImage(video2, 0, 0, canvas2.width, canvas2.height);
    const dataUrl = canvas2.toDataURL("image/jpeg", 0.95);
    runStep2Ocr({ image_data: dataUrl });
  });

  btnAnalyzeUpload2.addEventListener("click", () => {
    if (!state.file2) return;
    runStep2Ocr({ file: state.file2 });
  });

  async function runStep2Ocr(payload) {
    if (!navigator.onLine || state.forceDevice) {
      showToast(state.forceDevice
        ? "Resin-code reading runs on the server. Turn off On-device mode to use it."
        : "Resin-code reading needs a connection. The item result above works offline.");
      return;
    }
    showLoading("Reading Resin Code", "Enhancing contrast with CLAHE and running EasyOCR…");
    scannerLaser2.classList.add("scanning");

    const formData = new FormData();
    if (payload.file) {
      formData.append("file", payload.file);
    } else if (payload.image_data) {
      formData.append("image_data", payload.image_data);
    }

    try {
      const res = await fetch("/api/step2-ocr", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Server error");
      }

      const data = await res.json();
      state.step2Data = data;
      renderStep2Results(data);
    } catch (err) {
      showToast(`OCR Scan failed: ${err.message}`);
    } finally {
      hideLoading();
      scannerLaser2.classList.remove("scanning");
    }
  }

  function renderStep2Results(data) {
    step2Results.classList.remove("hidden");

    // CV Pipeline Image
    cvPreprocessedImg.src = data.preprocessed_preview;

    // Matched Code
    if (data.success && data.matched_code) {
      ocrResinCode.textContent = data.matched_code;
      ocrConfidenceScore.textContent = `Fuzzy Match Score: ${data.fuzzy_score}% (Raw: "${data.raw_text_matched}")`;
      showToast(`Verified polymer: ${data.matched_code}`);

      // Update Step 1 Estimated Polymer badge if visible
      estimatedPolymerCode.textContent = `${data.matched_code} (OCR Confirmed)`;
      Impact.record({
        event: "resin_confirmed",
        material: state.step1Data?.stage0?.label || "plastic",
        item: state.step1Data?.stage1?.effective_item || null,
        polymer: data.matched_code.replace(/[<>]/g, ""),
        confirmed_by_ocr: true,
      });
    } else {
      ocrResinCode.textContent = "No Code Matched";
      ocrConfidenceScore.textContent = `Best guess: "${data.raw_text_matched || 'none'}" (${data.fuzzy_score}%) — Try closer/sharper shot`;
    }

    // Raw OCR Tags
    if (data.ocr_findings && data.ocr_findings.length > 0) {
      rawOcrTags.innerHTML = data.ocr_findings
        .map((f) => `<span class="ocr-tag">${f.text} (${Math.round(f.confidence * 100)}%)</span>`)
        .join("");
    } else {
      rawOcrTags.innerHTML = `<span class="ocr-tag">No text tokens found</span>`;
    }

    // Polymer properties text
    if (data.plastic_info && data.plastic_info.notes) {
      polymerPropertiesText.textContent = data.plastic_info.notes;
    } else {
      polymerPropertiesText.textContent = "Polymer properties will be displayed upon matching standard ISO 11469 codes.";
    }
  }

  // ── Regulations Modal ────────────────────────────────────────────────────
  btnHelpModal.addEventListener("click", () => {
    refModal.classList.remove("hidden");
  });

  btnCloseModal.addEventListener("click", () => {
    refModal.classList.add("hidden");
  });

  refModal.addEventListener("click", (e) => {
    if (e.target === refModal) {
      refModal.classList.add("hidden");
    }
  });

  // ── Where to take it: authorised recyclers ──────────────────────────────
  const MATERIAL_NOTES = {
    battery: "Batteries: tape the terminals and keep them separate. Tell the recycler it is a battery before you go.",
    PCB: "Circuit boards contain precious metals and hazardous solder. Hand them over intact; don't burn or acid-strip them.",
    glass_screen: "Screens: keep them intact. Older CRT and some LCD screens contain lead or mercury.",
    plastic: "Plastic casings: remove batteries and circuit boards first, then hand over the shell.",
    metal: "Metal parts: separate them from plastic and circuit boards where you can.",
  };

  async function loadRecyclers() {
    if (state.recyclers) return state.recyclers;
    try {
      const res = await fetch("/api/recyclers");
      if (!res.ok) throw new Error(res.status);
      state.recyclers = await res.json();
      localStorage.setItem("reform.recyclers.v1", JSON.stringify(state.recyclers));
    } catch {
      const cached = localStorage.getItem("reform.recyclers.v1");
      state.recyclers = cached ? JSON.parse(cached) : { meta: {}, recyclers: [] };
    }
    const states = [...new Set(state.recyclers.recyclers.map((r) => r.state).filter(Boolean))].sort();
    recyclerState.innerHTML = '<option value="">Or choose a state…</option>' +
      states.map((s) => `<option value="${escapeHtml(s)}">${escapeHtml(s)}</option>`).join("");
    const saved = localStorage.getItem("reform.state");
    if (saved && states.includes(saved)) recyclerState.value = saved;
    const heroCount = document.getElementById("heroRecyclerCount");
    if (heroCount && state.recyclers.recyclers.length) heroCount.textContent = state.recyclers.recyclers.length;
    const m = state.recyclers.meta || {};
    recyclerSource.innerHTML = m.source
      ? `Source: <a href="${escapeHtml(m.source_url)}" target="_blank" rel="noopener">CPCB list</a> as on ${escapeHtml(m.as_on)}. `
        + "Map pins are approximate (PIN code or district). Call ahead to confirm they accept your item."
      : "";
    return state.recyclers;
  }

  function haversineKm(a, b) {
    const R = 6371, rad = Math.PI / 180;
    const dLat = (b.lat - a.lat) * rad, dLon = (b.lon - a.lon) * rad;
    const h = Math.sin(dLat / 2) ** 2 + Math.cos(a.lat * rad) * Math.cos(b.lat * rad) * Math.sin(dLon / 2) ** 2;
    return 2 * R * Math.asin(Math.sqrt(h));
  }

  function mapsUrl(r) {
    return "https://www.google.com/maps/search/?api=1&query=" + encodeURIComponent(`${r.name}, ${r.address}, ${r.state}`);
  }

  async function renderRecyclers() {
    const data = await loadRecyclers();
    const material = state.step1Data?.stage0?.label;
    const note = MATERIAL_NOTES[material];
    recyclerMaterialNote.textContent = note || "";
    recyclerMaterialNote.classList.toggle("hidden", !note);

    let rows = data.recyclers;
    let mode;
    if (state.userLocation) {
      rows = rows.filter((r) => r.lat != null)
        .map((r) => ({ ...r, distance: haversineKm(state.userLocation, r) }))
        // Entries we could only place at the state centre go last: their distance means little.
        .map((r) => ({ ...r, rank: r.location_precision === "state" ? 1e6 + r.distance : r.distance }))
        // Pins are PIN-code or town-level, so treat distances within 2 km as a tie and prefer larger facilities.
        .sort((a, b) => (Math.round(a.rank / 2) - Math.round(b.rank / 2)) || ((b.capacity_tpa || 0) - (a.capacity_tpa || 0)));
      mode = "near";
    } else if (recyclerState.value) {
      rows = rows.filter((r) => r.state === recyclerState.value)
        .sort((a, b) => (b.capacity_tpa || 0) - (a.capacity_tpa || 0));
      mode = "state";
    } else {
      recyclerList.innerHTML = '<li class="recycler-empty">Tap <strong>Near me</strong> or choose your state to see authorised recyclers.</li>';
      return;
    }
    rows = rows.slice(0, 5);
    if (!rows.length) {
      recyclerList.innerHTML = '<li class="recycler-empty">No authorised recyclers listed for this state. Try the nearest neighbouring state.</li>';
      return;
    }
    recyclerList.innerHTML = rows.map((r) => {
      const meta = [];
      if (mode === "near") meta.push(distanceLabel(r));
      if (r.capacity_tpa) meta.push(`${Math.round(r.capacity_tpa).toLocaleString("en-IN")} tonnes/year capacity`);
      meta.push(escapeHtml(r.state));
      return `<li class="recycler-item">
        <div class="recycler-main">
          <strong>${escapeHtml(r.name)}</strong>
          <span class="recycler-address">${escapeHtml(r.address)}${r.pincode && !String(r.address).includes(r.pincode) ? " " + escapeHtml(r.pincode) : ""}</span>
          <span class="recycler-meta">${meta.join(" · ")}</span>
        </div>
        <div class="recycler-actions">
          <a class="btn-secondary btn-sm" href="${mapsUrl(r)}" target="_blank" rel="noopener"><i class="fa-solid fa-map"></i> Map</a>
          <button class="btn-primary btn-sm btn-dropoff" data-id="${r.id}"><i class="fa-solid fa-check"></i> I dropped it off</button>
        </div>
      </li>`;
    }).join("");
  }

  function distanceLabel(r) {
    if (r.location_precision === "state") {
      return '<span class="recycler-distance">Distance unknown</span> (only the state is known)';
    }
    const km = r.distance < 10 ? r.distance.toFixed(1) : Math.round(r.distance);
    const where = r.location_precision === "pincode" ? "PIN code area" : "town centre";
    return `<span class="recycler-distance">≈ ${km} km</span> to ${where}`;
  }

  btnNearMe?.addEventListener("click", () => {
    if (!navigator.geolocation) { showToast("Location isn't available in this browser. Choose your state instead."); return; }
    btnNearMe.disabled = true;
    navigator.geolocation.getCurrentPosition((pos) => {
      state.userLocation = { lat: pos.coords.latitude, lon: pos.coords.longitude };
      recyclerState.value = "";
      btnNearMe.disabled = false;
      renderRecyclers();
    }, () => {
      btnNearMe.disabled = false;
      showToast("Couldn't get your location. Choose your state instead.");
    }, { enableHighAccuracy: false, timeout: 15000, maximumAge: 600000 });
  });

  recyclerState?.addEventListener("change", () => {
    state.userLocation = null;
    localStorage.setItem("reform.state", recyclerState.value);
    renderRecyclers();
  });

  recyclerList?.addEventListener("click", (e) => {
    const btn = e.target.closest(".btn-dropoff");
    if (!btn || btn.disabled) return;
    const d = state.step1Data;
    Impact.record({
      event: "dropoff",
      material: d?.stage0?.label || null,
      item: d?.stage1?.effective_item || null,
      hazardous: d ? scanEvent(d).hazardous : false,
    });
    recyclerList.querySelectorAll(".btn-dropoff").forEach((b) => { b.disabled = true; });
    btn.innerHTML = '<i class="fa-solid fa-circle-check"></i> Recorded';
    showToast("Thanks — drop-off recorded.");
  });

  // ── Impact log ───────────────────────────────────────────────────────────
  // Events are queued on the device and uploaded when online, so offline scans still count.
  const Impact = (() => {
    const QUEUE = "reform.impactQueue";
    const MINE = "reform.myImpact";
    const SUMMARY = "reform.impactSummary";
    const read = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } };
    const write = (k, v) => localStorage.setItem(k, JSON.stringify(v));
    let flushing = false;

    function record(evt) {
      const queue = read(QUEUE, []);
      queue.push(evt);
      write(QUEUE, queue.slice(-500));
      const mine = read(MINE, { scans: 0, dropoffs: 0 });
      if (evt.event === "scan") mine.scans++;
      if (evt.event === "dropoff") mine.dropoffs++;
      write(MINE, mine);
      renderMine();
      flush();
    }

    async function flush() {
      const queue = read(QUEUE, []);
      if (flushing || !queue.length || !navigator.onLine) return;
      flushing = true;
      try {
        const res = await fetch("/api/impact", {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(queue),
        });
        if (res.ok) {
          write(QUEUE, read(QUEUE, []).slice(queue.length));
          if (!state.serverOk) checkHealth();
          await refresh();
        }
      } catch { /* stay queued */ } finally {
        flushing = false;
        renderMine();
      }
    }

    function renderMine() {
      const mine = read(MINE, { scans: 0, dropoffs: 0 });
      document.getElementById("mineScans").textContent = mine.scans;
      document.getElementById("mineDropoffs").textContent = mine.dropoffs;
      document.getElementById("mineQueued").textContent = read(QUEUE, []).length;
    }

    function render(s, cachedAt) {
      const set = (id, v) => { document.getElementById(id).textContent = v; };
      set("impScans", s.scans.toLocaleString("en-IN"));
      set("impDropoffs", s.dropoffs.toLocaleString("en-IN"));
      set("impRate", `${Math.round(s.dropoff_rate * 100)}%`);
      set("impHazard", s.hazardous_flagged.toLocaleString("en-IN"));
      set("impBfr", s.bfr_plastics_flagged.toLocaleString("en-IN"));
      set("impOcr", s.polymers_confirmed_by_ocr.toLocaleString("en-IN"));
      const entries = Object.entries(s.by_material || {});
      const max = Math.max(1, ...entries.map(([, v]) => v));
      document.getElementById("impByMaterial").innerHTML = entries.length
        ? entries.map(([k, v]) => `<div class="impact-bar-row">
            <span class="impact-bar-label">${escapeHtml(String(k).replace("_", " "))}</span>
            <span class="impact-bar"><span style="width:${(v / max) * 100}%"></span></span>
            <span class="impact-bar-value">${v}</span></div>`).join("")
        : '<p class="sub-detail">No scans yet.</p>';
      set("impUpdated", cachedAt ? `Offline — showing figures from ${new Date(cachedAt).toLocaleString()}.` : "");
    }

    async function refresh() {
      try {
        const res = await fetch("/api/impact/summary");
        if (!res.ok) throw new Error(res.status);
        const s = await res.json();
        write(SUMMARY, { at: Date.now(), s });
        render(s);
      } catch {
        const c = read(SUMMARY, null);
        if (c) render(c.s, c.at);
      }
    }

    return { record, flush, refresh, renderMine };
  })();

  document.getElementById("btnRefreshImpact")?.addEventListener("click", () => Impact.refresh());
  Impact.renderMine();
  Impact.refresh();
  Impact.flush();
  // Retry queued uploads periodically: the server can come back without the browser firing an "online" event.
  setInterval(() => Impact.flush(), 30000);
  loadRecyclers();

  // ── Progressive Web App (PWA) Controller ────────────────────────────────
  let deferredPrompt = null;

  // Listen for beforeinstallprompt event
  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();
    deferredPrompt = e;
    if (btnInstallPwa) {
      btnInstallPwa.classList.remove("hidden");
    }
  });

  if (btnInstallPwa) {
    btnInstallPwa.addEventListener("click", async () => {
      if (!deferredPrompt) return;
      btnInstallPwa.classList.add("hidden");
      deferredPrompt.prompt();
      const { outcome } = await deferredPrompt.userChoice;
      if (outcome === "accepted") {
        showToast("ReForm installed to device!");
      }
      deferredPrompt = null;
    });
  }

  window.addEventListener("appinstalled", () => {
    if (btnInstallPwa) btnInstallPwa.classList.add("hidden");
    showToast("ReForm is running as an installed PWA.");
  });

  // Online / Offline Connectivity Monitor
  function updateNetworkStatus() {
    if (navigator.onLine) {
      checkHealth();
      Impact.flush();
    } else {
      updateStatus();
      showToast("You're offline. Identification and the recycler list still work on this device.");
    }
  }

  window.addEventListener("online", updateNetworkStatus);
  window.addEventListener("offline", updateNetworkStatus);

  // Register Service Worker
  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => {
      navigator.serviceWorker
        .register("/sw.js", { scope: "/" })
        .then((reg) => {
          console.log("[PWA] Service Worker active with scope:", reg.scope);
        })
        .catch((err) => {
          console.warn("[PWA] Service Worker registration failed:", err);
        });
    });
  }
});
