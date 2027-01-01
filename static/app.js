(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const dropzonePrompt = document.getElementById("dropzone-prompt");
  const selectedFileBox = document.getElementById("selected-file");
  const fileTypeBadge = document.getElementById("file-type-badge");
  const fileNameEl = document.getElementById("file-name");
  const fileSizeEl = document.getElementById("file-size");

  const analyzeBtn = document.getElementById("analyze-btn");
  const analyzeSpinner = document.getElementById("analyze-spinner");
  const btnLabel = analyzeBtn.querySelector(".btn-label");
  const clearBtn = document.getElementById("clear-btn");
  const loadSampleBtn = document.getElementById("load-sample-btn");
  const feedbackBar = document.getElementById("feedback-bar");

  // KPI cards
  const cardMotorcycles = document.getElementById("card-motorcycles");
  const totalMotorcyclesValue = document.getElementById("total-motorcycles-value");
  const totalMotorcyclesMeta = document.getElementById("total-motorcycles-meta");

  const cardPlates = document.getElementById("card-plates");
  const totalPlatesValue = document.getElementById("total-plates-value");
  const totalPlatesMeta = document.getElementById("total-plates-meta");

  const cardViolations = document.getElementById("card-violations");
  const totalViolationsValue = document.getElementById("total-violations-value");
  const totalViolationsMeta = document.getElementById("total-violations-meta");

  const plateTextValue = document.getElementById("plate-text-value");
  const confidenceValue = document.getElementById("confidence-value");
  const confidenceSource = document.getElementById("confidence-source");
  const confidenceMeter = document.getElementById("confidence-meter");

  // Class legend counts
  const countEls = {
    motorcycle: document.getElementById("count-motorcycle"),
    person: document.getElementById("count-person"),
    helmet: document.getElementById("count-helmet"),
    no_helmet: document.getElementById("count-no-helmet"),
    number_plate: document.getElementById("count-number-plate"),
  };

  // Media preview
  const originalEmpty = document.getElementById("original-empty");
  const originalImage = document.getElementById("original-image");
  const originalVideo = document.getElementById("original-video");
  const annotatedEmpty = document.getElementById("annotated-empty");
  const annotatedImage = document.getElementById("annotated-image");
  const videoKeyframeTag = document.getElementById("video-keyframe-tag");
  const downloadOutputLink = document.getElementById("download-output-link");
  const detailsStrip = document.getElementById("details-strip");

  // Structured sections
  const motoCardsGrid = document.getElementById("moto-cards-grid");
  const platesTbody = document.getElementById("plates-tbody");
  const violationsTbody = document.getElementById("violations-tbody");
  const logCountPill = document.getElementById("log-count-pill");
  const clearLogBtn = document.getElementById("clear-log-btn");

  // Status chips
  const reloadModelsBtn = document.getElementById("reload-models-btn");
  const deviceLabel = document.getElementById("device-label");
  const detectorModelChip = document.getElementById("detector-model-chip");
  const detectorModelLabel = document.getElementById("detector-model-label");
  const helmetModelChip = document.getElementById("helmet-model-chip");
  const helmetModelLabel = document.getElementById("helmet-model-label");
  const charModelChip = document.getElementById("char-model-chip");
  const charModelLabel = document.getElementById("char-model-label");
  const warningBanner = document.getElementById("model-warning-banner");

  let selectedFile = null;
  let localPreviewUrl = null;

  const esc = (value) =>
    String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");

  const formatBytes = (bytes) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  };

  const showFeedback = (message, tone = "info") => {
    feedbackBar.textContent = message;
    feedbackBar.classList.remove("hidden", "is-error", "is-warning", "is-success");
    if (tone === "error") feedbackBar.classList.add("is-error");
    if (tone === "warning") feedbackBar.classList.add("is-warning");
    if (tone === "success") feedbackBar.classList.add("is-success");
  };

  const hideFeedback = () => {
    feedbackBar.classList.add("hidden");
    feedbackBar.textContent = "";
  };

  const clearLocalPreviewUrl = () => {
    if (localPreviewUrl) {
      URL.revokeObjectURL(localPreviewUrl);
      localPreviewUrl = null;
    }
  };

  const resetResults = () => {
    [cardMotorcycles, cardPlates, cardViolations].forEach((c) =>
      c.classList.remove("state-ok", "state-danger", "state-warn")
    );
    totalMotorcyclesValue.textContent = "0";
    totalMotorcyclesMeta.textContent = "Awaiting image or video input.";
    totalPlatesValue.textContent = "0";
    totalPlatesMeta.textContent = "Associated per motorcycle via ROI.";
    totalViolationsValue.textContent = "0";
    totalViolationsMeta.textContent = "Checks No Helmet & Triple Riding (>2).";

    plateTextValue.textContent = "—";
    plateTextValue.classList.remove("is-populated");
    confidenceValue.textContent = "—";
    confidenceSource.textContent = "No prediction yet";
    confidenceMeter.style.width = "0%";
    confidenceMeter.style.background = "var(--accent)";

    Object.values(countEls).forEach((el) => {
      if (el) el.textContent = "0";
    });

    annotatedImage.classList.add("hidden");
    annotatedImage.removeAttribute("src");
    annotatedEmpty.classList.remove("hidden");
    videoKeyframeTag.classList.add("hidden");
    downloadOutputLink.classList.add("hidden");
    downloadOutputLink.removeAttribute("href");
    detailsStrip.classList.add("hidden");
    detailsStrip.innerHTML = "";

    motoCardsGrid.innerHTML =
      '<div class="empty-panel-state">Run detection on an image or video to inspect per-motorcycle riders, plate numbers, and violations.</div>';
    platesTbody.innerHTML =
      '<tr><td colspan="7" class="table-empty">No number plates detected yet.</td></tr>';
  };

  const updateStatusBadges = (status) => {
    if (!status) return;
    if (status.device) deviceLabel.textContent = String(status.device).toUpperCase();

    if (detectorModelChip && detectorModelLabel) {
      detectorModelChip.classList.toggle("status-ok", Boolean(status.detector_model_loaded));
      detectorModelChip.classList.toggle("status-warn", !status.detector_model_loaded);
      detectorModelLabel.textContent = status.detector_model_loaded ? "Ready" : "Not Trained";
    }

    helmetModelChip.classList.toggle("status-ok", Boolean(status.helmet_model_loaded));
    helmetModelChip.classList.toggle("status-muted", !status.helmet_model_loaded);
    helmetModelLabel.textContent = status.helmet_model_loaded ? "Ready" : "Optional";

    charModelChip.classList.toggle("status-ok", Boolean(status.char_model_loaded));
    charModelChip.classList.toggle("status-warn", !status.char_model_loaded);
    charModelLabel.textContent = status.char_model_loaded ? "Ready" : "Not Trained";

    warningBanner.classList.toggle("hidden", Boolean(status.models_ready));

    if (typeof status.violation_count === "number") {
      logCountPill.textContent = String(status.violation_count);
    }
  };

  const renderMotorcycleCards = (motorcycles) => {
    if (!motorcycles || motorcycles.length === 0) {
      motoCardsGrid.innerHTML =
        '<div class="empty-panel-state">No motorcycles detected in this frame. Train <code>best_detector.pth</code> or try a traffic photo with visible two-wheelers.</div>';
      return;
    }

    motoCardsGrid.innerHTML = motorcycles
      .map((m) => {
        const hasViol = Boolean(m.has_violation);
        const badges = hasViol
          ? m.violations
              .map((v) => {
                const cls = v.includes("Triple") ? "vbadge-triple" : "vbadge-helmet";
                return `<span class="vbadge ${cls}">${esc(v)}</span>`;
              })
              .join("")
          : '<span class="vbadge vbadge-ok">Compliant</span>';

        const plateHtml = m.plate_number
          ? `<span class="plate-display is-populated">${esc(m.plate_number)}</span>`
          : `<span class="plate-display">${m.plate_bbox ? "OCR Pending" : "No Plate"}</span>`;

        const validTag = m.plate_number
          ? `<span class="format-pill ${m.plate_valid ? "valid" : "invalid"}">${
              m.plate_valid ? "IN Regex OK" : "Raw OCR"
            }</span>`
          : "";

        return `
          <article class="moto-card ${hasViol ? "has-violation" : "is-compliant"}">
            <div class="moto-card-head">
              <span class="moto-title">Motorcycle #${esc(m.motorcycle_id)}</span>
              <span class="moto-conf">${(Number(m.confidence || 0) * 100).toFixed(1)}% conf</span>
            </div>
            <div class="moto-badges">${badges} ${validTag}</div>
            <div>${plateHtml}</div>
            <div class="moto-stats-row">
              <div class="moto-stat"><span>Riders</span><strong>${esc(m.rider_count)}</strong></div>
              <div class="moto-stat"><span>Helmets</span><strong>${esc(m.helmet_count)}</strong></div>
              <div class="moto-stat"><span>No Helmet</span><strong>${esc(m.no_helmet_count)}</strong></div>
            </div>
          </article>
        `;
      })
      .join("");
  };

  const renderPlatesTable = (plates) => {
    if (!plates || plates.length === 0) {
      platesTbody.innerHTML =
        '<tr><td colspan="7" class="table-empty">No number plates detected in this upload.</td></tr>';
      return;
    }

    platesTbody.innerHTML = plates
      .map((p) => {
        const displayNum = p.plate_number
          ? `<span class="mini-plate">${esc(p.plate_number)}</span>`
          : '<span class="muted-cell">OCR Pending</span>';
        const formatBadge = p.plate_number
          ? `<span class="format-pill ${p.plate_valid ? "valid" : "invalid"}">${
              p.plate_valid ? "Valid" : "Unmatched"
            }</span>`
          : "—";
        const motoLabel = p.motorcycle_id ? `Motorcycle #${esc(p.motorcycle_id)}` : "Unassigned";
        const conf = p.plate_confidence > 0 ? `${(p.plate_confidence * 100).toFixed(1)}%` : "—";
        return `
          <tr>
            <td class="mono">${esc(p.plate_id)}</td>
            <td>${displayNum}</td>
            <td class="mono muted-cell">${esc(p.plate_raw || "—")}</td>
            <td>${formatBadge}</td>
            <td>${motoLabel}</td>
            <td class="mono">${esc(p.num_chars_segmented ?? 0)}</td>
            <td class="mono">${conf}</td>
          </tr>
        `;
      })
      .join("");
  };

  const renderViolationLog = (rows, totalCount) => {
    if (typeof totalCount === "number") {
      logCountPill.textContent = String(totalCount);
    }
    if (!rows || rows.length === 0) {
      violationsTbody.innerHTML =
        '<tr><td colspan="6" class="table-empty">No violations recorded yet.</td></tr>';
      return;
    }

    violationsTbody.innerHTML = rows
      .map((row) => {
        const vbadges = String(row.violations || "")
          .split(",")
          .map((v) => v.trim())
          .filter(Boolean)
          .map((v) => {
            const cls = v.includes("Triple") ? "vbadge-triple" : "vbadge-helmet";
            return `<span class="vbadge ${cls}">${esc(v)}</span>`;
          })
          .join("");
        return `
          <tr>
            <td class="mono muted-cell">${esc(row.timestamp)}</td>
            <td>${esc(row.source_file)}</td>
            <td><span class="mini-plate">${esc(row.plate_number)}</span></td>
            <td class="mono">${esc(row.rider_count)}</td>
            <td>${vbadges}</td>
            <td class="mono">${(Number(row.confidence || 0) * 100).toFixed(1)}%</td>
          </tr>
        `;
      })
      .join("");
  };

  const renderResult = (data) => {
    updateStatusBadges(data);
    [cardMotorcycles, cardPlates, cardViolations].forEach((c) =>
      c.classList.remove("state-ok", "state-danger", "state-warn")
    );

    const totalMotos = Number(data.total_motorcycles ?? 0);
    const totalPlates = Number(data.total_plates ?? 0);
    const totalViols = Number(data.total_violations ?? 0);

    totalMotorcyclesValue.textContent = String(totalMotos);
    totalMotorcyclesMeta.textContent = data.detector_model_loaded
      ? `${totalMotos} tracked bike(s) after per-class NMS.`
      : "Train best_detector.pth for motorcycle boxes.";

    totalPlatesValue.textContent = String(totalPlates);
    totalPlatesMeta.textContent =
      totalPlates > 0
        ? `${data.num_chars_segmented ?? 0} char(s) segmented on primary plate.`
        : "No license plate region detected.";

    totalViolationsValue.textContent = String(totalViols);
    if (!data.detector_model_loaded) {
      cardViolations.classList.add("state-warn");
      totalViolationsMeta.textContent = "Preview mode — detector weights missing.";
    } else if (totalViols > 0) {
      cardViolations.classList.add("state-danger");
      const flags = [];
      if (data.has_no_helmet) flags.push("No Helmet");
      if (data.has_triple_riding) flags.push("Triple Riding");
      totalViolationsMeta.textContent = `${flags.join(" + ")} flagged & logged.`;
    } else {
      cardViolations.classList.add("state-ok");
      totalViolationsMeta.textContent = "All detected riders compliant.";
    }

    // Primary Plate & Confidence card
    if (data.plate_text) {
      plateTextValue.textContent = data.plate_text;
      plateTextValue.classList.add("is-populated");
    } else if (!data.char_model_loaded && data.plate_detected) {
      plateTextValue.textContent = "OCR Pending";
      plateTextValue.classList.remove("is-populated");
    } else {
      plateTextValue.textContent = "—";
      plateTextValue.classList.remove("is-populated");
    }

    const conf =
      data.plate_text && data.plate_confidence > 0
        ? data.plate_confidence
        : data.helmet_confidence || 0;
    if (conf > 0) {
      const pct = Math.max(0, Math.min(100, conf * 100));
      confidenceValue.textContent = `${pct.toFixed(1)}%`;
      confidenceSource.textContent =
        data.plate_text && data.plate_confidence > 0 ? "Plate OCR conf." : "Helmet det. conf.";
      confidenceMeter.style.width = `${pct}%`;
      confidenceMeter.style.background = totalViols > 0 ? "#f87171" : "var(--accent)";
    } else {
      confidenceValue.textContent = "—";
      confidenceSource.textContent = data.models_ready ? "No plate OCR yet" : "Weights required";
      confidenceMeter.style.width = "0%";
    }

    // Update legend counts
    const counts = data.class_counts || {};
    Object.keys(countEls).forEach((k) => {
      if (countEls[k]) countEls[k].textContent = String(counts[k] ?? 0);
    });

    // Annotated preview
    if (data.preview_image_url) {
      annotatedImage.src = `${data.preview_image_url}?t=${Date.now()}`;
      annotatedImage.classList.remove("hidden");
      annotatedEmpty.classList.add("hidden");
      videoKeyframeTag.classList.toggle("hidden", data.media_type !== "video");
    }
    if (data.annotated_url) {
      downloadOutputLink.href = data.annotated_url;
      downloadOutputLink.classList.remove("hidden");
    }

    // Metadata strip
    const chips = [
      `<span>Device: <strong>${esc(String(data.device || "cpu").toUpperCase())}</strong></span>`,
      `<span>Type: <strong>${esc(String(data.media_type || "image").toUpperCase())}</strong></span>`,
      `<span>Mode: <strong>${data.used_opencv_fallback ? "OpenCV Preview" : "CustomGridDetector + NMS"}</strong></span>`,
    ];
    if (data.media_type === "video") {
      chips.push(`<span>Frames: <strong>${esc(data.frames_processed ?? 0)}</strong></span>`);
    }
    chips.push(`<span>Logged: <strong>${esc(data.logged_violations ?? 0)}</strong></span>`);
    detailsStrip.innerHTML = chips.join("");
    detailsStrip.classList.remove("hidden");

    renderMotorcycleCards(data.motorcycles || []);
    renderPlatesTable(data.number_plates || []);
    if (Array.isArray(data.recent_violations)) {
      renderViolationLog(data.recent_violations, data.violation_count);
    }

    if (!data.detector_model_loaded) {
      showFeedback(data.message || "CustomGridDetector weights not trained yet.", "warning");
    } else if (totalViols > 0) {
      showFeedback(data.message || "Violations detected and logged.", "error");
    } else {
      showFeedback(data.message || "Analysis complete.", "success");
    }
  };

  const handleFileSelected = (file) => {
    if (!file) return;
    selectedFile = file;
    clearLocalPreviewUrl();
    hideFeedback();
    resetResults();

    const isVideo = file.type.startsWith("video/") || /\.(mp4|avi|mov|mkv|webm)$/i.test(file.name);
    fileTypeBadge.textContent = isVideo ? "VIDEO" : "IMAGE";
    fileNameEl.textContent = file.name;
    fileSizeEl.textContent = formatBytes(file.size);

    dropzonePrompt.classList.add("hidden");
    selectedFileBox.classList.remove("hidden");
    analyzeBtn.disabled = false;
    clearBtn.classList.remove("hidden");

    localPreviewUrl = URL.createObjectURL(file);
    originalEmpty.classList.add("hidden");

    if (isVideo) {
      originalImage.classList.add("hidden");
      originalImage.removeAttribute("src");
      originalVideo.src = localPreviewUrl;
      originalVideo.classList.remove("hidden");
    } else {
      originalVideo.classList.add("hidden");
      originalVideo.pause();
      originalVideo.removeAttribute("src");
      originalImage.src = localPreviewUrl;
      originalImage.classList.remove("hidden");
    }
  };

  const clearSelection = () => {
    selectedFile = null;
    fileInput.value = "";
    clearLocalPreviewUrl();
    hideFeedback();
    resetResults();

    dropzonePrompt.classList.remove("hidden");
    selectedFileBox.classList.add("hidden");
    analyzeBtn.disabled = true;
    clearBtn.classList.add("hidden");

    originalImage.classList.add("hidden");
    originalImage.removeAttribute("src");
    originalVideo.classList.add("hidden");
    originalVideo.pause();
    originalVideo.removeAttribute("src");
    originalEmpty.classList.remove("hidden");
  };

  const setLoading = (loading) => {
    analyzeBtn.disabled = loading || !selectedFile;
    clearBtn.disabled = loading;
    analyzeSpinner.classList.toggle("hidden", !loading);
    btnLabel.textContent = loading ? "Analyzing..." : "Run Detection";
  };

  const runPrediction = async () => {
    if (!selectedFile) return;
    setLoading(true);
    hideFeedback();

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await fetch("/predict", {
        method: "POST",
        body: formData,
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok || !payload.ok) {
        showFeedback(payload.error || `Upload failed (HTTP ${response.status}).`, "error");
        return;
      }
      renderResult(payload);
    } catch (err) {
      showFeedback(`Network error while contacting server: ${err.message}`, "error");
    } finally {
      setLoading(false);
    }
  };

  // Wire events
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    if (file) handleFileSelected(file);
  });

  ["dragenter", "dragover"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (event) => {
      event.preventDefault();
      dropzone.classList.add("drag-active");
    });
  });

  ["dragleave", "drop"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (event) => {
      event.preventDefault();
      dropzone.classList.remove("drag-active");
    });
  });

  dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer?.files?.[0];
    if (file) handleFileSelected(file);
  });

  analyzeBtn.addEventListener("click", runPrediction);
  clearBtn.addEventListener("click", clearSelection);

  if (loadSampleBtn) {
    loadSampleBtn.addEventListener("click", async () => {
      loadSampleBtn.disabled = true;
      try {
        const res = await fetch("/static/sample_rider.jpg");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const blob = await res.blob();
        const file = new File([blob], "test_rider.jpg", { type: blob.type || "image/jpeg" });
        handleFileSelected(file);
        showFeedback("Sample rider image loaded. Click Run Detection to test the pipeline.", "info");
      } catch (err) {
        showFeedback(`Could not load sample image: ${err.message}`, "error");
      } finally {
        loadSampleBtn.disabled = false;
      }
    });
  }

  reloadModelsBtn.addEventListener("click", async () => {
    reloadModelsBtn.disabled = true;
    try {
      const res = await fetch("/api/reload-models", { method: "POST" });
      const data = await res.json();
      if (data.ok) {
        updateStatusBadges(data);
        showFeedback(
          data.models_ready
            ? "CustomGridDetector and Char OCR checkpoints loaded and ready."
            : "Model status refreshed. Train missing weights via train_detector.py / train_char_cnn.py.",
          data.models_ready ? "success" : "warning"
        );
      }
    } catch (err) {
      showFeedback(`Could not refresh model status: ${err.message}`, "error");
    } finally {
      reloadModelsBtn.disabled = false;
    }
  });

  if (clearLogBtn) {
    clearLogBtn.addEventListener("click", async () => {
      clearLogBtn.disabled = true;
      try {
        const res = await fetch("/api/violations/clear", { method: "POST" });
        const data = await res.json();
        if (data.ok) {
          renderViolationLog([], 0);
          showFeedback("Violation log cleared.", "info");
        }
      } catch (err) {
        showFeedback(`Could not clear violation log: ${err.message}`, "error");
      } finally {
        clearLogBtn.disabled = false;
      }
    });
  }
})();
