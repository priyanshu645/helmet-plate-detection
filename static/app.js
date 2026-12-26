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

  const cardHelmet = document.getElementById("card-helmet");
  const helmetStatusValue = document.getElementById("helmet-status-value");
  const helmetStatusMeta = document.getElementById("helmet-status-meta");
  const plateTextValue = document.getElementById("plate-text-value");
  const plateStatusMeta = document.getElementById("plate-status-meta");
  const confidenceValue = document.getElementById("confidence-value");
  const confidenceSource = document.getElementById("confidence-source");
  const confidenceMeter = document.getElementById("confidence-meter");

  const originalEmpty = document.getElementById("original-empty");
  const originalImage = document.getElementById("original-image");
  const originalVideo = document.getElementById("original-video");
  const annotatedEmpty = document.getElementById("annotated-empty");
  const annotatedImage = document.getElementById("annotated-image");
  const videoKeyframeTag = document.getElementById("video-keyframe-tag");
  const downloadOutputLink = document.getElementById("download-output-link");
  const detailsStrip = document.getElementById("details-strip");

  const reloadModelsBtn = document.getElementById("reload-models-btn");
  const deviceLabel = document.getElementById("device-label");
  const helmetModelChip = document.getElementById("helmet-model-chip");
  const helmetModelLabel = document.getElementById("helmet-model-label");
  const charModelChip = document.getElementById("char-model-chip");
  const charModelLabel = document.getElementById("char-model-label");
  const warningBanner = document.getElementById("model-warning-banner");

  let selectedFile = null;
  let localPreviewUrl = null;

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
    cardHelmet.classList.remove("state-ok", "state-danger", "state-warn");
    helmetStatusValue.textContent = "Awaiting Input";
    helmetStatusMeta.textContent = "Upload media to run CustomHelmetCNN classification.";

    plateTextValue.textContent = "—";
    plateTextValue.classList.remove("is-populated");
    plateStatusMeta.textContent = "OpenCV Indian plate ROI (1.2–5.5 aspect ratio) + Char CNN.";

    confidenceValue.textContent = "—";
    confidenceSource.textContent = "No prediction yet";
    confidenceMeter.style.width = "0%";
    confidenceMeter.style.background = "var(--accent)";

    annotatedImage.classList.add("hidden");
    annotatedImage.removeAttribute("src");
    annotatedEmpty.classList.remove("hidden");
    videoKeyframeTag.classList.add("hidden");
    downloadOutputLink.classList.add("hidden");
    downloadOutputLink.removeAttribute("href");
    detailsStrip.classList.add("hidden");
    detailsStrip.innerHTML = "";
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

  const updateStatusBadges = (status) => {
    if (!status) return;
    if (status.device) deviceLabel.textContent = String(status.device).toUpperCase();

    helmetModelChip.classList.toggle("status-ok", Boolean(status.helmet_model_loaded));
    helmetModelChip.classList.toggle("status-warn", !status.helmet_model_loaded);
    helmetModelLabel.textContent = status.helmet_model_loaded ? "Ready" : "Not Trained";

    charModelChip.classList.toggle("status-ok", Boolean(status.char_model_loaded));
    charModelChip.classList.toggle("status-warn", !status.char_model_loaded);
    charModelLabel.textContent = status.char_model_loaded ? "Ready" : "Not Trained";

    warningBanner.classList.toggle("hidden", Boolean(status.models_ready));
  };

  const renderResult = (data) => {
    updateStatusBadges(data);
    cardHelmet.classList.remove("state-ok", "state-danger", "state-warn");

    // Helmet Status card
    if (!data.helmet_model_loaded) {
      cardHelmet.classList.add("state-warn");
      helmetStatusValue.textContent = "Model Not Trained";
      helmetStatusMeta.textContent = "Run train_helmet_gwo.py to generate best_helmet_cnn.pth.";
    } else if (data.helmet_status === "helmet") {
      cardHelmet.classList.add("state-ok");
      helmetStatusValue.textContent = "Helmet";
      helmetStatusMeta.textContent = "Compliant rider detected; number plate OCR skipped.";
    } else if (data.helmet_status === "no_helmet") {
      cardHelmet.classList.add("state-danger");
      helmetStatusValue.textContent = "No Helmet";
      helmetStatusMeta.textContent = "Violation flagged — plate localization pipeline executed.";
    } else {
      cardHelmet.classList.add("state-warn");
      helmetStatusValue.textContent = "No Rider Found";
      helmetStatusMeta.textContent = "No moving motorcycle contour crossed the MOG2 threshold.";
    }

    // Number Plate card
    if (data.plate_text) {
      plateTextValue.textContent = data.plate_text;
      plateTextValue.classList.add("is-populated");
      plateStatusMeta.textContent = data.num_chars_segmented
        ? `Recognized across ${data.num_chars_segmented} segmented character(s).`
        : "Recognized via 1-channel CustomHelmetCNN OCR.";
    } else if (!data.char_model_loaded && data.plate_detected) {
      plateTextValue.textContent = "OCR Pending";
      plateTextValue.classList.remove("is-populated");
      plateStatusMeta.textContent = `Plate ROI localized (${data.num_chars_segmented || 0} chars). Train best_char_cnn.pth to read text.`;
    } else if (data.plate_detected) {
      plateTextValue.textContent = "Unreadable";
      plateTextValue.classList.remove("is-populated");
      plateStatusMeta.textContent = "Plate region found, but no valid characters could be classified.";
    } else if (data.helmet_status === "helmet") {
      plateTextValue.textContent = "Skipped";
      plateTextValue.classList.remove("is-populated");
      plateStatusMeta.textContent = "Plate lookup only runs on no-helmet detections.";
    } else {
      plateTextValue.textContent = "Not Detected";
      plateTextValue.classList.remove("is-populated");
      plateStatusMeta.textContent = "No region matched Indian plate aspect ratios (1.2–5.5).";
    }

    // Confidence card
    const primaryConf =
      data.helmet_status === "no_helmet" && data.plate_text && data.plate_confidence > 0
        ? data.plate_confidence
        : data.helmet_confidence || 0;
    const confSource =
      data.helmet_status === "no_helmet" && data.plate_text && data.plate_confidence > 0
        ? "Plate OCR confidence"
        : data.helmet_model_loaded
        ? "Helmet CNN confidence"
        : "Weights required";

    if (primaryConf > 0) {
      const pct = Math.max(0, Math.min(100, primaryConf * 100));
      confidenceValue.textContent = `${pct.toFixed(1)}%`;
      confidenceSource.textContent = confSource;
      confidenceMeter.style.width = `${pct}%`;
      confidenceMeter.style.background =
        data.helmet_status === "no_helmet"
          ? "#f87171"
          : data.helmet_status === "helmet"
          ? "#22c55e"
          : "var(--accent)";
    } else {
      confidenceValue.textContent = "—";
      confidenceSource.textContent = confSource;
      confidenceMeter.style.width = "0%";
    }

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

    // Extra metadata strip
    const chips = [];
    chips.push(`<span>Device: <strong>${String(data.device || "cpu").toUpperCase()}</strong></span>`);
    chips.push(`<span>Type: <strong>${String(data.media_type || "image").toUpperCase()}</strong></span>`);
    if (data.media_type === "video") {
      chips.push(`<span>Frames: <strong>${data.frames_processed ?? 0}</strong></span>`);
      chips.push(`<span>Moving Bikes: <strong>${data.moving_detections ?? 0}</strong></span>`);
      chips.push(`<span>Violations: <strong>${data.no_helmet_count ?? 0}</strong></span>`);
    } else {
      chips.push(`<span>Plate ROI: <strong>${data.plate_detected ? "Localized" : "None"}</strong></span>`);
      chips.push(`<span>Segmented Chars: <strong>${data.num_chars_segmented ?? 0}</strong></span>`);
    }
    detailsStrip.innerHTML = chips.join("");
    detailsStrip.classList.remove("hidden");

    // Feedback bar
    if (!data.models_ready) {
      showFeedback(data.message || "Model weights are not trained yet.", "warning");
    } else if (data.helmet_status === "no_helmet") {
      showFeedback(data.message || "Helmet violation detected.", "error");
    } else {
      showFeedback(data.message || "Analysis complete.", "success");
    }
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

  // Event wiring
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
            ? "Both model checkpoints loaded and ready."
            : "Model status refreshed. Missing weights can be trained via the CLI scripts.",
          data.models_ready ? "success" : "warning"
        );
      }
    } catch (err) {
      showFeedback(`Could not refresh model status: ${err.message}`, "error");
    } finally {
      reloadModelsBtn.disabled = false;
    }
  });
})();
