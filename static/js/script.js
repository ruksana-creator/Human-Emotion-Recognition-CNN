
const uploadForm = document.getElementById("uploadForm");
const imageInput = document.getElementById("imageInput");
const analyzeBtn = document.getElementById("analyzeBtn");
const previewWrapper = document.getElementById("imagePreviewWrapper");
const annotatedPreview = document.getElementById("annotatedPreview");
const predictionResult = document.getElementById("predictionResult");
const topEmotionEl = document.getElementById("topEmotion");
const topConfidenceEl = document.getElementById("topConfidence");
const probabilityBarsEl = document.getElementById("probabilityBars");

const startWebcamBtn = document.getElementById("startWebcamBtn");
const captureBtn = document.getElementById("captureBtn");
const stopWebcamBtn = document.getElementById("stopWebcamBtn");
const webcamVideo = document.getElementById("webcamVideo");
const webcamOverlay = document.getElementById("webcamOverlay");
const webcamPlaceholder = document.getElementById("webcamPlaceholder");
const webcamResultText = document.getElementById("webcamResultText");

const totalPredictionsEl = document.getElementById("totalPredictions");
const resetStatsBtn = document.getElementById("resetStatsBtn");
const modelStatusEl = document.getElementById("modelStatus");
const globalAlertEl = document.getElementById("globalAlert");

const MAX_FILE_BYTES = 5 * 1024 * 1024;
const ALLOWED_MIME = ["image/jpeg", "image/png", "image/webp"];

const emotionLabels = [
  "Angry",
  "Disgust",
  "Fear",
  "Happy",
  "Neutral",
  "Sad",
  "Surprise"
];

let mediaStream = null;
let webcamInterval = null;
let frameBusy = false;

const captureCanvas = document.createElement("canvas");

function showAlert(message) {
  globalAlertEl.textContent = message;
  globalAlertEl.classList.remove("hidden");
}

function clearAlert() {
  globalAlertEl.textContent = "";
  globalAlertEl.classList.add("hidden");
}

// Initialize Chart.js Dashboard
const ctx = document.getElementById("emotionChart").getContext("2d");

const emotionChart = new Chart(ctx, {
  type: "bar",
  data: {
    labels: emotionLabels,
    datasets: [
      {
        label: "Predictions Count",
        data: [0, 0, 0, 0, 0, 0, 0],
        backgroundColor: "#0284c7",
        borderRadius: 6
      }
    ]
  },
  options: {
    responsive: true,
    scales: {
      y: {
        beginAtZero: true,
        ticks: {
          precision: 0
        }
      }
    }
  }
});

// Check CNN Model Status
async function checkModelHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();

    if (data.model_loaded) {
      modelStatusEl.textContent = "Model Ready (CNN Loaded)";
      modelStatusEl.style.color = "#047857";
    } else {
      modelStatusEl.textContent = "Model Not Trained Yet";
      modelStatusEl.style.color = "#b91c1c";

      showAlert(
        data.message || "CNN model weights are missing."
      );
    }
  } catch (err) {
    modelStatusEl.textContent = "Server Offline";
    showAlert("Unable to connect to the server.");
  }
}

// Display Emotion Probability Bars
function renderProbabilityBars(scores) {
  probabilityBarsEl.innerHTML = "";

  Object.entries(scores)
    .sort((a, b) => b[1] - a[1])
    .forEach(([label, score]) => {
      const row = document.createElement("div");
      row.className = "bar-row";

      const nameSpan = document.createElement("span");
      nameSpan.textContent = label;

      const track = document.createElement("div");
      track.className = "bar-track";

      const fill = document.createElement("div");
      fill.className = "bar-fill";

      fill.style.width =
        Math.max(0, Math.min(100, Number(score))) + "%";

      track.appendChild(fill);

      const valSpan = document.createElement("span");
      valSpan.textContent = score + "%";

      row.appendChild(nameSpan);
      row.appendChild(track);
      row.appendChild(valSpan);

      probabilityBarsEl.appendChild(row);
    });
}

// Image Upload Prediction
uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearAlert();

  const file = imageInput.files[0];

  if (!file) {
    showAlert("Please choose an image file first.");
    return;
  }

  if (!ALLOWED_MIME.includes(file.type)) {
    showAlert("Please choose a JPG, PNG, or WEBP image.");
    return;
  }

  if (file.size > MAX_FILE_BYTES) {
    showAlert("Image exceeds the 5 MB size limit.");
    return;
  }

  analyzeBtn.disabled = true;
  analyzeBtn.textContent = "Analyzing...";

  try {
    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch("/predict", {
      method: "POST",
      body: formData
    });

    const data = await response.json();

    if (!response.ok) {
      showAlert(data.error || "Prediction request failed.");
      return;
    }

    if (!data.face_detected) {
      previewWrapper.classList.add("hidden");

      topEmotionEl.textContent = "No Face Detected";
      topConfidenceEl.textContent = "--";

      probabilityBarsEl.innerHTML = "";

      predictionResult.classList.remove("hidden");

      showAlert(data.message || "No face found.");
      return;
    }

    annotatedPreview.src =
      data.annotated_image_url + "?t=" + Date.now();

    previewWrapper.classList.remove("hidden");

    const primary = data.primary_result;

    topEmotionEl.textContent = primary.emotion;
    topConfidenceEl.textContent = primary.confidence + "%";

    renderProbabilityBars(primary.scores);

    predictionResult.classList.remove("hidden");

    await refreshDashboardStats();

  } catch (err) {
    console.error("Image prediction error:", err);
    showAlert("Network error while contacting the Flask server.");

  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = "Analyze Image";
  }
});

// Webcam Frame Prediction
async function sendWebcamFrame() {

  if (!mediaStream || frameBusy || webcamVideo.videoWidth === 0) {
    return;
  }

  frameBusy = true;

  try {

    captureCanvas.width = webcamVideo.videoWidth;
    captureCanvas.height = webcamVideo.videoHeight;

    const capCtx = captureCanvas.getContext("2d");

    capCtx.drawImage(
      webcamVideo,
      0,
      0,
      captureCanvas.width,
      captureCanvas.height
    );

    const dataUrl = captureCanvas.toDataURL("image/jpeg", 0.8);

    const res = await fetch("/predict_frame", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        image: dataUrl
      })
    });

    const data = await res.json();

    if (!res.ok) {
      throw new Error(
        data.error || "Webcam prediction failed."
      );
    }

    const overlayCtx = webcamOverlay.getContext("2d");

    webcamOverlay.width = webcamVideo.clientWidth;
    webcamOverlay.height = webcamVideo.clientHeight;

    overlayCtx.clearRect(
      0,
      0,
      webcamOverlay.width,
      webcamOverlay.height
    );

    if (data.face_detected && data.primary_result) {

      const p = data.primary_result;

      webcamResultText.textContent =
        "Live Prediction: " +
        p.emotion +
        " (" +
        p.confidence +
        "%)";

      webcamResultText.classList.remove("hidden");

      const scaleX =
        webcamOverlay.width / data.frame_width;

      const scaleY =
        webcamOverlay.height / data.frame_height;

      const [bx, by, bw, bh] = p.box;

      overlayCtx.strokeStyle = "#10b981";
      overlayCtx.lineWidth = 2.5;

      overlayCtx.strokeRect(
        bx * scaleX,
        by * scaleY,
        bw * scaleX,
        bh * scaleY
      );

      await refreshDashboardStats();

    } else {

      webcamResultText.textContent =
        "No face detected in current frame.";

      webcamResultText.classList.remove("hidden");
    }

  } catch (err) {

    console.error("Webcam prediction error:", err);

    webcamResultText.textContent =
      "Prediction error: " + err.message;

    webcamResultText.classList.remove("hidden");

  } finally {

    frameBusy = false;
  }
}

// Start Webcam
startWebcamBtn.addEventListener("click", async () => {

  clearAlert();

  if (
    !navigator.mediaDevices ||
    !navigator.mediaDevices.getUserMedia
  ) {
    showAlert("Webcam is not supported in this browser.");
    return;
  }

  try {

    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 640 },
        height: { ideal: 480 }
      },
      audio: false
    });

    webcamVideo.srcObject = mediaStream;

    await webcamVideo.play();

    webcamVideo.classList.remove("hidden");
    webcamOverlay.classList.remove("hidden");
    webcamPlaceholder.classList.add("hidden");

    startWebcamBtn.classList.add("hidden");
    captureBtn.classList.remove("hidden");
    stopWebcamBtn.classList.remove("hidden");

    webcamResultText.textContent =
      "Camera started. Detecting emotion...";

    webcamResultText.classList.remove("hidden");

    // Automatically send frames for prediction
    webcamInterval = window.setInterval(
      sendWebcamFrame,
      1500
    );

    sendWebcamFrame();

  } catch (err) {

    console.error("Webcam startup error:", err);

    showAlert(
      "Camera permission denied or webcam could not start: " +
      err.message
    );
  }
});

// Stop Webcam
function stopWebcam() {

  if (webcamInterval) {
    clearInterval(webcamInterval);
    webcamInterval = null;
  }

  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => {
      track.stop();
    });

    mediaStream = null;
  }

  webcamVideo.srcObject = null;

  webcamVideo.classList.add("hidden");
  webcamOverlay.classList.add("hidden");
  webcamPlaceholder.classList.remove("hidden");

  webcamResultText.textContent = "";
  webcamResultText.classList.add("hidden");

  startWebcamBtn.classList.remove("hidden");
  captureBtn.classList.add("hidden");
  stopWebcamBtn.classList.add("hidden");
}

// Capture Button
captureBtn.addEventListener("click", sendWebcamFrame);

// Stop Button
stopWebcamBtn.addEventListener("click", stopWebcam);

// Reset Dashboard Statistics
resetStatsBtn.addEventListener("click", async () => {

  try {
    await fetch("/api/reset-stats", {
      method: "POST"
    });

    await refreshDashboardStats();

  } catch (err) {
    console.error("Reset statistics error:", err);
    showAlert("Unable to reset dashboard statistics.");
  }
});

// Refresh Dashboard Statistics
async function refreshDashboardStats() {

  try {

    const res = await fetch("/api/dashboard-stats");

    if (!res.ok) {
      throw new Error("Dashboard statistics unavailable.");
    }

    const stats = await res.json();

    totalPredictionsEl.textContent =
      stats.total_predictions;

    emotionChart.data.datasets[0].data =
      emotionLabels.map(
        (label) => stats.counts[label] || 0
      );

    emotionChart.update();

  } catch (err) {
    console.error("Dashboard statistics error:", err);
  }
}

// Initialize Application
checkModelHealth();
refreshDashboardStats();
