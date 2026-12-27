
import { useEffect, useRef, useState } from "react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000/predict";

const speakResult = (prediction) => {
  if (!("speechSynthesis" in window)) {
    console.warn("Text-to-speech is not supported in this browser.");
    return;
  }

  window.speechSynthesis.cancel();

  const isReal = prediction?.toLowerCase() === "real";

  const englishMessage = isReal
    ? "This currency note is detected as Real."
    : "Warning! This currency note is detected as Fake.";

  const tamilMessage = isReal
    ? "இந்த ரூபாய் நோட்டு உண்மையானது."
    : "எச்சரிக்கை! இந்த ரூபாய் நோட்டு போலியானது.";

  const englishSpeech = new SpeechSynthesisUtterance(englishMessage);
  englishSpeech.lang = "en-IN";
  englishSpeech.rate = 0.9;

  const tamilSpeech = new SpeechSynthesisUtterance(tamilMessage);
  tamilSpeech.lang = "ta-IN";
  tamilSpeech.rate = 0.85;

  englishSpeech.onend = () => {
    window.speechSynthesis.speak(tamilSpeech);
  };

  window.speechSynthesis.speak(englishSpeech);
};

function App() {
  const inputRef = useRef(null);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const recognitionRef = useRef(null);
  const voiceControlActiveRef = useRef(false);
  const captureTimerRef = useRef(null);

  const qualityPassCountRef = useRef(0);
  const lastGuidanceRef = useRef("");

  const [voiceControlActive, setVoiceControlActive] = useState(false);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraMessage, setCameraMessage] = useState(
    "Camera is not started."
  );

  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    return () => {
      if (captureTimerRef.current) {
        clearInterval(captureTimerRef.current);
      }

      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }

      if (recognitionRef.current) {
        recognitionRef.current.onend = null;
        recognitionRef.current.stop();
      }
    };
  }, []);

  const speakCameraMessage = (englishMessage, tamilMessage) => {
    if (!("speechSynthesis" in window)) return;

    window.speechSynthesis.cancel();

    const englishSpeech = new SpeechSynthesisUtterance(englishMessage);
    englishSpeech.lang = "en-IN";
    englishSpeech.rate = 0.9;

    const tamilSpeech = new SpeechSynthesisUtterance(tamilMessage);
    tamilSpeech.lang = "ta-IN";
    tamilSpeech.rate = 0.85;

    englishSpeech.onend = () => {
      window.speechSynthesis.speak(tamilSpeech);
    };

    window.speechSynthesis.speak(englishSpeech);
  };

  const startVoiceControl = () => {
    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;

    if (!SpeechRecognition) {
      setError("Speech recognition is not supported in this browser.");
      return;
    }

    if (recognitionRef.current) {
      recognitionRef.current.stop();
    }

    const recognition = new SpeechRecognition();

    recognition.lang = "en-IN";
    recognition.continuous = true;
    recognition.interimResults = false;

    recognition.onresult = (event) => {
      const command = event.results[event.results.length - 1][0]
        .transcript.toLowerCase()
        .trim();

      console.log("Voice command:", command);

      if (command.includes("start scanning")) {
        if (!streamRef.current) {
          startCamera();
        }
      } else if (command.includes("scan again")) {
        if (!streamRef.current) {
          startCamera();
        }
      } else if (command.includes("stop camera")) {
        stopCamera();
      }
    };

    recognition.onerror = (event) => {
      console.log("Speech recognition error:", event.error);
    };

    recognition.onend = () => {
      if (voiceControlActiveRef.current) {
        recognition.start();
      }
    };

    recognitionRef.current = recognition;
    voiceControlActiveRef.current = true;
    setVoiceControlActive(true);

    recognition.start();
  };

  const stopVoiceControl = () => {
    voiceControlActiveRef.current = false;

    if (recognitionRef.current) {
      recognitionRef.current.onend = null;
      recognitionRef.current.stop();
      recognitionRef.current = null;
    }

    setVoiceControlActive(false);
  };

  const stopCamera = () => {
    if (captureTimerRef.current) {
      clearInterval(captureTimerRef.current);
      captureTimerRef.current = null;
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    setCameraActive(false);
    setCameraMessage("Camera is not started.");
  };

  const startCamera = async () => {
    try {
      setError("");
      setResult(null);

      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera access is not supported by this browser.");
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: "user",
        },
        audio: false,
      });

      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      setCameraActive(true);
      setCameraMessage("Place the currency note in front of the camera.");

      speakCameraMessage(
        "Place the currency note in front of the camera.",
        "ரூபாய் நோட்டை கேமராவின் முன் வைக்கவும்."
      );

      beginAutomaticCapture();
    } catch (err) {
      setError(
        err.message ||
          "Unable to access the camera. Please check camera permission."
      );
      stopCamera();
    }
  };

  const checkCameraFrame = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;

    if (!video || !canvas || video.readyState < 2) {
      return { ready: false, message: "Preparing camera..." };
    }

    const width = 320;
    const height = 240;

    canvas.width = width;
    canvas.height = height;

    const context = canvas.getContext("2d", {
      willReadFrequently: true,
    });

    context.drawImage(video, 0, 0, width, height);

    const imageData = context.getImageData(0, 0, width, height);
    const pixels = imageData.data;

    const gray = new Uint8Array(width * height);
    let brightness = 0;

    for (let i = 0, j = 0; i < pixels.length; i += 4, j++) {
      const value =
        0.299 * pixels[i] +
        0.587 * pixels[i + 1] +
        0.114 * pixels[i + 2];

      gray[j] = value;
      brightness += value;
    }

    brightness /= gray.length;

    let total = 0;
    let squaredTotal = 0;
    let sharpness = 0;
    let count = 0;

    for (let y = 40; y < 200; y++) {
      for (let x = 50; x < 270; x++) {
        const value = gray[y * width + x];

        total += value;
        squaredTotal += value * value;

        sharpness += Math.abs(
          value - gray[y * width + x + 1]
        );

        sharpness += Math.abs(
          value - gray[(y + 1) * width + x]
        );

        count++;
      }
    }

    const mean = total / count;
    const variance = squaredTotal / count - mean * mean;
    const detail = Math.sqrt(Math.max(0, variance));
    const sharpnessScore = sharpness / (count * 2);

    if (brightness < 55) {
      return {
        ready: false,
        message: "Image is too dark. Improve the lighting.",
        tamil: "படம் மிகவும் இருட்டாக உள்ளது. வெளிச்சத்தை அதிகரிக்கவும்.",
      };
    }

    if (brightness > 225) {
      return {
        ready: false,
        message: "Too much light. Avoid direct glare.",
        tamil: "வெளிச்சம் அதிகமாக உள்ளது. நேரடி ஒளியைத் தவிர்க்கவும்.",
      };
    }

    if (detail < 8) {
      return {
        ready: false,
        message: "Move closer and keep the note centered.",
        tamil: "நோட்டை கேமராவுக்கு அருகில் கொண்டு வந்து நடுவில் வைக்கவும்.",
      };
    }

    if (sharpnessScore < 2.5) {
      return {
        ready: false,
        message: "Image is blurry. Hold the note steady.",
        tamil: "படம் தெளிவாக இல்லை. நோட்டை அசையாமல் பிடிக்கவும்.",
      };
    }

    return {
      ready: true,
      message: "Image quality looks good. Hold still.",
    };
  };

  const captureCameraImage = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;

    if (!video || !canvas) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d");
    context.drawImage(video, 0, 0);

    canvas.toBlob(
      (blob) => {
        if (!blob) {
          setError("Unable to capture the camera image.");
          return;
        }

        const capturedFile = new File(
          [blob],
          `camera-capture-${Date.now()}.jpg`,
          { type: "image/jpeg" }
        );

        stopCamera();
        selectFile(capturedFile);

        setCameraMessage("Image captured successfully.");

        speakCameraMessage(
          "Image captured successfully. Starting currency analysis.",
          "படம் வெற்றிகரமாக எடுக்கப்பட்டது. இப்போது ரூபாய் நோட்டு பரிசோதிக்கப்படுகிறது."
        );

        analyze(capturedFile);
      },
      "image/jpeg",
      0.95
    );
  };

  const beginAutomaticCapture = () => {
    qualityPassCountRef.current = 0;
    lastGuidanceRef.current = "";

    captureTimerRef.current = setInterval(() => {
      const check = checkCameraFrame();

      setCameraMessage(check.message);

      if (!check.ready) {
        qualityPassCountRef.current = 0;

        if (check.message !== lastGuidanceRef.current) {
          lastGuidanceRef.current = check.message;

          if (check.tamil) {
            speakCameraMessage(check.message, check.tamil);
          }
        }

        return;
      }

      qualityPassCountRef.current += 1;

      if (qualityPassCountRef.current === 1) {
        speakCameraMessage(
          "Image quality looks good. Hold still.",
          "படம் தெளிவாக உள்ளது. அசையாமல் பிடிக்கவும்."
        );
      }

      if (qualityPassCountRef.current >= 5) {
        clearInterval(captureTimerRef.current);
        captureTimerRef.current = null;

        captureCameraImage();
      }
    }, 1000);
  };

  const selectFile = (selected) => {
    setError("");
    setResult(null);

    if (!selected) return;

    if (!["image/jpeg", "image/png", "image/webp"].includes(selected.type)) {
      setError("Please upload a JPG, PNG, or WEBP image.");
      return;
    }

    if (selected.size > 10 * 1024 * 1024) {
      setError("The image must be 10 MB or smaller.");
      return;
    }

    if (preview) URL.revokeObjectURL(preview);

    setFile(selected);
    setPreview(URL.createObjectURL(selected));
  };

  const reset = () => {
    stopCamera();

    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setFile(null);
    setPreview("");
    setResult(null);
    setError("");
    setLoading(false);

    if (inputRef.current) {
      inputRef.current.value = "";
    }
  };

  const analyze = async (selectedFile = file) => {
    if (!selectedFile || loading) return;

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const form = new FormData();
      form.append("file", selectedFile);

      const response = await fetch(API_URL, {
        method: "POST",
        body: form,
      });

      const data = await response.json();

      if (!response.ok) {
        const detail = data.detail;

        const errorMessage = Array.isArray(detail)
          ? detail
              .map((item) => {
                const location = Array.isArray(item.loc)
                  ? item.loc.join(" → ")
                  : "";

                return `${location}: ${item.msg || "Validation error"}`;
              })
              .join("; ")
          : typeof detail === "string"
            ? detail
            : JSON.stringify(detail);

        throw new Error(errorMessage || "Image analysis failed.");
      }

      setResult(data);
      speakResult(data.prediction);
    } catch (err) {
      setError(
        err.message ||
          "Cannot connect to the API. Please check that the FastAPI server is running."
      );
    } finally {
      setLoading(false);
    }
  };

  const isReal = result?.prediction?.toLowerCase() === "real";

  return (
    <div className="dashboard">
      <aside className="sidebar">
        <a className="logo" href="#home">
          <span className="logo-mark">N</span>
          <span>
            NOTE<span className="logo-light">GUARD</span>
            <small>INTELLIGENCE PLATFORM</small>
          </span>
        </a>

        <div className="side-caption">WORKSPACE</div>

        <a className="nav-item active" href="#home">
          <span className="nav-icon">▦</span>
          Detection Studio
          <span className="nav-arrow">›</span>
        </a>

        <div className="nav-item muted-nav">
          <span className="nav-icon">◈</span>
          AI Analysis
        </div>

        <div className="sidebar-bottom">
          <div className="system-card">
            <span className="online-dot" />
            <div>
              <strong>Inference engine</strong>
              <p>MobileNetV2 · API mode</p>
            </div>
          </div>

          <div className="side-foot">
            <span>NOTE GUARD v1.0</span>
            <span>ACADEMIC AI PROJECT</span>
          </div>
        </div>
      </aside>

      <main className="main-area" id="home">
        <header className="topbar">
          <div className="breadcrumb">
            Workspace <span>/</span> <strong>Detection Studio</strong>
          </div>

          <div className="topbar-right">
            <span className="secure-badge">
              <span>◆</span> LOCAL INFERENCE
            </span>
            <div className="avatar">NG</div>
          </div>
        </header>

        <section className="page-content">
          <div className="heading-row">
            <div>
              <div className="eyebrow">
                <span className="eyebrow-line" />
                COMPUTER VISION / CURRENCY INTELLIGENCE
              </div>

              <h1>
                Currency <span>Detection Studio</span>
              </h1>

              <p className="subtitle">
                Analyze currency note images using deep learning-based
                visual classification.
              </p>
            </div>

            <div className="model-chip">
              <span className="model-symbol">✳</span>
              <div>
                <small>ACTIVE MODEL</small>
                <strong>MobileNetV2</strong>
              </div>
              <span className="online-dot" />
            </div>
          </div>

          <div className="metrics">
            <div className="metric-card">
              <div className="metric-top">
                <span>MODEL ARCHITECTURE</span>
                <span className="metric-icon">⌘</span>
              </div>
              <strong className="metric-value">MobileNetV2</strong>
              <span className="metric-foot">Transfer learning model</span>
            </div>

            <div className="metric-card">
              <div className="metric-top">
                <span>INPUT RESOLUTION</span>
                <span className="metric-icon">▧</span>
              </div>
              <strong className="metric-value">128 × 128</strong>
              <span className="metric-foot">RGB image processing</span>
            </div>

            <div className="metric-card">
              <div className="metric-top">
                <span>CLASSIFICATION</span>
                <span className="metric-icon">◎</span>
              </div>
              <strong className="metric-value">1 Model</strong>
              <span className="metric-foot">
                2 Authenticity Classes · Real / Fake
              </span>
            </div>

            <div className="metric-card">
              <div className="metric-top">
                <span>API STATUS</span>
                <span className="metric-icon">⌁</span>
              </div>
              <strong className="metric-value api-value">
                <span className="online-dot" /> Ready to analyze
              </strong>
              <span className="metric-foot">
                Status confirmed on request
              </span>
            </div>
          </div>

          <div className="section-title">
            <div>
              <h2>Inspection workspace</h2>
              <p>
                Upload a note image to begin the authenticity screening.
              </p>
            </div>
            <span className="step-indicator">
              01 <span> / </span> 02
            </span>
          </div>

          <div className="workspace-grid">
            <section className="panel upload-panel">
              <div className="panel-header">
                <div className="panel-heading">
                  <span className="panel-number">01</span>
                  <div>
                    <h3>Input image</h3>
                    <p>Source image acquisition</p>
                  </div>
                </div>

                {file && (
                  <button className="text-button" onClick={reset}>
                    Clear
                  </button>
                )}
              </div>

              <input
                ref={inputRef}
                className="hidden-input"
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={(event) =>
                  selectFile(event.target.files?.[0])
                }
              />

              <div className="camera-section">
                <div className="voice-control-section">
                  <button
                    type="button"
                    className="voice-control-button"
                    onClick={
                      voiceControlActive
                        ? stopVoiceControl
                        : startVoiceControl
                    }
                  >
                    {voiceControlActive
                      ? "Disable Voice Commands"
                      : "Enable Voice Commands"}
                  </button>

                  <p>
                    {voiceControlActive
                      ? 'Listening... Say "Start scanning", "Scan again", or "Stop camera".'
                      : "Enable voice commands for hands-free scanning."}
                  </p>
                </div>

                <div className="camera-heading">
                  <h4>Scan Using Camera</h4>
                  <p>Use your laptop webcam to scan a currency note.</p>
                </div>

                <video
                  ref={videoRef}
                  className="camera-preview"
                  autoPlay
                  playsInline
                  muted
                  style={{
                    display: cameraActive ? "block" : "none",
                  }}
                />

                <canvas
                  ref={canvasRef}
                  style={{ display: "none" }}
                />

                {cameraActive && (
                  <p className="camera-message" aria-live="polite">
                    {cameraMessage}
                  </p>
                )}

                <div className="camera-actions">
                  {!cameraActive ? (
                    <button
                      type="button"
                      className="camera-button"
                      onClick={startCamera}
                    >
                      Start Camera
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="camera-stop-button"
                      onClick={stopCamera}
                    >
                      Stop Camera
                    </button>
                  )}
                </div>
              </div>

              <div
                className={`dropzone ${dragging ? "dragging" : ""} ${
                  preview ? "has-preview" : ""
                }`}
                onDragOver={(event) => {
                  event.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(event) => {
                  event.preventDefault();
                  setDragging(false);
                  selectFile(event.dataTransfer.files?.[0]);
                }}
                onClick={() => !preview && inputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(event) => {
                  if (
                    !preview &&
                    (event.key === "Enter" || event.key === " ")
                  ) {
                    event.preventDefault();
                    inputRef.current?.click();
                  }
                }}
              >
                {preview ? (
                  <>
                    <img
                      src={preview}
                      alt="Uploaded currency note preview"
                      className="note-preview"
                    />

                    <div className="preview-caption">
                      <span className="online-dot" />
                      IMAGE LOADED SUCCESSFULLY
                    </div>

                    <button
                      className="change-image"
                      type="button"
                      onClick={(event) => {
                        event.stopPropagation();
                        inputRef.current?.click();
                      }}
                    >
                      Change image
                    </button>
                  </>
                ) : (
                  <>
                    <div className="upload-graphic">
                      <div className="upload-art-card">
                        <span className="art-corner">₹</span>
                        <span className="art-circle" />
                        <span className="art-lines" />
                      </div>
                      <span className="upload-arrow">↑</span>
                    </div>

                    <h4>Drop your currency image here</h4>
                    <p>
                      Drag and drop your file, or browse your device
                    </p>

                    <button
                      className="browse-button"
                      type="button"
                      onClick={(event) => {
                        event.stopPropagation();
                        inputRef.current?.click();
                      }}
                    >
                      Browse image <span>↗</span>
                    </button>

                    <span className="upload-limit">
                      JPG, PNG or WEBP <span>·</span> MAX 10 MB
                    </span>
                  </>
                )}
              </div>

              {file && (
                <div className="file-card">
                  <div className="file-type">IMG</div>

                  <div className="file-info">
                    <strong>{file.name}</strong>
                    <span>
                      {(file.size / 1024).toFixed(1)} KB · Ready for analysis
                    </span>
                  </div>

                  <span className="file-check">✓</span>
                </div>
              )}

              <div className="upload-note">
                <span>ⓘ</span>
                <p>
                  Use a clear, well-lit image showing the currency note.
                  Blurry or cropped images may affect prediction quality.
                </p>
              </div>

              {error && <div className="error-box">{error}</div>}

              <button
                className="analyze-button"
                disabled={!file || loading}
                onClick={() => analyze()}
              >
                {loading ? (
                  <>
                    <span className="button-spinner" />
                    Analyzing image...
                  </>
                ) : (
                  <>
                    Run authenticity analysis <span>→</span>
                  </>
                )}
              </button>

              <div className="button-caption">
                <span>⌁</span> Powered by your local FastAPI inference service
              </div>
            </section>

            <section className="panel result-panel">
              <div className="panel-header">
                <div className="panel-heading">
                  <span className="panel-number">02</span>
                  <div>
                    <h3>Analysis report</h3>
                    <p>Model prediction and confidence</p>
                  </div>
                </div>

                <span className="report-badge">
                  {result
                    ? "COMPLETE"
                    : loading
                      ? "PROCESSING"
                      : "AWAITING"}
                </span>
              </div>

              {!result && !loading && (
                <div className="report-empty">
                  <div className="scan-illustration">
                    <div className="scan-frame">
                      <span className="scan-corner tl" />
                      <span className="scan-corner tr" />
                      <span className="scan-corner bl" />
                      <span className="scan-corner br" />

                      <div className="scan-note">
                        <span>₹</span>
                        <div />
                        <div />
                        <div />
                      </div>

                      <span className="scan-line" />
                    </div>

                    <span className="scan-orbit orbit-one" />
                    <span className="scan-orbit orbit-two" />
                  </div>

                  <h3>Ready for inspection</h3>
                  <p>
                    Your classification report will appear here after
                    the image has been analyzed.
                  </p>

                  <div className="empty-steps">
                    <span>01</span> Upload image
                    <i />
                    <span>02</span> Run analysis
                  </div>
                </div>
              )}

              {loading && (
                <div className="report-empty">
                  <div className="processing-ring" />
                  <h3>Inspecting image...</h3>
                  <p>
                    The MobileNetV2 model is processing your image.
                    Please wait for the prediction.
                  </p>
                </div>
              )}

              {result && (
                <div className="report-result">
                  <div
                    className={`verdict ${
                      isReal ? "verdict-real" : "verdict-fake"
                    }`}
                  >
                    <span className="verdict-icon">
                      {isReal ? "✓" : "!"}
                    </span>

                    <div>
                      <span>MODEL CLASSIFICATION</span>
                      <h3>{result.prediction}</h3>
                      <p>
                        {isReal
                          ? "Classified as real by the model"
                          : "Classified as fake by the model"}
                      </p>
                    </div>

                    <span className="verdict-tag">
                      {isReal ? "REAL" : "FAKE"}
                    </span>
                  </div>

                  <div className="confidence-section">
                    <div className="confidence-heading">
                      <span>Prediction confidence</span>
                      <strong>{result.confidence_percent}%</strong>
                    </div>

                    <div className="confidence-track">
                      <div
                        className={`confidence-fill ${
                          isReal ? "fill-real" : "fill-fake"
                        }`}
                        style={{
                          width: `${Math.max(
                            0,
                            Math.min(
                              100,
                              Number(result.confidence_percent) || 0
                            )
                          )}%`,
                        }}
                      />
                    </div>

                    <p>
                      Confidence in the predicted class, not a guarantee
                      of authenticity.
                    </p>
                  </div>

                  <div className="probability-card">
                    <div className="probability-header">
                      <span>CLASS PROBABILITY</span>
                      <span>MODEL OUTPUT</span>
                    </div>

                    <div className="probability-item">
                      <span>
                        <i className="class-dot real-dot" /> Real
                      </span>
                      <strong>
                        {result.real_probability_percent}%
                      </strong>
                    </div>

                    <div className="probability-item">
                      <span>
                        <i className="class-dot fake-dot" /> Fake
                      </span>
                      <strong>
                        {(
                          100 -
                          Number(result.real_probability_percent)
                        ).toFixed(2)}
                        %
                      </strong>
                    </div>
                  </div>

                  <div className="report-meta">
                    <span>FILE</span>
                    <strong>{result.filename}</strong>
                  </div>

                  <div className="report-disclaimer">
                    <span>ⓘ</span>
                    <p>
                      AI-assisted screening only. This prediction is not
                      official proof of authenticity. Please verify suspicious
                      currency through an authorized bank.
                    </p>
                  </div>

                  <button className="secondary-button" onClick={reset}>
                    <span>＋</span> Inspect another note
                  </button>
                </div>
              )}
            </section>
          </div>

          <footer className="page-footer">
            <span>© 2026 NoteGuard · Deep Learning Project</span>
            <span>
              <i className="online-dot" /> LOCAL API · IMAGE CLASSIFICATION
            </span>
          </footer>
        </section>
      </main>
    </div>
  );
}

export default App;
