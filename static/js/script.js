(() => {
  const imageInput = document.getElementById("soil-image-input");
  const uploadBtn = document.getElementById("upload-btn");
  const dropzone = document.getElementById("upload-dropzone");
  const imagePreview = document.getElementById("image-preview");
  const uploadPlaceholder = document.getElementById("upload-placeholder");

  const soilResult = document.getElementById("soil-result");
  const cropResult = document.getElementById("crop-result");
  const imageMetrics = document.getElementById("image-metrics");
  const confidenceSection = document.getElementById("confidence-section");
  const confidenceBars = document.getElementById("confidence-bars");

  const cropForm = document.getElementById("crop-form");
  const recommendBtn = document.getElementById("recommend-btn");
  const resetBtn = document.getElementById("reset-btn");
  const statusBanner = document.getElementById("status-banner");

  const soilTypeSelect = document.getElementById("input-soil-type");
  const seasonSelect = document.getElementById("input-season");

  const paramKeys = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"];
  let soilDefaults = {
    Alluvial: { N: 80, P: 45, K: 40, temperature: 25, humidity: 75, ph: 6.5, rainfall: 100 },
    Black: { N: 60, P: 40, K: 50, temperature: 28, humidity: 65, ph: 7.2, rainfall: 90 },
    Clay: { N: 50, P: 35, K: 45, temperature: 24, humidity: 80, ph: 6.8, rainfall: 120 },
    Red: { N: 40, P: 30, K: 35, temperature: 27, humidity: 60, ph: 6.0, rainfall: 85 },
    Sandy: { N: 30, P: 25, K: 30, temperature: 30, humidity: 50, ph: 6.3, rainfall: 60 },
  };

  function setStatus(message, isError = false) {
    statusBanner.textContent = message;
    statusBanner.classList.toggle("error", isError);
  }

  function applySoilParameters(soilType) {
    const params = soilDefaults[soilType];
    if (!params) return;
    paramKeys.forEach((key) => {
      const input = document.getElementById(`input-${key}`);
      if (input && params[key] !== undefined) {
        input.value = params[key];
      }
    });
    soilTypeSelect.value = soilType;
  }

  function renderMetrics(metrics) {
    if (!metrics) {
      imageMetrics.classList.add("hidden");
      imageMetrics.innerHTML = "";
      return;
    }
    const items = [
      ["R", metrics.red],
      ["G", metrics.green],
      ["B", metrics.blue],
      ["Bright", metrics.brightness],
      ["Sat", metrics.saturation],
    ];
    imageMetrics.innerHTML = items
      .map(([label, val]) => `<div class="metric-chip"><span>${label}</span><strong>${val}</strong></div>`)
      .join("");
    imageMetrics.classList.remove("hidden");
  }

  function renderConfidence(probabilities) {
    if (!Array.isArray(probabilities) || probabilities.length === 0) {
      confidenceSection.classList.add("hidden");
      confidenceBars.innerHTML = "";
      return;
    }
    confidenceBars.innerHTML = probabilities
      .map(
        ({ crop, confidence }) => `
        <div class="bar-row">
          <span>${crop}</span>
          <div class="bar-track">
            <div class="bar-fill" style="width: ${Math.max(0, Math.min(100, confidence))}%"></div>
          </div>
          <span class="bar-pct">${confidence.toFixed(1)}%</span>
        </div>`
      )
      .join("");
    confidenceSection.classList.remove("hidden");
  }

  async function loadSoilDefaults() {
    try {
      const res = await fetch("/api/soil-defaults");
      if (res.ok) {
        soilDefaults = await res.json();
      }
    } catch (_err) {
      // Fall back to built-in defaults silently.
    }
  }

  async function handleImageFile(file) {
    if (!file) return;
    if (file.size > 4 * 1024 * 1024) {
      setStatus("Image must be smaller than 4 MB.", true);
      return;
    }

    const reader = new FileReader();
    reader.onload = (event) => {
      imagePreview.src = event.target.result;
      imagePreview.classList.remove("hidden");
      uploadPlaceholder.classList.add("hidden");
    };
    reader.readAsDataURL(file);

    uploadBtn.disabled = true;
    setStatus("Analyzing soil image...");

    try {
      const formData = new FormData();
      formData.append("image", file);

      const response = await fetch("/api/classify-soil", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Unable to classify soil image.");
      }

      soilResult.textContent = data.soil_type;
      cropResult.textContent = "Not available";
      renderConfidence([]);
      renderMetrics(data.metrics);
      applySoilParameters(data.soil_type);
      setStatus(`Soil image analyzed: estimated ${data.soil_type} soil. Defaults auto-filled.`);
    } catch (error) {
      setStatus(error.message, true);
    } finally {
      uploadBtn.disabled = false;
    }
  }

  uploadBtn.addEventListener("click", () => imageInput.click());

  imageInput.addEventListener("change", () => {
    const file = imageInput.files && imageInput.files[0];
    handleImageFile(file);
  });

  ["dragenter", "dragover"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) {
      handleImageFile(file);
    }
  });

  soilTypeSelect.addEventListener("change", () => {
    applySoilParameters(soilTypeSelect.value);
    setStatus(`Loaded typical parameters for ${soilTypeSelect.value} soil.`);
  });

  cropForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    recommendBtn.disabled = true;
    setStatus("Generating crop recommendation...");

    const payload = {
      soil_type: soilTypeSelect.value,
      season: seasonSelect.value,
    };
    paramKeys.forEach((key) => {
      payload[key] = document.getElementById(`input-${key}`).value;
    });

    try {
      const response = await fetch("/api/recommend-crop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Could not generate crop recommendation.");
      }

      cropResult.textContent = data.recommended_crop;
      renderConfidence(data.probabilities);
      setStatus(`Recommended crop: ${data.recommended_crop}`);
    } catch (error) {
      setStatus(error.message, true);
    } finally {
      recommendBtn.disabled = false;
    }
  });

  resetBtn.addEventListener("click", () => {
    applySoilParameters("Alluvial");
    seasonSelect.value = "Kharif";
    imageInput.value = "";
    imagePreview.src = "";
    imagePreview.classList.add("hidden");
    uploadPlaceholder.classList.remove("hidden");
    soilResult.textContent = "Not detected";
    cropResult.textContent = "Not available";
    renderMetrics(null);
    renderConfidence([]);
    setStatus("Inputs reset.");
  });

  loadSoilDefaults();
})();
