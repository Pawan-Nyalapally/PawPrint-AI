// frontend/script.js

// Same-origin relative path for API calls (compatible with local, containerized, and proxy environments)
const API_URL = "";

let currentDebugImage = null;
let currentOriginalImage = null;
let isDebugView = false;

document.addEventListener("DOMContentLoaded", () => {
    fetchHistory();
});

// ==========================================
// HISTORY SIDEBAR MANAGEMENT
// ==========================================
function toggleHistory() {
    const sidebar = document.getElementById("historySidebar");
    const overlay = document.getElementById("sidebarOverlay");
    sidebar.classList.toggle("open");
    overlay.classList.toggle("open");
}

async function fetchHistory() {
    try {
        const res = await fetch(`${API_URL}/history`);
        if (!res.ok) throw new Error("Failed to load scan history");
        const history = await res.json();
        renderHistory(history);
    } catch (err) {
        console.error("History fetch error:", err);
    }
}

function renderHistory(history) {
    const list = document.getElementById("historyList");
    if (!history || history.length === 0) {
        list.innerHTML = '<div class="history-empty">No scans yet.</div>';
        return;
    }

    list.innerHTML = history.map(item => `
        <div class="history-card">
            <div class="h-header">
                <strong>${formatAnimalName(item.animal)}</strong>
                <span class="h-conf">${item.confidence}%</span>
            </div>
            <div class="h-meta">
                <span>${item.age_group}</span> • 
                <span>${new Date(item.timestamp).toLocaleString(undefined, {
                    month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'
                })}</span>
            </div>
        </div>
    `).join('');
}

function formatAnimalName(name) {
    if (!name) return "Unknown";
    return name.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
}

// ==========================================
// IMAGE UPLOAD & PREVIEW
// ==========================================
function handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        document.getElementById("imageInput").files = files;
        previewImage({ target: { files: files } });
    }
}

function previewImage(event) {
    const file = event.target.files[0];
    if (!file) return;

    resetUI(false);

    currentOriginalImage = URL.createObjectURL(file);
    const preview = document.getElementById("preview");
    preview.src = currentOriginalImage;

    const container = document.getElementById("imagePreviewContainer");
    container.style.display = "block";

    document.getElementById("predictBtn").disabled = false;
}

// ==========================================
// PREDICTION API REQUEST
// ==========================================
async function uploadImage() {
    const input = document.getElementById("imageInput");
    const file = input.files[0];
    if (!file) return;

    const btn = document.getElementById("predictBtn");
    const loader = document.getElementById("loader");
    const errorDiv = document.getElementById("error");

    btn.disabled = true;
    loader.style.display = "flex";
    errorDiv.style.display = "none";
    document.getElementById("result").style.display = "none";
    document.getElementById("viewToggle").style.display = "none";
    isDebugView = false;
    document.getElementById("debugToggle").checked = false;

    const formData = new FormData();
    formData.append("file", file);

    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: "POST",
            body: formData,
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.message || data.error || "Prediction failed");
        }

        displayResult(data);
        fetchHistory();

    } catch (err) {
        showError(err.message);
    } finally {
        loader.style.display = "none";
        btn.disabled = false;
    }
}

function displayResult(data) {
    const resultSection = document.getElementById("result");
    resultSection.style.display = "block";

    document.getElementById("animalName").textContent = formatAnimalName(data.animal);
    document.getElementById("confidenceValue").textContent = data.confidence + "%";
    document.getElementById("ageValue").textContent = data.estimated_age_group;
    document.getElementById("wildnessValue").textContent = data.wildness_level;
    document.getElementById("riskValue").textContent = data.human_risk_level;

    const fill = document.getElementById("confidenceFill");
    fill.style.width = "0%";

    fill.className = "confidence-bar-fill";
    if (data.confidence > 80) fill.classList.add("high");
    else if (data.confidence > 50) fill.classList.add("medium");
    else fill.classList.add("low");

    setTimeout(() => {
        fill.style.width = data.confidence + "%";
    }, 100);

    if (data.debug_image) {
        currentDebugImage = data.debug_image;
        document.getElementById("debugPreview").src = currentDebugImage;
        document.getElementById("viewToggle").style.display = "flex";
    }

    resultSection.scrollIntoView({ behavior: 'smooth' });
}

// ==========================================
// ANALYSIS OVERLAY TOGGLE
// ==========================================
function toggleDebugView() {
    const toggle = document.getElementById("debugToggle");
    const preview = document.getElementById("preview");
    const debugPreview = document.getElementById("debugPreview");

    if (toggle.checked) {
        preview.style.display = "none";
        debugPreview.style.display = "block";
    } else {
        preview.style.display = "block";
        debugPreview.style.display = "none";
    }
}

// ==========================================
// UI RESET & HELPERS
// ==========================================
function resetUI(clearFile = true) {
    document.getElementById("result").style.display = "none";
    document.getElementById("error").style.display = "none";
    document.getElementById("viewToggle").style.display = "none";
    document.getElementById("debugPreview").src = "";
    document.getElementById("debugToggle").checked = false;

    if (clearFile) {
        document.getElementById("imageInput").value = "";
        document.getElementById("imagePreviewContainer").style.display = "none";
        document.getElementById("predictBtn").disabled = true;
        currentOriginalImage = null;
    }

    currentDebugImage = null;
}

function showError(msg) {
    const errDiv = document.getElementById("error");
    errDiv.textContent = msg;
    errDiv.style.display = "block";
}

function openHowModal(e) {
    e.preventDefault();
    document.getElementById("howModal").style.display = "flex";
    document.getElementById("howModal").setAttribute("aria-hidden", "false");
}

function closeHowModal() {
    document.getElementById("howModal").style.display = "none";
    document.getElementById("howModal").setAttribute("aria-hidden", "true");
}

window.onclick = function (event) {
    const modal = document.getElementById("howModal");
    if (event.target == modal) {
        closeHowModal();
    }
}
