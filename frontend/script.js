let activePack = "english_to_hindi";

// GSAP Initial Animations
window.addEventListener("DOMContentLoaded", () => {
    if (typeof gsap !== "undefined") {
        // Staggered card entrance
        gsap.from(".gsap-reveal", {
            y: 26,
            opacity: 0,
            duration: 0.7,
            stagger: 0.1,
            ease: "power3.out",
            clearProps: "transform",
        });

        // Subtle floating ambient orbs
        gsap.to(".orb-1", {
            x: 40,
            y: 30,
            duration: 9,
            repeat: -1,
            yoyo: true,
            ease: "sine.inOut",
        });
        gsap.to(".orb-2", {
            x: -35,
            y: -25,
            duration: 11,
            repeat: -1,
            yoyo: true,
            ease: "sine.inOut",
        });

        // Pulsing active dot
        gsap.to(".dot", {
            scale: 1.35,
            opacity: 0.55,
            duration: 1.2,
            repeat: -1,
            yoyo: true,
            ease: "sine.inOut",
        });
    }
});

// Toast Notification Helper
function showToast(message, isError = false) {
    const container = document.getElementById("toastContainer");
    const toast = document.createElement("div");
    toast.className = "toast" + (isError ? " error" : "");
    toast.innerText = message;
    container.appendChild(toast);

    if (typeof gsap !== "undefined") {
        gsap.fromTo(
            toast,
            { x: 60, opacity: 0 },
            { x: 0, opacity: 1, duration: 0.35, ease: "power2.out" }
        );
        setTimeout(() => {
            gsap.to(toast, {
                x: 60,
                opacity: 0,
                duration: 0.3,
                ease: "power2.in",
                onComplete: () => toast.remove(),
            });
        }, 3000);
    } else {
        setTimeout(() => toast.remove(), 3000);
    }
}

async function createPack() {
    const form = new FormData();
    form.append("source_lang", document.getElementById("srcLang").value);
    form.append("target_lang", document.getElementById("tgtLang").value);

    const res = await fetch("/api/packs", { method: "POST", body: form });
    const data = await res.json();
    activePack = data.pack.pack_id;

    const statusEl = document.getElementById("packStatus");
    statusEl.innerText = activePack;
    if (typeof gsap !== "undefined") {
        gsap.fromTo(statusEl, { scale: 1.25 }, { scale: 1, duration: 0.35, ease: "back.out(2)" });
    }
    showToast(`Active pack switched to ${activePack}`);
}

function showFileName(inputId, labelId) {
    const input = document.getElementById(inputId);
    const label = document.getElementById(labelId);
    if (input.files.length > 0) {
        label.innerText = input.files[0].name;
        label.style.color = "#f8fafc";
    }
}

async function uploadFile(fileType, inputId, statusId) {
    const input = document.getElementById(inputId);
    const statusEl = document.getElementById(statusId);

    if (!input.files.length) {
        statusEl.style.color = "#ef4444";
        statusEl.innerText = "Pehle CSV file select karo.";
        showToast("Please select a CSV file first.", true);
        return;
    }

    const form = new FormData();
    form.append("file_type", fileType);
    form.append("file", input.files[0]);

    const res = await fetch(`/api/packs/${activePack}/upload`, { method: "POST", body: form });
    const data = await res.json();

    if (res.ok) {
        statusEl.style.color = "#10b981";
        statusEl.innerText = "Uploaded successfully!";
        showToast("Dataset uploaded successfully!");
    } else {
        statusEl.style.color = "#ef4444";
        statusEl.innerText = "Error: " + data.detail;
        showToast("Upload failed: " + data.detail, true);
    }
}

async function runEDA() {
    const statsDiv = document.getElementById("edaStats");
    const errBox = document.getElementById("edaError");
    statsDiv.classList.add("hidden");
    errBox.classList.add("hidden");

    const res = await fetch(`/api/packs/${activePack}/process`, { method: "POST" });
    const data = await res.json();

    if (!res.ok) {
        errBox.innerText = "EDA Error: " + data.detail;
        errBox.classList.remove("hidden");
        showToast("EDA failed: " + data.detail, true);
        return;
    }

    const r = data.eda_report;
    statsDiv.innerHTML = `
        <div class="eda-stat"><div class="val" data-target="${r.initial_rows}">0</div><div class="lbl">Raw Rows</div></div>
        <div class="eda-stat"><div class="val" data-target="${r.cleaned_rows}">0</div><div class="lbl">Cleaned Rows</div></div>
        <div class="eda-stat"><div class="val" data-target="${r.removed_duplicates_or_empty}">0</div><div class="lbl">Removed</div></div>
        <div class="eda-stat"><div class="val" data-target="${r.dictionary_words}">0</div><div class="lbl">Dict Words</div></div>
        <div class="eda-stat"><div class="val" data-target="${r.train_rows}">0</div><div class="lbl">Train Split</div></div>
        <div class="eda-stat"><div class="val" data-target="${r.val_rows}">0</div><div class="lbl">Val Split</div></div>
    `;
    statsDiv.classList.remove("hidden");

    if (typeof gsap !== "undefined") {
        gsap.from(".eda-stat", {
            scale: 0.85,
            opacity: 0,
            duration: 0.4,
            stagger: 0.06,
            ease: "back.out(1.7)",
        });
        document.querySelectorAll(".eda-stat .val").forEach((el) => {
            const target = Number(el.dataset.target);
            const obj = { val: 0 };
            gsap.to(obj, {
                val: target,
                duration: 0.8,
                ease: "power2.out",
                onUpdate: () => {
                    el.innerText = Math.round(obj.val).toLocaleString();
                },
            });
        });
    } else {
        document.querySelectorAll(".eda-stat .val").forEach((el) => {
            el.innerText = el.dataset.target;
        });
    }
    showToast("Data cleaned & EDA report ready!");
}

function startTraining() {
    const btn = document.getElementById("trainBtn");
    const preset = document.getElementById("presetSelect").value;
    btn.disabled = true;
    btn.innerText = `Training (${preset})...`;

    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/train/${activePack}?preset=${preset}`);

    ws.onmessage = (event) => {
        const d = JSON.parse(event.data);
        if (d.status === "training") {
            document.getElementById("progressFill").style.width = d.progress_percent + "%";
            document.getElementById("progressPct").innerText = d.progress_percent + "%";
            document.getElementById("progressText").innerText =
                `Epoch ${d.epoch}/${d.total_epochs} • Loss: ${d.loss} • Val: ${d.val_loss ?? "-"}`;
        } else if (d.status === "completed") {
            document.getElementById("progressFill").style.width = "100%";
            document.getElementById("progressPct").innerText = "100%";
            document.getElementById("progressText").innerText =
                `Completed • Best Val Loss: ${d.final_loss}`;
            btn.disabled = false;
            btn.innerText = "Start Training (Live Progress)";
            showToast(`Training completed! Best Val Loss: ${d.final_loss}`);
        } else if (d.status === "error") {
            document.getElementById("progressText").innerText = `Error: ${d.message}`;
            btn.disabled = false;
            btn.innerText = "Start Training (Live Progress)";
            showToast("Training error: " + d.message, true);
        }
    };

    ws.onerror = () => {
        document.getElementById("progressText").innerText = "Connection error.";
        btn.disabled = false;
        btn.innerText = "Start Training (Live Progress)";
        showToast("WebSocket connection error.", true);
    };
}

async function sendTranslate() {
    const input = document.getElementById("chatInput");
    const text = input.value.trim();
    if (!text) return;

    const empty = document.getElementById("chatEmpty");
    if (empty) empty.remove();

    const form = new FormData();
    form.append("text", text);

    const res = await fetch(`/api/packs/${activePack}/translate`, { method: "POST", body: form });
    const data = await res.json();

    const box = document.getElementById("chatBox");
    const safeSrc = escapeHtml(data.source);
    const safeTgt = escapeHtml(data.translation);

    const userMsg = document.createElement("div");
    userMsg.className = "msg msg-user";
    userMsg.innerHTML = `<div class="sender">You</div><div>${safeSrc}</div>`;

    const aiMsg = document.createElement("div");
    aiMsg.className = "msg msg-ai";
    aiMsg.innerHTML = `
        <div class="sender">CustomTranslatorAI</div>
        <div>${safeTgt}</div>
        <button class="correct-btn" onclick="correctTranslation(${JSON.stringify(data.source).replace(/"/g, '&quot;')}, ${JSON.stringify(data.translation).replace(/"/g, '&quot;')})">
            ✎ Correct
        </button>
    `;

    box.appendChild(userMsg);
    box.appendChild(aiMsg);

    if (typeof gsap !== "undefined") {
        gsap.from([userMsg, aiMsg], {
            y: 14,
            opacity: 0,
            duration: 0.35,
            stagger: 0.1,
            ease: "power2.out",
        });
    }

    input.value = "";
    box.scrollTop = box.scrollHeight;
}

async function correctTranslation(sourceText, oldTranslation) {
    const newTarget = prompt(`Sahi translation likho for:\n"${sourceText}"`, oldTranslation);
    if (!newTarget || !newTarget.trim()) return;

    const form = new FormData();
    form.append("source", sourceText);
    form.append("target", newTarget.trim());

    const res = await fetch(`/api/packs/${activePack}/feedback`, { method: "POST", body: form });
    if (res.ok) {
        showToast(`Saved: "${sourceText}" → "${newTarget.trim()}"`);
    } else {
        showToast("Correction save karne mein error aaya.", true);
    }
}

function escapeHtml(str) {
    return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}