import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";

const AUDIO_EXT = /\.(mp3|wav|flac|ogg|m4a|aac)$/i;

async function pickAudioFile() {
  return invoke("plugin:dialog|open", {
    options: {
      multiple: false,
      filters: [{ name: "Audio", extensions: ["mp3", "wav", "flac", "ogg", "m4a", "aac"] }],
    },
  });
}

async function revealItemInDir(path) {
  // Command plugin opener: `reveal_item_in_dir(paths: Vec<PathBuf>)`
  return invoke("plugin:opener|reveal_item_in_dir", { paths: [path] });
}

const $ = (id) => document.getElementById(id);
const dropzone = $("dropzone");
const fileInfo = $("file-info");
const pickBtn = $("pick");
const runBtn = $("run");
const cancelBtn = $("cancel");
const statusEl = $("status");
const barFill = $("bar-fill");
const resultsEl = $("results");
const modelStatusEl = $("model-status");
const stemFieldset = document.querySelector(".options fieldset");
const stemChecks = [...document.querySelectorAll(".stem")];

let currentFile = null;
let running = false;

function setStatus(text, isError = false) {
  statusEl.className = isError ? "status error" : "status";
  statusEl.textContent = text;
}

function setBar(percent) {
  const p = Number.isFinite(percent) ? percent : 0;
  barFill.style.width = `${Math.min(100, Math.max(0, p))}%`;
}

function setBusy(busy) {
  running = busy;
  runBtn.disabled = busy || !currentFile;
  pickBtn.disabled = busy;
  stemFieldset.disabled = busy;
  cancelBtn.hidden = !busy;
  cancelBtn.disabled = false;
  dropzone.classList.toggle("disabled", busy);
}

function setFile(path) {
  if (!path || running) return;
  currentFile = path;
  fileInfo.textContent = path;
  runBtn.disabled = false;
  setStatus("Siap diproses.");
  resultsEl.replaceChildren();
  setBar(0);
}

async function refreshModelStatus() {
  try {
    const st = await invoke("model_status");
    if (st && st.available) {
      modelStatusEl.textContent = "Model htdemucs siap (offline).";
      modelStatusEl.className = "model-status ok";
    } else {
      modelStatusEl.textContent =
        "Model htdemucs belum ada — akan diunduh otomatis (±304 MB) saat pertama kali Proses ditekan.";
      modelStatusEl.className = "model-status";
    }
  } catch {
    modelStatusEl.textContent = "";
  }
}

function renderResults(outputs, folder) {
  resultsEl.replaceChildren();
  if (!outputs.length) return;

  const head = document.createElement("div");
  head.className = "results-head";
  const title = document.createElement("span");
  title.textContent = `Tersimpan di: ${folder}`;
  title.className = "results-folder";
  head.appendChild(title);
  if (folder) {
    const openBtn = document.createElement("button");
    openBtn.textContent = "Buka Folder";
    openBtn.addEventListener("click", async () => {
      try {
        await revealItemInDir(folder);
      } catch (e) {
        setStatus(String(e), true);
      }
    });
    head.appendChild(openBtn);
  }
  resultsEl.appendChild(head);

  for (const out of outputs) {
    const row = document.createElement("div");
    row.className = "result";
    const name = out.path.split("/").pop();
    const label = document.createElement("span");
    label.textContent = `${out.stem} — ${name}`;
    row.appendChild(label);
    const btn = document.createElement("button");
    btn.textContent = "Tampilkan";
    btn.addEventListener("click", async () => {
      try {
        await revealItemInDir(out.path);
      } catch (e) {
        setStatus(String(e), true);
      }
    });
    row.appendChild(btn);
    resultsEl.appendChild(row);
  }
}

pickBtn.addEventListener("click", async () => {
  if (running) return;
  try {
    const file = await pickAudioFile();
    if (file) setFile(file);
  } catch (e) {
    setStatus(`Gagal membuka dialog file: ${e}`, true);
  }
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  if (!running) dropzone.classList.add("over");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("over"));
dropzone.addEventListener("drop", (e) => e.preventDefault());

if (window.__TAURI_INTERNALS__) {
  getCurrentWebview()
    .onDragDropEvent((event) => {
      if (event.payload.type === "over") {
        if (!running) dropzone.classList.add("over");
      } else if (event.payload.type === "drop") {
        dropzone.classList.remove("over");
        if (running) return;
        const files = event.payload.paths.filter((p) => AUDIO_EXT.test(p));
        if (files.length) {
          setFile(files[0]);
        } else if (event.payload.paths.length) {
          setStatus("File tidak didukung. Pilih audio mp3/wav/flac/ogg/m4a/aac.", true);
        }
      } else {
        dropzone.classList.remove("over");
      }
    })
    .catch(() => {});

  listen("progress", (event) => {
    const { percent, stage } = event.payload || {};
    if (typeof percent === "number") setBar(percent);
    if (stage) setStatus(stage);
  }).catch(() => {});
}

runBtn.addEventListener("click", async () => {
  if (!currentFile || running) return;
  const stems = stemChecks.filter((el) => el.checked).map((el) => el.value);
  if (!stems.length) {
    setStatus("Pilih minimal satu stem.", true);
    return;
  }
  resultsEl.replaceChildren();
  setBar(0);
  setStatus("Menyiapkan…");
  setBusy(true);
  try {
    const outputs = await invoke("split_audio", { filePath: currentFile, stems });
    setBar(100);
    const folder = outputs.length ? outputs[0].path.replace(/\/[^/]+$/, "") : "";
    setStatus(`Selesai — ${outputs.length} stem disimpan.`);
    renderResults(outputs, folder);
    refreshModelStatus();
  } catch (err) {
    const msg = String(err ?? "Terjadi kesalahan tidak diketahui");
    if (msg.includes("Dibatalkan")) {
      setStatus("Dibatalkan.");
      setBar(0);
    } else {
      setStatus(msg, true);
    }
  } finally {
    setBusy(false);
  }
});

cancelBtn.addEventListener("click", async () => {
  if (!running) return;
  cancelBtn.disabled = true;
  setStatus("Membatalkan…");
  try {
    await invoke("cancel_split");
  } catch {
    cancelBtn.disabled = false;
  }
});

refreshModelStatus();
