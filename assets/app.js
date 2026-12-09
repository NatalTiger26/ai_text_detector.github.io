// AI Text Detector: runs the LLM-Text-Detection model in the browser.
// Pipeline: tokenizer.json (bert-base-uncased) -> int8 ONNX model -> softmax -> P(AI).

import * as ort from "onnxruntime-web";
import { Tokenizer } from "@huggingface/tokenizers";

const MODEL_DIR = "model/";
const ORT_WASM_PATH =
  window.ORT_WASM_PATH || "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const CACHE_NAME = "ai-text-detector-model";

const $ = (id) => document.getElementById(id);
const ui = {
  input: $("input"), run: $("run"), clear: $("clear"), counter: $("counter"),
  progress: $("progress"), progressLabel: $("progress-label"), progressFill: $("progress-fill"),
  error: $("error"), result: $("result"), prob: $("prob"), meterFill: $("meter-fill"),
  verdict: $("verdict"), coverage: $("coverage"),
};

let manifest = null;
let tokenizer = null;
let session = null;
let loading = null;

// ---------- setup ----------

async function init() {
  try {
    const res = await fetch(MODEL_DIR + "manifest.json", { cache: "no-cache" });
    if (!res.ok) throw new Error("no manifest");
    manifest = await res.json();
  } catch {
    $("missing-banner").hidden = false;
    return;
  }
  if (manifest.is_test_model) $("test-banner").hidden = false;
  showMetrics(manifest.checkpoint_metrics || {});
  ui.run.disabled = false;
}

function showMetrics(raw) {
  // The training notebook stores each metric as a per-epoch list. The saved
  // weights are from the last epoch, so report the last entry.
  const m = {};
  for (const [k, v] of Object.entries(raw)) m[k] = Array.isArray(v) ? v[v.length - 1] : v;
  const pct = (v) => (v > 1 ? v : v * 100).toFixed(1) + "%";
  const num = (v) => Number(v).toFixed(3);
  if (m.val_acc != null) $("m-acc").textContent = pct(m.val_acc);
  if (m.val_precision != null) $("m-prec").textContent = num(m.val_precision);
  if (m.val_recall != null) $("m-rec").textContent = num(m.val_recall);
  if (m.val_f1 != null) $("m-f1").textContent = num(m.val_f1);
  if (m.epoch != null) $("epoch-note").textContent = `, checkpoint from epoch ${Number(m.epoch) + 1}`;
}

// ---------- model loading ----------

async function fetchModelBytes() {
  const key = MODEL_DIR + "model.int8.onnx?sha=" + manifest.sha256;
  let cache = null;
  try {
    cache = await caches.open(CACHE_NAME);
    const hit = await cache.match(key);
    if (hit) return new Uint8Array(await hit.arrayBuffer());
  } catch { cache = null; } // Cache Storage can be unavailable (private mode, file://)

  const total = manifest.total_bytes;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const part of manifest.parts) {
    const res = await fetch(MODEL_DIR + part.file);
    if (!res.ok) throw new Error(`Could not download ${part.file} (HTTP ${res.status})`);
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      out.set(value, offset);
      offset += value.length;
      setProgress(offset / total, `Downloading model, ${(offset / 1e6).toFixed(0)} of ${(total / 1e6).toFixed(0)} MB (first visit only)`);
    }
  }
  if (offset !== total) throw new Error("Model download was incomplete. Please reload and try again.");

  const digest = await crypto.subtle.digest("SHA-256", out);
  const hex = [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
  if (hex !== manifest.sha256) throw new Error("Model file failed its integrity check. Please reload and try again.");

  if (cache) {
    try {
      for (const k of await cache.keys()) await cache.delete(k); // drop older model versions
      await cache.put(key, new Response(out));
    } catch { /* storage quota: fine, it just will not be cached */ }
  }
  return out;
}

async function loadModel() {
  if (session) return;
  if (loading) return loading;
  loading = (async () => {
    ui.progress.hidden = false;
    setProgress(0, "Loading tokenizer");
    const [tj, tc] = await Promise.all([
      fetch(MODEL_DIR + "tokenizer.json").then((r) => r.json()),
      fetch(MODEL_DIR + "tokenizer_config.json").then((r) => r.json()),
    ]);
    tokenizer = new Tokenizer(tj, tc);

    const bytes = await fetchModelBytes();
    setProgress(1, "Starting the model");
    ort.env.wasm.wasmPaths = ORT_WASM_PATH;
    ort.env.wasm.numThreads = 1; // GitHub Pages cannot send the headers needed for threads
    session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    ui.progress.hidden = true;
  })();
  try {
    await loading;
  } finally {
    loading = null;
  }
}

function setProgress(frac, label) {
  ui.progressFill.style.width = `${Math.round(frac * 100)}%`;
  ui.progressLabel.textContent = label;
}

// ---------- inference ----------

// Matches the training notebook: encode_plus(max_length=400, padding to 400,
// truncation keeps [CLS] + the first 398 word pieces + [SEP]).
function encode(text) {
  const maxLen = manifest.max_length || 400;
  const enc = tokenizer.encode(text);
  let ids = enc.ids;
  const totalTokens = ids.length;
  if (ids.length > maxLen) ids = [...ids.slice(0, maxLen - 1), ids[ids.length - 1]];
  const inputIds = new BigInt64Array(maxLen);
  const mask = new BigInt64Array(maxLen);
  ids.forEach((id, i) => { inputIds[i] = BigInt(id); mask[i] = 1n; });
  return { inputIds, mask, used: ids.length, totalTokens, maxLen };
}

async function predict(text) {
  const { inputIds, mask, used, totalTokens, maxLen } = encode(text);
  const feeds = {
    input_ids: new ort.Tensor("int64", inputIds, [1, maxLen]),
    attention_mask: new ort.Tensor("int64", mask, [1, maxLen]),
  };
  const out = await session.run(feeds);
  const [l0, l1] = out.logits.data;
  const m = Math.max(l0, l1);
  const e0 = Math.exp(l0 - m), e1 = Math.exp(l1 - m);
  return { pAI: e1 / (e0 + e1), used, totalTokens };
}

// ---------- UI ----------

function wordCount(s) {
  const t = s.trim();
  return t ? t.split(/\s+/).length : 0;
}

function verdictText(p) {
  // Describes the score, not certainty: this model's scores are not calibrated.
  if (p >= 0.9) return "Scores as strongly AI-like.";
  if (p >= 0.6) return "Leans AI-like.";
  if (p > 0.4) return "No clear lean either way.";
  if (p > 0.1) return "Leans human-like.";
  return "Scores as strongly human-like.";
}

async function onRun() {
  const text = ui.input.value.trim();
  ui.error.hidden = true;
  if (!text) return;
  ui.run.disabled = true;
  ui.run.textContent = "Working";
  try {
    await loadModel();
    const r = await predict(text);
    showResult(r, wordCount(text));
  } catch (err) {
    console.error(err);
    ui.progress.hidden = true;
    ui.error.textContent = err.message || String(err);
    ui.error.hidden = false;
  } finally {
    ui.run.disabled = false;
    ui.run.textContent = "Analyse";
  }
}

function showResult({ pAI, used, totalTokens }, words) {
  const pct = Math.round(pAI * 1000) / 10;
  ui.prob.textContent = pAI > 0.999 ? ">99.9%" : pAI < 0.001 ? "<0.1%" : `${pct}%`;
  ui.meterFill.style.width = `${pAI * 100}%`;
  ui.verdict.textContent = verdictText(pAI);
  const notes = [];
  // used and totalTokens both include [CLS] and [SEP]
  if (totalTokens > used) notes.push(`Only the first ${used - 2} of ${totalTokens - 2} tokens (about the first ${Math.round((used - 2) * 0.75)} words) were read.`);
  else notes.push(`All ${totalTokens - 2} tokens were read.`);
  if (words < 40) notes.push("This text is short, so the estimate is less reliable.");
  ui.coverage.textContent = notes.join(" ");
  ui.result.hidden = false;
  window.__lastResult = { pAI, used, totalTokens }; // for automated tests
}

ui.input.addEventListener("input", () => {
  const w = wordCount(ui.input.value);
  ui.counter.textContent = `${w} word${w === 1 ? "" : "s"}` + (w > 300 ? " (only about the first 300 are read)" : "");
});
ui.clear.addEventListener("click", () => {
  ui.input.value = "";
  ui.input.dispatchEvent(new Event("input"));
  ui.result.hidden = true;
});
ui.run.addEventListener("click", onRun);
ui.input.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") onRun();
});

init();
