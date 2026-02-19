import { MODEL } from "./model-weights.js";

const GRID = 28;
const PIXELS = GRID * GRID;
const DOWNSAMPLED = 14 * 14;
const CANVAS_SIZE = 420;
const CELL = CANVAS_SIZE / GRID;
const SNAPSHOT_KEY = "digit-network-snapshots-v1";

const model = {
  inputSize: MODEL.inputSize,
  hidden1Size: MODEL.hidden1Size,
  hidden2Size: MODEL.hidden2Size,
  outputSize: MODEL.outputSize,
  w1: Float32Array.from(MODEL.w1),
  b1: Float32Array.from(MODEL.b1),
  w2: Float32Array.from(MODEL.w2),
  b2: Float32Array.from(MODEL.b2),
  w3: Float32Array.from(MODEL.w3),
  b3: Float32Array.from(MODEL.b3),
};

const refs = {
  drawCanvas: document.getElementById("drawCanvas"),
  brushSize: document.getElementById("brushSize"),
  normalizeToggle: document.getElementById("normalizeToggle"),
  heatmapToggle: document.getElementById("heatmapToggle"),
  undoBtn: document.getElementById("undoBtn"),
  redoBtn: document.getElementById("redoBtn"),
  clearBtn: document.getElementById("clearBtn"),
  exportPngBtn: document.getElementById("exportPngBtn"),
  exportJsonBtn: document.getElementById("exportJsonBtn"),
  importJsonBtn: document.getElementById("importJsonBtn"),
  importFileInput: document.getElementById("importFileInput"),
  saveSnapshotBtn: document.getElementById("saveSnapshotBtn"),
  snapshotSelect: document.getElementById("snapshotSelect"),
  loadSnapshotBtn: document.getElementById("loadSnapshotBtn"),
  deleteSnapshotBtn: document.getElementById("deleteSnapshotBtn"),
  predDigit: document.getElementById("predDigit"),
  predConfidence: document.getElementById("predConfidence"),
  top3List: document.getElementById("top3List"),
  probabilityBars: document.getElementById("probabilityBars"),
  rawPreview: document.getElementById("rawPreview"),
  normalizedPreview: document.getElementById("normalizedPreview"),
  connectionThreshold: document.getElementById("connectionThreshold"),
  animateToggle: document.getElementById("animateToggle"),
  networkCanvas: document.getElementById("networkCanvas"),
  explanation: document.getElementById("explanation"),
};

const drawCtx = refs.drawCanvas.getContext("2d");
const rawPreviewCtx = refs.rawPreview.getContext("2d");
const normalizedPreviewCtx = refs.normalizedPreview.getContext("2d");
const networkCtx = refs.networkCanvas.getContext("2d");

const state = {
  pixels: new Float32Array(PIXELS),
  normalizedPixels: new Float32Array(PIXELS),
  prediction: null,
  drawing: false,
  lastPoint: null,
  history: [],
  redo: [],
  bars: [],
  snapshots: [],
  predictionQueued: false,
  animationStep: 0,
};

function initialize() {
  buildProbabilityBars();
  loadSnapshots();
  wireEvents();
  resetDrawing();
  schedulePrediction();
  animationLoop();
}

function wireEvents() {
  refs.drawCanvas.addEventListener("pointerdown", onPointerDown);
  refs.drawCanvas.addEventListener("pointermove", onPointerMove);
  refs.drawCanvas.addEventListener("pointerup", onPointerUp);
  refs.drawCanvas.addEventListener("pointerleave", onPointerUp);
  refs.drawCanvas.addEventListener("pointercancel", onPointerUp);

  refs.undoBtn.addEventListener("click", undo);
  refs.redoBtn.addEventListener("click", redo);
  refs.clearBtn.addEventListener("click", () => {
    resetDrawing();
    schedulePrediction();
  });

  refs.exportPngBtn.addEventListener("click", exportPng);
  refs.exportJsonBtn.addEventListener("click", exportJson);
  refs.importJsonBtn.addEventListener("click", () => refs.importFileInput.click());
  refs.importFileInput.addEventListener("change", importJson);

  refs.saveSnapshotBtn.addEventListener("click", saveSnapshot);
  refs.loadSnapshotBtn.addEventListener("click", loadSnapshot);
  refs.deleteSnapshotBtn.addEventListener("click", deleteSnapshot);

  refs.normalizeToggle.addEventListener("change", schedulePrediction);
  refs.heatmapToggle.addEventListener("change", renderDrawCanvas);
  refs.connectionThreshold.addEventListener("input", renderNetwork);
  refs.animateToggle.addEventListener("change", renderNetwork);

  document.addEventListener("keydown", onKeyDown);
}

function buildProbabilityBars() {
  refs.probabilityBars.innerHTML = "";
  for (let digit = 0; digit <= 9; digit += 1) {
    const row = document.createElement("div");
    row.className = "bar-row";

    const label = document.createElement("strong");
    label.textContent = String(digit);

    const track = document.createElement("div");
    track.className = "bar-track";

    const fill = document.createElement("div");
    fill.className = "bar-fill";
    track.appendChild(fill);

    const percent = document.createElement("span");
    percent.textContent = "0.0%";

    row.append(label, track, percent);
    refs.probabilityBars.appendChild(row);
    state.bars.push({ fill, percent });
  }
}

function onPointerDown(event) {
  event.preventDefault();
  refs.drawCanvas.setPointerCapture(event.pointerId);
  state.drawing = true;
  state.lastPoint = pointFromEvent(event);
  state.redo = [];
  paintLine(state.lastPoint, state.lastPoint);
  schedulePrediction();
}

function onPointerMove(event) {
  if (!state.drawing) {
    return;
  }
  event.preventDefault();
  const current = pointFromEvent(event);
  paintLine(state.lastPoint, current);
  state.lastPoint = current;
  schedulePrediction();
}

function onPointerUp(event) {
  if (!state.drawing) {
    return;
  }
  event.preventDefault();
  state.drawing = false;
  state.lastPoint = null;
  commitHistory();
  schedulePrediction();
}

function pointFromEvent(event) {
  const rect = refs.drawCanvas.getBoundingClientRect();
  const x = ((event.clientX - rect.left) / rect.width) * GRID;
  const y = ((event.clientY - rect.top) / rect.height) * GRID;
  return { x, y };
}

function paintLine(from, to) {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const distance = Math.hypot(dx, dy);
  const steps = Math.max(1, Math.ceil(distance * 2.6));
  for (let i = 0; i <= steps; i += 1) {
    const t = i / steps;
    paintAt(from.x + dx * t, from.y + dy * t);
  }
}

function paintAt(gx, gy) {
  const brush = Number.parseFloat(refs.brushSize.value);
  const radius = brush;
  const minX = Math.max(0, Math.floor(gx - radius - 1));
  const maxX = Math.min(GRID - 1, Math.ceil(gx + radius + 1));
  const minY = Math.max(0, Math.floor(gy - radius - 1));
  const maxY = Math.min(GRID - 1, Math.ceil(gy + radius + 1));
  const sigma = Math.max(0.4, radius * 0.56);
  const sigmaSq2 = 2 * sigma * sigma;

  for (let y = minY; y <= maxY; y += 1) {
    for (let x = minX; x <= maxX; x += 1) {
      const d = Math.hypot(x + 0.5 - gx, y + 0.5 - gy);
      if (d > radius + 0.7) {
        continue;
      }
      const value = Math.exp(-(d * d) / sigmaSq2) * 0.74;
      const idx = y * GRID + x;
      state.pixels[idx] = Math.min(1, state.pixels[idx] + value);
    }
  }
}

function commitHistory() {
  const previous = state.history[state.history.length - 1];
  if (previous && arraysAlmostEqual(previous, state.pixels)) {
    return;
  }
  state.history.push(state.pixels.slice());
  if (state.history.length > 90) {
    state.history.shift();
  }
}

function arraysAlmostEqual(a, b) {
  if (!a || a.length !== b.length) {
    return false;
  }
  for (let i = 0; i < a.length; i += 1) {
    if (Math.abs(a[i] - b[i]) > 1e-4) {
      return false;
    }
  }
  return true;
}

function undo() {
  if (state.history.length <= 1) {
    return;
  }
  const current = state.history.pop();
  state.redo.push(current);
  const restored = state.history[state.history.length - 1];
  state.pixels.set(restored);
  schedulePrediction();
}

function redo() {
  if (state.redo.length === 0) {
    return;
  }
  const restored = state.redo.pop();
  state.history.push(restored);
  state.pixels.set(restored);
  schedulePrediction();
}

function resetDrawing() {
  state.pixels.fill(0);
  state.normalizedPixels.fill(0);
  state.history = [state.pixels.slice()];
  state.redo = [];
  renderDrawCanvas();
  renderPreview(rawPreviewCtx, state.pixels);
  renderPreview(normalizedPreviewCtx, state.normalizedPixels);
}

function schedulePrediction() {
  if (state.predictionQueued) {
    return;
  }
  state.predictionQueued = true;
  requestAnimationFrame(() => {
    state.predictionQueued = false;
    runPrediction();
  });
}

function runPrediction() {
  renderDrawCanvas();
  const processed = preprocessImage(state.pixels, refs.normalizeToggle.checked);
  state.normalizedPixels.set(processed);
  const input14 = downsampleTo14(processed);
  state.prediction = infer(input14);
  renderPrediction();
  renderPreview(rawPreviewCtx, state.pixels);
  renderPreview(normalizedPreviewCtx, state.normalizedPixels);
  renderNetwork();
}

function preprocessImage(inputPixels, normalizeCenter) {
  const out = new Float32Array(PIXELS);
  let maxVal = 0;
  for (let i = 0; i < inputPixels.length; i += 1) {
    if (inputPixels[i] > maxVal) {
      maxVal = inputPixels[i];
    }
  }
  if (maxVal < 1e-8) {
    return out;
  }

  const normalized = new Float32Array(PIXELS);
  for (let i = 0; i < normalized.length; i += 1) {
    normalized[i] = inputPixels[i] / maxVal;
  }

  if (!normalizeCenter) {
    return normalized;
  }

  let minX = GRID;
  let minY = GRID;
  let maxX = 0;
  let maxY = 0;
  let mass = 0;
  let cx = 0;
  let cy = 0;

  for (let y = 0; y < GRID; y += 1) {
    for (let x = 0; x < GRID; x += 1) {
      const v = normalized[y * GRID + x];
      if (v > 0.08) {
        minX = Math.min(minX, x);
        minY = Math.min(minY, y);
        maxX = Math.max(maxX, x);
        maxY = Math.max(maxY, y);
      }
      mass += v;
      cx += x * v;
      cy += y * v;
    }
  }

  if (mass < 1e-8) {
    return normalized;
  }

  const bboxW = Math.max(1, maxX - minX + 1);
  const bboxH = Math.max(1, maxY - minY + 1);
  const scale = 20 / Math.max(bboxW, bboxH);
  const centerX = cx / mass;
  const centerY = cy / mass;

  for (let y = 0; y < GRID; y += 1) {
    for (let x = 0; x < GRID; x += 1) {
      const v = normalized[y * GRID + x];
      if (v < 0.01) {
        continue;
      }
      const nx = (x - centerX) * scale + 14;
      const ny = (y - centerY) * scale + 14;
      splatToImage(out, nx, ny, v);
    }
  }

  let outMax = 0;
  for (let i = 0; i < out.length; i += 1) {
    if (out[i] > outMax) {
      outMax = out[i];
    }
  }
  if (outMax > 1e-8) {
    for (let i = 0; i < out.length; i += 1) {
      out[i] = Math.min(1, out[i] / outMax);
    }
  }

  return out;
}

function splatToImage(image, x, y, value) {
  if (value <= 0) {
    return;
  }
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const x1 = x0 + 1;
  const y1 = y0 + 1;
  const tx = x - x0;
  const ty = y - y0;

  const w00 = (1 - tx) * (1 - ty);
  const w10 = tx * (1 - ty);
  const w01 = (1 - tx) * ty;
  const w11 = tx * ty;

  addPixel(image, x0, y0, value * w00);
  addPixel(image, x1, y0, value * w10);
  addPixel(image, x0, y1, value * w01);
  addPixel(image, x1, y1, value * w11);
}

function addPixel(image, x, y, value) {
  if (x < 0 || x >= GRID || y < 0 || y >= GRID || value <= 0) {
    return;
  }
  const idx = y * GRID + x;
  image[idx] = Math.min(1, image[idx] + value);
}

function downsampleTo14(image28) {
  const out = new Float32Array(DOWNSAMPLED);
  for (let y = 0; y < 14; y += 1) {
    for (let x = 0; x < 14; x += 1) {
      let sum = 0;
      for (let dy = 0; dy < 2; dy += 1) {
        for (let dx = 0; dx < 2; dx += 1) {
          const px = x * 2 + dx;
          const py = y * 2 + dy;
          sum += image28[py * GRID + px];
        }
      }
      out[y * 14 + x] = sum * 0.25;
    }
  }
  return out;
}

function infer(input) {
  const z1 = new Float32Array(model.hidden1Size);
  const a1 = new Float32Array(model.hidden1Size);
  const z2 = new Float32Array(model.hidden2Size);
  const a2 = new Float32Array(model.hidden2Size);
  const logits = new Float32Array(model.outputSize);
  const probs = new Float32Array(model.outputSize);

  for (let j = 0; j < model.hidden1Size; j += 1) {
    let sum = model.b1[j];
    for (let i = 0; i < model.inputSize; i += 1) {
      sum += input[i] * model.w1[i * model.hidden1Size + j];
    }
    z1[j] = sum;
    a1[j] = sum > 0 ? sum : 0;
  }

  for (let j = 0; j < model.hidden2Size; j += 1) {
    let sum = model.b2[j];
    for (let i = 0; i < model.hidden1Size; i += 1) {
      sum += a1[i] * model.w2[i * model.hidden2Size + j];
    }
    z2[j] = sum;
    a2[j] = sum > 0 ? sum : 0;
  }

  for (let j = 0; j < model.outputSize; j += 1) {
    let sum = model.b3[j];
    for (let i = 0; i < model.hidden2Size; i += 1) {
      sum += a2[i] * model.w3[i * model.outputSize + j];
    }
    logits[j] = sum;
  }

  softmax(logits, probs);

  return { input, z1, a1, z2, a2, logits, probs };
}

function softmax(logits, out) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i += 1) {
    if (logits[i] > max) {
      max = logits[i];
    }
  }
  let sum = 0;
  for (let i = 0; i < logits.length; i += 1) {
    const value = Math.exp(logits[i] - max);
    out[i] = value;
    sum += value;
  }
  for (let i = 0; i < logits.length; i += 1) {
    out[i] /= sum;
  }
}

function renderDrawCanvas() {
  drawCtx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
  drawCtx.fillStyle = "#ffffff";
  drawCtx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);

  const heat = refs.heatmapToggle.checked;
  for (let y = 0; y < GRID; y += 1) {
    for (let x = 0; x < GRID; x += 1) {
      const v = state.pixels[y * GRID + x];
      if (v < 0.01) {
        continue;
      }
      if (heat) {
        const hue = 250 - Math.round(v * 220);
        drawCtx.fillStyle = `hsla(${hue}, 84%, 49%, ${0.2 + v * 0.8})`;
      } else {
        drawCtx.fillStyle = `rgba(15, 20, 35, ${0.12 + v * 0.88})`;
      }
      drawCtx.fillRect(x * CELL, y * CELL, CELL, CELL);
    }
  }

  drawCtx.strokeStyle = "rgba(41, 53, 84, 0.09)";
  drawCtx.lineWidth = 1;
  for (let i = 0; i <= GRID; i += 1) {
    const p = i * CELL;
    drawCtx.beginPath();
    drawCtx.moveTo(0, p);
    drawCtx.lineTo(CANVAS_SIZE, p);
    drawCtx.stroke();
    drawCtx.beginPath();
    drawCtx.moveTo(p, 0);
    drawCtx.lineTo(p, CANVAS_SIZE);
    drawCtx.stroke();
  }
}

function renderPreview(ctx, pixels) {
  const size = 140;
  const pixelSize = size / GRID;
  ctx.clearRect(0, 0, size, size);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, size, size);
  for (let y = 0; y < GRID; y += 1) {
    for (let x = 0; x < GRID; x += 1) {
      const v = pixels[y * GRID + x];
      if (v < 0.01) {
        continue;
      }
      ctx.fillStyle = `rgba(10, 15, 26, ${0.08 + v * 0.92})`;
      ctx.fillRect(x * pixelSize, y * pixelSize, pixelSize, pixelSize);
    }
  }
}

function renderPrediction() {
  if (!state.prediction) {
    return;
  }

  const { probs } = state.prediction;
  const sorted = topKIndices(probs, 3);
  const winner = sorted[0];
  const confidence = probs[winner];

  refs.predDigit.textContent = String(winner);
  refs.predConfidence.textContent = `${(confidence * 100).toFixed(1)}%`;

  refs.top3List.innerHTML = "";
  for (const idx of sorted) {
    const li = document.createElement("li");
    li.textContent = `Digit ${idx} - ${(probs[idx] * 100).toFixed(2)}%`;
    refs.top3List.appendChild(li);
  }

  for (let i = 0; i <= 9; i += 1) {
    state.bars[i].fill.style.width = `${Math.max(0.1, probs[i] * 100).toFixed(2)}%`;
    state.bars[i].percent.textContent = `${(probs[i] * 100).toFixed(1)}%`;
  }
}

function topKIndices(values, k) {
  return Array.from(values, (_, i) => i)
    .sort((a, b) => values[b] - values[a])
    .slice(0, k);
}

function renderNetwork() {
  const ctx = networkCtx;
  const width = refs.networkCanvas.width;
  const height = refs.networkCanvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#fbfcff";
  ctx.fillRect(0, 0, width, height);

  if (!state.prediction) {
    return;
  }

  const threshold = Number.parseFloat(refs.connectionThreshold.value);
  const { a1, a2, probs } = state.prediction;
  const winner = argMax(probs);

  const layer1 = makeLayerPositions(model.hidden1Size, 36, width - 36, 135);
  const layer2 = makeLayerPositions(model.hidden2Size, 64, width - 64, 290);
  const output = makeLayerPositions(10, 95, width - 95, 52);

  drawLayerConnections(layer1, layer2, model.w2, model.hidden2Size, a1, threshold);
  drawLayerConnections(layer2, output, model.w3, model.outputSize, a2, threshold);

  drawLayerNodes(layer1, a1, 5, "#dbe4ff", null);
  drawLayerNodes(layer2, a2, 7, "#d9edff", null);
  drawOutputNodes(output, probs, winner);
  drawLegend();
  drawAnimatedFlow(layer2, output, a2, winner, threshold);
  updateExplanation(a1, a2, probs, winner);
}

function makeLayerPositions(count, startX, endX, y) {
  const positions = [];
  const step = count === 1 ? 0 : (endX - startX) / (count - 1);
  for (let i = 0; i < count; i += 1) {
    positions.push({
      x: startX + i * step,
      y,
    });
  }
  return positions;
}

function drawLayerConnections(fromLayer, toLayer, weights, toSize, fromActivation, threshold) {
  const ctx = networkCtx;
  for (let i = 0; i < fromLayer.length; i += 1) {
    const active = Math.max(0, fromActivation[i]);
    if (active < 0.005) {
      continue;
    }
    for (let j = 0; j < toLayer.length; j += 1) {
      const weight = weights[i * toSize + j];
      const strength = Math.abs(weight) * active;
      if (strength < threshold) {
        continue;
      }
      const alpha = Math.min(0.88, 0.06 + strength * 2.35);
      ctx.strokeStyle = weight >= 0 ? `rgba(34, 186, 112, ${alpha})` : `rgba(198, 91, 222, ${alpha})`;
      ctx.lineWidth = 0.35 + Math.min(2.1, strength * 4.5);
      ctx.beginPath();
      ctx.moveTo(fromLayer[i].x, fromLayer[i].y);
      ctx.lineTo(toLayer[j].x, toLayer[j].y);
      ctx.stroke();
    }
  }
}

function drawLayerNodes(layer, activations, radius, color, labels) {
  const ctx = networkCtx;
  for (let i = 0; i < layer.length; i += 1) {
    const value = Math.max(0, activations[i]);
    const alpha = Math.min(1, 0.12 + value * 2);
    ctx.beginPath();
    ctx.arc(layer[i].x, layer[i].y, radius, 0, Math.PI * 2);
    ctx.fillStyle = rgbaFromHex(color, alpha);
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(31, 41, 66, 0.35)";
    ctx.stroke();

    if (labels) {
      ctx.fillStyle = "#1d2440";
      ctx.font = "600 12px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(labels[i], layer[i].x, layer[i].y + 4);
    }
  }
}

function drawOutputNodes(layer, probs, winner) {
  const ctx = networkCtx;
  const labels = Array.from({ length: 10 }, (_, i) => String(i));
  for (let i = 0; i < layer.length; i += 1) {
    const p = probs[i];
    const radius = 11 + p * 8;
    ctx.beginPath();
    ctx.arc(layer[i].x, layer[i].y, radius, 0, Math.PI * 2);
    ctx.fillStyle = i === winner ? `rgba(45, 115, 255, ${0.24 + p * 0.76})` : `rgba(225, 232, 255, ${0.35 + p * 0.5})`;
    ctx.fill();
    ctx.lineWidth = i === winner ? 2.3 : 1.2;
    ctx.strokeStyle = i === winner ? "rgba(21, 58, 188, 0.9)" : "rgba(38, 49, 81, 0.45)";
    ctx.stroke();

    ctx.fillStyle = i === winner ? "#ffffff" : "#213054";
    ctx.font = "700 13px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(labels[i], layer[i].x, layer[i].y + 4.5);
  }
}

function drawLegend() {
  const ctx = networkCtx;
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillStyle = "#3a4462";
  ctx.textAlign = "left";
  ctx.fillText("Output", 12, 22);
  ctx.fillText("Hidden Layer 2", 12, 278);
  ctx.fillText("Hidden Layer 1", 12, 120);

  ctx.strokeStyle = "rgba(34, 186, 112, 0.85)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(190, 18);
  ctx.lineTo(222, 18);
  ctx.stroke();

  ctx.strokeStyle = "rgba(198, 91, 222, 0.85)";
  ctx.beginPath();
  ctx.moveTo(315, 18);
  ctx.lineTo(347, 18);
  ctx.stroke();

  ctx.fillStyle = "#3a4462";
  ctx.fillText("positive weight", 226, 22);
  ctx.fillText("negative weight", 351, 22);
}

function drawAnimatedFlow(layer2, output, a2, winner, threshold) {
  if (!refs.animateToggle.checked) {
    return;
  }
  state.animationStep += 0.019;
  const ctx = networkCtx;
  for (let i = 0; i < layer2.length; i += 1) {
    const weight = model.w3[i * model.outputSize + winner];
    const strength = Math.abs(weight) * Math.max(0, a2[i]);
    if (strength < threshold * 1.25) {
      continue;
    }
    const t = (state.animationStep + i * 0.037) % 1;
    const x = lerp(layer2[i].x, output[winner].x, t);
    const y = lerp(layer2[i].y, output[winner].y, t);
    const alpha = Math.min(0.95, 0.16 + strength * 2.6);
    const size = 1.5 + strength * 6.2;
    ctx.beginPath();
    ctx.arc(x, y, size, 0, Math.PI * 2);
    ctx.fillStyle = weight >= 0 ? `rgba(36, 200, 124, ${alpha})` : `rgba(208, 94, 234, ${alpha})`;
    ctx.fill();
  }
}

function updateExplanation(a1, a2, probs, winner) {
  const top2 = topKIndices(probs, 2);
  let strongestH2 = 0;
  let strongestH2Value = 0;
  let strongestH2Magnitude = -1;

  for (let i = 0; i < model.hidden2Size; i += 1) {
    const contribution = a2[i] * model.w3[i * model.outputSize + winner];
    const magnitude = Math.abs(contribution);
    if (magnitude > strongestH2Magnitude) {
      strongestH2Magnitude = magnitude;
      strongestH2Value = contribution;
      strongestH2 = i;
    }
  }

  let strongestH1 = 0;
  let strongestH1Magnitude = -1;
  for (let i = 0; i < model.hidden1Size; i += 1) {
    const contribution = a1[i] * model.w2[i * model.hidden2Size + strongestH2];
    const magnitude = Math.abs(contribution);
    if (magnitude > strongestH1Magnitude) {
      strongestH1Magnitude = magnitude;
      strongestH1 = i;
    }
  }

  const relation = strongestH2Value >= 0 ? "supports" : "suppresses";
  refs.explanation.innerHTML = `
    Predicted <strong>${winner}</strong> (${(probs[winner] * 100).toFixed(2)}%).
    Runner-up <strong>${top2[1]}</strong> (${(probs[top2[1]] * 100).toFixed(2)}%).
    Strongest path: H1 #${strongestH1 + 1} → H2 #${strongestH2 + 1}
    <span class="${strongestH2Value >= 0 ? "positive" : "negative"}">${relation}</span>
    digit ${winner}.
  `;
}

function argMax(values) {
  let idx = 0;
  for (let i = 1; i < values.length; i += 1) {
    if (values[i] > values[idx]) {
      idx = i;
    }
  }
  return idx;
}

function rgbaFromHex(hex, alpha) {
  const color = hex.replace("#", "");
  const bigint = Number.parseInt(color, 16);
  const r = (bigint >> 16) & 255;
  const g = (bigint >> 8) & 255;
  const b = bigint & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function exportPng() {
  const canvas = document.createElement("canvas");
  canvas.width = 280;
  canvas.height = 280;
  const ctx = canvas.getContext("2d");
  const block = 10;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  for (let y = 0; y < GRID; y += 1) {
    for (let x = 0; x < GRID; x += 1) {
      const v = state.pixels[y * GRID + x];
      if (v < 0.01) {
        continue;
      }
      const channel = Math.round((1 - v) * 255);
      ctx.fillStyle = `rgb(${channel}, ${channel}, ${channel})`;
      ctx.fillRect(x * block, y * block, block, block);
    }
  }
  const a = document.createElement("a");
  a.href = canvas.toDataURL("image/png");
  a.download = `digit-${Date.now()}.png`;
  a.click();
}

function exportJson() {
  const payload = {
    version: 1,
    createdAt: new Date().toISOString(),
    pixels: Array.from(state.pixels, (v) => Number(v.toFixed(5))),
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `digit-${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

function importJson(event) {
  const file = event.target.files?.[0];
  if (!file) {
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const parsed = JSON.parse(String(reader.result));
      if (!parsed || !Array.isArray(parsed.pixels) || parsed.pixels.length !== PIXELS) {
        throw new Error("Invalid file format");
      }
      state.pixels.set(parsed.pixels.map((v) => Number(v) || 0));
      commitHistory();
      state.redo = [];
      schedulePrediction();
    } catch (error) {
      alert(`Import failed: ${error.message}`);
    } finally {
      refs.importFileInput.value = "";
    }
  };
  reader.readAsText(file);
}

function saveSnapshot() {
  const probs = state.prediction?.probs;
  const winner = probs ? argMax(probs) : "-";
  const name = `${winner} • ${new Date().toLocaleTimeString()}`;
  state.snapshots.unshift({
    id: crypto.randomUUID(),
    name,
    pixels: Array.from(state.pixels, (v) => Number(v.toFixed(5))),
  });
  state.snapshots = state.snapshots.slice(0, 24);
  persistSnapshots();
  updateSnapshotSelect();
}

function loadSnapshot() {
  const id = refs.snapshotSelect.value;
  const snapshot = state.snapshots.find((entry) => entry.id === id);
  if (!snapshot) {
    return;
  }
  state.pixels.set(snapshot.pixels);
  commitHistory();
  state.redo = [];
  schedulePrediction();
}

function deleteSnapshot() {
  const id = refs.snapshotSelect.value;
  if (!id) {
    return;
  }
  state.snapshots = state.snapshots.filter((entry) => entry.id !== id);
  persistSnapshots();
  updateSnapshotSelect();
}

function persistSnapshots() {
  localStorage.setItem(SNAPSHOT_KEY, JSON.stringify(state.snapshots));
}

function loadSnapshots() {
  const raw = localStorage.getItem(SNAPSHOT_KEY);
  if (!raw) {
    updateSnapshotSelect();
    return;
  }
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      state.snapshots = parsed.filter((entry) => Array.isArray(entry.pixels) && entry.pixels.length === PIXELS);
    }
  } catch {
    state.snapshots = [];
  }
  updateSnapshotSelect();
}

function updateSnapshotSelect() {
  refs.snapshotSelect.innerHTML = "";
  if (state.snapshots.length === 0) {
    const option = document.createElement("option");
    option.textContent = "No snapshots";
    option.value = "";
    refs.snapshotSelect.appendChild(option);
    return;
  }
  for (const snapshot of state.snapshots) {
    const option = document.createElement("option");
    option.value = snapshot.id;
    option.textContent = snapshot.name;
    refs.snapshotSelect.appendChild(option);
  }
}

function onKeyDown(event) {
  const targetTag = event.target?.tagName;
  if (targetTag === "INPUT" || targetTag === "SELECT" || targetTag === "TEXTAREA") {
    return;
  }
  const key = event.key.toLowerCase();
  if (key === "z" && event.shiftKey) {
    event.preventDefault();
    redo();
  } else if (key === "z") {
    event.preventDefault();
    undo();
  } else if (key === "c") {
    event.preventDefault();
    resetDrawing();
    schedulePrediction();
  } else if (key === "s") {
    event.preventDefault();
    saveSnapshot();
  } else if (key === "e") {
    event.preventDefault();
    exportPng();
  }
}

function animationLoop() {
  requestAnimationFrame(animationLoop);
  if (!refs.animateToggle.checked || !state.prediction) {
    return;
  }
  renderNetwork();
}

initialize();
