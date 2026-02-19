import fs from "node:fs";
import path from "node:path";

const GRID = 28;
const INPUT_SIZE = 14 * 14;
const HIDDEN_1 = 48;
const HIDDEN_2 = 24;
const OUTPUT_SIZE = 10;

const SAMPLES_PER_DIGIT = 320;
const EPOCHS = 26;
const BATCH_SIZE = 64;
const LEARNING_RATE = 0.004;

function createRng(seed) {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), t | 1);
    r ^= r + Math.imul(r ^ (r >>> 7), r | 61);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

function randRange(rng, min, max) {
  return min + (max - min) * rng();
}

function randInt(rng, min, maxInclusive) {
  return Math.floor(randRange(rng, min, maxInclusive + 1));
}

function addEllipsePoints(points, cx, cy, rx, ry, start, end, steps) {
  for (let i = 0; i <= steps; i += 1) {
    const t = start + ((end - start) * i) / steps;
    points.push([cx + rx * Math.cos(t), cy + ry * Math.sin(t)]);
  }
}

function addPolyline(img, points, width) {
  for (let i = 0; i < points.length - 1; i += 1) {
    const [x0, y0] = points[i];
    const [x1, y1] = points[i + 1];
    drawStroke(img, x0, y0, x1, y1, width);
  }
}

function drawStroke(img, x0n, y0n, x1n, y1n, width) {
  const x0 = x0n * (GRID - 1);
  const y0 = y0n * (GRID - 1);
  const x1 = x1n * (GRID - 1);
  const y1 = y1n * (GRID - 1);

  const dx = x1 - x0;
  const dy = y1 - y0;
  const dist = Math.hypot(dx, dy);
  const steps = Math.max(1, Math.ceil(dist * 2.6));

  for (let i = 0; i <= steps; i += 1) {
    const t = i / steps;
    const x = x0 + dx * t;
    const y = y0 + dy * t;
    stampBrush(img, x, y, width);
  }
}

function stampBrush(img, x, y, width) {
  const radius = width;
  const minX = Math.max(0, Math.floor(x - radius - 1));
  const maxX = Math.min(GRID - 1, Math.ceil(x + radius + 1));
  const minY = Math.max(0, Math.floor(y - radius - 1));
  const maxY = Math.min(GRID - 1, Math.ceil(y + radius + 1));
  const sigma = Math.max(0.45, radius * 0.58);
  const sigmaSq2 = 2 * sigma * sigma;

  for (let py = minY; py <= maxY; py += 1) {
    for (let px = minX; px <= maxX; px += 1) {
      const d = Math.hypot(px - x, py - y);
      if (d > radius + 0.75) {
        continue;
      }
      const value = Math.exp(-(d * d) / sigmaSq2) * 0.75;
      const idx = py * GRID + px;
      img[idx] = Math.min(1, img[idx] + value);
    }
  }
}

function jitterPoint([x, y], rng, amount) {
  return [x + randRange(rng, -amount, amount), y + randRange(rng, -amount, amount)];
}

function transformPoint([x, y], transform) {
  const cx = x - 0.5;
  const cy = y - 0.5;
  const sx = cx * transform.scaleX + cy * transform.slant;
  const sy = cy * transform.scaleY;
  return [sx + 0.5 + transform.shiftX, sy + 0.5 + transform.shiftY];
}

function drawDigit(digit, rng) {
  const image = new Float32Array(GRID * GRID);

  const transform = {
    scaleX: randRange(rng, 0.82, 1.02),
    scaleY: randRange(rng, 0.8, 1.04),
    slant: randRange(rng, -0.18, 0.18),
    shiftX: randRange(rng, -0.08, 0.08),
    shiftY: randRange(rng, -0.08, 0.08),
  };

  const width = randRange(rng, 1.2, 2.45);
  const jitter = randRange(rng, 0.005, 0.032);

  const stroke = (polyline) => {
    const transformed = polyline
      .map((p) => jitterPoint(p, rng, jitter))
      .map((p) => transformPoint(p, transform))
      .map(([x, y]) => [Math.max(0.04, Math.min(0.96, x)), Math.max(0.04, Math.min(0.96, y))]);
    addPolyline(image, transformed, width);
  };

  if (digit === 0) {
    const loop = [];
    addEllipsePoints(loop, 0.5, 0.5, randRange(rng, 0.24, 0.31), randRange(rng, 0.33, 0.39), 0, Math.PI * 2, 42);
    stroke(loop);
  } else if (digit === 1) {
    stroke([
      [0.44, 0.28],
      [0.56, 0.16],
      [0.56, 0.9],
    ]);
    if (rng() > 0.45) {
      stroke([
        [0.38, 0.9],
        [0.68, 0.9],
      ]);
    }
  } else if (digit === 2) {
    stroke([
      [0.24, 0.28],
      [0.42, 0.14],
      [0.72, 0.18],
      [0.78, 0.34],
      [0.26, 0.86],
      [0.8, 0.88],
    ]);
  } else if (digit === 3) {
    const top = [];
    const bottom = [];
    addEllipsePoints(top, 0.48, 0.36, 0.25, 0.22, -2.5, 0.95, 26);
    addEllipsePoints(bottom, 0.48, 0.69, 0.25, 0.2, -2.3, 0.95, 24);
    stroke(top);
    stroke(bottom);
  } else if (digit === 4) {
    stroke([
      [0.72, 0.16],
      [0.72, 0.9],
    ]);
    stroke([
      [0.24, 0.56],
      [0.82, 0.56],
    ]);
    stroke([
      [0.26, 0.56],
      [0.64, 0.12],
    ]);
  } else if (digit === 5) {
    stroke([
      [0.78, 0.14],
      [0.3, 0.14],
      [0.28, 0.52],
      [0.62, 0.52],
      [0.78, 0.68],
      [0.68, 0.88],
      [0.28, 0.86],
    ]);
  } else if (digit === 6) {
    stroke([
      [0.72, 0.18],
      [0.44, 0.16],
      [0.28, 0.44],
      [0.3, 0.75],
      [0.54, 0.9],
      [0.74, 0.76],
      [0.62, 0.56],
      [0.32, 0.56],
    ]);
  } else if (digit === 7) {
    stroke([
      [0.22, 0.16],
      [0.8, 0.16],
      [0.42, 0.9],
    ]);
  } else if (digit === 8) {
    const top = [];
    const bottom = [];
    addEllipsePoints(top, 0.5, 0.34, 0.2, 0.18, 0, Math.PI * 2, 34);
    addEllipsePoints(bottom, 0.5, 0.7, 0.23, 0.22, 0, Math.PI * 2, 34);
    stroke(top);
    stroke(bottom);
  } else if (digit === 9) {
    stroke([
      [0.72, 0.58],
      [0.72, 0.2],
      [0.52, 0.12],
      [0.3, 0.24],
      [0.36, 0.5],
      [0.74, 0.54],
      [0.46, 0.88],
    ]);
  }

  if (rng() > 0.55) {
    applyBlur(image);
  }
  if (rng() > 0.42) {
    addNoise(image, rng, randRange(rng, 0.01, 0.045));
  }

  return normalizeAndCenter(image);
}

function applyBlur(img) {
  const out = new Float32Array(img.length);
  const kernel = [0.12, 0.24, 0.28, 0.24, 0.12];
  const temp = new Float32Array(img.length);

  for (let y = 0; y < GRID; y += 1) {
    for (let x = 0; x < GRID; x += 1) {
      let sum = 0;
      for (let k = -2; k <= 2; k += 1) {
        const nx = Math.max(0, Math.min(GRID - 1, x + k));
        sum += img[y * GRID + nx] * kernel[k + 2];
      }
      temp[y * GRID + x] = sum;
    }
  }

  for (let y = 0; y < GRID; y += 1) {
    for (let x = 0; x < GRID; x += 1) {
      let sum = 0;
      for (let k = -2; k <= 2; k += 1) {
        const ny = Math.max(0, Math.min(GRID - 1, y + k));
        sum += temp[ny * GRID + x] * kernel[k + 2];
      }
      out[y * GRID + x] = Math.min(1, sum);
    }
  }

  img.set(out);
}

function addNoise(img, rng, strength) {
  for (let i = 0; i < img.length; i += 1) {
    const noisy = img[i] + randRange(rng, -strength, strength);
    img[i] = Math.max(0, Math.min(1, noisy));
  }
}

function normalizeAndCenter(img) {
  const out = new Float32Array(GRID * GRID);
  let maxVal = 0;
  for (let i = 0; i < img.length; i += 1) {
    if (img[i] > maxVal) {
      maxVal = img[i];
    }
  }
  if (maxVal < 1e-6) {
    return out;
  }

  const normalized = new Float32Array(img.length);
  for (let i = 0; i < img.length; i += 1) {
    normalized[i] = img[i] / maxVal;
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

  if (mass < 1e-6) {
    return out;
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
      splatBilinear(out, nx, ny, v);
    }
  }

  let finalMax = 0;
  for (let i = 0; i < out.length; i += 1) {
    if (out[i] > finalMax) {
      finalMax = out[i];
    }
  }
  if (finalMax > 1e-6) {
    for (let i = 0; i < out.length; i += 1) {
      out[i] = Math.min(1, out[i] / finalMax);
    }
  }

  return out;
}

function splatBilinear(img, x, y, value) {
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

  addToPixel(img, x0, y0, value * w00);
  addToPixel(img, x1, y0, value * w10);
  addToPixel(img, x0, y1, value * w01);
  addToPixel(img, x1, y1, value * w11);
}

function addToPixel(img, x, y, value) {
  if (x < 0 || x >= GRID || y < 0 || y >= GRID || value <= 0) {
    return;
  }
  const idx = y * GRID + x;
  img[idx] = Math.min(1, img[idx] + value);
}

function downsampleTo14(image28) {
  const out = new Float32Array(INPUT_SIZE);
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
      out[y * 14 + x] = sum / 4;
    }
  }
  return out;
}

function createDataset() {
  const rng = createRng(0x11ce5eed);
  const count = SAMPLES_PER_DIGIT * 10;
  const inputs = new Float32Array(count * INPUT_SIZE);
  const labels = new Uint8Array(count);

  let index = 0;
  for (let digit = 0; digit <= 9; digit += 1) {
    for (let i = 0; i < SAMPLES_PER_DIGIT; i += 1) {
      const image = drawDigit(digit, rng);
      const input = downsampleTo14(image);
      inputs.set(input, index * INPUT_SIZE);
      labels[index] = digit;
      index += 1;
    }
  }

  const order = Array.from({ length: count }, (_, i) => i);
  for (let i = order.length - 1; i > 0; i -= 1) {
    const j = randInt(rng, 0, i);
    const tmp = order[i];
    order[i] = order[j];
    order[j] = tmp;
  }

  const shuffledInputs = new Float32Array(inputs.length);
  const shuffledLabels = new Uint8Array(labels.length);
  for (let i = 0; i < order.length; i += 1) {
    const src = order[i];
    const srcOffset = src * INPUT_SIZE;
    const dstOffset = i * INPUT_SIZE;
    shuffledInputs.set(inputs.subarray(srcOffset, srcOffset + INPUT_SIZE), dstOffset);
    shuffledLabels[i] = labels[src];
  }

  const trainCount = Math.floor(count * 0.9);
  return {
    trainInputs: shuffledInputs.subarray(0, trainCount * INPUT_SIZE),
    trainLabels: shuffledLabels.subarray(0, trainCount),
    valInputs: shuffledInputs.subarray(trainCount * INPUT_SIZE),
    valLabels: shuffledLabels.subarray(trainCount),
  };
}

function xavier(sizeIn, sizeOut, rng) {
  const scale = Math.sqrt(6 / (sizeIn + sizeOut));
  return randRange(rng, -scale, scale);
}

function relu(x) {
  return x > 0 ? x : 0;
}

function softmax(logits, out) {
  let maxLogit = -Infinity;
  for (let i = 0; i < logits.length; i += 1) {
    if (logits[i] > maxLogit) {
      maxLogit = logits[i];
    }
  }

  let sum = 0;
  for (let i = 0; i < logits.length; i += 1) {
    const e = Math.exp(logits[i] - maxLogit);
    out[i] = e;
    sum += e;
  }

  for (let i = 0; i < logits.length; i += 1) {
    out[i] /= sum;
  }
}

function createNetwork(rng) {
  const w1 = new Float32Array(INPUT_SIZE * HIDDEN_1);
  const b1 = new Float32Array(HIDDEN_1);
  const w2 = new Float32Array(HIDDEN_1 * HIDDEN_2);
  const b2 = new Float32Array(HIDDEN_2);
  const w3 = new Float32Array(HIDDEN_2 * OUTPUT_SIZE);
  const b3 = new Float32Array(OUTPUT_SIZE);

  for (let i = 0; i < INPUT_SIZE; i += 1) {
    for (let j = 0; j < HIDDEN_1; j += 1) {
      w1[i * HIDDEN_1 + j] = xavier(INPUT_SIZE, HIDDEN_1, rng);
    }
  }
  for (let i = 0; i < HIDDEN_1; i += 1) {
    for (let j = 0; j < HIDDEN_2; j += 1) {
      w2[i * HIDDEN_2 + j] = xavier(HIDDEN_1, HIDDEN_2, rng);
    }
  }
  for (let i = 0; i < HIDDEN_2; i += 1) {
    for (let j = 0; j < OUTPUT_SIZE; j += 1) {
      w3[i * OUTPUT_SIZE + j] = xavier(HIDDEN_2, OUTPUT_SIZE, rng);
    }
  }

  return { w1, b1, w2, b2, w3, b3 };
}

function createAdamState(paramLength) {
  return {
    m: new Float32Array(paramLength),
    v: new Float32Array(paramLength),
  };
}

function applyAdam(param, grad, state, step, lr) {
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const biasCorrected = (Math.sqrt(1 - beta2 ** step) / (1 - beta1 ** step)) * lr;
  for (let i = 0; i < param.length; i += 1) {
    state.m[i] = beta1 * state.m[i] + (1 - beta1) * grad[i];
    state.v[i] = beta2 * state.v[i] + (1 - beta2) * grad[i] * grad[i];
    param[i] -= (biasCorrected * state.m[i]) / (Math.sqrt(state.v[i]) + eps);
    grad[i] = 0;
  }
}

function evaluate(inputs, labels, net) {
  const z1 = new Float32Array(HIDDEN_1);
  const a1 = new Float32Array(HIDDEN_1);
  const z2 = new Float32Array(HIDDEN_2);
  const a2 = new Float32Array(HIDDEN_2);
  const logits = new Float32Array(OUTPUT_SIZE);
  const probs = new Float32Array(OUTPUT_SIZE);

  let correct = 0;
  let loss = 0;

  for (let n = 0; n < labels.length; n += 1) {
    const x = inputs.subarray(n * INPUT_SIZE, n * INPUT_SIZE + INPUT_SIZE);
    forward(x, net, z1, a1, z2, a2, logits, probs);
    const target = labels[n];
    loss += -Math.log(Math.max(1e-9, probs[target]));
    let bestIdx = 0;
    let best = probs[0];
    for (let i = 1; i < OUTPUT_SIZE; i += 1) {
      if (probs[i] > best) {
        best = probs[i];
        bestIdx = i;
      }
    }
    if (bestIdx === target) {
      correct += 1;
    }
  }

  return {
    loss: loss / labels.length,
    accuracy: correct / labels.length,
  };
}

function forward(x, net, z1, a1, z2, a2, logits, probs) {
  for (let j = 0; j < HIDDEN_1; j += 1) {
    let sum = net.b1[j];
    for (let i = 0; i < INPUT_SIZE; i += 1) {
      sum += x[i] * net.w1[i * HIDDEN_1 + j];
    }
    z1[j] = sum;
    a1[j] = relu(sum);
  }

  for (let j = 0; j < HIDDEN_2; j += 1) {
    let sum = net.b2[j];
    for (let i = 0; i < HIDDEN_1; i += 1) {
      sum += a1[i] * net.w2[i * HIDDEN_2 + j];
    }
    z2[j] = sum;
    a2[j] = relu(sum);
  }

  for (let j = 0; j < OUTPUT_SIZE; j += 1) {
    let sum = net.b3[j];
    for (let i = 0; i < HIDDEN_2; i += 1) {
      sum += a2[i] * net.w3[i * OUTPUT_SIZE + j];
    }
    logits[j] = sum;
  }

  softmax(logits, probs);
}

function trainModel(dataset) {
  const rng = createRng(0x9ae31ad4);
  const net = createNetwork(rng);

  const gW1 = new Float32Array(net.w1.length);
  const gB1 = new Float32Array(net.b1.length);
  const gW2 = new Float32Array(net.w2.length);
  const gB2 = new Float32Array(net.b2.length);
  const gW3 = new Float32Array(net.w3.length);
  const gB3 = new Float32Array(net.b3.length);

  const adamW1 = createAdamState(net.w1.length);
  const adamB1 = createAdamState(net.b1.length);
  const adamW2 = createAdamState(net.w2.length);
  const adamB2 = createAdamState(net.b2.length);
  const adamW3 = createAdamState(net.w3.length);
  const adamB3 = createAdamState(net.b3.length);

  const z1 = new Float32Array(HIDDEN_1);
  const a1 = new Float32Array(HIDDEN_1);
  const z2 = new Float32Array(HIDDEN_2);
  const a2 = new Float32Array(HIDDEN_2);
  const logits = new Float32Array(OUTPUT_SIZE);
  const probs = new Float32Array(OUTPUT_SIZE);

  const dZ3 = new Float32Array(OUTPUT_SIZE);
  const dA2 = new Float32Array(HIDDEN_2);
  const dZ2 = new Float32Array(HIDDEN_2);
  const dA1 = new Float32Array(HIDDEN_1);
  const dZ1 = new Float32Array(HIDDEN_1);

  const sampleCount = dataset.trainLabels.length;
  const order = Array.from({ length: sampleCount }, (_, i) => i);
  let step = 0;

  for (let epoch = 1; epoch <= EPOCHS; epoch += 1) {
    for (let i = order.length - 1; i > 0; i -= 1) {
      const j = randInt(rng, 0, i);
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    let epochLoss = 0;
    let seen = 0;

    for (let batchStart = 0; batchStart < sampleCount; batchStart += BATCH_SIZE) {
      const batchEnd = Math.min(sampleCount, batchStart + BATCH_SIZE);
      const batchLen = batchEnd - batchStart;

      for (let bi = batchStart; bi < batchEnd; bi += 1) {
        const idx = order[bi];
        const x = dataset.trainInputs.subarray(idx * INPUT_SIZE, idx * INPUT_SIZE + INPUT_SIZE);
        const target = dataset.trainLabels[idx];

        forward(x, net, z1, a1, z2, a2, logits, probs);
        epochLoss += -Math.log(Math.max(1e-9, probs[target]));
        seen += 1;

        dZ3.set(probs);
        dZ3[target] -= 1;

        dA2.fill(0);
        for (let i = 0; i < HIDDEN_2; i += 1) {
          for (let j = 0; j < OUTPUT_SIZE; j += 1) {
            gW3[i * OUTPUT_SIZE + j] += a2[i] * dZ3[j];
            dA2[i] += net.w3[i * OUTPUT_SIZE + j] * dZ3[j];
          }
        }
        for (let j = 0; j < OUTPUT_SIZE; j += 1) {
          gB3[j] += dZ3[j];
        }

        for (let i = 0; i < HIDDEN_2; i += 1) {
          dZ2[i] = z2[i] > 0 ? dA2[i] : 0;
        }

        dA1.fill(0);
        for (let i = 0; i < HIDDEN_1; i += 1) {
          for (let j = 0; j < HIDDEN_2; j += 1) {
            gW2[i * HIDDEN_2 + j] += a1[i] * dZ2[j];
            dA1[i] += net.w2[i * HIDDEN_2 + j] * dZ2[j];
          }
        }
        for (let j = 0; j < HIDDEN_2; j += 1) {
          gB2[j] += dZ2[j];
        }

        for (let i = 0; i < HIDDEN_1; i += 1) {
          dZ1[i] = z1[i] > 0 ? dA1[i] : 0;
        }

        for (let i = 0; i < INPUT_SIZE; i += 1) {
          const xi = x[i];
          const base = i * HIDDEN_1;
          for (let j = 0; j < HIDDEN_1; j += 1) {
            gW1[base + j] += xi * dZ1[j];
          }
        }
        for (let j = 0; j < HIDDEN_1; j += 1) {
          gB1[j] += dZ1[j];
        }
      }

      const invBatch = 1 / batchLen;
      scaleGradients(gW1, invBatch);
      scaleGradients(gB1, invBatch);
      scaleGradients(gW2, invBatch);
      scaleGradients(gB2, invBatch);
      scaleGradients(gW3, invBatch);
      scaleGradients(gB3, invBatch);

      step += 1;
      applyAdam(net.w1, gW1, adamW1, step, LEARNING_RATE);
      applyAdam(net.b1, gB1, adamB1, step, LEARNING_RATE);
      applyAdam(net.w2, gW2, adamW2, step, LEARNING_RATE);
      applyAdam(net.b2, gB2, adamB2, step, LEARNING_RATE);
      applyAdam(net.w3, gW3, adamW3, step, LEARNING_RATE);
      applyAdam(net.b3, gB3, adamB3, step, LEARNING_RATE);
    }

    const trainEval = evaluate(dataset.trainInputs, dataset.trainLabels, net);
    const valEval = evaluate(dataset.valInputs, dataset.valLabels, net);
    console.log(
      `epoch ${String(epoch).padStart(2, "0")} | train loss ${trainEval.loss.toFixed(4)} | train acc ${(trainEval.accuracy * 100).toFixed(2)}% | val acc ${(valEval.accuracy * 100).toFixed(2)}% | avg batch loss ${(epochLoss / seen).toFixed(4)}`,
    );
  }

  return net;
}

function scaleGradients(array, scale) {
  for (let i = 0; i < array.length; i += 1) {
    array[i] *= scale;
  }
}

function formatArray(values) {
  const rows = [];
  const chunk = 20;
  for (let i = 0; i < values.length; i += chunk) {
    const part = [];
    for (let j = i; j < Math.min(values.length, i + chunk); j += 1) {
      part.push(Number(values[j].toFixed(6)));
    }
    rows.push(`  ${part.join(", ")}`);
  }
  return rows.join(",\n");
}

function writeModel(net) {
  const filePath = path.resolve(process.cwd(), "project-subfolder-advanced-features", "model-weights.js");
  const text = `export const MODEL = {
  inputSize: ${INPUT_SIZE},
  hidden1Size: ${HIDDEN_1},
  hidden2Size: ${HIDDEN_2},
  outputSize: ${OUTPUT_SIZE},
  w1: [
${formatArray(net.w1)}
  ],
  b1: [
${formatArray(net.b1)}
  ],
  w2: [
${formatArray(net.w2)}
  ],
  b2: [
${formatArray(net.b2)}
  ],
  w3: [
${formatArray(net.w3)}
  ],
  b3: [
${formatArray(net.b3)}
  ]
};
`;
  fs.writeFileSync(filePath, text, "utf8");
  console.log(`saved model to ${filePath}`);
}

function main() {
  console.log("Generating synthetic handwritten dataset...");
  const dataset = createDataset();
  console.log(
    `train samples: ${dataset.trainLabels.length}, validation samples: ${dataset.valLabels.length}`,
  );
  console.log("Training compact neural network...");
  const net = trainModel(dataset);
  writeModel(net);
}

main();
