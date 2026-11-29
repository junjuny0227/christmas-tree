// Browser front end: Pyodide runs the same Python scene + rasterizer as the
// desktop app; this file only draws the resulting character grid on a canvas.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

// Keep in sync with the desktop defaults in src/christmas_tree/app.py.
const COLS = 110;
const ROWS = 48;
const FONT_SIZE = 12;
const FONT = `bold ${FONT_SIZE}px Menlo, Consolas, "DejaVu Sans Mono", "Courier New", monospace`;

const canvas = document.getElementById("screen");
const status = document.getElementById("status");
const ctx = canvas.getContext("2d", { alpha: false });

function setupCanvas() {
  ctx.font = FONT;
  const cellW = Math.ceil(ctx.measureText("@").width);
  const cellH = Math.round(FONT_SIZE * 1.25);
  const dpr = window.devicePixelRatio || 1;
  canvas.width = COLS * cellW * dpr;
  canvas.height = ROWS * cellH * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.font = FONT; // resizing the canvas resets the context state
  ctx.textBaseline = "top";
  return { cellW, cellH };
}

async function loadView(cellAspect) {
  const pyodide = await loadPyodide();
  await pyodide.loadPackage("numpy");
  const archive = await (await fetch("christmas_tree.zip")).arrayBuffer();
  pyodide.unpackArchive(archive, "zip");
  const web = pyodide.pyimport("christmas_tree.web");
  const view = web.WebView(COLS, ROWS, cellAspect);
  return { view, glyphs: web.GLYPHS };
}

function draw(cells, glyphs, cellW, cellH) {
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, COLS * cellW, ROWS * cellH);
  for (let i = 0, n = COLS * ROWS; i < n; i++) {
    const g = cells[i * 4];
    if (g === 0) continue;
    ctx.fillStyle = `rgb(${cells[i * 4 + 1]},${cells[i * 4 + 2]},${cells[i * 4 + 3]})`;
    ctx.fillText(glyphs[g], (i % COLS) * cellW, Math.floor(i / COLS) * cellH);
  }
}

async function main() {
  const { cellW, cellH } = setupCanvas();
  const { view, glyphs } = await loadView(cellH / cellW);

  let t = 0;
  let paused = false;
  let last = performance.now();
  let fps = 0;
  window.addEventListener("keydown", (e) => {
    if (e.code === "Space") paused = !paused;
    if (e.code === "KeyR") t = 0;
  });
  // touch devices have no keyboard: tap pauses, double tap restarts
  canvas.addEventListener("click", () => { paused = !paused; });
  canvas.addEventListener("dblclick", () => { t = 0; paused = false; });
  const hint = matchMedia("(pointer: coarse)").matches
    ? "탭 일시정지 · 더블탭 처음부터"
    : "Space 일시정지 · R 처음부터";

  function tick(now) {
    const dt = Math.min((now - last) / 1000, 0.1); // don't jump after a hidden tab
    last = now;
    if (!paused) t += dt;
    fps = fps * 0.9 + (dt > 0 ? 1 / dt : 0) * 0.1;

    const packed = view.render(t);
    const buffer = packed.getBuffer("u8");
    try {
      draw(buffer.data, glyphs, cellW, cellH);
    } finally {
      buffer.release();
      packed.destroy();
    }
    status.textContent = `t=${t.toFixed(1)}s  ${fps.toFixed(0)} fps   ${hint}`;
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

main().catch((err) => {
  status.textContent = `불러오기 실패: ${err}`;
  console.error(err);
});
