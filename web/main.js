// Browser front end: Pyodide runs the same Python scene + rasterizer as the
// desktop app; this file only draws the resulting character grid on a canvas.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const FONT_FAMILY = `Menlo, Consolas, "DejaVu Sans Mono", "Courier New", monospace`;

const canvas = document.getElementById("screen");
const status = document.getElementById("status");
const ctx = canvas.getContext("2d", { alpha: false });

async function loadPython() {
  const pyodide = await loadPyodide();
  await pyodide.loadPackage("numpy");
  // content-hashed file name (see scripts/build_web.py), so a cached old build is never reused
  const packageUrl = document.querySelector('meta[name="package"]').content;
  const archive = await (await fetch(packageUrl)).arrayBuffer();
  pyodide.unpackArchive(archive, "zip");
  return pyodide.pyimport("christmas_tree.web");
}

// The grid follows the viewport's aspect ratio so the canvas (and the snow)
// fill the screen edge to edge. The shorter side always spans `baseRows` rows
// (christmas_tree/display.py); the rasterizer measures its focal length against
// that side too, so the tree is the same size on every screen shape.
function setupCanvas(baseRows, fontSize) {
  const font = `bold ${fontSize}px ${FONT_FAMILY}`;
  ctx.font = font;
  const cellW = Math.ceil(ctx.measureText("@").width);
  const cellH = Math.round(fontSize * 1.25);
  const aspect = window.innerWidth / window.innerHeight;
  const rowsPerCol = cellW / cellH;
  let rows = baseRows;
  let cols = Math.round((rows * aspect) / rowsPerCol);
  if (aspect < 1) {
    cols = Math.round(baseRows / rowsPerCol);
    rows = Math.round((cols * rowsPerCol) / aspect);
  }
  // 2x is already crisp for 8px glyphs; 3x phones would triple the fill cost
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = cols * cellW * dpr;
  canvas.height = rows * cellH * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.font = font; // resizing the canvas resets the context state
  ctx.textBaseline = "top";

  // cell backgrounds are one pixel per cell, scaled up with a single drawImage
  const bgCanvas = new OffscreenCanvas(cols, rows);
  return { cols, rows, cellW, cellH, bgCanvas, bgCtx: bgCanvas.getContext("2d") };
}

// `cells`: first cols*rows*4 bytes = glyph, R, G, B; the rest = background RGBA.
function draw(cells, glyphs, layout) {
  const { cols, rows, cellW, cellH, bgCanvas, bgCtx } = layout;
  const n = cols * rows;
  const background = new Uint8ClampedArray(cells.buffer, cells.byteOffset + n * 4, n * 4);
  bgCtx.putImageData(new ImageData(background, cols, rows), 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(bgCanvas, 0, 0, cols * cellW, rows * cellH);

  for (let i = 0; i < n; i++) {
    const g = cells[i * 4];
    if (g === 0) continue;
    ctx.fillStyle = `rgb(${cells[i * 4 + 1]},${cells[i * 4 + 2]},${cells[i * 4 + 3]})`;
    ctx.fillText(glyphs[g], (i % cols) * cellW, Math.floor(i / cols) * cellH);
  }
}

async function main() {
  const web = await loadPython();
  const { ROWS: rows, FONT_SIZE: fontSize } = web.display;
  let layout = setupCanvas(rows, fontSize);
  const view = web.WebView(layout.cols, layout.rows, layout.cellH / layout.cellW);
  const glyphs = web.GLYPHS;

  let resizeTimer = 0;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      layout = setupCanvas(rows, fontSize);
      view.resize(layout.cols, layout.rows, layout.cellH / layout.cellW);
    }, 150);
  });

  let t = 0;
  let paused = false;
  let last = performance.now();
  let fps = 0;
  window.addEventListener("keydown", (e) => {
    if (e.code === "Space") paused = !paused;
    if (e.code === "KeyR") t = 0;
    if (e.key.length === 1) view.key(e.key); // easter egg lives in Python (stage.py)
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
      draw(buffer.data, glyphs, layout);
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
