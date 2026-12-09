import { useEffect, useRef } from "react";

interface RadarCanvasProps {
  matrix: number[][];
  mode: "spectrum" | "mask" | "truth" | "probability";
  boxes?: { range_m: number; azimuth_deg: number }[];
  showBoxes?: boolean;
  /** Component boxes in source-bin coordinates [row0, col0, row1, col1], drawn against sourceShape. */
  binBoxes?: number[][];
  sourceShape?: number[];
  square?: boolean;
  labels?: [string, string, string];
  footer?: string;
  testId?: string;
  /** Translucent layers at display resolution (e.g. dense annotation, predicted mask), drawn in order. */
  overlays?: { mask: number[][]; color: string }[];
  /** Point markers in source-bin coordinates [row, col] (e.g. sparse annotations). */
  points?: number[][];
  boxColor?: string;
}

function colorFor(value: number, mode: RadarCanvasProps["mode"]): string {
  if (mode === "truth") return value > 0 ? "#818CF8" : "#0d1828";
  if (mode === "mask") return value > 0 ? "#10B981" : "#0d1828";
  if (mode === "probability") return `hsl(${38 - value * 10} 92% ${8 + value * 52}%)`;
  const hue = 198 + value * 42;
  const lightness = 12 + value * 58;
  return `hsl(${hue} 94% ${lightness}%)`;
}

export default function RadarCanvas({
  matrix,
  mode,
  boxes = [],
  showBoxes = true,
  binBoxes = [],
  sourceShape,
  square = false,
  labels = ["5 m", "−36° · 0° · +36°", "50 m"],
  footer = "range → / azimuth ↑",
  testId,
  overlays = [],
  points = [],
  boxColor,
}: RadarCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const width = square ? 520 : 760;
  const height = square ? 520 : 390;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !matrix.length) return;
    const context = canvas.getContext("2d");
    if (!context) return;
    const pixelRatio = window.devicePixelRatio || 1;
    canvas.width = width * pixelRatio;
    canvas.height = height * pixelRatio;
    canvas.style.aspectRatio = `${width} / ${height}`;
    context.scale(pixelRatio, pixelRatio);
    context.fillStyle = "#08111e";
    context.fillRect(0, 0, width, height);
    const rows = matrix.length;
    const cols = matrix[0]?.length ?? 1;
    const cellWidth = width / cols;
    const cellHeight = height / rows;
    matrix.forEach((row, rowIndex) => {
      row.forEach((value, columnIndex) => {
        context.fillStyle = colorFor(value, mode);
        context.fillRect(columnIndex * cellWidth, rowIndex * cellHeight, cellWidth + 0.6, cellHeight + 0.6);
      });
    });
    overlays.forEach(({ mask, color }) => {
      const overlayRows = mask.length;
      const overlayCols = mask[0]?.length ?? 1;
      context.fillStyle = color;
      mask.forEach((row, rowIndex) => row.forEach((value, columnIndex) => {
        if (value > 0) context.fillRect((columnIndex / overlayCols) * width, (rowIndex / overlayRows) * height, width / overlayCols + 0.6, height / overlayRows + 0.6);
      }));
    });
    context.strokeStyle = "rgba(148,163,184,.18)";
    context.lineWidth = 1;
    for (let i = 0; i <= 5; i += 1) {
      const x = (i / 5) * width;
      const y = (i / 5) * height;
      context.beginPath();
      context.moveTo(x, 0);
      context.lineTo(x, height);
      context.moveTo(0, y);
      context.lineTo(width, y);
      context.stroke();
    }
    if (showBoxes && mode !== "truth") {
      context.lineWidth = 2;
      context.strokeStyle = boxColor ?? (mode === "mask" ? "#f59e0b" : "#00f0ff");
      boxes.forEach((box) => {
        const x = ((box.azimuth_deg + 36) / 72) * width;
        const y = ((box.range_m - 5) / 45) * height;
        context.strokeRect(Math.max(5, x - 24), Math.max(5, y - 18), 48, 36);
      });
      const [sourceRows, sourceCols] = sourceShape ?? [rows, cols];
      binBoxes.forEach(([row0, col0, row1, col1]) => {
        const x = (col0 / sourceCols) * width;
        const y = (row0 / sourceRows) * height;
        const boxWidth = ((col1 - col0 + 1) / sourceCols) * width;
        const boxHeight = ((row1 - row0 + 1) / sourceRows) * height;
        context.strokeRect(x - 2, y - 2, boxWidth + 4, boxHeight + 4);
      });
    }
    if (points.length) {
      const [sourceRows, sourceCols] = sourceShape ?? [rows, cols];
      context.fillStyle = "#fde047";
      context.strokeStyle = "#070b11";
      context.lineWidth = 1;
      points.forEach(([row, col]) => {
        context.beginPath();
        context.arc(((col + 0.5) / sourceCols) * width, ((row + 0.5) / sourceRows) * height, 3.5, 0, Math.PI * 2);
        context.fill();
        context.stroke();
      });
    }
  }, [binBoxes, boxColor, boxes, height, matrix, mode, overlays, points, showBoxes, sourceShape, width]);

  const id = testId ?? `${mode}-radar-plot`;
  return (
    <div className="relative overflow-hidden rounded-xl border border-slate-700/70 bg-[#08111e]" data-testid={id}>
      <canvas ref={canvasRef} className="block h-auto w-full" aria-label={`${mode} radar heatmap`} />
      <div className="pointer-events-none absolute inset-x-3 top-3 flex justify-between text-[10px] font-mono uppercase tracking-widest text-slate-400">
        <span data-testid={`${id}-label-start`}>{labels[0]}</span>
        <span data-testid={`${id}-label-mid`}>{labels[1]}</span>
        <span data-testid={`${id}-label-end`}>{labels[2]}</span>
      </div>
      <div className="pointer-events-none absolute bottom-3 left-3 text-[10px] font-mono uppercase tracking-widest text-slate-500">{footer}</div>
    </div>
  );
}
