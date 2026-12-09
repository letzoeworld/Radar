import { AlertTriangle, CheckCircle2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import RadarCanvas from "@/components/RadarCanvas";
import type { InferenceResult } from "@/lib/radarTypes";

const BIN_LABELS: [string, string, string] = ["angle bin 0", "range ↓ · angle →", "max bin"];

export default function InferenceResultView({ result, testPrefix }: { result: InferenceResult; testPrefix: string }) {
  const isReal = result.mode === "checkpoint";
  const boxes = result.components.map((component) => component.box);
  const metrics = result.metrics;
  return <Card className={isReal ? "border-emerald-400/25 bg-[#0d131f]" : "border-amber-400/25 bg-[#0d131f]"} data-testid={`${testPrefix}-inference-result`}>
    <CardHeader className="px-5 py-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <CardTitle className="text-sm text-slate-100" data-testid={`${testPrefix}-inference-title`}>Segmentation · {result.source_label}</CardTitle>
          <p className="mt-1 text-xs text-slate-500">Source {result.source_shape.join(" × ")} · threshold {result.threshold.toFixed(2)} · {result.latency_ms.toFixed(1)} ms</p>
        </div>
        <Badge variant="outline" className={isReal ? "border-emerald-400/30 text-emerald-300" : "border-amber-400/30 text-amber-300"} data-testid={`${testPrefix}-inference-mode`}>
          {isReal ? <CheckCircle2 size={12} /> : <AlertTriangle size={12} />} {isReal ? `U-Net · ${result.checkpoint_filename}` : "EDUCATIONAL FALLBACK"}
        </Badge>
      </div>
    </CardHeader>
    <CardContent className="space-y-5 px-5 pb-5">
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
        <div><div className="mb-2 text-[10px] font-mono uppercase tracking-widest text-slate-500">Range–Angle input</div><RadarCanvas matrix={result.range_angle} mode="spectrum" square labels={BIN_LABELS} footer="normalized power" binBoxes={boxes} sourceShape={result.source_shape} testId={`${testPrefix}-input-plot`} /></div>
        <div><div className="mb-2 text-[10px] font-mono uppercase tracking-widest text-slate-500">Vehicle probability</div><RadarCanvas matrix={result.probability} mode="probability" square labels={BIN_LABELS} footer="sigmoid output" showBoxes={false} testId={`${testPrefix}-probability-plot`} /></div>
        <div><div className="mb-2 text-[10px] font-mono uppercase tracking-widest text-slate-500">Predicted mask</div><RadarCanvas matrix={result.prediction_mask} mode="mask" square labels={BIN_LABELS} footer="components boxed" binBoxes={boxes} sourceShape={result.source_shape} testId={`${testPrefix}-prediction-plot`} /></div>
        <div><div className="mb-2 text-[10px] font-mono uppercase tracking-widest text-slate-500">Ground truth</div>{result.ground_truth_mask ? <RadarCanvas matrix={result.ground_truth_mask} mode="truth" square labels={BIN_LABELS} footer="annotation mask" showBoxes={false} testId={`${testPrefix}-truth-plot`} /> : <div className="flex aspect-square items-center justify-center rounded-xl border border-dashed border-slate-700 bg-[#08111e] px-4 text-center text-xs text-slate-600" data-testid={`${testPrefix}-truth-missing`}>No annotation for this source</div>}</div>
      </div>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-5" data-testid={`${testPrefix}-inference-metrics`}>
        {metrics ? ([["IoU", metrics.iou], ["F1", metrics.f1_score], ["Precision", metrics.precision], ["Recall", metrics.recall], ["Dice loss", metrics.dice_loss]] as const).map(([label, value]) => <div key={label} className="rounded-lg border border-slate-800 bg-[#08111e] p-3" data-testid={`${testPrefix}-metric-${label.toLowerCase().replace(" ", "-")}`}><div className="text-[10px] font-mono uppercase tracking-widest text-slate-500">{label}</div><div className="mt-1 font-mono text-lg font-bold text-cyan-300">{value.toFixed(3)}</div></div>) : <div className="col-span-2 rounded-lg border border-slate-800 bg-[#08111e] p-3 text-xs text-slate-500 md:col-span-5" data-testid={`${testPrefix}-metrics-unavailable`}>Overlap metrics need a ground-truth mask with vehicle pixels.</div>}
      </div>
      <div className="overflow-x-auto rounded-lg border border-slate-800">
        <table className="w-full text-left text-xs" data-testid={`${testPrefix}-components-table`}>
          <thead className="bg-[#08111e] text-[10px] font-mono uppercase tracking-widest text-slate-500"><tr><th className="px-4 py-2">ID</th><th className="px-3 py-2">Range bin</th><th className="px-3 py-2">Angle bin</th><th className="px-3 py-2">≈ Range</th><th className="px-3 py-2">≈ Azimuth</th><th className="px-3 py-2">Area</th><th className="px-4 py-2">Mean conf.</th></tr></thead>
          <tbody>
            {result.components.length ? result.components.map((component) => <tr key={component.id} className="border-t border-slate-800/70" data-testid={`${testPrefix}-component-row-${component.id}`}><td className="px-4 py-2 font-mono text-cyan-300">C-{String(component.id).padStart(2, "0")}</td><td className="px-3 py-2 font-mono text-slate-300">{component.center_range_bin}</td><td className="px-3 py-2 font-mono text-slate-300">{component.center_angle_bin}</td><td className="px-3 py-2 font-mono text-slate-300">{component.approx_range_m.toFixed(1)} m</td><td className="px-3 py-2 font-mono text-slate-300">{component.approx_azimuth_deg.toFixed(1)}°</td><td className="px-3 py-2 font-mono text-slate-300">{component.area_bins}</td><td className="px-4 py-2 font-mono text-emerald-300">{(component.mean_confidence * 100).toFixed(0)}%</td></tr>) : <tr><td colSpan={7} className="px-4 py-6 text-center text-slate-600" data-testid={`${testPrefix}-components-empty`}>No connected components above the threshold</td></tr>}
          </tbody>
        </table>
      </div>
      <ul className="space-y-1 text-xs text-slate-500" data-testid={`${testPrefix}-inference-notes`}>{result.notes.map((note) => <li key={note} className={note.startsWith("EDUCATIONAL") ? "text-amber-200/80" : undefined}>· {note}</li>)}</ul>
    </CardContent>
  </Card>;
}
