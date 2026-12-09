import { BarChart3, LoaderCircle } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { BatchEvalResult } from "@/lib/radarTypes";

interface BatchEvalPanelProps {
  result: BatchEvalResult | null;
  running: boolean;
  canRun: boolean;
  currentSequence: string | null;
  currentFrame: string | null;
  onRunSequence: () => void;
  onRunAll: () => void;
  onPickFrame: (sequence: string, frame: string) => void;
}

const fmt = (value: number | null) => (value === null ? "—" : value.toFixed(3));

export default function BatchEvalPanel({ result, running, canRun, currentSequence, currentFrame, onRunSequence, onRunAll, onPickFrame }: BatchEvalPanelProps) {
  return <Card className="border-cyan-400/20 bg-[#0d131f]" data-testid="batch-eval-card">
    <CardHeader className="flex-row flex-wrap items-center justify-between gap-3 px-5 py-4">
      <div>
        <CardTitle className="flex items-center gap-2 text-sm text-slate-100" data-testid="batch-eval-title"><BarChart3 size={16} className="text-cyan-300" /> Batch evaluation</CardTitle>
        <p className="mt-1 text-xs text-slate-500">Runs the selected checkpoint on every frame and averages precision, recall, F1 and IoU over annotated frames.</p>
      </div>
      <div className="flex flex-wrap gap-2">
        <Button size="sm" onClick={onRunSequence} disabled={!canRun || running} className="bg-cyan-300 text-[#061018] hover:bg-cyan-200" data-testid="batch-eval-sequence-button">{running ? <LoaderCircle size={14} className="animate-spin" /> : <BarChart3 size={14} />} Evaluate sequence</Button>
        <Button size="sm" variant="outline" onClick={onRunAll} disabled={!canRun || running} className="border-cyan-400/30 text-cyan-200" data-testid="batch-eval-all-button">Evaluate all sequences</Button>
      </div>
    </CardHeader>
    <CardContent className="space-y-4 px-5 pb-5">
      {result ? <>
        <div className="flex flex-wrap items-center gap-3 text-xs" data-testid="batch-eval-summary">
          <Badge variant="outline" className={result.mode === "checkpoint" ? "border-emerald-400/30 text-emerald-300" : "border-amber-400/30 text-amber-300"} data-testid="batch-eval-mode">{result.mode === "checkpoint" ? `U-Net · ${result.checkpoint_filename}` : "EDUCATIONAL FALLBACK"}</Badge>
          <span className="font-mono text-slate-400">overall mean IoU <span className="text-cyan-300" data-testid="batch-eval-overall-iou">{fmt(result.overall_mean_iou)}</span></span>
          <span className="font-mono text-slate-400">mean F1 <span className="text-cyan-300" data-testid="batch-eval-overall-f1">{fmt(result.overall_mean_f1)}</span></span>
          <span className="font-mono text-slate-400">precision <span className="text-cyan-300" data-testid="batch-eval-overall-precision">{fmt(result.overall_mean_precision)}</span></span>
          <span className="font-mono text-slate-400">recall <span className="text-cyan-300" data-testid="batch-eval-overall-recall">{fmt(result.overall_mean_recall)}</span></span>
          <span className="font-mono text-slate-500">thr {result.threshold.toFixed(2)} · {(result.latency_ms / 1000).toFixed(1)} s</span>
        </div>
        {result.sequences.map((sequence) => <div key={sequence.name} className="rounded-lg border border-slate-800 bg-[#08111e] p-4" data-testid={`batch-sequence-${sequence.name}`}>
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <span className="font-mono text-xs text-slate-200">{sequence.name}</span>
            <span className="font-mono text-[11px] text-slate-400">IoU <span className="text-cyan-300" data-testid={`batch-sequence-iou-${sequence.name}`}>{fmt(sequence.mean_iou)}</span> · F1 <span className="text-cyan-300" data-testid={`batch-sequence-f1-${sequence.name}`}>{fmt(sequence.mean_f1)}</span> · P <span className="text-cyan-300" data-testid={`batch-sequence-precision-${sequence.name}`}>{fmt(sequence.mean_precision)}</span> · R <span className="text-cyan-300" data-testid={`batch-sequence-recall-${sequence.name}`}>{fmt(sequence.mean_recall)}</span> · {sequence.evaluated_frames}/{sequence.total_frames} annotated</span>
          </div>
          <div className="flex h-16 items-end gap-1" data-testid={`batch-frame-bars-${sequence.name}`}>
            {sequence.frames.map((frame) => {
              const active = sequence.name === currentSequence && frame.frame === currentFrame;
              return <button key={frame.frame} type="button" onClick={() => onPickFrame(sequence.name, frame.frame)} title={`frame ${frame.frame} · IoU ${fmt(frame.iou)} · F1 ${fmt(frame.f1_score)} · ${frame.components} component(s)`} className={`flex-1 rounded-t transition-[background-color,height] ${frame.iou === null ? "bg-slate-700/50" : active ? "bg-cyan-300" : "bg-emerald-400/70 hover:bg-emerald-300"}`} style={{ height: `${frame.iou === null ? 8 : Math.max(8, frame.iou * 100)}%`, minWidth: 4 }} data-testid={`batch-frame-bar-${sequence.name}-${frame.frame}`} />;
            })}
          </div>
          <div className="mt-1 flex justify-between font-mono text-[9px] text-slate-600"><span>{sequence.frames[0]?.frame}</span><span>bar height = IoU · grey = no annotation</span><span>{sequence.frames[sequence.frames.length - 1]?.frame}</span></div>
        </div>)}
      </> : <div className="rounded-lg border border-dashed border-slate-700 bg-[#08111e] p-5 text-center text-xs text-slate-600" data-testid="batch-eval-empty">{canRun ? "Evaluate a sequence to see mean IoU and F1 per sequence." : "Upload an annotated archive first."}</div>}
    </CardContent>
  </Card>;
}
