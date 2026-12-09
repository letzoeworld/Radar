import { useQuery } from "@tanstack/react-query";
import { ExternalLink, FlaskConical } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import { apiGet } from "@/lib/api";
import type { EvaluationSummary } from "@/lib/radarTypes";

const DEFINITIONS: { key: "precision" | "recall" | "f1_score" | "iou"; label: string; formula: string; meaning: string }[] = [
  { key: "precision", label: "Precision", formula: "TP / (TP + FP)", meaning: "Share of predicted vehicle bins that are truly vehicle" },
  { key: "recall", label: "Recall", formula: "TP / (TP + FN)", meaning: "Share of ground-truth vehicle bins the model recovered" },
  { key: "f1_score", label: "F1-score", formula: "2PR / (P + R)", meaning: "Harmonic mean of precision and recall (equals the Dice coefficient)" },
  { key: "iou", label: "IoU", formula: "TP / (TP + FP + FN)", meaning: "Intersection over union of predicted and ground-truth masks" },
];

export default function MetricsView() {
  const query = useQuery({ queryKey: ["radar-metrics"], queryFn: () => apiGet<EvaluationSummary>("/radar/metrics"), retry: false });
  const summary = query.data;
  const available = Boolean(summary?.available);
  return <section className="space-y-6" data-testid="metrics-view">
    <div>
      <div className="mb-2 text-[10px] font-mono uppercase tracking-[0.22em] text-cyan-300">Detection performance</div>
      <h2 className="font-heading text-2xl font-bold text-slate-100" data-testid="metrics-title">Performance metrics</h2>
      <p className="mt-2 max-w-2xl text-sm leading-relaxed text-slate-400" data-testid="metrics-description">Pixel-level precision, recall, F1-score and IoU from the latest real batch evaluation, averaged over annotated frames. Nothing here is hard-coded: run <span className="text-slate-200">Batch evaluation</span> in the CARRADA browser to update it.</p>
    </div>
    {available && summary ? <div className="flex flex-wrap items-center gap-3 text-xs" data-testid="metrics-source">
      <Badge variant="outline" className={summary.mode === "checkpoint" ? "border-emerald-400/30 text-emerald-300" : "border-amber-400/30 text-amber-300"} data-testid="metrics-mode-badge">{summary.mode === "checkpoint" ? `U-Net · ${summary.checkpoint_filename}` : "EDUCATIONAL FALLBACK"}</Badge>
      <span className="text-slate-400" data-testid="metrics-source-label">{summary.source_label} · {summary.frames_evaluated} annotated frame(s) · threshold {summary.threshold?.toFixed(2)}</span>
      {summary.commit_url && <a href={summary.commit_url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-violet-300 hover:text-violet-200" data-testid="metrics-commit-link">logged commit <ExternalLink size={12} /></a>}
    </div> : <div className="flex items-center gap-3 rounded-lg border border-dashed border-slate-700 bg-[#08111e] px-4 py-4 text-xs text-slate-500" data-testid="metrics-empty-state"><FlaskConical size={16} className="text-cyan-300" />{query.isLoading ? "Loading latest evaluation…" : "No evaluation yet. Upload a CARRADA archive and a checkpoint, then run Batch evaluation."}</div>}
    <Card className="border-slate-800 bg-[#0d131f]" data-testid="metrics-table"><CardContent className="p-0"><div className="divide-y divide-slate-800/80">
      {DEFINITIONS.map((item) => <div key={item.key} className="grid gap-2 px-5 py-5 sm:grid-cols-[120px_110px_150px_1fr] sm:items-center" data-testid={`metrics-row-${item.key}`}>
        <span className="font-mono text-xs uppercase tracking-widest text-slate-400">{item.label}</span>
        <span className="font-mono text-2xl font-bold text-cyan-300" data-testid={`metrics-value-${item.key}`}>{available && summary?.[item.key] != null ? summary[item.key]!.toFixed(3) : "—"}</span>
        <span className="font-mono text-[11px] text-slate-500">{item.formula}</span>
        <span className="text-xs text-slate-500">{item.meaning}</span>
      </div>)}
    </div></CardContent></Card>
    <Card className="border-amber-400/20 bg-[#0d131f]" data-testid="metrics-loss-card"><CardContent className="p-5 text-sm leading-relaxed text-slate-400">
      <div className="mb-2 text-[10px] font-mono uppercase tracking-widest text-slate-500">Training objective</div>
      The U-Net is trained with <span className="font-mono text-amber-200">L = BCE + Dice loss</span>. Vehicle bins are a tiny fraction of each Range–Angle frame, so BCE alone would reward predicting background everywhere; the Dice term directly optimizes mask overlap and counters that imbalance. The training notebook prints the same four metrics on held-out sequences.
    </CardContent></Card>
  </section>;
}
