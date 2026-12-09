import { useQuery } from "@tanstack/react-query";
import { CheckCircle2, CircleAlert, ExternalLink, GitCommitHorizontal, LoaderCircle, MinusCircle } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { apiGet } from "@/lib/api";
import type { ExperimentLogEntry } from "@/lib/radarTypes";

function StatusIcon({ status }: { status: ExperimentLogEntry["status"] }) {
  if (status === "committed") return <CheckCircle2 size={13} className="text-emerald-300" />;
  if (status === "pending") return <LoaderCircle size={13} className="animate-spin text-cyan-300" />;
  if (status === "failed") return <CircleAlert size={13} className="text-rose-300" />;
  return <MinusCircle size={13} className="text-slate-500" />;
}

const fmt = (value: number | null) => (value === null ? "—" : value.toFixed(3));

export default function ExperimentLog() {
  const logQuery = useQuery({
    queryKey: ["experiments"],
    queryFn: () => apiGet<ExperimentLogEntry[]>("/radar/experiments"),
    retry: false,
    refetchInterval: (query) => (query.state.data?.some((entry) => entry.status === "pending") ? 2500 : false),
  });
  const entries = logQuery.data ?? [];

  // Compare checkpoints on batch runs: best and latest mean IoU/F1 per checkpoint file.
  const comparison = Object.values(
    entries.filter((entry) => entry.kind === "batch" && entry.mean_iou !== null).reduce<Record<string, { name: string; runs: number; bestIou: number; bestF1: number; latest: ExperimentLogEntry }>>((acc, entry) => {
      const name = entry.checkpoint_filename ?? "educational fallback";
      const current = acc[name];
      if (!current) acc[name] = { name, runs: 1, bestIou: entry.mean_iou ?? 0, bestF1: entry.mean_f1 ?? 0, latest: entry };
      else { current.runs += 1; current.bestIou = Math.max(current.bestIou, entry.mean_iou ?? 0); current.bestF1 = Math.max(current.bestF1, entry.mean_f1 ?? 0); }
      return acc;
    }, {}),
  ).sort((a, b) => b.bestIou - a.bestIou);

  return <Card className="border-slate-800 bg-[#0d131f]" data-testid="experiment-log-card">
    <CardHeader className="px-5 pb-3 pt-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <CardTitle className="flex items-center gap-2 text-sm text-slate-100" data-testid="experiment-log-title"><GitCommitHorizontal size={16} className="text-violet-300" /> Experiment log</CardTitle>
        <a href="https://github.com/letzoeworld/Radar/tree/main/experiments" target="_blank" rel="noreferrer" className="inline-flex items-center gap-1.5 text-xs text-violet-300 hover:text-violet-200" data-testid="experiment-log-repo-link">letzoeworld/Radar/experiments <ExternalLink size={12} /></a>
      </div>
      <p className="mt-1 text-xs text-slate-500">Every inference and batch run is committed automatically as JSON to the public repo.</p>
    </CardHeader>
    <CardContent className="space-y-4 px-5 pb-5">
      {comparison.length > 0 && <div className="overflow-x-auto rounded-lg border border-violet-400/20" data-testid="checkpoint-comparison">
        <table className="w-full text-left text-xs">
          <thead className="bg-[#08111e] text-[10px] font-mono uppercase tracking-widest text-slate-500"><tr><th className="px-4 py-2">Checkpoint</th><th className="px-3 py-2">Batch runs</th><th className="px-3 py-2">Best mean IoU</th><th className="px-3 py-2">Best mean F1</th><th className="px-4 py-2">Latest IoU</th></tr></thead>
          <tbody>{comparison.map((row, index) => <tr key={row.name} className="border-t border-slate-800/70" data-testid={`comparison-row-${index}`}><td className="px-4 py-2 font-mono text-slate-200">{index === 0 && <Badge variant="outline" className="mr-2 border-emerald-400/30 text-[9px] text-emerald-300">best</Badge>}{row.name}</td><td className="px-3 py-2 font-mono text-slate-400">{row.runs}</td><td className="px-3 py-2 font-mono text-cyan-300">{row.bestIou.toFixed(3)}</td><td className="px-3 py-2 font-mono text-cyan-300">{row.bestF1.toFixed(3)}</td><td className="px-4 py-2 font-mono text-slate-400">{fmt(row.latest.mean_iou)}</td></tr>)}</tbody>
        </table>
      </div>}
      <div className="max-h-72 overflow-y-auto rounded-lg border border-slate-800">
        <table className="w-full text-left text-xs" data-testid="experiment-log-table">
          <thead className="sticky top-0 bg-[#08111e] text-[10px] font-mono uppercase tracking-widest text-slate-500"><tr><th className="px-4 py-2">When</th><th className="px-3 py-2">Run</th><th className="px-3 py-2">Checkpoint</th><th className="px-3 py-2">Source</th><th className="px-3 py-2">IoU</th><th className="px-3 py-2">F1</th><th className="px-4 py-2">GitHub</th></tr></thead>
          <tbody>
            {entries.length ? entries.map((entry) => <tr key={entry.id} className="border-t border-slate-800/70" data-testid={`experiment-row-${entry.id}`}>
              <td className="px-4 py-2 font-mono text-slate-500">{new Date(entry.created_at).toLocaleTimeString()}</td>
              <td className="px-3 py-2 font-mono text-slate-300">{entry.kind}{entry.kind === "batch" ? ` · ${entry.frames_evaluated}f` : ""}</td>
              <td className="max-w-40 truncate px-3 py-2 font-mono text-slate-300">{entry.checkpoint_filename ?? "fallback"}</td>
              <td className="max-w-56 truncate px-3 py-2 text-slate-400">{entry.source_label}</td>
              <td className="px-3 py-2 font-mono text-cyan-300">{fmt(entry.mean_iou)}</td>
              <td className="px-3 py-2 font-mono text-cyan-300">{fmt(entry.mean_f1)}</td>
              <td className="px-4 py-2" data-testid={`experiment-status-${entry.id}`}><span className="inline-flex items-center gap-1.5" title={entry.error ?? undefined}><StatusIcon status={entry.status} />{entry.commit_url ? <a href={entry.commit_url} target="_blank" rel="noreferrer" className="text-violet-300 hover:text-violet-200">commit</a> : <span className="text-slate-500">{entry.status}</span>}</span></td>
            </tr>) : <tr><td colSpan={7} className="px-4 py-6 text-center text-slate-600" data-testid="experiment-log-empty">No runs logged yet</td></tr>}
          </tbody>
        </table>
      </div>
    </CardContent>
  </Card>;
}
