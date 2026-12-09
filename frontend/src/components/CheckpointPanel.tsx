import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { BrainCircuit, CheckCircle2, LoaderCircle, Upload } from "lucide-react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { apiGet, apiPostForm } from "@/lib/api";
import { errorText, formatBytes } from "@/lib/radarTypes";
import type { ModelCheckpoint } from "@/lib/radarTypes";

interface CheckpointPanelProps {
  selectedId: string | null;
  onSelect: (id: string | null) => void;
}

export default function CheckpointPanel({ selectedId, onSelect }: CheckpointPanelProps) {
  const queryClient = useQueryClient();
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const checkpointsQuery = useQuery({ queryKey: ["radar-checkpoints"], queryFn: () => apiGet<ModelCheckpoint[]>("/radar/checkpoints"), retry: false });
  const checkpoints = checkpointsQuery.data ?? [];

  const uploadMutation = useMutation({
    mutationFn: (file: File) => {
      const body = new FormData();
      body.append("file", file);
      return apiPostForm<ModelCheckpoint>("/radar/checkpoints", body);
    },
    onSuccess: (data) => {
      setErrorMessage(null);
      onSelect(data.id);
      queryClient.invalidateQueries({ queryKey: ["radar-checkpoints"] });
      toast.success("Checkpoint loaded", { description: data.note });
    },
    onError: (error) => setErrorMessage(errorText(error, "Checkpoint upload failed")),
  });

  const chooseFile = (file: File | undefined) => {
    if (!file) return;
    if (!/\.(pt|pth)$/i.test(file.name)) { setErrorMessage("Choose a .pt or .pth checkpoint."); return; }
    if (file.size > 50 * 1024 * 1024) { setErrorMessage("Checkpoints are limited to 50 MB."); return; }
    uploadMutation.mutate(file);
  };

  return <Card className="border-amber-400/20 bg-[#0d131f]" data-testid="checkpoint-panel">
    <CardHeader className="px-5 pb-3 pt-5">
      <div className="flex items-center justify-between gap-3">
        <CardTitle className="flex items-center gap-2 text-sm text-slate-100" data-testid="checkpoint-panel-title"><BrainCircuit size={16} className="text-amber-300" /> U-Net checkpoint</CardTitle>
        <Badge variant="outline" className={selectedId ? "border-emerald-400/30 text-emerald-300" : "border-amber-400/30 text-amber-300"} data-testid="inference-mode-badge">{selectedId ? "Real U-Net inference" : "Educational fallback"}</Badge>
      </div>
      <p className="mt-1 text-xs leading-relaxed text-slate-500">Upload a RadarUNet <span className="font-mono">state_dict</span> from the Colab script or any TorchScript 1→1 channel model. Without one, a labelled contrast rule stands in.</p>
    </CardHeader>
    <CardContent className="space-y-3 px-5 pb-5">
      {errorMessage && <div className="rounded-lg border border-rose-400/25 bg-rose-400/5 px-3 py-2 text-xs text-rose-200" data-testid="checkpoint-error-message">{errorMessage}</div>}
      <label className="flex cursor-pointer items-center justify-between rounded-lg border border-dashed border-amber-400/25 bg-[#08111e] p-3 transition-colors hover:border-amber-300/50" data-testid="checkpoint-dropzone">
        <span className="flex items-center gap-2 text-xs text-slate-300">{uploadMutation.isPending ? <LoaderCircle size={15} className="animate-spin text-amber-300" /> : <Upload size={15} className="text-amber-300" />}{uploadMutation.isPending ? "Validating checkpoint…" : "Upload .pt / .pth (50 MB max)"}</span>
        <input type="file" accept=".pt,.pth" className="sr-only" disabled={uploadMutation.isPending} onChange={(event) => { chooseFile(event.target.files?.[0]); event.target.value = ""; }} data-testid="checkpoint-file-input" />
      </label>
      <div className="space-y-2" data-testid="checkpoint-list">
        <button type="button" onClick={() => onSelect(null)} className={`flex w-full items-center justify-between rounded-lg border px-3 py-2 text-left text-xs transition-colors ${selectedId === null ? "border-amber-400/40 bg-amber-400/5 text-amber-100" : "border-slate-800 text-slate-400 hover:border-slate-600"}`} data-testid="checkpoint-option-fallback">
          <span>No checkpoint · educational fallback</span>{selectedId === null && <CheckCircle2 size={14} className="text-amber-300" />}
        </button>
        {checkpoints.map((checkpoint) => <button key={checkpoint.id} type="button" onClick={() => onSelect(checkpoint.id)} className={`flex w-full items-center justify-between gap-3 rounded-lg border px-3 py-2 text-left text-xs transition-colors ${selectedId === checkpoint.id ? "border-emerald-400/40 bg-emerald-400/5 text-emerald-100" : "border-slate-800 text-slate-400 hover:border-slate-600"}`} data-testid={`checkpoint-option-${checkpoint.id}`}>
          <span className="min-w-0"><span className="block truncate font-mono">{checkpoint.original_filename}</span><span className="block text-[10px] text-slate-500">{checkpoint.format === "state_dict" ? `RadarUNet base ${checkpoint.base_channels}` : "TorchScript"} · {(checkpoint.parameter_count / 1e6).toFixed(2)}M params · {formatBytes(checkpoint.size_bytes)}</span></span>
          {selectedId === checkpoint.id && <CheckCircle2 size={14} className="shrink-0 text-emerald-300" />}
        </button>)}
      </div>
    </CardContent>
  </Card>;
}
