import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import type { FormEvent } from "react";
import { CheckCircle2, ExternalLink, FileUp, Link2, LoaderCircle, UploadCloud } from "lucide-react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { apiPost, apiPostForm } from "@/lib/api";
import RadarCanvas from "@/components/RadarCanvas";
import InferenceResultView from "@/components/InferenceResultView";
import { errorText } from "@/lib/radarTypes";
import type { InferenceResult } from "@/lib/radarTypes";

interface RadarImportFile {
  id: string;
  kind: "radar" | "annotation";
  original_filename: string;
  format: string;
  size_bytes: number;
  shape: number[];
  min_value: number | null;
  max_value: number | null;
  mask_coverage: number | null;
  parsed_note: string;
  created_at: string;
}

interface RadarImportPreview {
  radar_file_id: string;
  annotation_file_id: string | null;
  radar_filename: string;
  annotation_filename: string | null;
  source_shape: number[];
  range_angle: number[][];
  mask: number[][];
  normalization: string;
  mask_coverage: number;
  preprocessing: string[];
  note: string;
}

function formatBytes(bytes: number): string {
  return `${(bytes / 1024).toFixed(1)} KB`;
}

export default function ImportPanel({ checkpointId }: { checkpointId: string | null }) {
  const [radarFile, setRadarFile] = useState<RadarImportFile | null>(null);
  const [annotationFile, setAnnotationFile] = useState<RadarImportFile | null>(null);
  const [url, setUrl] = useState("");
  const [urlKind, setUrlKind] = useState<"radar" | "annotation">("radar");
  const [preview, setPreview] = useState<RadarImportPreview | null>(null);
  const [inference, setInference] = useState<InferenceResult | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const inferenceMutation = useMutation({
    mutationFn: () => apiPost<InferenceResult>("/radar/inference", { radar_file_id: radarFile?.id, annotation_file_id: annotationFile?.id ?? null, checkpoint_id: checkpointId, threshold: 0.5 }),
    onSuccess: (data) => { setInference(data); setErrorMessage(null); },
    onError: (error) => setErrorMessage(errorText(error, "Inference failed")),
  });

  const uploadMutation = useMutation({
    mutationFn: async ({ file, kind }: { file: File; kind: "radar" | "annotation" }) => {
      const body = new FormData();
      body.append("file", file);
      body.append("kind", kind);
      return apiPostForm<RadarImportFile>("/radar/import/upload", body);
    },
    onSuccess: (data) => {
      setErrorMessage(null);
      if (data.kind === "radar") setRadarFile(data);
      else setAnnotationFile(data);
      toast.success(`${data.kind === "radar" ? "Radar array" : "Annotation mask"} imported`, { description: data.parsed_note });
    },
    onError: (error: Error) => setErrorMessage(error.message || "Import failed"),
  });

  const urlMutation = useMutation({
    mutationFn: () => apiPost<RadarImportFile>("/radar/import/download", { url, kind: urlKind }),
    onSuccess: (data) => {
      setErrorMessage(null);
      if (data.kind === "radar") setRadarFile(data);
      else setAnnotationFile(data);
      toast.success("Official-host file imported", { description: data.original_filename });
    },
    onError: (error: Error) => setErrorMessage(error.message || "URL import failed"),
  });

  const previewMutation = useMutation({
    mutationFn: () => apiPost<RadarImportPreview>("/radar/import/preview", { radar_file_id: radarFile?.id, annotation_file_id: annotationFile?.id ?? null }),
    onSuccess: (data) => { setPreview(data); setErrorMessage(null); toast.success("Range–Angle preprocessing complete"); },
    onError: (error: Error) => setErrorMessage(error.message || "Preprocessing failed"),
  });

  const chooseFile = (kind: "radar" | "annotation", file: File | undefined) => {
    if (!file) return;
    if (file.size > 20 * 1024 * 1024) { setErrorMessage("Files are limited to 20 MB in the preview."); return; }
    uploadMutation.mutate({ file, kind });
  };

  const handleUrlSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!url.trim()) { setErrorMessage("Paste an official CARRADA or GitHub file URL first."); return; }
    urlMutation.mutate();
  };

  return <section className="space-y-6" data-testid="import-view">
    <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end"><div><div className="mb-2 text-[10px] font-mono uppercase tracking-[0.22em] text-cyan-300">Real-data bridge</div><h2 className="font-heading text-2xl font-bold text-slate-100" data-testid="import-title">Import CARRADA arrays</h2><p className="mt-2 max-w-2xl text-sm leading-relaxed text-slate-400" data-testid="import-description">Bring a small Range–Angle array and its annotation mask into the lab. The backend stores the originals, then normalizes a preview without changing your files.</p></div><a href="https://arthurouaknine.github.io/codeanddata/carrada" target="_blank" rel="noreferrer" className="inline-flex items-center gap-2 text-xs text-cyan-300 hover:text-cyan-200" data-testid="official-carrada-link">Official CARRADA release <ExternalLink size={13} /></a></div>
    {errorMessage && <div className="rounded-lg border border-rose-400/25 bg-rose-400/5 px-4 py-3 text-xs text-rose-200" data-testid="import-error-message">{errorMessage}</div>}
    <div className="grid gap-6 lg:grid-cols-2">
      <Card className="border-cyan-400/20 bg-[#0d131f]" data-testid="file-upload-card"><CardHeader className="px-5 pb-3 pt-5"><CardTitle className="flex items-center gap-2 text-sm text-slate-100"><UploadCloud size={16} className="text-cyan-300" /> Upload local files</CardTitle><p className="text-xs text-slate-500">Accepted: .npy, .npz, .csv, .txt, .json · 20 MB max</p></CardHeader><CardContent className="space-y-4 px-5 pb-5"><label className="flex cursor-pointer items-center justify-between rounded-lg border border-dashed border-cyan-400/25 bg-[#08111e] p-4 transition-colors hover:border-cyan-300/50" data-testid="radar-file-dropzone"><span className="flex items-center gap-3"><FileUp size={17} className="text-cyan-300" /><span><span className="block text-xs font-medium text-slate-200">Range–Angle array</span><span className="block text-[10px] text-slate-500">2D numeric radar values</span></span></span><input type="file" accept=".npy,.npz,.csv,.txt,.json" className="sr-only" onChange={(event) => chooseFile("radar", event.target.files?.[0])} data-testid="radar-file-input" />{radarFile ? <CheckCircle2 size={16} className="text-emerald-300" /> : <Badge variant="outline" className="border-slate-700 text-[10px] text-slate-500">Choose</Badge>}</label><label className="flex cursor-pointer items-center justify-between rounded-lg border border-dashed border-violet-400/25 bg-[#08111e] p-4 transition-colors hover:border-violet-300/50" data-testid="annotation-file-dropzone"><span className="flex items-center gap-3"><FileUp size={17} className="text-violet-300" /><span><span className="block text-xs font-medium text-slate-200">Annotation mask / JSON</span><span className="block text-[10px] text-slate-500">Dense mask or coordinate annotations</span></span></span><input type="file" accept=".npy,.npz,.csv,.txt,.json" className="sr-only" onChange={(event) => chooseFile("annotation", event.target.files?.[0])} data-testid="annotation-file-input" />{annotationFile ? <CheckCircle2 size={16} className="text-emerald-300" /> : <Badge variant="outline" className="border-slate-700 text-[10px] text-slate-500">Choose</Badge>}</label>{uploadMutation.isPending && <div className="flex items-center gap-2 text-xs text-cyan-200" data-testid="upload-progress"><LoaderCircle size={13} className="animate-spin" /> Uploading and parsing…</div>}{radarFile && <div className="rounded-lg border border-slate-800 bg-[#08111e] p-3 text-xs" data-testid="radar-file-summary"><div className="flex items-center justify-between"><span className="font-mono text-cyan-200">{radarFile.original_filename}</span><span className="text-slate-500">{formatBytes(radarFile.size_bytes)}</span></div><div className="mt-2 flex gap-4 font-mono text-[10px] text-slate-500"><span>shape {radarFile.shape.length ? radarFile.shape.join(" × ") : "—"}</span><span>range {radarFile.min_value?.toFixed(2)} → {radarFile.max_value?.toFixed(2)}</span></div></div>}{annotationFile && <div className="rounded-lg border border-slate-800 bg-[#08111e] p-3 text-xs" data-testid="annotation-file-summary"><div className="flex items-center justify-between"><span className="font-mono text-violet-200">{annotationFile.original_filename}</span><span className="text-slate-500">{formatBytes(annotationFile.size_bytes)}</span></div><p className="mt-2 text-slate-500">{annotationFile.parsed_note}</p></div>}</CardContent></Card>
      <Card className="border-slate-800 bg-[#0d131f]" data-testid="url-import-card"><CardHeader className="px-5 pb-3 pt-5"><CardTitle className="flex items-center gap-2 text-sm text-slate-100"><Link2 size={16} className="text-cyan-300" /> Import from official URL</CardTitle><p className="text-xs text-slate-500">Only CARRADA and GitHub hosts are accepted</p></CardHeader><CardContent className="space-y-4 px-5 pb-5"><form onSubmit={handleUrlSubmit} data-testid="url-import-form"><label className="mb-2 block text-[10px] font-mono uppercase tracking-widest text-slate-500" htmlFor="official-url">Small frame or annotation URL</label><input id="official-url" type="url" value={url} onChange={(event) => setUrl(event.target.value)} placeholder="https://raw.githubusercontent.com/..." className="w-full rounded-lg border border-slate-700 bg-[#08111e] px-3 py-2.5 text-xs text-slate-200 outline-none placeholder:text-slate-600 focus:border-cyan-300" data-testid="official-url-input" /><div className="mt-3 flex gap-2"><select value={urlKind} onChange={(event) => setUrlKind(event.target.value as "radar" | "annotation")} className="rounded-lg border border-slate-700 bg-[#08111e] px-3 py-2 text-xs text-slate-300" data-testid="url-kind-select"><option value="radar">Radar array</option><option value="annotation">Annotation JSON</option></select><Button type="submit" size="sm" className="bg-cyan-300 text-[#061018] hover:bg-cyan-200" disabled={urlMutation.isPending} data-testid="official-url-import-button">{urlMutation.isPending ? "Fetching…" : "Fetch file"}</Button></div></form><div className="rounded-lg border border-amber-400/15 bg-amber-400/5 p-3 text-xs leading-relaxed text-amber-100/70" data-testid="url-import-limit-note">The full CARRADA archive is too large for a preview request. Use a small extracted frame or annotation file; the official release link above explains the complete dataset.</div></CardContent></Card>
    </div>
    <Card className="border-emerald-400/20 bg-[#0d131f]" data-testid="preprocess-import-card"><CardHeader className="flex-row items-center justify-between px-5 py-4"><div><CardTitle className="text-sm text-slate-100">Preprocess imported frame</CardTitle><p className="mt-1 text-xs text-slate-500">Min-max normalization · 64 × 32 preview grid</p></div><div className="flex flex-wrap gap-2"><Button onClick={() => previewMutation.mutate()} disabled={!radarFile || previewMutation.isPending} className="bg-emerald-300 text-[#04120e] hover:bg-emerald-200" data-testid="preprocess-import-button">{previewMutation.isPending ? <LoaderCircle size={15} className="animate-spin" /> : <FileUp size={15} />} {previewMutation.isPending ? "Processing…" : "Build preview"}</Button><Button variant="outline" onClick={() => inferenceMutation.mutate()} disabled={!radarFile || inferenceMutation.isPending} className="border-cyan-400/30 text-cyan-200" data-testid="import-run-inference-button">{inferenceMutation.isPending ? <LoaderCircle size={15} className="animate-spin" /> : <FileUp size={15} />} {checkpointId ? "Run U-Net" : "Run fallback"}</Button></div></CardHeader><CardContent className="px-5 pb-5">{preview ? <div className="grid gap-5 lg:grid-cols-2" data-testid="import-preview-result"><div><RadarCanvas matrix={preview.range_angle} mode="spectrum" showBoxes={false} /><div className="mt-3 flex items-center justify-between text-[10px] font-mono uppercase tracking-widest text-slate-500"><span data-testid="import-source-shape">source {preview.source_shape.join(" × ")}</span><span data-testid="import-normalization-label">{preview.normalization}</span></div></div><div><RadarCanvas matrix={preview.mask} mode="mask" showBoxes={false} /><div className="mt-3 flex items-center justify-between text-[10px] font-mono uppercase tracking-widest text-slate-500"><span data-testid="import-mask-coverage">mask {(preview.mask_coverage * 100).toFixed(2)}%</span><span>annotation</span></div></div><div className="lg:col-span-2 grid gap-2 sm:grid-cols-2">{preview.preprocessing.map((step, index) => <div key={step} className="flex gap-2 rounded-lg border border-slate-800 bg-[#08111e] p-3 text-xs text-slate-400" data-testid={`import-preprocessing-step-${index}`}><span className="font-mono text-emerald-300">0{index + 1}</span>{step}</div>)}</div><p className="lg:col-span-2 text-xs text-slate-500" data-testid="import-preview-note">{preview.note}</p></div> : <div className="rounded-lg border border-dashed border-slate-700 bg-[#08111e] px-5 py-10 text-center text-xs text-slate-600" data-testid="import-preview-empty-state">Choose a radar array, optionally add an annotation mask, then build the preview.</div>}</CardContent></Card>
    {inference && <InferenceResultView result={inference} testPrefix="import" />}
  </section>;
}