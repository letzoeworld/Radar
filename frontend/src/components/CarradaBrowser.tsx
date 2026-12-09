import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { ChevronLeft, ChevronRight, ExternalLink, FolderArchive, LoaderCircle, Pause, Play, ScanLine } from "lucide-react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { apiGet, apiPost, apiPostForm } from "@/lib/api";
import RadarCanvas from "@/components/RadarCanvas";
import InferenceResultView from "@/components/InferenceResultView";
import BatchEvalPanel from "@/components/BatchEvalPanel";
import ExperimentLog from "@/components/ExperimentLog";
import { errorText, formatBytes } from "@/lib/radarTypes";
import type { BatchEvalResult, CarradaDataset, CarradaDatasetSummary, CarradaFrame, InferenceResult } from "@/lib/radarTypes";

type OverlayKey = "dense" | "sparse" | "boxes" | "prediction";
const OVERLAY_LABELS: Record<OverlayKey, string> = { dense: "Dense mask", sparse: "Sparse points", boxes: "Boxes", prediction: "Predicted mask" };
const FPS_OPTIONS = [1, 2, 4, 8];

const BIN_LABELS: [string, string, string] = ["angle bin 0", "range ↓ · angle →", "max bin"];

export default function CarradaBrowser({ checkpointId }: { checkpointId: string | null }) {
  const queryClient = useQueryClient();
  const [datasetId, setDatasetId] = useState<string | null>(null);
  const [sequenceName, setSequenceName] = useState<string | null>(null);
  const [frameIndex, setFrameIndex] = useState(0);
  const [threshold, setThreshold] = useState(0.5);
  const [result, setResult] = useState<InferenceResult | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [overlays, setOverlays] = useState<Record<OverlayKey, boolean>>({ dense: true, sparse: true, boxes: true, prediction: true });
  const [playing, setPlaying] = useState(false);
  const [fps, setFps] = useState(2);
  const [batchResult, setBatchResult] = useState<BatchEvalResult | null>(null);

  const datasetsQuery = useQuery({ queryKey: ["carrada-datasets"], queryFn: () => apiGet<CarradaDatasetSummary[]>("/radar/carrada/datasets"), retry: false });
  const datasets = datasetsQuery.data ?? [];
  const activeDatasetId = datasetId ?? datasets[0]?.id ?? null;

  const datasetQuery = useQuery({ queryKey: ["carrada-dataset", activeDatasetId], queryFn: () => apiGet<CarradaDataset>(`/radar/carrada/datasets/${activeDatasetId}`), enabled: Boolean(activeDatasetId), retry: false });
  const dataset = datasetQuery.data ?? null;
  const sequence = dataset?.sequences.find((item) => item.name === sequenceName) ?? dataset?.sequences[0] ?? null;
  const frameRef = sequence?.frames[Math.min(frameIndex, (sequence?.frames.length ?? 1) - 1)] ?? null;

  const frameQuery = useQuery({
    queryKey: ["carrada-frame", activeDatasetId, sequence?.name, frameRef?.frame],
    queryFn: () => apiGet<CarradaFrame>(`/radar/carrada/datasets/${activeDatasetId}/frames/${encodeURIComponent(sequence?.name ?? "")}/${encodeURIComponent(frameRef?.frame ?? "")}`),
    enabled: Boolean(activeDatasetId && sequence && frameRef),
    retry: false,
    placeholderData: keepPreviousData,
  });
  const frame = frameQuery.data ?? null;

  useEffect(() => { setResult(null); }, [activeDatasetId, sequence?.name, frameRef?.frame, checkpointId]);

  const uploadMutation = useMutation({
    mutationFn: (file: File) => {
      const body = new FormData();
      body.append("file", file);
      return apiPostForm<CarradaDataset>("/radar/carrada/datasets", body);
    },
    onSuccess: (data) => {
      setErrorMessage(null);
      queryClient.setQueryData(["carrada-dataset", data.id], data);
      queryClient.invalidateQueries({ queryKey: ["carrada-datasets"] });
      setDatasetId(data.id);
      setSequenceName(data.sequences[0]?.name ?? null);
      setFrameIndex(0);
      toast.success("CARRADA folder indexed", { description: `${data.sequence_count} sequence(s) · ${data.frame_count} frame(s)` });
    },
    onError: (error) => setErrorMessage(errorText(error, "Dataset upload failed")),
  });

  const inferenceMutation = useMutation({
    mutationFn: () => apiPost<InferenceResult>("/radar/inference", { dataset_id: activeDatasetId, sequence: sequence?.name, frame: frameRef?.frame, checkpoint_id: checkpointId, threshold }),
    onSuccess: (data) => { setResult(data); setErrorMessage(null); queryClient.invalidateQueries({ queryKey: ["experiments"] }); },
    onError: (error) => setErrorMessage(errorText(error, "Inference failed")),
  });

  const batchMutation = useMutation({
    mutationFn: (sequenceToRun: string | null) => apiPost<BatchEvalResult>("/radar/batch-eval", { dataset_id: activeDatasetId, sequence: sequenceToRun, checkpoint_id: checkpointId, threshold }),
    onSuccess: (data) => {
      setBatchResult(data);
      setErrorMessage(null);
      queryClient.invalidateQueries({ queryKey: ["experiments"] });
      toast.success("Batch evaluation complete", { description: `mean IoU ${data.overall_mean_iou?.toFixed(3) ?? "—"} · mean F1 ${data.overall_mean_f1?.toFixed(3) ?? "—"}` });
    },
    onError: (error) => setErrorMessage(errorText(error, "Batch evaluation failed")),
  });

  const chooseZip = (file: File | undefined) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".zip")) { setErrorMessage("Zip the extracted CARRADA folder (or a few of its sequences) first."); return; }
    if (file.size > 50 * 1024 * 1024) { setErrorMessage("Dataset zips are limited to 50 MB; include fewer sequences or frames."); return; }
    uploadMutation.mutate(file);
  };

  const frameCount = sequence?.frames.length ?? 0;

  // Batch results are tied to the dataset + checkpoint + threshold they were computed with.
  useEffect(() => { setBatchResult(null); }, [activeDatasetId, checkpointId, threshold]);
  useEffect(() => {
    if (!playing || frameCount < 2) return;
    const timer = window.setInterval(() => setFrameIndex((index) => (index + 1) % frameCount), 1000 / fps);
    return () => window.clearInterval(timer);
  }, [playing, fps, frameCount]);
  useEffect(() => { setPlaying(false); }, [activeDatasetId, sequence?.name]);
  useEffect(() => {
    // Prefetch the next frame so playback does not stall on network round trips.
    const next = sequence?.frames[(frameIndex + 1) % Math.max(frameCount, 1)];
    if (!activeDatasetId || !sequence || !next) return;
    void queryClient.prefetchQuery({ queryKey: ["carrada-frame", activeDatasetId, sequence.name, next.frame], queryFn: () => apiGet<CarradaFrame>(`/radar/carrada/datasets/${activeDatasetId}/frames/${encodeURIComponent(sequence.name)}/${encodeURIComponent(next.frame)}`) });
  }, [activeDatasetId, frameCount, frameIndex, queryClient, sequence]);

  const sequenceEval = batchResult?.sequences.find((item) => item.name === sequence?.name) ?? null;
  const frameEval = sequenceEval?.frames.find((item) => item.frame === frame?.frame) ?? null;
  const predictionMask = frameEval?.prediction_mask ?? null;
  const togglePlayback = () => {
    if (!playing && overlays.prediction && !sequenceEval && dataset?.has_annotations && sequence) batchMutation.mutate(sequence.name);
    setPlaying((value) => !value);
  };
  const pickFrame = (sequenceToShow: string, frameToShow: string) => {
    const target = dataset?.sequences.find((item) => item.name === sequenceToShow);
    const index = target?.frames.findIndex((item) => item.frame === frameToShow) ?? -1;
    if (!target || index < 0) return;
    setPlaying(false);
    setSequenceName(target.name);
    setFrameIndex(index);
  };
  const goToFrame = (index: number) => setFrameIndex(Math.max(0, Math.min(frameCount - 1, index)));
  const instanceBoxes = useMemo(() => frame?.instances.map((item) => (item.annotated_box.length === 4 ? item.annotated_box : item.box)).filter((box) => box.length === 4) ?? [], [frame]);
  const sparsePoints = useMemo(() => frame?.instances.flatMap((item) => item.sparse) ?? [], [frame]);
  const spectrumOverlays = useMemo(() => {
    const layers: { mask: number[][]; color: string }[] = [];
    if (overlays.dense && frame) layers.push({ mask: frame.mask, color: "rgba(129,140,248,0.45)" });
    if (overlays.prediction && predictionMask) layers.push({ mask: predictionMask, color: "rgba(16,185,129,0.55)" });
    return layers;
  }, [frame, overlays.dense, overlays.prediction, predictionMask]);

  return <section className="space-y-6" data-testid="carrada-browser">
    <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
      <div>
        <div className="mb-2 text-[10px] font-mono uppercase tracking-[0.22em] text-cyan-300">Official folder layout</div>
        <h2 className="font-heading text-2xl font-bold text-slate-100" data-testid="carrada-browser-title">CARRADA frame browser</h2>
        <p className="mt-2 max-w-2xl text-sm leading-relaxed text-slate-400" data-testid="carrada-browser-description">Zip part of the extracted <span className="font-mono text-slate-300">Carrada/</span> folder — <span className="font-mono text-slate-300">annotations_frame_oriented.json</span> plus <span className="font-mono text-slate-300">&lt;sequence&gt;/range_angle_numpy/*.npy</span> — then step through sequences and frames and run the U-Net on any frame.</p>
      </div>
      <a href="https://github.com/valeoai/carrada_dataset" target="_blank" rel="noreferrer" className="inline-flex items-center gap-2 text-xs text-cyan-300 hover:text-cyan-200" data-testid="carrada-repo-link">Official dataset repo <ExternalLink size={13} /></a>
    </div>

    {errorMessage && <div className="rounded-lg border border-rose-400/25 bg-rose-400/5 px-4 py-3 text-xs text-rose-200" data-testid="carrada-error-message">{errorMessage}</div>}

    <div className="grid gap-6 lg:grid-cols-12">
      <Card className="border-cyan-400/20 bg-[#0d131f] lg:col-span-4" data-testid="carrada-dataset-card">
        <CardHeader className="px-5 pb-3 pt-5"><CardTitle className="flex items-center gap-2 text-sm text-slate-100"><FolderArchive size={16} className="text-cyan-300" /> Dataset archive</CardTitle><p className="text-xs text-slate-500">.zip of the extracted folder · 50 MB max</p></CardHeader>
        <CardContent className="space-y-4 px-5 pb-5">
          <label className="flex cursor-pointer items-center justify-between rounded-lg border border-dashed border-cyan-400/25 bg-[#08111e] p-4 transition-colors hover:border-cyan-300/50" data-testid="carrada-zip-dropzone">
            <span className="flex items-center gap-2 text-xs text-slate-300">{uploadMutation.isPending ? <LoaderCircle size={15} className="animate-spin text-cyan-300" /> : <FolderArchive size={15} className="text-cyan-300" />}{uploadMutation.isPending ? "Uploading and indexing…" : "Choose Carrada .zip"}</span>
            <input type="file" accept=".zip" className="sr-only" disabled={uploadMutation.isPending} onChange={(event) => { chooseZip(event.target.files?.[0]); event.target.value = ""; }} data-testid="carrada-zip-input" />
          </label>
          {datasets.length > 0 && <label className="block"><span className="mb-2 block text-[10px] font-mono uppercase tracking-widest text-slate-500">Indexed archive</span>
            <select value={activeDatasetId ?? ""} onChange={(event) => { setDatasetId(event.target.value); setSequenceName(null); setFrameIndex(0); }} className="w-full rounded-lg border border-slate-700 bg-[#08111e] px-3 py-2.5 text-xs text-slate-200 outline-none focus:border-cyan-300" data-testid="carrada-dataset-select">
              {datasets.map((item) => <option key={item.id} value={item.id}>{item.original_filename} · {item.frame_count} frames</option>)}
            </select></label>}
          {dataset && <div className="rounded-lg border border-slate-800 bg-[#08111e] p-3 text-xs" data-testid="carrada-dataset-summary">
            <div className="flex items-center justify-between"><span className="truncate font-mono text-cyan-200">{dataset.original_filename}</span><span className="text-slate-500">{formatBytes(dataset.size_bytes)}</span></div>
            <div className="mt-2 flex flex-wrap gap-3 font-mono text-[10px] text-slate-500"><span>{dataset.sequence_count} sequences</span><span>{dataset.frame_count} frames</span><span className={dataset.has_annotations ? "text-emerald-300" : "text-amber-300"}>{dataset.has_annotations ? "annotations found" : "no annotations json"}</span></div>
          </div>}
          {dataset && <label className="block"><span className="mb-2 block text-[10px] font-mono uppercase tracking-widest text-slate-500">Sequence</span>
            <select value={sequence?.name ?? ""} onChange={(event) => { setSequenceName(event.target.value); setFrameIndex(0); }} className="w-full rounded-lg border border-slate-700 bg-[#08111e] px-3 py-2.5 text-xs text-slate-200 outline-none focus:border-cyan-300" data-testid="carrada-sequence-select">
              {dataset.sequences.map((item) => <option key={item.name} value={item.name}>{item.name} · {item.frame_count} frames · {item.annotated_count} annotated</option>)}
            </select></label>}
          {sequence && frameRef && <div className="space-y-3" data-testid="carrada-frame-picker">
            <div className="flex items-center justify-between gap-2">
              <Button variant="outline" size="icon-sm" onClick={() => goToFrame(frameIndex - 1)} disabled={frameIndex <= 0} className="border-slate-700" data-testid="carrada-prev-frame-button" aria-label="Previous frame"><ChevronLeft size={14} /></Button>
              <div className="text-center"><div className="font-mono text-sm text-slate-100" data-testid="carrada-current-frame">frame {frameRef.frame}</div><div className="text-[10px] text-slate-500" data-testid="carrada-frame-position">{frameIndex + 1} / {frameCount} · {frameRef.instance_count} instance(s)</div></div>
              <Button variant="outline" size="icon-sm" onClick={() => goToFrame(frameIndex + 1)} disabled={frameIndex >= frameCount - 1} className="border-slate-700" data-testid="carrada-next-frame-button" aria-label="Next frame"><ChevronRight size={14} /></Button>
            </div>
            {frameCount > 1 && <input type="range" min={0} max={frameCount - 1} value={frameIndex} onChange={(event) => { setPlaying(false); goToFrame(Number(event.target.value)); }} className="h-1.5 w-full cursor-pointer accent-cyan-300" data-testid="carrada-frame-slider" />}
            {frameCount > 1 && <div className="flex items-center gap-2" data-testid="carrada-playback-controls">
              <Button size="sm" onClick={togglePlayback} className={playing ? "bg-amber-300 text-[#140d02] hover:bg-amber-200" : "bg-cyan-300 text-[#061018] hover:bg-cyan-200"} data-testid="carrada-play-button">{playing ? <Pause size={14} /> : <Play size={14} />} {playing ? "Pause" : "Play sequence"}</Button>
              <div className="flex rounded-md border border-slate-700 p-0.5" data-testid="carrada-fps-selector">{FPS_OPTIONS.map((option) => <button key={option} type="button" onClick={() => setFps(option)} className={`rounded px-2 py-1 font-mono text-[10px] transition-colors ${fps === option ? "bg-slate-700 text-cyan-200" : "text-slate-500 hover:text-slate-300"}`} data-testid={`carrada-fps-${option}`}>{option} fps</button>)}</div>
            </div>}
            <div className="flex max-h-40 flex-wrap gap-1.5 overflow-y-auto" data-testid="carrada-frame-chips">{sequence.frames.map((item, index) => <button key={item.frame} type="button" onClick={() => goToFrame(index)} className={`rounded px-2 py-1 font-mono text-[10px] transition-colors ${index === frameIndex ? "bg-cyan-300 text-[#061018]" : item.instance_count ? "bg-slate-800 text-emerald-300 hover:bg-slate-700" : "bg-slate-900 text-slate-500 hover:bg-slate-800"}`} data-testid={`carrada-frame-chip-${item.frame}`}>{item.frame}</button>)}</div>
          </div>}
          {!dataset && !datasetQuery.isLoading && <div className="rounded-lg border border-dashed border-slate-700 bg-[#08111e] p-4 text-center text-xs text-slate-600" data-testid="carrada-empty-state">No archive indexed yet.</div>}
        </CardContent>
      </Card>

      <Card className="border-slate-800 bg-[#0d131f] lg:col-span-8" data-testid="carrada-frame-card">
        <CardHeader className="flex-row flex-wrap items-center justify-between gap-3 px-5 py-4">
          <div><CardTitle className="text-sm text-slate-100" data-testid="carrada-frame-title">{frame ? `${frame.sequence} · frame ${frame.frame}` : "Frame preview"}</CardTitle><p className="mt-1 text-xs text-slate-500" data-testid="carrada-frame-meta">{frame ? `source ${frame.source_shape.join(" × ")} · ${frame.normalization} · mask ${(frame.mask_coverage * 100).toFixed(2)}%` : "Select a frame to load its Range–Angle matrix"}</p></div>
          <div className="flex items-center gap-3">
            <label className="flex items-center gap-2 text-[10px] font-mono uppercase tracking-widest text-slate-500">thr<input type="range" min={0.05} max={0.95} step={0.05} value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} className="h-1.5 w-24 cursor-pointer accent-cyan-300" data-testid="carrada-threshold-slider" /><span className="w-8 text-cyan-300" data-testid="carrada-threshold-value">{threshold.toFixed(2)}</span></label>
            <Button onClick={() => inferenceMutation.mutate()} disabled={!frame || inferenceMutation.isPending} className="bg-cyan-300 text-[#061018] hover:bg-cyan-200" data-testid="carrada-run-inference-button">{inferenceMutation.isPending ? <LoaderCircle size={15} className="animate-spin" /> : <ScanLine size={15} />} {inferenceMutation.isPending ? "Running…" : checkpointId ? "Run U-Net" : "Run fallback"}</Button>
          </div>
        </CardHeader>
        <CardContent className="px-5 pb-5">
          {frameQuery.isFetching && !frame ? <div className="flex aspect-[2/1] items-center justify-center rounded-xl border border-slate-800 bg-[#08111e] text-xs text-slate-500" data-testid="carrada-frame-loading"><LoaderCircle size={16} className="mr-2 animate-spin" /> Loading frame…</div>
            : frame ? <div className="grid gap-4 md:grid-cols-2" data-testid="carrada-frame-preview">
              <div className="flex flex-wrap items-center gap-2 md:col-span-2" data-testid="carrada-overlay-toggles">
                <span className="text-[10px] font-mono uppercase tracking-widest text-slate-500">Overlays</span>
                {(Object.keys(OVERLAY_LABELS) as OverlayKey[]).map((key) => <button key={key} type="button" onClick={() => setOverlays((current) => ({ ...current, [key]: !current[key] }))} className={`rounded-md border px-2.5 py-1 text-[10px] font-mono uppercase tracking-wider transition-colors ${overlays[key] ? key === "prediction" ? "border-emerald-400/40 bg-emerald-400/10 text-emerald-200" : key === "sparse" ? "border-yellow-300/40 bg-yellow-300/10 text-yellow-200" : key === "boxes" ? "border-cyan-400/40 bg-cyan-400/10 text-cyan-200" : "border-violet-400/40 bg-violet-400/10 text-violet-200" : "border-slate-700 text-slate-500"}`} data-testid={`carrada-overlay-${key}-toggle`} aria-pressed={overlays[key]}>{OVERLAY_LABELS[key]}</button>)}
                {overlays.prediction && !predictionMask && <span className="text-[10px] text-slate-600" data-testid="carrada-prediction-overlay-hint">{batchMutation.isPending ? "computing predictions…" : "run batch evaluation or Play to see predictions"}</span>}
                {frameEval?.iou !== undefined && frameEval?.iou !== null && <span className="font-mono text-[10px] text-emerald-300" data-testid="carrada-frame-eval-iou">frame IoU {frameEval.iou.toFixed(3)}</span>}
              </div>
              <div><div className="mb-2 text-[10px] font-mono uppercase tracking-widest text-slate-500">Range–Angle matrix + overlays</div><RadarCanvas matrix={frame.range_angle} mode="spectrum" square labels={BIN_LABELS} footer="normalized power" overlays={spectrumOverlays} points={overlays.sparse ? sparsePoints : []} binBoxes={overlays.boxes ? instanceBoxes : []} showBoxes={overlays.boxes} sourceShape={frame.source_shape} boxColor="#00f0ff" testId="carrada-frame-spectrum-plot" /></div>
              <div><div className="mb-2 text-[10px] font-mono uppercase tracking-widest text-slate-500">Dense annotation mask</div><RadarCanvas matrix={frame.mask} mode="truth" square labels={BIN_LABELS} footer={`${frame.instances.length} instance(s)`} showBoxes={false} testId="carrada-frame-mask-plot" /></div>
              {frame.instances.length > 0 && <div className="flex flex-wrap gap-2 md:col-span-2" data-testid="carrada-instance-list">{frame.instances.map((item) => <Badge key={item.instance_id} variant="outline" className="border-violet-400/30 font-mono text-[10px] text-violet-200" data-testid={`carrada-instance-${item.instance_id}`}>#{item.instance_id}{item.label ? ` · ${item.label}` : ""} · {item.dense_points} dense / {item.sparse_points} sparse</Badge>)}</div>}
            </div>
            : <div className="flex aspect-[2/1] items-center justify-center rounded-xl border border-dashed border-slate-700 bg-[#08111e] text-xs text-slate-600" data-testid="carrada-frame-empty">{frameQuery.isError ? errorText(frameQuery.error, "Could not load this frame") : "Upload an archive to browse frames"}</div>}
        </CardContent>
      </Card>
    </div>

    {result && <InferenceResultView result={result} testPrefix="carrada" />}

    <BatchEvalPanel result={batchResult} running={batchMutation.isPending} canRun={Boolean(dataset?.has_annotations)} currentSequence={sequence?.name ?? null} currentFrame={frame?.frame ?? null} onRunSequence={() => sequence && batchMutation.mutate(sequence.name)} onRunAll={() => batchMutation.mutate(null)} onPickFrame={pickFrame} />
    <ExperimentLog />
  </section>;
}
