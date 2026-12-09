import { useMutation } from "@tanstack/react-query";
import { ArrowUpRight, BookOpen, CheckCircle2, Download, NotebookPen } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { apiGet } from "@/lib/api";

interface ColabExport { filename: string; content: string }

// Each stage of the abstract mapped to where it actually runs.
const PIPELINE: { stage: string; where: string; code: string }[] = [
  { stage: "Radar data preprocessing", where: "Min-max normalization, NaN cleanup, padding to a multiple of 8, block downsampling for display", code: "routers/carrada.py · _clean_2d, _normalize · notebook §1 normalize()" },
  { stage: "Ground-truth annotation extraction", where: "annotations_frame_oriented.json → range_angle dense/sparse/box → dense mask (distance < 3 bins)", code: "routers/carrada.py · _instances_mask · notebook §1 dense_mask()" },
  { stage: "Model training", where: "U-Net trained in Google Colab with PyTorch, split by sequence, BCE + Dice loss", code: "lib/radar_unet.py · dice_bce_loss · notebook §2 train()" },
  { stage: "Vehicle-region segmentation", where: "Checkpoint forward pass → sigmoid → threshold → binary vehicle mask", code: "routers/carrada.py · _predict, _segment · notebook §3 segment()" },
  { stage: "Evaluation: precision, recall, F1, IoU", where: "Per frame, averaged per sequence and overall (batch evaluation, Metrics tab)", code: "routers/carrada.py · _metrics, _mean_scores · notebook §3 evaluate()" },
  { stage: "Localization", where: "8-connected components → centroid range/angle bins, ≈ metres and degrees", code: "routers/carrada.py · _components · notebook §4 localize()" },
];

function download({ filename, content }: ColabExport, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

export default function DocsView() {
  const scriptMutation = useMutation({ mutationFn: () => apiGet<ColabExport>("/radar/export-colab"), onSuccess: (data) => { download(data, "text/x-python"); toast.success("Training script downloaded"); } });
  const notebookMutation = useMutation({ mutationFn: () => apiGet<ColabExport>("/radar/export-notebook"), onSuccess: (data) => { download(data, "application/x-ipynb+json"); toast.success("Colab notebook downloaded", { description: "Open it at colab.research.google.com → Upload" }); } });

  return <section className="space-y-6" data-testid="research-doc-container">
    <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
      <div>
        <div className="mb-2 text-[10px] font-mono uppercase tracking-[0.22em] text-cyan-300">Reproduction notes</div>
        <h2 className="font-heading text-2xl font-bold text-slate-100" data-testid="documentation-title">Colab & documentation</h2>
        <p className="mt-2 max-w-2xl text-sm leading-relaxed text-slate-400" data-testid="documentation-intro">Implemented in Python with PyTorch; training runs in Google Colab. The notebook contains the exact RadarUNet the app loads, so a checkpoint trained there drops straight into the CARRADA browser.</p>
      </div>
      <div className="flex flex-wrap gap-2">
        <Button onClick={() => notebookMutation.mutate()} disabled={notebookMutation.isPending} className="bg-cyan-300 text-[#061018] hover:bg-cyan-200" data-testid="download-notebook-button"><NotebookPen size={15} /> {notebookMutation.isPending ? "Preparing…" : "Colab notebook (.ipynb)"}</Button>
        <Button variant="outline" onClick={() => scriptMutation.mutate()} disabled={scriptMutation.isPending} className="border-cyan-400/25 bg-cyan-400/5 text-cyan-200 hover:bg-cyan-400/10" data-testid="download-script-button"><Download size={15} /> {scriptMutation.isPending ? "Preparing…" : "Python script (.py)"}</Button>
      </div>
    </div>

    <Card className="border-emerald-400/20 bg-[#0d131f]" data-testid="pipeline-coverage-card">
      <CardHeader className="px-5 py-4"><CardTitle className="flex items-center gap-2 text-sm text-slate-100"><CheckCircle2 size={15} className="text-emerald-300" /> Pipeline coverage</CardTitle><p className="text-xs text-slate-500">Every stage of the system, and where it lives in this project</p></CardHeader>
      <CardContent className="p-0"><div className="divide-y divide-slate-800/80">{PIPELINE.map((item, index) => <div key={item.stage} className="grid gap-1 px-5 py-3 md:grid-cols-[240px_1fr_300px] md:items-center" data-testid={`pipeline-stage-${index}`}>
        <span className="flex items-center gap-2 text-xs font-medium text-slate-200"><span className="font-mono text-emerald-300">{String(index + 1).padStart(2, "0")}</span>{item.stage}</span>
        <span className="text-xs text-slate-400">{item.where}</span>
        <span className="font-mono text-[10px] text-slate-500">{item.code}</span>
      </div>)}</div></CardContent>
    </Card>

    <div className="grid gap-6 lg:grid-cols-2">
      <Card className="border-slate-800 bg-[#0d131f]" data-testid="carrada-documentation-card"><CardHeader className="px-5 py-4"><CardTitle className="flex items-center gap-2 text-sm text-slate-100"><BookOpen size={15} className="text-cyan-300" /> What this project shows</CardTitle></CardHeader><CardContent className="space-y-4 px-5 pb-5 text-sm leading-relaxed text-slate-400">
        <p><strong className="text-slate-200">FMCW radar</strong> measures distance and relative velocity from the frequency difference between transmitted chirps and their echoes; an angle FFT across the virtual antenna array adds azimuth.</p>
        <p><strong className="text-slate-200">Range–Angle maps</strong> turn those returns into an image-like 256 × 256 tensor. Cars appear as bright, structured regions; clutter, multipath and noise create ambiguous background returns.</p>
        <p><strong className="text-slate-200">CARRADA</strong> provides these representations with semantic annotations. The Lab tab uses synthetic scenes; the CARRADA browser works on the real folder layout.</p>
      </CardContent></Card>
      <Card className="border-slate-800 bg-[#0d131f]" data-testid="pipeline-documentation-card"><CardHeader className="px-5 py-4"><CardTitle className="flex items-center gap-2 text-sm text-slate-100"><ArrowUpRight size={15} className="text-emerald-300" /> Reproduce in Colab</CardTitle></CardHeader><CardContent className="space-y-3 px-5 pb-5">
        {["Open the .ipynb at colab.research.google.com (Upload) and pick a GPU runtime", "Upload a zip of an extracted CARRADA subset, or mount Drive at /content/Carrada", "Run all cells: preprocessing → masks → BCE + Dice training → evaluation → localization", "Read precision / recall / F1 / IoU on held-out sequences, saved to *_metrics.json", "Upload radar_unet_carrada.pt in the CARRADA browser and run Batch evaluation"].map((step, index) => <div key={step} className="flex gap-3 text-xs text-slate-400" data-testid={`documentation-step-${index}`}><span className="font-mono text-emerald-300">{String(index + 1).padStart(2, "0")}</span><span>{step}</span></div>)}
      </CardContent></Card>
    </div>

    <Card className="border-cyan-400/15 bg-[#0d131f]" data-testid="colab-code-card"><CardHeader className="px-5 py-4"><CardTitle className="text-sm text-slate-100">Core of the training loop</CardTitle></CardHeader><CardContent className="px-5 pb-5"><pre className="overflow-x-auto rounded-lg border border-slate-800 bg-[#08111e] p-4 text-xs leading-relaxed text-cyan-100" data-testid="colab-code-preview"><code>{`image = normalize(np.load(range_angle_npy))          # preprocessing
mask = dense_mask(image.shape, frame_annotations)     # ground-truth extraction
logits = model(image_tensor)                          # RadarUNet forward pass
loss = dice_bce_loss(logits, mask_tensor)             # BCE + Dice for class imbalance
loss.backward(); optimizer.step()

prediction = torch.sigmoid(logits) > 0.5              # vehicle-region segmentation
scores = frame_scores(prediction, truth)              # precision, recall, F1, IoU
vehicles = localize(prediction)                       # connected-component localization`}</code></pre></CardContent></Card>
  </section>;
}
