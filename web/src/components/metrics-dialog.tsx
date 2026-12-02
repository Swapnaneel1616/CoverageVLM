"use client";

import { useEffect, useState } from "react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { getTrainingMetrics, type TrainingMetrics } from "@/lib/api";

function LossChart({ train, val }: { train: number[]; val: number[] }) {
  const n = Math.max(train.length, val.length, 1);
  const all = [...train, ...val];
  const min = Math.min(...all);
  const max = Math.max(...all);
  const w = 520;
  const h = 180;
  const pad = 16;
  const scaleX = (i: number) => pad + (i / Math.max(n - 1, 1)) * (w - pad * 2);
  const scaleY = (v: number) =>
    h - pad - ((v - min) / Math.max(max - min, 1e-6)) * (h - pad * 2);

  const line = (arr: number[]) =>
    arr
      .map((v, i) => `${i === 0 ? "M" : "L"} ${scaleX(i).toFixed(1)} ${scaleY(v).toFixed(1)}`)
      .join(" ");

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full border border-neutral-800 bg-black">
      <path d={line(train)} fill="none" stroke="white" strokeWidth="2" opacity="0.9" />
      <path d={line(val)} fill="none" stroke="white" strokeWidth="2" strokeDasharray="5 4" opacity="0.55" />
      <text x={pad} y={14} fill="white" fontSize="11">
        solid = train L1 · dashed = val L1
      </text>
    </svg>
  );
}

function fmt(n: number | null | undefined, digits = 1) {
  if (n == null || Number.isNaN(n)) return "—";
  return n.toFixed(digits);
}

export function MetricsDialog() {
  const [open, setOpen] = useState(false);
  const [data, setData] = useState<TrainingMetrics | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!open) return;
    setLoading(true);
    setError(null);
    getTrainingMetrics()
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setLoading(false));
  }, [open]);

  const test = data?.test_summary;

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger className="inline-flex h-8 items-center border border-neutral-700 bg-transparent px-3 text-sm text-white transition hover:bg-white hover:text-black">
        View training metrics
      </DialogTrigger>
      <DialogContent className="max-h-[85vh] overflow-y-auto border-neutral-800 bg-neutral-950 text-white sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle className="font-[family-name:var(--font-display)] text-xl">
            Model training metrics
          </DialogTitle>
          <DialogDescription className="text-neutral-400">
            Ranking-aware Coverage UNet (presentation checkpoint). Placement metrics matter
            more than raw L1.
          </DialogDescription>
        </DialogHeader>
        {loading && <p className="text-sm text-neutral-400">Loading…</p>}
        {error && <p className="text-sm text-red-400">{error}</p>}
        {data && (
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
              <div className="border border-neutral-800 p-3">
                <div className="text-neutral-400">Test % of oracle</div>
                <div className="text-lg font-semibold">{fmt(test?.mean_pct_opt)}%</div>
              </div>
              <div className="border border-neutral-800 p-3">
                <div className="text-neutral-400">Test top-5 hit</div>
                <div className="text-lg font-semibold">{fmt(test?.top5_hit)}%</div>
              </div>
              <div className="border border-neutral-800 p-3">
                <div className="text-neutral-400">Test mean rank</div>
                <div className="text-lg font-semibold">{fmt(test?.mean_gt_rank)}</div>
              </div>
              <div className="border border-neutral-800 p-3">
                <div className="text-neutral-400">Stop metric</div>
                <div className="text-lg font-semibold">{data.stop_metric ?? "—"}</div>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-3 text-sm">
              <div className="border border-neutral-800 p-3">
                <div className="text-neutral-400">Best val L1</div>
                <div className="text-lg font-semibold">
                  {data.best_val_l1 != null ? data.best_val_l1.toFixed(4) : "—"}
                </div>
              </div>
              <div className="border border-neutral-800 p-3">
                <div className="text-neutral-400">Best epoch</div>
                <div className="text-lg font-semibold">{data.best_epoch ?? "—"}</div>
              </div>
              <div className="border border-neutral-800 p-3">
                <div className="text-neutral-400">Epochs logged</div>
                <div className="text-lg font-semibold">{data.epochs_ran}</div>
              </div>
            </div>

            {(data.train_l1?.length ?? 0) > 1 && (
              <LossChart train={data.train_l1} val={data.val_l1} />
            )}
            <p className="text-xs text-neutral-400">{data.note}</p>
            {data.checkpoint && (
              <p className="truncate text-xs text-neutral-500">ckpt: {data.checkpoint}</p>
            )}
            <pre className="overflow-x-auto border border-neutral-800 bg-black p-3 text-xs text-neutral-300">
              {JSON.stringify(data.config, null, 2)}
            </pre>
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}
