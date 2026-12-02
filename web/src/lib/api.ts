const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export type Site = {
  rank: number;
  tx_id: number;
  score: number;
  x: number;
  y: number;
  site_label: string;
  coverage_after_pct?: number;
};

export type AltPlan = {
  plan_id: number;
  label: string;
  tx_ids: number[];
  towers_used: number;
  coverage_pct: number;
  coverage_curve: number[];
  sites: Site[];
};

export type PlanResult = {
  map_id: number;
  plan_mode?: "single" | "multi";
  score_mode: string;
  pred_thr: number | null;
  cover_thr?: number;
  num_tx: number;
  top_k: number;
  max_towers?: number;
  coverage_target?: number;
  coverage_pct?: number;
  coverage_curve?: number[];
  coverage_note?: string;
  towers_used?: number;
  best_tx_id: number;
  selected_tx_ids?: number[];
  ranking: Omit<Site, "site_label">[];
  sites: Site[];
  alternatives?: Site[];
  alternative_plans?: AltPlan[];
  active_plan_id?: number;
  baselines: Record<
    string,
    { name: string; tx_id: number; score: number; x: number; y: number; vs_best_pct: number }
  >;
  gt: {
    oracle_tx_id: number;
    oracle_gt_pct: number;
    recommended_gt_pct: number;
    pct_of_oracle: number;
  } | null;
  headline: string;
};

function normalizePlan(raw: PlanResult): PlanResult {
  const sites = raw.sites ?? [];
  const selected =
    raw.selected_tx_ids ??
    (raw.best_tx_id != null ? [raw.best_tx_id] : sites.map((s) => s.tx_id));
  return {
    ...raw,
    plan_mode: raw.plan_mode ?? (selected.length > 1 ? "multi" : "single"),
    max_towers: raw.max_towers ?? selected.length ?? 1,
    coverage_target: raw.coverage_target ?? 70,
    coverage_pct: raw.coverage_pct ?? 0,
    coverage_curve: raw.coverage_curve ?? [],
    towers_used: raw.towers_used ?? selected.length,
    selected_tx_ids: selected,
    alternatives: raw.alternatives ?? [],
    alternative_plans: raw.alternative_plans ?? [],
    active_plan_id: raw.active_plan_id ?? 0,
    coverage_note: raw.coverage_note ?? "",
  };
}

export type TrainingMetrics = {
  best_val_l1: number | null;
  best_epoch: number | null;
  epochs_ran: number;
  train_l1: number[];
  val_l1: number[];
  rank_top5_hit?: number[];
  rank_mean_pct_opt?: number[];
  best_rank_top5?: number | null;
  best_rank_pct_opt?: number | null;
  stop_metric?: string | null;
  test_summary?: {
    n_maps?: number;
    mean_gt_rank?: number;
    mean_pct_opt?: number;
    top5_hit?: number;
  };
  checkpoint?: string;
  run_dir?: string;
  config: Record<string, unknown>;
  note: string;
};

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || res.statusText);
  }
  return res.json() as Promise<T>;
}

export function apiUrl(path: string) {
  return `${API_URL}${path}`;
}

export async function getHealth() {
  const res = await fetch(apiUrl("/health"), { cache: "no-store" });
  return handle<{ ready: boolean; checkpoint?: string; explain?: { openai_key_set: boolean } }>(
    res
  );
}

export async function getMaps() {
  const res = await fetch(apiUrl("/maps"), { cache: "no-store" });
  return handle<{ count: number; map_ids: number[] }>(res);
}

export async function postPlan(body: {
  map_id: number;
  top_k?: number;
  max_towers?: number;
  coverage_target?: number;
  score_mode?: string;
}) {
  const res = await fetch(apiUrl("/plan"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      top_k: 5,
      max_towers: 1,
      coverage_target: 70,
      score_mode: "continuous",
      ...body,
    }),
  });
  const raw = await handle<PlanResult>(res);
  return normalizePlan(raw);
}

export function buildingsUrl(
  mapId: number,
  markers?: { x: number; y: number; label: string }[]
) {
  const qs = new URLSearchParams();
  for (const m of markers || []) {
    qs.append("mark_x", String(m.x));
    qs.append("mark_y", String(m.y));
    qs.append("mark_label", m.label);
  }
  const q = qs.toString();
  return apiUrl(`/maps/${mapId}/buildings${q ? `?${q}` : ""}`);
}

export function coverageUrl(
  mapId: number,
  txIds: number | number[],
  scoreMode = "continuous"
) {
  const ids = Array.isArray(txIds) ? txIds : [txIds];
  const qs = new URLSearchParams();
  qs.set("map_id", String(mapId));
  qs.set("score_mode", scoreMode);
  for (const id of ids) {
    qs.append("tx_ids", String(id));
  }
  return apiUrl(`/coverage?${qs.toString()}`);
}

export async function getTrainingMetrics() {
  const res = await fetch(apiUrl("/metrics/training"), { cache: "no-store" });
  return handle<TrainingMetrics>(res);
}

export async function postChat(body: {
  message: string;
  plan: PlanResult;
  selected_tx_id?: number;
  selected_site_label?: string;
  history?: { role: string; content: string }[];
  mode?: string;
}) {
  const res = await fetch(apiUrl("/chat"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      include_coverage_image: true,
      score_mode: "continuous",
      mode: "auto",
      ...body,
    }),
  });
  return handle<{ reply: string; model: string; scoped: boolean }>(res);
}

/** Client-side cleanup if the model still returns **bold**. */
export function cleanChatText(text: string) {
  return text
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/(?<!\*)\*([^*]+)\*(?!\*)/g, "$1")
    .replace(/\*\*/g, "");
}
