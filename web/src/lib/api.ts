const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export type Site = {
  rank: number;
  tx_id: number;
  score: number;
  x: number;
  y: number;
  site_label: string;
};

export type PlanResult = {
  map_id: number;
  score_mode: string;
  pred_thr: number | null;
  num_tx: number;
  top_k: number;
  best_tx_id: number;
  ranking: Omit<Site, "site_label">[];
  sites: Site[];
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

export type TrainingMetrics = {
  best_val_l1: number;
  best_epoch: number | null;
  epochs_ran: number;
  train_l1: number[];
  val_l1: number[];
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
  return handle<{ ready: boolean; explain?: { openai_key_set: boolean } }>(res);
}

export async function getMaps() {
  const res = await fetch(apiUrl("/maps"), { cache: "no-store" });
  return handle<{ count: number; map_ids: number[] }>(res);
}

export async function postPlan(body: {
  map_id: number;
  top_k?: number;
  score_mode?: string;
}) {
  const res = await fetch(apiUrl("/plan"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ top_k: 3, score_mode: "continuous", ...body }),
  });
  return handle<PlanResult>(res);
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

export function coverageUrl(mapId: number, txId: number, scoreMode = "continuous") {
  return apiUrl(
    `/coverage?map_id=${mapId}&tx_id=${txId}&score_mode=${encodeURIComponent(scoreMode)}`
  );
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
