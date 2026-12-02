"use client";

import { Suspense, useEffect, useMemo, useState } from "react";
import { useSearchParams } from "next/navigation";
import { SiteHeader } from "@/components/site-header";
import { MetricsDialog } from "@/components/metrics-dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
  buildingsUrl,
  cleanChatText,
  coverageUrl,
  postChat,
  postPlan,
  type AltPlan,
  type PlanResult,
} from "@/lib/api";

const DEMO_MAPS = [0, 1, 10, 20, 23, 42, 100];
const CHAT_PROMPTS = [
  "Where are the weakest coverage zones for this plan?",
  "Why were these towers chosen?",
  "Would adding another tower help much?",
];

type ChatTurn = { role: "user" | "assistant"; content: string };

function NumberStepper({
  label,
  value,
  onChange,
  min,
  max,
  hint,
  error,
}: {
  label: string;
  value: string;
  onChange: (next: string) => void;
  min: number;
  max: number;
  hint?: string;
  error?: string | null;
}) {
  const n = value.trim() === "" ? null : Number(value);
  function bump(delta: number) {
    const base = n == null || Number.isNaN(n) ? min : n;
    const next = Math.min(max, Math.max(min, base + delta));
    onChange(String(next));
  }
  return (
    <div>
      <Label className="text-white/70">{label}</Label>
      <div className="mt-1 flex items-center gap-2">
        <button
          type="button"
          aria-label="Decrease"
          onClick={() => bump(-1)}
          className="h-9 w-9 border border-white/25 text-lg text-white/80 hover:border-white/60"
        >
          −
        </button>
        <Input
          type="text"
          inputMode="numeric"
          value={value}
          onChange={(e) => {
            const v = e.target.value;
            if (v === "" || /^\d+$/.test(v)) onChange(v);
          }}
          className="rounded-none border-white/20 bg-black text-center"
        />
        <button
          type="button"
          aria-label="Increase"
          onClick={() => bump(1)}
          className="h-9 w-9 border border-white/25 text-lg text-white/80 hover:border-white/60"
        >
          +
        </button>
      </div>
      {error ? (
        <p className="mt-1 text-[11px] text-red-400">{error}</p>
      ) : hint ? (
        <p className="mt-1 text-[11px] text-white/40">{hint}</p>
      ) : null}
    </div>
  );
}

function PredictPageInner() {
  const search = useSearchParams();
  const [mapId, setMapId] = useState(0);
  const [customMap, setCustomMap] = useState("");
  const [maxTowersStr, setMaxTowersStr] = useState("1");
  const [coverageTargetStr, setCoverageTargetStr] = useState("70");
  const [topKStr, setTopKStr] = useState("5");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [plan, setPlan] = useState<PlanResult | null>(null);
  const [activePlanId, setActivePlanId] = useState(0);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [showCoverage, setShowCoverage] = useState(false);
  const [showCombined, setShowCombined] = useState(true);
  const [chat, setChat] = useState<ChatTurn[]>([]);
  const [draft, setDraft] = useState("");
  const [chatLoading, setChatLoading] = useState(false);

  useEffect(() => {
    const q = search.get("map");
    if (q != null && q !== "" && !Number.isNaN(Number(q))) {
      setMapId(Number(q));
      setCustomMap("");
    }
  }, [search]);

  const activeMapId = customMap.trim() === "" ? mapId : Number(customMap);
  const maxTowersNum = maxTowersStr.trim() === "" ? null : Number(maxTowersStr);
  const coverageTargetNum =
    coverageTargetStr.trim() === "" ? null : Number(coverageTargetStr);
  const topKNum = topKStr.trim() === "" ? null : Number(topKStr);

  const maxTowersError =
    maxTowersStr.trim() === "" || maxTowersNum == null || Number.isNaN(maxTowersNum)
      ? "Enter at least 1 tower"
      : maxTowersNum < 1
        ? "Put at least 1 tower"
        : maxTowersNum > 10
          ? "Max 10 towers for this demo"
          : null;

  const canRun =
    !loading &&
    !Number.isNaN(activeMapId) &&
    maxTowersError == null &&
    coverageTargetNum != null &&
    !Number.isNaN(coverageTargetNum) &&
    topKNum != null &&
    !Number.isNaN(topKNum) &&
    topKNum >= 1;

  const altPlans: AltPlan[] = plan?.alternative_plans ?? [];
  const activeAlt =
    altPlans.find((p) => p.plan_id === activePlanId) ?? altPlans[0] ?? null;
  const displaySites = activeAlt?.sites ?? plan?.sites ?? [];
  const displayTxIds =
    activeAlt?.tx_ids ??
    plan?.selected_tx_ids ??
    displaySites.map((s) => s.tx_id);
  const displayCoverage = activeAlt?.coverage_pct ?? plan?.coverage_pct ?? 0;
  const site = displaySites[selectedIdx] ?? displaySites[0];
  const isMulti = (plan?.plan_mode ?? "single") === "multi";
  const step = !plan ? 1 : showCoverage || chat.length > 0 ? 3 : 2;

  function clearPlan() {
    setPlan(null);
    setActivePlanId(0);
    setSelectedIdx(0);
    setShowCoverage(false);
    setChat([]);
  }

  const markedUrl = useMemo(() => {
    if (!plan) return buildingsUrl(activeMapId);
    return buildingsUrl(
      plan.map_id,
      displaySites.map((s) => ({ x: s.x, y: s.y, label: String(s.rank) }))
    );
  }, [plan, activeMapId, displaySites]);

  const coverageSrc = useMemo(() => {
    if (!plan) return "";
    if (isMulti && showCombined) {
      return coverageUrl(plan.map_id, displayTxIds);
    }
    if (!site) return "";
    return coverageUrl(plan.map_id, site.tx_id);
  }, [plan, site, isMulti, showCombined, displayTxIds]);

  async function runPlan() {
    if (!canRun || maxTowersNum == null || coverageTargetNum == null || topKNum == null) {
      return;
    }
    setLoading(true);
    setError(null);
    setShowCoverage(false);
    setChat([]);
    try {
      const result = await postPlan({
        map_id: activeMapId,
        top_k: Math.min(5, Math.max(1, topKNum)),
        max_towers: Math.min(10, Math.max(1, maxTowersNum)),
        coverage_target: Math.min(100, Math.max(1, coverageTargetNum)),
        score_mode: "continuous",
      });
      setPlan(result);
      setActivePlanId(0);
      setSelectedIdx(0);
      setShowCoverage(true);
      setShowCombined(result.plan_mode === "multi");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setPlan(null);
    } finally {
      setLoading(false);
    }
  }

  function selectAltPlan(p: AltPlan) {
    setActivePlanId(p.plan_id);
    setSelectedIdx(0);
    setShowCoverage(true);
    setShowCombined(true);
    setChat([]);
  }

  async function sendChat(messageOverride?: string) {
    if (!plan || !site) return;
    const message = (messageOverride ?? draft).trim();
    if (!message) return;
    setDraft("");
    const nextHistory = [...chat, { role: "user" as const, content: message }];
    setChat(nextHistory);
    setChatLoading(true);
    try {
      const planForChat: PlanResult = {
        ...plan,
        sites: displaySites,
        selected_tx_ids: displayTxIds,
        coverage_pct: displayCoverage,
        towers_used: displayTxIds.length,
        active_plan_id: activePlanId,
        headline:
          activeAlt != null
            ? `${activeAlt.label}: ${activeAlt.towers_used} tower(s), ~${activeAlt.coverage_pct.toFixed(0)}% covered`
            : plan.headline,
      };
      const res = await postChat({
        message,
        plan: planForChat,
        selected_tx_id: site.tx_id,
        selected_site_label: site.site_label,
        history: nextHistory.slice(0, -1),
        mode: "auto",
      });
      setChat((h) => [
        ...h,
        { role: "assistant", content: cleanChatText(res.reply) },
      ]);
    } catch (e) {
      setChat((h) => [
        ...h,
        {
          role: "assistant",
          content: `Error: ${e instanceof Error ? e.message : String(e)}`,
        },
      ]);
    } finally {
      setChatLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-black text-white">
      <SiteHeader />
      <main className="mx-auto max-w-6xl px-6 py-10">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="font-[family-name:var(--font-display)] text-3xl font-bold tracking-tight sm:text-4xl">
              Predict Coverage
            </h1>
            <p className="mt-2 max-w-2xl text-white/55">
              Set a tower budget, compare plan options, preview coverage, then ask about this plan.
            </p>
          </div>
          <ol className="flex flex-wrap gap-2 text-xs uppercase tracking-wider text-white/40">
            {[
              { n: 1, label: "Map" },
              { n: 2, label: "Plan" },
              { n: 3, label: "Explain" },
            ].map((s) => (
              <li
                key={s.n}
                className={`border px-3 py-1 ${
                  step === s.n
                    ? "border-white text-white"
                    : step > s.n
                      ? "border-white/40 text-white/70"
                      : "border-white/15"
                }`}
              >
                {s.n}. {s.label}
              </li>
            ))}
          </ol>
        </div>

        <div className="grid gap-8 lg:grid-cols-[320px_1fr]">
          <aside className="space-y-5 border border-white/15 p-5">
            <div>
              <Label className="text-white/70">1 · Select your map</Label>
              <div className="mt-2 grid grid-cols-4 gap-2">
                {DEMO_MAPS.map((id) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => {
                      setMapId(id);
                      setCustomMap("");
                      clearPlan();
                    }}
                    className={`border px-2 py-2 text-sm ${
                      activeMapId === id && customMap === ""
                        ? "border-white bg-white text-black"
                        : "border-white/20 text-white/70 hover:border-white/50"
                    }`}
                  >
                    {id}
                  </button>
                ))}
              </div>
              <div className="mt-3">
                <Label htmlFor="custom-map" className="text-white/50">
                  Or map number
                </Label>
                <Input
                  id="custom-map"
                  className="mt-1 rounded-none border-white/20 bg-black"
                  placeholder="e.g. 55"
                  value={customMap}
                  onChange={(e) => {
                    setCustomMap(e.target.value);
                    clearPlan();
                  }}
                />
              </div>
            </div>

            <NumberStepper
              label="Max towers (budget)"
              value={maxTowersStr}
              onChange={(v) => {
                setMaxTowersStr(v);
                clearPlan();
              }}
              min={1}
              max={10}
              error={maxTowersError}
              hint="1 = single site + top options. Higher = multi-tower plans (stops early when covered)."
            />

            {(maxTowersNum == null || maxTowersNum > 1) && (
              <NumberStepper
                label="Coverage target (%)"
                value={coverageTargetStr}
                onChange={(v) => {
                  setCoverageTargetStr(v);
                  clearPlan();
                }}
                min={1}
                max={100}
                hint="Stop early when free-space coverage hits this target."
              />
            )}

            <NumberStepper
              label={
                maxTowersNum === 1 ? "Top sites / options" : "Plan options to show"
              }
              value={topKStr}
              onChange={(v) => {
                setTopKStr(v);
                clearPlan();
              }}
              min={1}
              max={5}
              hint="How many alternative plans (or single sites) to list."
            />

            <Button
              onClick={runPlan}
              disabled={!canRun}
              className="w-full rounded-none bg-white text-black hover:bg-white/90 disabled:opacity-40"
            >
              {loading
                ? maxTowersNum != null && maxTowersNum > 1
                  ? "Planning towers…"
                  : "Finding sites…"
                : maxTowersNum != null && maxTowersNum > 1
                  ? "Plan multi-tower coverage"
                  : "Find best tower sites"}
            </Button>

            <Separator className="bg-white/15" />

            {!plan && (
              <div className="border border-white/10 p-2">
                <p className="mb-2 text-xs text-white/45">Map preview</p>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={buildingsUrl(Number.isNaN(activeMapId) ? 0 : activeMapId)}
                  alt="Map preview"
                  className="w-full"
                />
              </div>
            )}
          </aside>

          <section className="space-y-6">
            {error && (
              <div className="border border-red-500/40 bg-red-500/10 p-4 text-sm text-red-200">
                {error}
                <div className="mt-1 text-red-200/70">
                  Restart API from project root:{" "}
                  <code className="text-red-100">
                    cd D:\Semester3\LLVM\Assignments\SemesterProject && py -m uvicorn
                    api.main:app --port 8000
                  </code>
                </div>
              </div>
            )}

            {!plan && !error && (
              <div className="border border-dashed border-white/20 p-10 text-center text-white/45">
                <p className="font-[family-name:var(--font-display)] text-lg text-white/70">
                  Ready when you are
                </p>
                <p className="mt-2">
                  Choose a map and tower budget, then run the planner.
                </p>
              </div>
            )}

            {plan && site && (
              <>
                <div className="flex flex-wrap items-start justify-between gap-4">
                  <div>
                    <div className="flex flex-wrap gap-2">
                      <Badge className="rounded-none bg-white text-black">
                        Map {plan.map_id}
                      </Badge>
                      <Badge className="rounded-none border border-white/30 bg-transparent text-white">
                        {isMulti
                          ? `${displayTxIds.length} / ${plan.max_towers ?? "?"} towers`
                          : "1 tower · top options"}
                      </Badge>
                      <Badge className="rounded-none border border-white/30 bg-transparent text-white">
                        ~{Number(displayCoverage).toFixed(0)}% free-space covered
                      </Badge>
                    </div>
                    <h2 className="mt-3 font-[family-name:var(--font-display)] text-2xl font-semibold">
                      {activeAlt?.label
                        ? `${activeAlt.label} — ~${Number(displayCoverage).toFixed(0)}% covered`
                        : plan.headline}
                    </h2>
                    {plan.coverage_note && (
                      <p className="mt-2 max-w-2xl text-xs text-white/45">
                        {plan.coverage_note}
                      </p>
                    )}
                  </div>
                  <MetricsDialog />
                </div>

                {altPlans.length > 1 && (
                  <div className="space-y-2">
                    <p className="text-sm text-white/50">
                      2 · Choose a plan option (even if coverage is lower)
                    </p>
                    <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                      {altPlans.map((p) => (
                        <button
                          key={p.plan_id}
                          type="button"
                          onClick={() => selectAltPlan(p)}
                          className={`border px-3 py-3 text-left text-sm ${
                            p.plan_id === activePlanId
                              ? "border-white bg-white text-black"
                              : "border-white/20 text-white/80 hover:border-white/50"
                          }`}
                        >
                          <div className="font-medium">{p.label}</div>
                          <div className="mt-1 opacity-70">
                            {p.towers_used} tower{p.towers_used === 1 ? "" : "s"} · ~
                            {Number(p.coverage_pct).toFixed(0)}% covered
                          </div>
                          <div className="mt-1 text-[11px] opacity-60">
                            TX {p.tx_ids.join(", ")}
                          </div>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                <div className="grid gap-6 md:grid-cols-2">
                  <div>
                    <p className="mb-2 text-sm text-white/50">
                      Numbered boxes = towers in the selected plan
                    </p>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={markedUrl}
                      alt="Suggested sites"
                      className="w-full border border-white/15"
                    />
                  </div>
                  <div className="space-y-2">
                    <p className="text-sm text-white/50">
                      {isMulti ? "Towers in this plan" : "Your options"}
                    </p>
                    {displaySites.map((s, i) => (
                      <button
                        key={`${s.tx_id}-${s.rank}`}
                        type="button"
                        onClick={() => {
                          setSelectedIdx(i);
                          setShowCoverage(true);
                          setShowCombined(false);
                        }}
                        className={`flex w-full items-center justify-between border px-3 py-3 text-left text-sm ${
                          i === selectedIdx && !showCombined
                            ? "border-white bg-white text-black"
                            : "border-white/20 text-white/80 hover:border-white/50"
                        }`}
                      >
                        <span className="font-medium">{s.site_label}</span>
                        <span className="opacity-70">
                          ({s.x}, {s.y})
                          {s.coverage_after_pct != null
                            ? ` · ${Number(s.coverage_after_pct).toFixed(0)}% cumulative`
                            : ` · score ${Number(s.score ?? 0).toFixed(1)}`}
                        </span>
                      </button>
                    ))}

                    {!isMulti && (
                      <div className="mt-4 border border-white/15 p-3 text-sm">
                        <p className="mb-2 text-white/50">Why not guess?</p>
                        <ul className="space-y-1">
                          {Object.values(plan.baselines).map((b) => (
                            <li key={b.name} className="flex justify-between gap-3">
                              <span>{b.name}</span>
                              <span className="text-white/60">
                                {b.score.toFixed(1)} · {b.vs_best_pct.toFixed(0)}% of best
                              </span>
                            </li>
                          ))}
                        </ul>
                        {plan.gt && (
                          <p className="mt-3 text-xs text-white/45">
                            Ground-truth check: this pick reaches about{" "}
                            <strong className="text-white/80">
                              {plan.gt.pct_of_oracle.toFixed(0)}%
                            </strong>{" "}
                            of the best possible site on this map.
                          </p>
                        )}
                      </div>
                    )}
                  </div>
                </div>

                <div className="grid gap-6 lg:grid-cols-2">
                  <div className="border border-white/15 p-4">
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
                      <h3 className="font-[family-name:var(--font-display)] text-lg font-semibold">
                        3 ·{" "}
                        {isMulti && showCombined
                          ? "Combined coverage"
                          : `Coverage at ${site.site_label}`}
                      </h3>
                      <div className="flex gap-2">
                        {isMulti && (
                          <Button
                            size="sm"
                            className={`rounded-none ${
                              showCombined
                                ? "bg-white text-black"
                                : "border border-white/30 bg-transparent text-white"
                            }`}
                            onClick={() => {
                              setShowCombined(true);
                              setShowCoverage(true);
                            }}
                          >
                            Combined
                          </Button>
                        )}
                        <Button
                          size="sm"
                          className="rounded-none bg-white text-black hover:bg-white/90"
                          onClick={() => {
                            setShowCoverage(true);
                            if (isMulti) setShowCombined(false);
                          }}
                        >
                          {isMulti ? "This tower" : "Show coverage"}
                        </Button>
                      </div>
                    </div>
                    {showCoverage ? (
                      <>
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img src={coverageSrc} alt="Coverage" className="w-full" />
                        <p className="mt-2 text-xs text-white/45">
                          {isMulti && showCombined
                            ? "Pixel-wise max over towers in the selected plan. Red marks = placed towers. Cumulative % is not additive."
                            : "Brighter free space = stronger predicted signal. Dark blocks = buildings."}
                        </p>
                      </>
                    ) : (
                      <p className="text-sm text-white/45">
                        Show coverage to preview signal strength.
                      </p>
                    )}
                  </div>

                  <div className="flex min-h-[360px] flex-col border border-white/15 p-4">
                    <h3 className="font-[family-name:var(--font-display)] text-lg font-semibold">
                      Ask about this result
                    </h3>
                    <p className="mt-1 text-xs text-white/45">
                      Chat is locked to the current map and selected plan.
                    </p>
                    <div className="mt-3 flex flex-wrap gap-2">
                      {CHAT_PROMPTS.map((p) => (
                        <button
                          key={p}
                          type="button"
                          disabled={chatLoading}
                          onClick={() => sendChat(p)}
                          className="border border-white/20 px-2 py-1 text-left text-[11px] text-white/65 hover:border-white/50 hover:text-white"
                        >
                          {p}
                        </button>
                      ))}
                    </div>
                    <ScrollArea className="mt-3 h-52 flex-1 border border-white/10 p-3">
                      <div className="space-y-3 text-sm">
                        {chat.length === 0 && (
                          <p className="text-white/40">
                            Tap a prompt above, or type your own question.
                          </p>
                        )}
                        {chat.map((t, i) => (
                          <div
                            key={`${t.role}-${i}`}
                            className={
                              t.role === "user" ? "text-white" : "text-white/70"
                            }
                          >
                            <span className="text-[10px] uppercase tracking-wider text-white/35">
                              {t.role === "user" ? "You" : "CoverageVLM"}
                            </span>
                            <p className="mt-1 whitespace-pre-wrap">{t.content}</p>
                          </div>
                        ))}
                        {chatLoading && (
                          <p className="text-white/40">Thinking…</p>
                        )}
                      </div>
                    </ScrollArea>
                    <div className="mt-3 flex gap-2">
                      <Textarea
                        value={draft}
                        onChange={(e) => setDraft(e.target.value)}
                        placeholder="Ask about dead zones, why this plan, or a refine idea…"
                        className="min-h-16 rounded-none border-white/20 bg-black"
                      />
                    </div>
                    <Button
                      onClick={() => sendChat()}
                      disabled={chatLoading || !draft.trim()}
                      className="mt-2 rounded-none bg-white text-black hover:bg-white/90"
                    >
                      Send
                    </Button>
                  </div>
                </div>
              </>
            )}
          </section>
        </div>
      </main>
    </div>
  );
}

export default function PredictPage() {
  return (
    <Suspense
      fallback={
        <div className="flex min-h-screen items-center justify-center bg-black text-white/50">
          Loading…
        </div>
      }
    >
      <PredictPageInner />
    </Suspense>
  );
}
