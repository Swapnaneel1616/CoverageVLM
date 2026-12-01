"use client";

import { useMemo, useState } from "react";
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
  coverageUrl,
  postChat,
  postPlan,
  type PlanResult,
} from "@/lib/api";

const DEMO_MAPS = [0, 1, 10, 20, 23, 42, 100];

type ChatTurn = { role: "user" | "assistant"; content: string };

export default function PredictPage() {
  const [mapId, setMapId] = useState(0);
  const [customMap, setCustomMap] = useState("");
  const [topK, setTopK] = useState(3);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [plan, setPlan] = useState<PlanResult | null>(null);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [showCoverage, setShowCoverage] = useState(false);
  const [chat, setChat] = useState<ChatTurn[]>([]);
  const [draft, setDraft] = useState("");
  const [chatLoading, setChatLoading] = useState(false);

  const activeMapId = customMap.trim() === "" ? mapId : Number(customMap);
  const site = plan?.sites[selectedIdx];

  const markedUrl = useMemo(() => {
    if (!plan) return buildingsUrl(activeMapId);
    return buildingsUrl(
      plan.map_id,
      plan.sites.map((s) => ({ x: s.x, y: s.y, label: String(s.rank) }))
    );
  }, [plan, activeMapId]);

  async function runPlan() {
    setLoading(true);
    setError(null);
    setShowCoverage(false);
    setChat([]);
    try {
      const result = await postPlan({
        map_id: activeMapId,
        top_k: topK,
        score_mode: "continuous",
      });
      setPlan(result);
      setSelectedIdx(0);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setPlan(null);
    } finally {
      setLoading(false);
    }
  }

  async function sendChat() {
    if (!plan || !site || !draft.trim()) return;
    const message = draft.trim();
    setDraft("");
    const nextHistory = [...chat, { role: "user" as const, content: message }];
    setChat(nextHistory);
    setChatLoading(true);
    try {
      const res = await postChat({
        message,
        plan,
        selected_tx_id: site.tx_id,
        selected_site_label: site.site_label,
        history: nextHistory.slice(0, -1),
        mode: "auto",
      });
      setChat((h) => [...h, { role: "assistant", content: res.reply }]);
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
        <div className="mb-8">
          <h1 className="font-[family-name:var(--font-display)] text-3xl font-bold tracking-tight sm:text-4xl">
            Predict Coverage
          </h1>
          <p className="mt-2 max-w-2xl text-white/55">
            Choose a city map, rank candidate tower sites, inspect coverage, then
            chat about this result.
          </p>
        </div>

        <div className="grid gap-8 lg:grid-cols-[320px_1fr]">
          {/* Controls */}
          <aside className="space-y-5 border border-white/15 p-5">
            <div>
              <Label className="text-white/70">Select your map</Label>
              <div className="mt-2 grid grid-cols-4 gap-2">
                {DEMO_MAPS.map((id) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => {
                      setMapId(id);
                      setCustomMap("");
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
                  onChange={(e) => setCustomMap(e.target.value)}
                />
              </div>
            </div>

            <div>
              <Label className="text-white/70">How many sites?</Label>
              <Input
                type="number"
                min={1}
                max={5}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value) || 3)}
                className="mt-1 rounded-none border-white/20 bg-black"
              />
            </div>

            <Button
              onClick={runPlan}
              disabled={loading || Number.isNaN(activeMapId)}
              className="w-full rounded-none bg-white text-black hover:bg-white/90"
            >
              {loading ? "Finding sites…" : "Find best tower sites"}
            </Button>

            <Separator className="bg-white/15" />

            <div className="space-y-3 opacity-45">
              <p className="text-xs uppercase tracking-wider">Coming soon</p>
              <Button variant="outline" disabled className="w-full rounded-none border-white/20">
                Upload a map
              </Button>
              <Button variant="outline" disabled className="w-full rounded-none border-white/20">
                Use latitude / longitude
              </Button>
            </div>

            {!plan && (
              <div className="border border-white/10 p-2">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={buildingsUrl(Number.isNaN(activeMapId) ? 0 : activeMapId)}
                  alt="Map preview"
                  className="w-full"
                />
              </div>
            )}
          </aside>

          {/* Results */}
          <section className="space-y-6">
            {error && (
              <div className="border border-red-500/40 bg-red-500/10 p-4 text-sm text-red-200">
                {error}
                <div className="mt-1 text-red-200/70">
                  Is the API running? `py -m uvicorn api.main:app --port 8000`
                </div>
              </div>
            )}

            {!plan && !error && (
              <div className="border border-dashed border-white/20 p-10 text-center text-white/45">
                Select a map and click <span className="text-white">Find best tower sites</span>.
              </div>
            )}

            {plan && site && (
              <>
                <div className="flex flex-wrap items-start justify-between gap-4">
                  <div>
                    <Badge className="rounded-none bg-white text-black">Map {plan.map_id}</Badge>
                    <h2 className="mt-3 font-[family-name:var(--font-display)] text-2xl font-semibold">
                      {plan.headline}
                    </h2>
                  </div>
                  <MetricsDialog />
                </div>

                <div className="grid gap-6 md:grid-cols-2">
                  <div>
                    <p className="mb-2 text-sm text-white/50">
                      Numbered boxes = ranked sites (1 = best)
                    </p>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={markedUrl} alt="Suggested sites" className="w-full border border-white/15" />
                  </div>
                  <div className="space-y-2">
                    <p className="text-sm text-white/50">Your options</p>
                    {plan.sites.map((s, i) => (
                      <button
                        key={s.tx_id}
                        type="button"
                        onClick={() => {
                          setSelectedIdx(i);
                          setShowCoverage(false);
                        }}
                        className={`flex w-full items-center justify-between border px-3 py-3 text-left text-sm ${
                          i === selectedIdx
                            ? "border-white bg-white text-black"
                            : "border-white/20 text-white/80 hover:border-white/50"
                        }`}
                      >
                        <span className="font-medium">{s.site_label}</span>
                        <span className="opacity-70">
                          ({s.x}, {s.y}) · score {s.score.toFixed(1)}
                        </span>
                      </button>
                    ))}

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
                  </div>
                </div>

                <div className="grid gap-6 lg:grid-cols-2">
                  <div className="border border-white/15 p-4">
                    <div className="mb-3 flex items-center justify-between gap-3">
                      <h3 className="font-[family-name:var(--font-display)] text-lg font-semibold">
                        Coverage at {site.site_label}
                      </h3>
                      <Button
                        size="sm"
                        className="rounded-none bg-white text-black hover:bg-white/90"
                        onClick={() => setShowCoverage(true)}
                      >
                        Show coverage
                      </Button>
                    </div>
                    {showCoverage ? (
                      <>
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                          src={coverageUrl(plan.map_id, site.tx_id)}
                          alt="Coverage"
                          className="w-full"
                        />
                        <p className="mt-2 text-xs text-white/45">
                          Brighter free space = stronger predicted signal. Dark blocks =
                          buildings. Red mark = tower.
                        </p>
                      </>
                    ) : (
                      <p className="text-sm text-white/45">
                        Show coverage to preview signal strength for the selected site.
                      </p>
                    )}
                  </div>

                  <div className="flex min-h-[360px] flex-col border border-white/15 p-4">
                    <h3 className="font-[family-name:var(--font-display)] text-lg font-semibold">
                      Ask about this result
                    </h3>
                    <p className="mt-1 text-xs text-white/45">
                      Chat is locked to the current map and ranked sites — off-topic questions
                      are refused.
                    </p>
                    <ScrollArea className="mt-3 h-52 flex-1 border border-white/10 p-3">
                      <div className="space-y-3 text-sm">
                        {chat.length === 0 && (
                          <p className="text-white/40">
                            Try: “Where are the weakest zones for Site #1?”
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
                        placeholder="Ask about dead zones, why this site, or a refine idea…"
                        className="min-h-16 rounded-none border-white/20 bg-black"
                      />
                    </div>
                    <Button
                      onClick={sendChat}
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
