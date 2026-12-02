"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { SiteHeader } from "@/components/site-header";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { buildingsUrl, getMaps } from "@/lib/api";

const DEMO_MAPS = [0, 1, 10, 20, 23, 42, 100, 200, 300];

export default function MapsBrowsePage() {
  const [mapId, setMapId] = useState(0);
  const [customMap, setCustomMap] = useState("");
  const [available, setAvailable] = useState<number[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const activeMapId = customMap.trim() === "" ? mapId : Number(customMap);

  useEffect(() => {
    getMaps()
      .then((r) => setAvailable(r.map_ids.slice(0, 40)))
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, []);

  return (
    <div className="min-h-screen bg-black text-white">
      <SiteHeader />
      <main className="mx-auto max-w-6xl px-6 py-10">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="font-[family-name:var(--font-display)] text-3xl font-bold tracking-tight sm:text-4xl">
              Demo maps
            </h1>
            <p className="mt-2 max-w-2xl text-white/55">
              Browse RadioMapSeer building layouts only — no ranking. When you are ready
              to place towers, open Predict Coverage.
            </p>
          </div>
          <Link
            href="/predict"
            className="inline-flex h-10 items-center bg-white px-5 text-sm font-medium text-black hover:bg-white/90"
          >
            Predict Coverage
          </Link>
        </div>

        <div className="grid gap-8 lg:grid-cols-[280px_1fr]">
          <aside className="space-y-4 border border-white/15 p-5">
            <div>
              <Label className="text-white/70">Quick picks</Label>
              <div className="mt-2 grid grid-cols-3 gap-2">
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
            </div>
            <div>
              <Label htmlFor="browse-map" className="text-white/50">
                Map number
              </Label>
              <Input
                id="browse-map"
                className="mt-1 rounded-none border-white/20 bg-black"
                placeholder="e.g. 55"
                value={customMap}
                onChange={(e) => setCustomMap(e.target.value)}
              />
            </div>
            {available && (
              <p className="text-xs text-white/40">
                {available.length}+ maps available via API
              </p>
            )}
            <Link
              href={`/predict?map=${Number.isNaN(activeMapId) ? 0 : activeMapId}`}
              className="inline-flex h-10 w-full items-center justify-center bg-white text-sm font-medium text-black hover:bg-white/90"
            >
              Rank towers on map {Number.isNaN(activeMapId) ? "…" : activeMapId}
            </Link>
          </aside>

          <section className="border border-white/15 p-4">
            {error && (
              <div className="mb-4 border border-red-500/40 bg-red-500/10 p-3 text-sm text-red-200">
                {error}
              </div>
            )}
            <p className="mb-3 text-sm text-white/50">
              Map {Number.isNaN(activeMapId) ? "—" : activeMapId} · buildings only
            </p>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={buildingsUrl(Number.isNaN(activeMapId) ? 0 : activeMapId)}
              alt={`Map ${activeMapId}`}
              className="mx-auto max-h-[70vh] w-full max-w-xl border border-white/10 object-contain"
            />
          </section>
        </div>
      </main>
    </div>
  );
}
