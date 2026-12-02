import Link from "next/link";
import { SiteHeader } from "@/components/site-header";

const STEPS = [
  {
    n: "01",
    t: "Choose a city map",
    d: "Browse demo maps, or jump straight into Predict to score all 80 candidate tower sites.",
  },
  {
    n: "02",
    t: "Set a tower budget",
    d: "Max 1 tower → top-5 single-site options. Max 5–10 → greedy multi-tower plan that stops early when the map is covered.",
  },
  {
    n: "03",
    t: "Ask about the plan",
    d: "Preview combined coverage and chat about dead zones — locked to the current result.",
  },
];

export default function HomePage() {
  return (
    <div className="min-h-screen bg-black text-white">
      <SiteHeader />
      <main className="mx-auto max-w-6xl px-6 py-16">
        <section className="max-w-2xl">
          <p className="text-xs font-medium uppercase tracking-[0.3em] text-white/40">
            Demo flow
          </p>
          <h1 className="mt-4 font-[family-name:var(--font-display)] text-4xl font-bold tracking-tight sm:text-5xl">
            Plan where to place a tower.
          </h1>
          <p className="mt-5 text-lg leading-relaxed text-white/60">
            CoverageVLM ranks transmitter candidates with a ranking-aware Coverage
            UNet trained on RadioMapSeer, then explains the result with a vision
            language model.
          </p>
          <div className="mt-10 flex flex-wrap gap-4">
            <Link
              href="/predict"
              className="inline-flex h-11 items-center justify-center bg-white px-6 text-sm font-medium text-black transition hover:bg-white/90"
            >
              Predict Coverage
            </Link>
            <Link
              href="/maps"
              className="inline-flex h-11 items-center justify-center border border-white/25 px-6 text-sm text-white/80 transition hover:border-white/60 hover:text-white"
            >
              Open demo maps
            </Link>
          </div>
          <p className="mt-4 text-xs text-white/40">
            Predict = rank &amp; place towers · Demo maps = view buildings only
          </p>
        </section>

        <section className="mt-20 grid gap-6 border-t border-white/15 pt-12 sm:grid-cols-3">
          {STEPS.map((s) => (
            <div key={s.n} className="border border-white/15 p-5">
              <div className="font-[family-name:var(--font-display)] text-sm text-white/40">
                {s.n}
              </div>
              <h2 className="mt-2 font-[family-name:var(--font-display)] text-lg font-semibold">
                {s.t}
              </h2>
              <p className="mt-2 text-sm leading-relaxed text-white/55">{s.d}</p>
            </div>
          ))}
        </section>

        <section className="mt-16 border border-white/15 p-6 sm:p-8">
          <h2 className="font-[family-name:var(--font-display)] text-xl font-semibold">
            Presentation tip
          </h2>
          <p className="mt-3 max-w-3xl text-sm leading-relaxed text-white/55">
            Browse a map first, then Predict on map 0 or 23. Try max towers = 1
            (top-5 singles), then max = 5 with ~70% coverage target to show early
            stop at about 3 towers.
          </p>
        </section>
      </main>
    </div>
  );
}
