import Link from "next/link";
import { SiteHeader } from "@/components/site-header";

export default function HomePage() {
  return (
    <div className="min-h-screen bg-black text-white">
      <SiteHeader />
      <main className="mx-auto max-w-6xl px-6 py-16">
        <section className="max-w-2xl">
          <h1 className="font-[family-name:var(--font-display)] text-4xl font-bold tracking-tight sm:text-5xl">
            Plan where to place a tower.
          </h1>
          <p className="mt-5 text-lg leading-relaxed text-white/60">
            CoverageVLM scores candidate transmitter sites with a trained Coverage
            UNet, shows predicted coverage, and answers follow-up questions about
            that result only.
          </p>
          <div className="mt-10 flex flex-wrap gap-4">
            <Link
              href="/predict"
              className="inline-flex h-11 items-center justify-center bg-white px-6 text-sm font-medium text-black transition hover:bg-white/90"
            >
              Predict Coverage
            </Link>
          </div>
        </section>

        <section className="mt-20 grid gap-6 border-t border-white/15 pt-12 sm:grid-cols-3">
          {[
            {
              n: "01",
              t: "Select a city map",
              d: "Use RadioMapSeer maps loaded in the system. Upload and lat/long come later.",
            },
            {
              n: "02",
              t: "Get ranked sites",
              d: "Numbered recommendations with coverage preview and comparison to naive guesses.",
            },
            {
              n: "03",
              t: "Chat on this result",
              d: "Ask why a site works, where dead zones are, and how to refine — scoped to this plan.",
            },
          ].map((s) => (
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
      </main>
    </div>
  );
}
