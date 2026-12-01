import Link from "next/link";

export default function SplashPage() {
  return (
    <main className="relative flex min-h-screen flex-col items-center justify-center overflow-hidden bg-black px-6">
      {/* subtle monochrome atmosphere */}
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0 opacity-[0.12]"
        style={{
          backgroundImage:
            "radial-gradient(circle at 20% 20%, white 0.6px, transparent 0.7px), radial-gradient(circle at 80% 60%, white 0.6px, transparent 0.7px)",
          backgroundSize: "28px 28px, 36px 36px",
        }}
      />
      <div
        aria-hidden
        className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-white/40 to-transparent"
      />

      <div className="relative z-10 flex max-w-3xl flex-col items-center text-center">
        <p className="mb-6 text-xs font-medium uppercase tracking-[0.35em] text-white/50">
          Urban transmitter placement
        </p>
        <h1 className="font-[family-name:var(--font-display)] text-5xl font-bold tracking-tight text-white sm:text-7xl md:text-8xl">
          CoverageVLM
        </h1>
        <p className="mt-6 max-w-md text-base leading-relaxed text-white/60 sm:text-lg">
          Rank radio tower sites on city maps, preview coverage, and explain dead
          zones — trained model first, language second.
        </p>
        <Link
          href="/home"
          className="mt-10 inline-flex h-11 items-center justify-center bg-white px-10 text-sm font-medium text-black transition hover:bg-white/90"
        >
          Get started
        </Link>
      </div>
    </main>
  );
}
