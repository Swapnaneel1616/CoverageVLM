"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { cn } from "@/lib/utils";

const links = [
  { href: "/home", label: "Home" },
  { href: "/maps", label: "Demo maps" },
  { href: "/predict", label: "Predict Coverage" },
];

export function SiteHeader() {
  const pathname = usePathname();
  return (
    <header className="border-b border-white/15 bg-black text-white">
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-6">
        <Link href="/home" className="font-[family-name:var(--font-display)] text-lg font-bold tracking-tight">
          CoverageVLM
        </Link>
        <nav className="flex items-center gap-6 text-sm">
          {links.map((l) => (
            <Link
              key={l.href}
              href={l.href}
              className={cn(
                "transition-opacity hover:opacity-100",
                pathname === l.href ? "opacity-100" : "opacity-55"
              )}
            >
              {l.label}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}
