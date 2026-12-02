import type { Metadata } from "next";
import { Space_Grotesk, IBM_Plex_Sans } from "next/font/google";
import "./globals.css";

const display = Space_Grotesk({
  variable: "--font-display",
  subsets: ["latin"],
  weight: ["500", "600", "700"],
});

const sans = IBM_Plex_Sans({
  variable: "--font-sans",
  subsets: ["latin"],
  weight: ["400", "500", "600"],
});

export const metadata: Metadata = {
  title: "CoverageVLM — Urban tower placement",
  description:
    "Rank radio tower sites on city maps, preview coverage, and explain dead zones.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${display.variable} ${sans.variable} dark h-full`}>
      <body className="min-h-full bg-black font-[family-name:var(--font-sans)] text-white antialiased">
        {children}
      </body>
    </html>
  );
}
