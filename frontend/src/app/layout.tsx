import type { Metadata } from "next";
import { Caveat, Fraunces, IBM_Plex_Mono, IBM_Plex_Sans } from "next/font/google";
import Link from "next/link";

import { LogoMark, Wordmark } from "@/components/brand";
import { SiteHeader } from "@/components/site-header";
import { ThemeProvider } from "@/components/theme-provider";
import { API_URL } from "@/lib/api";
import { AuthProvider } from "@/lib/auth";
import { SessionProvider } from "@/lib/session";

import "./globals.css";

// The chart's type: an editorial serif for headings, a plain grotesque for text, a mono for every number, and a
// handwriting face for the doctor's blue-ballpoint notes.
const display = Fraunces({ subsets: ["latin"], variable: "--font-display", display: "swap", axes: ["SOFT", "WONK", "opsz"] });
const sans = IBM_Plex_Sans({ subsets: ["latin"], weight: ["400", "500", "600", "700"], variable: "--font-sans", display: "swap" });
const mono = IBM_Plex_Mono({ subsets: ["latin"], weight: ["400", "500", "600", "700"], variable: "--font-mono", display: "swap" });
const hand = Caveat({ subsets: ["latin"], weight: ["500", "700"], variable: "--font-hand", display: "swap" });

export const metadata: Metadata = {
  title: "CarmentaAI | Fetal Heart & Health Screening",
  description:
    "Forty weeks, listened to heart first: the fetal heart rate (CTG and recordings), the heart on ultrasound, the " +
    "mother, then the head, on one pregnancy chart with explained alerts. Academic research prototype, not a medical device.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" suppressHydrationWarning className={`${sans.variable} ${display.variable} ${mono.variable} ${hand.variable}`}>
      <body className="min-h-screen font-sans">
        <ThemeProvider attribute="class" defaultTheme="light" enableSystem={false} disableTransitionOnChange>
          <AuthProvider>
            <SessionProvider>
              <SiteHeader />
              <div
                role="note"
                className="border-b border-foreground/20 bg-alarm/[0.06] px-4 py-1.5 text-center font-mono text-[11px] tracking-wide text-alarm print:hidden"
              >
                Academic research prototype, <strong>not a medical device</strong>. Not clinically validated; do not use
                for diagnosis or pregnancy-care decisions.
              </div>
              <main>{children}</main>
              <footer className="mt-16 border-t-[3px] border-foreground bg-card print:hidden">
                <div className="mx-auto grid max-w-7xl gap-8 px-4 py-12 text-sm sm:grid-cols-[1.6fr_1fr_1fr]">
                  <div className="space-y-3">
                    <div className="flex items-center gap-2.5">
                      <LogoMark />
                      <Wordmark />
                    </div>
                    <p className="max-w-sm text-muted-foreground">
                      B.Tech Major Project, REVA University. A pregnancy chart built only on public data: CTU-UHB,
                      Matonia 2020, FOCUS, HC18, FETAL_PLANES_DB, UCI Cardiotocography and UCI Maternal Health Risk.
                    </p>
                    <p className="hand text-2xl">heart first, always.</p>
                  </div>
                  <div className="space-y-2">
                    <p className="readout">The monitor</p>
                    <ul className="space-y-1 text-muted-foreground">
                      <li><Link className="hover:text-foreground" href="/patients">Pregnancy monitor (doctor)</Link></li>
                      <li><Link className="hover:text-foreground" href="/login">Log in (demo roles)</Link></li>
                      <li><Link className="hover:text-foreground" href="/scan">Ultrasound: heart or head</Link></li>
                      <li><Link className="hover:text-foreground" href="/ctg">Fetal heart rate (CTG)</Link></li>
                      <li><Link className="hover:text-foreground" href="/report">Fetal health summary</Link></li>
                    </ul>
                  </div>
                  <div className="space-y-2">
                    <p className="readout">The project</p>
                    <ul className="space-y-1 text-muted-foreground">
                      <li><Link className="hover:text-foreground" href="/evidence">Evidence and metrics</Link></li>
                      <li><Link className="hover:text-foreground" href="/#team">Team</Link></li>
                      <li><a className="hover:text-foreground" href={`${API_URL}/docs`}>API docs</a></li>
                    </ul>
                  </div>
                </div>
                <div className="border-t border-foreground/20 py-3 text-center font-mono text-[10px] uppercase tracking-[0.2em] text-muted-foreground">
                  End of chart · research prototype · not a medical device
                </div>
              </footer>
            </SessionProvider>
          </AuthProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
