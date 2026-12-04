"use client";

import { useEffect, useRef, useState } from "react";

// Geometry of the sector (SVG user units). Apex at the top, like a curvilinear probe.
const W = 520;
const H = 440;
const APEX = { x: W / 2, y: 18 };
const R = 400;
const HALF = (38 * Math.PI) / 180;
// Four-chamber view: thorax (round), heart inside it towards the left-anterior side, apex pointing left.
const THORAX = { cx: W / 2, cy: 250, rx: 152, ry: 136, rot: 0 };
const HEART = { cx: W / 2 - 34, cy: 226, rx: 76, ry: 58, rot: -32 };

const pt = (a: number, r: number) => ({ x: APEX.x + r * Math.sin(a), y: APEX.y + r * Math.cos(a) });
const p1 = pt(-HALF, R);
const p2 = pt(HALF, R);
const SECTOR = `M${APEX.x},${APEX.y} L${p1.x},${p1.y} A${R},${R} 0 0 0 ${p2.x},${p2.y} Z`;

// Readouts replay a real analysis of FOCUS testing/images/008.png (held-out test image whose CTR error, 0.025, is
// the median of the test set) by this system (outputs/routing_predictions.csv, heart_uncertainty_predictions.csv).
const READOUTS = [
  { k: "VIEW", v: "HEART · THORAX", s: "P(thorax) 0.997 ≥ 0.924", tone: "ok" },
  { k: "CTR", v: "0.461 ± 0.005", s: "reference 0.435 (FOCUS)", tone: "heart" },
  { k: "AREA RATIO", v: "0.259", s: "heart / thorax ellipse", tone: "echo" },
  { k: "RELIABILITY", v: "OK · SD 0.005", s: "8 TTA passes", tone: "ok" },
];

function local(X: number, Y: number, e: typeof HEART) {
  const c = Math.cos((e.rot * Math.PI) / 180);
  const s = Math.sin((e.rot * Math.PI) / 180);
  const dx = X - e.cx;
  const dy = Y - e.cy;
  return { ex: (dx * c + dy * s) / e.rx, ey: (-dx * s + dy * c) / e.ry };
}

/** Animated ultrasound speckle of a four-chamber view (canvas, ~15 fps, paused off-screen / reduced motion). */
function Speckle() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    const scale = 0.5;
    canvas.width = W * scale;
    canvas.height = H * scale;
    const img = ctx.createImageData(canvas.width, canvas.height);
    let raf = 0;
    let last = 0;
    let visible = true;
    const io = new IntersectionObserver(([e]) => (visible = e.isIntersecting));
    io.observe(canvas);

    const draw = (t: number) => {
      raf = requestAnimationFrame(draw);
      if (!visible || t - last < 66) return;
      last = t;
      const d = img.data;
      for (let y = 0; y < canvas.height; y++) {
        for (let x = 0; x < canvas.width; x++) {
          const X = x / scale;
          const Y = y / scale;
          const depth = (Y - APEX.y) / R;
          let b = 36 + 48 * Math.random() * (1 - depth * 0.7);
          const th = local(X, Y, THORAX);
          const rt = Math.hypot(th.ex, th.ey);
          if (Math.abs(rt - 1) < 0.06) b += 120 * (1 - Math.abs(rt - 1) / 0.06) * (0.5 + 0.5 * Math.random()); // chest wall
          else if (rt < 1) b *= 0.9;
          // spine: bright, posterior
          if (Math.hypot((X - (THORAX.cx + 34)) / 22, (Y - (THORAX.cy + 104)) / 18) < 1) b += 140 * Math.random() + 40;
          const hp = local(X, Y, HEART);
          const rh = Math.hypot(hp.ex, hp.ey);
          if (rh < 1.08) {
            const wall = Math.abs(rh - 1) < 0.09;
            const septum = Math.abs(hp.ey) < 0.07 && rh < 1; // interventricular / interatrial septum
            const crux = Math.abs(hp.ex - 0.2) < 0.06 && rh < 1; // atrioventricular valve plane
            if (wall || septum || crux) b = 70 + 120 * Math.random();
            else if (rh < 1) b *= 0.22; // blood in the four chambers is anechoic
          }
          const i = (y * canvas.width + x) * 4;
          d[i] = b * 0.82;
          d[i + 1] = b;
          d[i + 2] = b * 0.98;
          d[i + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
      if (reduce) cancelAnimationFrame(raf);
    };
    raf = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(raf);
      io.disconnect();
    };
  }, []);
  return <canvas ref={ref} className="absolute inset-0 h-full w-full opacity-80 [image-rendering:auto]" aria-hidden />;
}

/** Fitted ellipse with its MINOR axis drawn as callipers (the CTR is a ratio of minor axes). */
function Fitted({ e, color, show }: { e: typeof HEART; color: string; show: boolean }) {
  if (!show) return null;
  return (
    <g transform={`rotate(${e.rot} ${e.cx} ${e.cy})`}>
      <ellipse
        cx={e.cx}
        cy={e.cy}
        rx={e.rx}
        ry={e.ry}
        fill={color}
        fillOpacity={0.08}
        stroke={color}
        strokeWidth="2"
        pathLength={1000}
        className="animate-trace"
        style={{ ["--len" as string]: 1000 }}
      />
      <line x1={e.cx} y1={e.cy - e.ry} x2={e.cx} y2={e.cy + e.ry} stroke={color} strokeDasharray="3 4" strokeWidth="1.2" />
      {[e.cy - e.ry, e.cy + e.ry].map((y) => (
        <line key={y} x1={e.cx - 6} y1={y} x2={e.cx + 6} y2={y} stroke={color} strokeWidth="1.6" />
      ))}
    </g>
  );
}

export function HeroScan() {
  const [step, setStep] = useState(0);
  useEffect(() => {
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (reduce) {
      setStep(READOUTS.length + 1);
      return;
    }
    const id = setInterval(() => setStep((s) => (s > READOUTS.length + 12 ? 0 : s + 1)), 900);
    return () => clearInterval(id);
  }, []);

  return (
    <div className="relative mx-auto w-full max-w-[560px]" data-testid="hero-scan">
      <div className="panel glow-ring overflow-hidden p-3">
        <div className="mb-2 flex items-center justify-between px-1 font-mono text-[10px] uppercase tracking-[0.2em] text-muted-foreground">
          <span className="flex items-center gap-2">
            <span className="relative flex size-2">
              <span className="absolute inline-flex size-full animate-ping-slow rounded-full bg-alarm opacity-60" />
              <span className="relative inline-flex size-2 rounded-full bg-alarm" />
            </span>
            live analysis replay
          </span>
          <span>four-chamber view</span>
        </div>
        <div className="relative aspect-[520/440] overflow-hidden rounded-xl bg-black">
          <svg viewBox={`0 0 ${W} ${H}`} className="absolute inset-0 h-full w-full">
            <defs>
              <clipPath id="sector">
                <path d={SECTOR} />
              </clipPath>
              <linearGradient id="beam" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0" stopColor="hsl(var(--echo))" stopOpacity="0.35" />
                <stop offset="1" stopColor="hsl(var(--echo))" stopOpacity="0" />
              </linearGradient>
            </defs>
            <foreignObject x="0" y="0" width={W} height={H} clipPath="url(#sector)">
              <div className="relative h-full w-full">
                <Speckle />
              </div>
            </foreignObject>
            <g clipPath="url(#sector)">
              <g className="animate-sweep" style={{ transformOrigin: `${APEX.x}px ${APEX.y}px` }}>
                <path d={`M${APEX.x},${APEX.y} L${APEX.x - 22},${APEX.y + R} L${APEX.x + 22},${APEX.y + R} Z`} fill="url(#beam)" />
              </g>
            </g>
            <path d={SECTOR} fill="none" stroke="hsl(var(--echo) / 0.35)" strokeWidth="1" />
            {[0.2, 0.4, 0.6, 0.8].map((f) => {
              const p = pt(HALF, R * f);
              return (
                <g key={f}>
                  <line x1={p.x + 6} y1={p.y} x2={p.x + 14} y2={p.y} stroke="hsl(var(--echo) / 0.6)" />
                  <text x={p.x + 18} y={p.y + 3} className="fill-[hsl(var(--echo)/0.7)] font-mono text-[9px]">
                    {Math.round(f * 12)}
                  </text>
                </g>
              );
            })}
            <Fitted e={THORAX} color="hsl(var(--ok))" show={step >= 2} />
            <Fitted e={HEART} color="hsl(var(--alarm))" show={step >= 3} />
          </svg>
          <div className="pointer-events-none absolute left-3 top-3 space-y-1.5">
            {READOUTS.map((r, i) => (
              <div
                key={r.k}
                className="rounded-md border border-white/10 bg-black/55 px-2 py-1 font-mono text-[10px] leading-tight text-white/90 backdrop-blur transition-all duration-500"
                style={{ opacity: step > i + 1 ? 1 : 0, transform: step > i + 1 ? "none" : "translateX(-8px)" }}
              >
                <span className="text-white/50">{r.k} </span>
                <span className={r.tone === "ok" ? "text-ok" : r.tone === "heart" ? "text-alarm" : "text-echo"}>{r.v}</span>
                <div className="text-[9px] text-white/40">{r.s}</div>
              </div>
            ))}
          </div>
          <div className="pointer-events-none absolute bottom-2 right-3 font-mono text-[9px] text-white/40">
            FOCUS test 008 · held-out
          </div>
        </div>
      </div>
      <p className="mt-3 text-center font-mono text-[10px] text-muted-foreground">
        Illustrative render; the readouts are this system&apos;s real output for the image named above (a median-error case).
      </p>
    </div>
  );
}
