"use client";

import dynamic from "next/dynamic";
import { useEffect, useRef, useState } from "react";
import { useReducedMotion } from "motion/react";
import { fetchSummary, useMine, type Summary } from "@/lib/impact";
import { MATERIAL_NAMES } from "@/lib/labels";

const BinScene = dynamic(() => import("./BinScene"), { ssr: false });

export function Impact() {
  const mine = useMine();
  const reduce = useReducedMotion();
  const box = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  const [summary, setSummary] = useState<Summary | null>(null);

  // The 3D bin (three.js + Rapier) is only downloaded once this section scrolls into view.
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const io = new IntersectionObserver(([e]) => e.isIntersecting && setVisible(true), { rootMargin: "200px" });
    io.observe(el);
    return () => io.disconnect();
  }, []);

  useEffect(() => {
    fetchSummary().then(setSummary);
  }, [mine.dropoffs]);

  const counts = mine.materials.reduce<Record<string, number>>((a, m) => ((a[m] = (a[m] ?? 0) + 1), a), {});

  return (
    <section aria-labelledby="impact" className="overflow-hidden rounded-[22px] bg-shell">
      <div className="p-6 pb-0">
        <h2 id="impact" className="wide text-[22px] font-bold leading-tight">What you&apos;ve kept out of landfill</h2>
        <dl className="mt-4 grid grid-cols-3 gap-3">
          {[
            ["Items checked", mine.scans],
            ["Dropped off", mine.dropoffs],
            ["Hazards caught", mine.hazardous],
          ].map(([k, v]) => (
            <div key={k as string} className="flex flex-col-reverse justify-end rounded-2xl bg-casing p-3">
              <dt className="mt-1.5 text-[13px] leading-tight text-graphite-soft">{k}</dt>
              <dd className="wide-max text-[28px] font-extrabold leading-none tabular-nums">{v}</dd>
            </div>
          ))}
        </dl>
      </div>

      <div ref={box} className={`relative mt-2 ${mine.dropoffs === 0 ? "h-[120px]" : "h-[260px]"}`}>
        {mine.dropoffs === 0 ? (
          <p className="absolute inset-x-6 top-1/2 -translate-y-1/2 text-center text-[15px] text-graphite-soft">
            Your bin is empty. When you hand something to a recycler, tap “I dropped it off here” and it lands in here.
          </p>
        ) : visible && !reduce ? (
          <BinScene materials={mine.materials} />
        ) : (
          <ul className="flex h-full flex-wrap content-center justify-center gap-2 p-6">
            {Object.entries(counts).map(([m, n]) => (
              <li key={m} className="rounded-full bg-casing px-4 py-2 text-[14px] font-semibold">
                {MATERIAL_NAMES[m] ?? m}: {n}
              </li>
            ))}
          </ul>
        )}
      </div>

      <p className="px-6 pb-6 text-[13px] leading-snug text-graphite-soft">
        {summary
          ? `Across everyone using ReForm: ${summary.scans.toLocaleString("en-IN")} items checked, ${summary.dropoffs.toLocaleString("en-IN")} dropped off at authorised recyclers, ${summary.hazardous_flagged.toLocaleString("en-IN")} hazardous items flagged.`
          : "These counts are stored on this phone only."}
      </p>
    </section>
  );
}
