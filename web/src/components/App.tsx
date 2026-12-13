"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { Camera, type Capture } from "./Camera";
import { Result } from "./Result";
import { Recyclers } from "./Recyclers";
import { ResinCode } from "./ResinCode";
import { Impact } from "./Impact";
import * as engine from "@/lib/engine";
import { flush, record } from "@/lib/impact";
import type { ScanResult } from "@/lib/types";

type Status = "loading" | "ready" | "failed";

export function App() {
  const [status, setStatus] = useState<Status>("loading");
  const [loadError, setLoadError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ScanResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const resultRef = useRef<HTMLDivElement>(null);
  const top = useRef<HTMLDivElement>(null);

  useEffect(() => {
    // Download the models in the background so they're ready, and cached, before the first photo.
    engine.init().then(
      () => setStatus("ready"),
      (e: Error) => {
        setStatus("failed");
        setLoadError(e.message);
      },
    );
    if ("serviceWorker" in navigator && process.env.NODE_ENV === "production") {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    }
    const onFocus = () => void flush();
    window.addEventListener("online", onFocus);
    window.addEventListener("focus", onFocus);
    return () => {
      window.removeEventListener("online", onFocus);
      window.removeEventListener("focus", onFocus);
    };
  }, []);

  async function analyse({ source }: Capture) {
    setBusy(true);
    setError(null);
    try {
      const r = await engine.classify(source);
      setResult(r);
      if (!r.rejected && !r.below_threshold && r.stage0.label !== "unknown") {
        const bfr = r.stage1?.bfr_risk ?? null;
        record({
          event: "scan",
          material: r.stage0.label,
          item: r.stage1?.effective_item ?? null,
          hazardous: ["battery", "PCB"].includes(r.stage0.label) || bfr === "high" || bfr === "very high",
          bfr_risk: bfr,
          on_device: true,
        });
      }
      requestAnimationFrame(() => resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const ok = result && !result.rejected ? result : null;
  const confident = ok && !ok.below_threshold && ok.stage0.label !== "unknown";

  return (
    <div className="mx-auto max-w-[1180px] px-4 pb-16 sm:px-6">
      <header className="flex items-center justify-between py-5">
        <Link href="/" className="wide-max text-[22px] font-extrabold tracking-tight">
          ReForm
        </Link>
        <p className="flex items-center gap-2 text-[13px] font-medium text-graphite-soft" aria-live="polite">
          <span
            aria-hidden
            className={`h-2 w-2 rounded-full ${status === "ready" ? "bg-mask" : status === "failed" ? "bg-danger" : "animate-pulse bg-hazard"}`}
          />
          {status === "ready" ? "Ready, works offline" : status === "failed" ? "AI didn't load" : "Loading the AI…"}
        </p>
      </header>

      <div className="grid gap-8 lg:grid-cols-[minmax(0,520px)_minmax(0,1fr)] lg:gap-12">
        <div ref={top} className="lg:sticky lg:top-6 lg:self-start">
          <h1 className="wide-max text-[clamp(34px,8.5vw,52px)] font-extrabold leading-[0.98] tracking-tight">
            What is it made of, and who will take it?
          </h1>
          <p className="mt-4 max-w-[46ch] text-[16px] leading-relaxed text-graphite-soft">
            Photograph an old keyboard, charger, battery or circuit board. ReForm tells you what it is, how to handle it
            safely, and which authorised recycler near you accepts it. The photo stays on your phone.
          </p>
          <div className="mt-6">
            <Camera
              busy={busy}
              onCapture={analyse}
              hint="Fill the frame with one item, on a plain background, in daylight."
              captureLabel="Identify"
            />
          </div>
          {loadError && <p className="mt-3 text-[14px] text-danger">{loadError}</p>}
          {error && <p className="mt-3 text-[14px] text-danger">{error}</p>}
        </div>

        <div ref={resultRef} className="scroll-mt-4 space-y-4">
          {result?.rejected && (
            <section aria-live="polite" className="rounded-[22px] bg-danger-tint p-6">
              <h2 className="wide text-[22px] font-bold">Retake the photo</h2>
              <ul className="mt-2 space-y-1 text-[15px]">
                {result.quality.issues.map((i) => <li key={i.code}>{i.message}</li>)}
              </ul>
            </section>
          )}
          {ok && <Result data={ok} onRetake={() => top.current?.scrollIntoView({ behavior: "smooth" })} />}
          {confident && (
            <>
              <div className="trace mx-8" aria-hidden />
              <Recyclers
                key={ok.preview}
                material={ok.stage0.label}
                onDropoff={() => {
                  const bfr = ok.stage1?.bfr_risk ?? null;
                  record({
                    event: "dropoff",
                    material: ok.stage0.label,
                    item: ok.stage1?.effective_item ?? null,
                    hazardous: ["battery", "PCB"].includes(ok.stage0.label) || bfr === "high" || bfr === "very high",
                  });
                }}
              />
              {ok.is_plastic && (
                <ResinCode
                  onConfirmed={(code) =>
                    record({
                      event: "resin_confirmed",
                      material: "plastic",
                      item: ok.stage1?.effective_item ?? null,
                      polymer: code.replace(/[<>]/g, ""),
                      confirmed_by_ocr: true,
                    })
                  }
                />
              )}
            </>
          )}
          {!result && <HowItWorks />}
          <Impact />
        </div>
      </div>

      <footer className="mt-16 max-w-[70ch] text-[13px] leading-relaxed text-graphite-soft">
        <p>
          ReForm identifies six materials and seven common plastic items with two EfficientNetV2 models (96.7% and 98.6%
          accurate on held-out photos). Advice follows India&apos;s E-Waste (Management) Rules, 2022 and is guidance only.{" "}
          <a className="underline" href="https://github.com/rujopujo/reform" target="_blank" rel="noopener noreferrer">
            Source code
          </a>
        </p>
      </footer>
    </div>
  );
}

function HowItWorks() {
  const steps = [
    ["Photograph the item", "The material and item type are identified on your phone, offline, in under a second."],
    ["Read the safety advice", "Batteries, circuit boards and flame-retardant plastics are flagged with how to handle them."],
    ["Take it to a recycler", "Pick from 569 CPCB-authorised recyclers, nearest first, and record the drop-off."],
  ];
  return (
    <section aria-label="How it works" className="rounded-[22px] bg-shell p-6">
      <ol className="space-y-5">
        {steps.map(([t, d], i) => (
          <li key={t} className="grid grid-cols-[2.25rem_1fr] gap-3">
            <span className="wide flex h-9 w-9 items-center justify-center rounded-full bg-mask text-[15px] font-bold text-shell">
              {i + 1}
            </span>
            <div>
              <p className="wide font-bold">{t}</p>
              <p className="mt-0.5 text-[15px] leading-snug text-graphite-soft">{d}</p>
            </div>
          </li>
        ))}
      </ol>
    </section>
  );
}
