"use client";

import { useState } from "react";
import { Camera, type Capture } from "./Camera";
import { hasServer, readResinCode } from "@/lib/api";
import type { OcrResult } from "@/lib/types";

type Props = { onConfirmed: (code: string) => void };

/** Step 2: read the moulded >ABS< style marking. Runs on the server (EasyOCR). */
export function ResinCode({ onConfirmed }: Props) {
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<OcrResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function run({ blob }: Capture) {
    setBusy(true);
    setError(null);
    try {
      const r = await readResinCode(blob);
      setResult(r);
      if (r.success && r.matched_code) onConfirmed(r.matched_code);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section aria-labelledby="resin" className="rounded-[22px] bg-shell p-6">
      <h2 id="resin" className="wide text-[22px] font-bold leading-tight">Confirm the exact plastic</h2>
      <p className="mt-1 text-[15px] text-graphite-soft">
        Most casings have a code moulded inside, such as <span className="marking text-[15px]">&gt;ABS&lt;</span> or{" "}
        <span className="marking text-[15px]">&gt;PC+ABS&lt;</span>. A close-up photo of it tells the recycler exactly what
        they are getting.
      </p>
      {!hasServer ? (
        <p className="mt-4 rounded-2xl bg-casing p-4 text-[14px] leading-snug text-graphite-soft">
          Reading the code needs the ReForm server, which isn&apos;t connected to this site yet. You can still look for the
          code yourself: it is usually on the inside of the back cover.
        </p>
      ) : (
        <div className="mt-4">
          <Camera
            compact
            busy={busy}
            onCapture={run}
            hint="Get close to the moulded code. Light it from the side so the raised letters cast a shadow."
            captureLabel="Read the code"
          />
          {error && <p className="mt-3 text-[14px] text-danger">{error}</p>}
          {result && (
            <div aria-live="polite" className="mt-4 rounded-2xl bg-casing p-4">
              {result.success && result.matched_code ? (
                <>
                  <p className="marking text-[34px] leading-none">{result.matched_code}</p>
                  <p className="mt-2 text-[14px] text-graphite-soft">
                    Read as “{result.raw_text_matched}”, {result.fuzzy_score}% match.
                    {result.plastic_info?.notes ? ` ${result.plastic_info.notes}` : ""}
                  </p>
                </>
              ) : (
                <p className="text-[14px] text-graphite-soft">
                  No code found{result.raw_text_matched ? ` (closest: “${result.raw_text_matched}”)` : ""}. Move closer, hold
                  steady and light the code from the side.
                </p>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
