"use client";

import { motion, useReducedMotion } from "motion/react";
import type { ScanResult } from "@/lib/types";
import { ITEM_NAMES, MATERIAL_CODES, MATERIAL_NAMES, pct } from "@/lib/labels";

type Ok = Extract<ScanResult, { rejected: false }>;

const BFR_COPY: Record<string, string> = {
  "very high": "Very likely to contain brominated flame retardants. Never burn or melt it; only an authorised recycler should process it.",
  high: "Likely to contain brominated flame retardants. Never burn or melt it; only an authorised recycler should process it.",
  medium: "May contain brominated flame retardants, especially if made before about 2010. Don't burn it, and wear gloves if you take it apart.",
  low: "Unlikely to contain flame retardants. Suitable for ordinary mechanical recycling.",
};

/** "PC/ABS or PC" -> "PC+ABS", "HIPS or ABS" -> "HIPS": the first candidate, in ISO 11469 form. */
function plasticCode(typical: string) {
  return typical.split(/\s+or\s+/i)[0].replace("/", "+").trim();
}

function List({ title, items }: { title: string; items: string[] }) {
  if (!items.length) return null;
  return (
    <div>
      <h3 className="wide text-[15px] font-bold">{title}</h3>
      <ul className="mt-2 space-y-2 text-[15px] leading-snug text-graphite-soft">
        {items.map((t) => (
          <li key={t} className="flex gap-3">
            <span aria-hidden className="mt-[0.55em] h-1.5 w-1.5 shrink-0 rounded-full bg-copper" />
            <span>{t}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Confidence({ value, label }: { value: number; label: string }) {
  return (
    <div className="flex items-center gap-3 text-[14px] text-graphite-soft">
      <span className="w-24 shrink-0">{label}</span>
      <span className="h-1.5 flex-1 overflow-hidden rounded-full bg-graphite/10">
        <span className="block h-full rounded-full bg-mask" style={{ width: pct(value) }} />
      </span>
      <span className="w-10 text-right font-semibold tabular-nums text-graphite">{pct(value)}</span>
    </div>
  );
}

export function Result({ data, onRetake }: { data: Ok; onRetake: () => void }) {
  const reduce = useReducedMotion();
  const material = data.stage0.label;
  const item = data.stage1;
  const route = data.route;
  const unsure = data.below_threshold || material === "unknown";
  const knownPlastic = item && !/^unknown|^not an/i.test(item.typical_plastic);
  const code = item ? (knownPlastic ? plasticCode(item.typical_plastic) : "PLASTIC") : MATERIAL_CODES[material];
  const safety = route?.safety_warning?.replace(/^[^A-Za-z]+/, "").replace(/^HAZARDOUS ITEM\s*[—-]\s*/, "");
  const bfr = item?.bfr_risk;
  const hazardous = material === "battery" || material === "PCB" || bfr === "high" || bfr === "very high";

  if (unsure) {
    return (
      <section aria-live="polite" className="rounded-[22px] bg-shell p-6">
        <p className="marking text-[44px] leading-none">&gt;?&lt;</p>
        <h2 className="wide mt-4 text-[22px] font-bold leading-tight">Not sure what this is</h2>
        <p className="mt-2 text-[15px] text-graphite-soft">
          Best guess is {MATERIAL_NAMES[material].toLowerCase()} at {pct(data.stage0.confidence)}, below the{" "}
          {pct(data.threshold)} needed to give advice. Retake the photo with the item filling the frame, on a plain
          background, in good light.
        </p>
        <button type="button" onClick={onRetake} className="mt-5 rounded-2xl bg-mask px-5 py-3 font-semibold text-shell">
          Retake photo
        </button>
      </section>
    );
  }

  return (
    <section aria-live="polite" className="overflow-hidden rounded-[22px] bg-shell">
      <div className="p-6 pb-5">
        <motion.p
          initial={reduce ? false : { opacity: 0, scale: 1.08, filter: "blur(6px)" }}
          animate={{ opacity: 1, scale: 1, filter: "blur(0px)" }}
          transition={{ duration: 0.5, ease: [0.2, 0.7, 0.2, 1] }}
          className="marking origin-left break-all text-[clamp(32px,10vw,56px)] leading-none"
          aria-label={`Material: ${MATERIAL_NAMES[material]}${item ? `, likely ${item.typical_plastic}` : ""}`}
        >
          &gt;{code}&lt;
        </motion.p>
        <div className="mt-4 flex items-start justify-between gap-4">
          <div className="min-w-0">
            <h2 className="wide text-[24px] font-bold leading-tight">
              {item ? ITEM_NAMES[item.effective_item] ?? "Plastic housing" : MATERIAL_NAMES[material]}
            </h2>
            <p className="mt-1 text-[15px] text-graphite-soft">
              {item
                ? knownPlastic
                  ? `Plastic, most likely ${item.typical_plastic}. The moulded code on the casing confirms it.`
                  : "Plastic. Read the moulded code on the casing to find out which kind."
                : route?.recovery_route.replace(/\s+—.*$/, "")}
            </p>
          </div>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={data.preview} alt="Your photo" className="h-16 w-16 shrink-0 rounded-2xl object-cover sm:h-20 sm:w-20" />
        </div>
      </div>

      <div className="space-y-2 px-6 pb-5">
        <Confidence label="Material" value={data.stage0.confidence} />
        {item && <Confidence label="Item" value={item.confidence} />}
        <p className="pt-1 text-[13px] text-graphite-soft">
          Analysed on this phone in {data.ms} ms. Your photo was not uploaded.
        </p>
      </div>

      {data.quality.issues.length > 0 && (
        <div className="mx-6 mb-5 rounded-2xl bg-hazard-tint p-4 text-[14px]">
          {data.quality.issues.map((i) => <p key={i.code}>{i.message}</p>)}
        </div>
      )}

      {(safety || (hazardous && bfr)) && (
        <div className={`mx-6 mb-5 rounded-2xl p-4 ${material === "battery" ? "bg-danger-tint" : "bg-hazard-tint"}`}>
          <p className="wide text-[15px] font-bold">
            {material === "battery" ? "Fire risk" : `Flame retardants: ${bfr} risk`}
          </p>
          <p className="mt-1 text-[14px] leading-snug">{safety || BFR_COPY[bfr!]}</p>
        </div>
      )}

      <div className="space-y-6 border-t border-graphite/10 p-6">
        {item && bfr && !hazardous && BFR_COPY[bfr] && (
          <p className="text-[15px] leading-snug text-graphite-soft">
            <span className="font-semibold text-graphite">Flame retardants, {bfr} risk. </span>
            {BFR_COPY[bfr]}
          </p>
        )}
        {route?.recovery_detail && <p className="text-[15px] leading-snug text-graphite-soft">{route.recovery_detail}</p>}
        <List title="Handle it safely" items={(item?.handling_rules ?? route?.handling_rules ?? []).slice(0, 4)} />
        <List title="Before recycling, consider" items={(item?.reuse_options ?? route?.reuse_options ?? []).slice(0, 3)} />
        <p className="text-[13px] leading-snug text-graphite-soft">
          {item?.regulation_note || route?.regulation_note} Guidance only: check with the recycler before you go.
        </p>
      </div>
    </section>
  );
}
