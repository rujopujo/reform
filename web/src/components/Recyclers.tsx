"use client";

import { useEffect, useMemo, useState } from "react";
import { distanceLabel, inState, loadRecyclers, mapsUrl, nearest } from "@/lib/recyclers";
import type { RecyclerData } from "@/lib/types";
import { MATERIAL_NOTES } from "@/lib/labels";

type Props = { material: string | null; onDropoff: () => void };

export function Recyclers({ material, onDropoff }: Props) {
  const [data, setData] = useState<RecyclerData | null>(null);
  const [error, setError] = useState<string | null>(null);
  // Only mounted after a scan, so it never renders on the server.
  const [state, setState] = useState(() => localStorage.getItem("reform.state") ?? "");
  const [query, setQuery] = useState("");
  const [here, setHere] = useState<{ lat: number; lon: number } | null>(null);
  const [locating, setLocating] = useState(false);
  const [dropped, setDropped] = useState<number | null>(null);

  useEffect(() => {
    loadRecyclers().then(setData, (e: Error) => setError(e.message));
  }, []);

  const states = useMemo(
    () => (data ? [...new Set(data.recyclers.map((r) => r.state).filter(Boolean))].sort() : []),
    [data],
  );
  const rows = useMemo(() => {
    if (!data) return [];
    if (here) return nearest(data.recyclers, here);
    if (state) return inState(data.recyclers, state, query);
    return [];
  }, [data, here, state, query]);

  function locate() {
    if (!navigator.geolocation) {
      setError("Location isn't available in this browser. Choose your state instead.");
      return;
    }
    setLocating(true);
    navigator.geolocation.getCurrentPosition(
      (p) => {
        setHere({ lat: p.coords.latitude, lon: p.coords.longitude });
        setLocating(false);
        setError(null);
      },
      () => {
        setLocating(false);
        setError("Couldn't get your location. Choose your state instead.");
      },
      { enableHighAccuracy: false, timeout: 15000, maximumAge: 600000 },
    );
  }

  const note = material ? MATERIAL_NOTES[material] : null;

  return (
    <section aria-labelledby="where" className="rounded-[22px] bg-shell p-6">
      <h2 id="where" className="wide text-[22px] font-bold leading-tight">Where to take it</h2>
      <p className="mt-1 text-[15px] text-graphite-soft">
        Recyclers authorised by the Central Pollution Control Board. Your location is used on this phone only.
      </p>
      {note && <p className="mt-4 rounded-2xl bg-mask-tint p-4 text-[14px] leading-snug text-mask-deep">{note}</p>}

      <div className="mt-4 flex flex-wrap gap-2">
        <button
          type="button"
          onClick={locate}
          disabled={locating}
          className="rounded-2xl bg-mask px-5 py-3 text-[15px] font-semibold text-shell disabled:opacity-50"
        >
          {locating ? "Finding you…" : here ? "Update location" : "Use my location"}
        </button>
        <label className="sr-only" htmlFor="state">State</label>
        <select
          id="state"
          value={here ? "" : state}
          onChange={(e) => {
            setHere(null);
            setState(e.target.value);
            localStorage.setItem("reform.state", e.target.value);
          }}
          className="min-w-0 flex-1 rounded-2xl border-2 border-graphite/15 bg-shell px-4 py-3 text-[15px]"
        >
          <option value="">{here ? "Nearest to you" : "Or choose a state"}</option>
          {states.map((s) => <option key={s} value={s}>{s}</option>)}
        </select>
      </div>
      {state && !here && (
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Filter by town or district"
          aria-label="Filter by town or district"
          className="mt-2 w-full rounded-2xl border-2 border-graphite/15 bg-shell px-4 py-3 text-[15px]"
        />
      )}
      {error && <p className="mt-3 text-[14px] text-danger">{error}</p>}

      {rows.length > 0 && (
        <ol className="mt-5 divide-y divide-graphite/10">
          {rows.map((r) => (
            <li key={r.id} className="py-4 first:pt-0">
              <p className="font-semibold leading-snug">{r.name}</p>
              <p className="mt-0.5 text-[14px] leading-snug text-graphite-soft">
                {r.address}
                {r.pincode && !r.address.includes(r.pincode) ? ` ${r.pincode}` : ""}
              </p>
              <p className="mt-1 text-[13px] text-graphite-soft">
                {[distanceLabel(r), r.capacity_tpa ? `${Math.round(r.capacity_tpa).toLocaleString("en-IN")} tonnes a year` : null, here ? r.state : null]
                  .filter(Boolean)
                  .join(", ")}
              </p>
              <div className="mt-3 flex gap-2">
                <a
                  href={mapsUrl(r)}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="rounded-xl border-2 border-graphite/15 px-4 py-2 text-[14px] font-semibold"
                >
                  Open in Maps
                </a>
                <button
                  type="button"
                  disabled={dropped !== null}
                  onClick={() => {
                    setDropped(r.id);
                    onDropoff();
                  }}
                  className="rounded-xl bg-mask-tint px-4 py-2 text-[14px] font-semibold text-mask-deep disabled:opacity-60"
                >
                  {dropped === r.id ? "Drop-off recorded" : "I dropped it off here"}
                </button>
              </div>
            </li>
          ))}
        </ol>
      )}
      {data && (state || here) && rows.length === 0 && (
        <p className="mt-5 text-[15px] text-graphite-soft">No authorised recyclers match. Try a neighbouring state.</p>
      )}
      {data?.meta.source_url && (
        <p className="mt-5 text-[12px] leading-snug text-graphite-soft">
          Source:{" "}
          <a className="underline" href={data.meta.source_url} target="_blank" rel="noopener noreferrer">
            CPCB list of authorised recyclers
          </a>
          , as on {data.meta.as_on}. Map pins are approximate. Call ahead to confirm they accept your item.
        </p>
      )}
    </section>
  );
}
