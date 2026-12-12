import type { Recycler, RecyclerData } from "./types";

let cache: Promise<RecyclerData> | null = null;

export function loadRecyclers(): Promise<RecyclerData> {
  cache ??= fetch("/data/recyclers.json").then((r) => {
    if (!r.ok) throw new Error("Couldn't load the recycler list.");
    return r.json();
  });
  return cache;
}

export type RankedRecycler = Recycler & { distance?: number };

export function haversineKm(a: { lat: number; lon: number }, b: { lat: number; lon: number }) {
  const R = 6371, rad = Math.PI / 180;
  const dLat = (b.lat - a.lat) * rad, dLon = (b.lon - a.lon) * rad;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(a.lat * rad) * Math.cos(b.lat * rad) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(h));
}

/** Nearest first. Location stays on the device: the full list is searched here. */
export function nearest(rows: Recycler[], at: { lat: number; lon: number }, limit = 5): RankedRecycler[] {
  return rows
    .filter((r) => r.lat != null && r.lon != null)
    .map((r) => {
      const distance = haversineKm(at, { lat: r.lat!, lon: r.lon! });
      // Entries placed only at a state centre go last; pins are PIN-code or town level,
      // so distances within 2 km count as a tie and the larger facility wins.
      const rank = r.location_precision === "state" ? 1e6 + distance : distance;
      return { ...r, distance, rank };
    })
    .sort((a, b) => Math.round(a.rank / 2) - Math.round(b.rank / 2) || (b.capacity_tpa ?? 0) - (a.capacity_tpa ?? 0))
    .slice(0, limit);
}

export function inState(rows: Recycler[], state: string, query = "", limit = 5): RankedRecycler[] {
  const q = query.trim().toLowerCase();
  return rows
    .filter((r) => r.state === state && (!q || `${r.name} ${r.address}`.toLowerCase().includes(q)))
    .sort((a, b) => (b.capacity_tpa ?? 0) - (a.capacity_tpa ?? 0))
    .slice(0, limit);
}

export function mapsUrl(r: Recycler) {
  return "https://www.google.com/maps/search/?api=1&query=" + encodeURIComponent(`${r.name}, ${r.address}, ${r.state}`);
}

export function distanceLabel(r: RankedRecycler) {
  if (r.distance == null) return null;
  if (r.location_precision === "state") return "Distance unknown, only the state is listed";
  const km = r.distance < 10 ? r.distance.toFixed(1) : Math.round(r.distance).toString();
  return `About ${km} km to the ${r.location_precision === "pincode" ? "PIN code area" : "town centre"}`;
}
