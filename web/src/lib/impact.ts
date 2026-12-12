"use client";

import { useSyncExternalStore } from "react";
import { API_URL, hasServer } from "./api";

export type ImpactEvent = {
  event: "scan" | "dropoff" | "resin_confirmed";
  material?: string | null;
  item?: string | null;
  hazardous?: boolean;
  bfr_risk?: string | null;
  polymer?: string | null;
  confirmed_by_ocr?: boolean;
  on_device?: boolean;
};

export type Mine = { scans: number; dropoffs: number; hazardous: number; materials: string[] };

export type Summary = {
  scans: number;
  dropoffs: number;
  dropoff_rate: number;
  hazardous_flagged: number;
  bfr_plastics_flagged: number;
  polymers_confirmed_by_ocr: number;
  by_material: Record<string, number>;
};

const MINE = "reform.mine.v2";
const QUEUE = "reform.impactQueue";
const EMPTY: Mine = { scans: 0, dropoffs: 0, hazardous: 0, materials: [] };

const listeners = new Set<() => void>();
let snapshot: Mine | null = null;

function read<T>(key: string, fallback: T): T {
  try {
    return (JSON.parse(localStorage.getItem(key) ?? "null") as T) ?? fallback;
  } catch {
    return fallback;
  }
}

function emit() {
  snapshot = null;
  listeners.forEach((l) => l());
}

export function useMine(): Mine {
  return useSyncExternalStore(
    (l) => { listeners.add(l); return () => listeners.delete(l); },
    () => (snapshot ??= read(MINE, EMPTY)),
    () => EMPTY,
  );
}

export function record(evt: ImpactEvent) {
  const mine = read(MINE, EMPTY);
  if (evt.event === "scan") {
    mine.scans++;
    if (evt.hazardous) mine.hazardous++;
  }
  if (evt.event === "dropoff") {
    mine.dropoffs++;
    if (evt.material) mine.materials = [...mine.materials, evt.material].slice(-60);
  }
  localStorage.setItem(MINE, JSON.stringify(mine));
  if (hasServer) {
    localStorage.setItem(QUEUE, JSON.stringify([...read<ImpactEvent[]>(QUEUE, []), evt].slice(-500)));
    void flush();
  }
  emit();
}

let flushing = false;
export async function flush() {
  const queue = read<ImpactEvent[]>(QUEUE, []);
  if (!hasServer || flushing || !queue.length || !navigator.onLine) return;
  flushing = true;
  try {
    const res = await fetch(`${API_URL}/api/impact`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(queue),
    });
    if (res.ok) localStorage.setItem(QUEUE, JSON.stringify(read<ImpactEvent[]>(QUEUE, []).slice(queue.length)));
  } catch {
    // Stay queued; retried on the next scan or when the page regains focus.
  } finally {
    flushing = false;
  }
}

export async function fetchSummary(): Promise<Summary | null> {
  if (!hasServer) return null;
  try {
    const res = await fetch(`${API_URL}/api/impact/summary`);
    return res.ok ? res.json() : null;
  } catch {
    return null;
  }
}
