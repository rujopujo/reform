import type { OcrResult } from "./types";

/**
 * The Python API (src/server.py) is optional. Without it the app still identifies items,
 * finds recyclers and keeps a personal impact log; with it, resin-code reading and the
 * shared impact dashboard turn on. Set NEXT_PUBLIC_API_URL to its origin, for example
 * https://<user>-reform.hf.space
 */
export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/$/, "");
export const hasServer = API_URL.length > 0;

export async function readResinCode(image: Blob): Promise<OcrResult> {
  const body = new FormData();
  body.append("file", image, "resin.jpg");
  let res: Response;
  try {
    res = await fetch(`${API_URL}/api/step2-ocr`, { method: "POST", body });
  } catch {
    throw new Error("Couldn't reach the ReForm server. Check your connection and try again.");
  }
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `The server returned an error (${res.status}).`);
  }
  return res.json();
}
