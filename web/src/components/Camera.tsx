"use client";

import { useEffect, useRef, useState } from "react";

export type Capture = { source: HTMLCanvasElement | HTMLImageElement; blob: Blob };

type Props = {
  busy: boolean;
  onCapture: (c: Capture) => void;
  hint: string;
  captureLabel: string;
  compact?: boolean;
};

/** Live camera with a native-camera / file fallback. Nothing is uploaded from here. */
export function Camera({ busy, onCapture, hint, captureLabel, compact }: Props) {
  const video = useRef<HTMLVideoElement>(null);
  const file = useRef<HTMLInputElement>(null);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [facing, setFacing] = useState<"environment" | "user">("environment");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => () => stream?.getTracks().forEach((t) => t.stop()), [stream]);

  async function start(mode = facing) {
    setError(null);
    stream?.getTracks().forEach((t) => t.stop());
    try {
      const s = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: mode, width: { ideal: 1280 }, height: { ideal: 1280 } },
        audio: false,
      });
      setStream(s);
      if (video.current) video.current.srcObject = s;
    } catch {
      setStream(null);
      setError("Camera access was blocked. Use “Choose a photo” instead, or allow the camera in your browser settings.");
    }
  }

  function snap() {
    const v = video.current;
    if (!v || !v.videoWidth) return;
    const c = document.createElement("canvas");
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext("2d")!.drawImage(v, 0, 0);
    c.toBlob((blob) => blob && onCapture({ source: c, blob }), "image/jpeg", 0.92);
  }

  function pick(f: File | undefined) {
    if (!f) return;
    const img = new Image();
    img.onload = () => onCapture({ source: img, blob: f });
    img.src = URL.createObjectURL(f);
  }

  return (
    <div>
      <div
        className={`silk relative overflow-hidden rounded-[22px] bg-graphite ${compact ? "aspect-[4/3]" : "aspect-[4/5] sm:aspect-[4/3]"} ${busy ? "scanning" : ""}`}
      >
        <video
          ref={video}
          autoPlay
          playsInline
          muted
          className={`absolute inset-0 h-full w-full object-cover ${stream ? "" : "hidden"}`}
          aria-label="Camera preview"
        />
        {!stream && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 p-8 text-center text-shell">
            <p className="max-w-[28ch] text-[15px] leading-snug text-shell/80">{error ?? hint}</p>
            <button
              type="button"
              onClick={() => start()}
              className="rounded-full bg-shell px-6 py-3 text-[15px] font-semibold text-graphite transition active:scale-[0.98]"
            >
              Open camera
            </button>
          </div>
        )}
        {stream && (
          <button
            type="button"
            onClick={() => {
              const next = facing === "environment" ? "user" : "environment";
              setFacing(next);
              start(next);
            }}
            className="absolute right-4 top-4 z-10 rounded-full bg-graphite/60 px-3 py-1.5 text-[13px] font-medium text-shell backdrop-blur"
          >
            Flip
          </button>
        )}
      </div>

      <div className="mt-3 flex gap-2">
        <button
          type="button"
          disabled={busy}
          onClick={() => (stream ? snap() : start())}
          className="flex-1 rounded-2xl bg-mask px-5 py-4 text-[16px] font-semibold text-shell transition enabled:active:scale-[0.99] disabled:opacity-40"
        >
          {busy ? "Checking…" : stream ? captureLabel : "Open camera"}
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={() => file.current?.click()}
          className="rounded-2xl border-2 border-graphite/15 bg-shell px-5 py-4 text-[16px] font-semibold text-graphite disabled:opacity-40"
        >
          Choose a photo
        </button>
        <input
          ref={file}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            pick(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </div>
    </div>
  );
}
