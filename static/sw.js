/**
 * ReForm service worker.
 *
 * Caches the app shell, the TensorFlow.js runtime, both on-device models and the
 * data the app needs offline (knowledge base, recycler list), so identification
 * and the recycler finder keep working without a connection.
 */

const CACHE_NAME = "reform-v2.2.0";

const PRECACHE_ASSETS = [
  "/",
  "/static/style.css",
  "/static/app.js",
  "/static/ondevice.js",
  "/static/manifest.webmanifest",
  "/static/icons/icon-192.png",
  "/static/icons/icon-512.png",
  "/static/icons/icon-maskable.png",
  "/static/icons/apple-touch-icon.png",
  "/static/icons/favicon.png",
  "/static/icons/icon.svg",
  "/static/models/stage0/model.json",
  "/static/models/stage0/group1-shard1of2.bin",
  "/static/models/stage0/group1-shard2of2.bin",
  "/static/models/stage1/model.json",
  "/static/models/stage1/group1-shard1of2.bin",
  "/static/models/stage1/group1-shard2of2.bin",
  "/api/bundle",
  "/api/recyclers",
  "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.17.0/dist/tf.min.js",
  "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css",
  "https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap",
];

// GET API responses that are safe to serve from cache when offline.
const CACHEABLE_API = ["/api/bundle", "/api/recyclers", "/api/impact/summary", "/api/health"];

self.addEventListener("install", (event) => {
  self.skipWaiting();
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) =>
      // Cache each asset separately so one failure (e.g. a font CDN) doesn't block the rest.
      Promise.all(PRECACHE_ASSETS.map((url) =>
        cache.add(url).catch((err) => console.warn("[Service Worker] Could not cache", url, err))))
    )
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

function networkFirst(request) {
  return fetch(request)
    .then((response) => {
      if (response && response.ok) {
        const copy = response.clone();
        caches.open(CACHE_NAME).then((cache) => cache.put(request, copy));
      }
      return response;
    })
    .catch(() => caches.match(request));
}

function staleWhileRevalidate(request) {
  return caches.match(request).then((cached) => {
    const network = fetch(request)
      .then((response) => {
        if (response && (response.ok || response.type === "opaque")) {
          const copy = response.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(request, copy));
        }
        return response;
      })
      .catch(() => cached);
    return cached || network;
  });
}

self.addEventListener("fetch", (event) => {
  const { request } = event;
  const url = new URL(request.url);

  if (url.origin === self.location.origin && url.pathname.startsWith("/api/")) {
    if (request.method === "GET" && CACHEABLE_API.includes(url.pathname)) {
      event.respondWith(networkFirst(request).then((r) => r || offlineJson()));
      return;
    }
    // Inference, OCR and impact uploads need the server; the app falls back to on-device
    // inference and queues impact events when it gets this 503.
    event.respondWith(fetch(request).catch(offlineJson));
    return;
  }

  if (request.method !== "GET") return;

  if (request.mode === "navigate") {
    event.respondWith(networkFirst(request).then((r) => r || caches.match("/")));
    return;
  }

  event.respondWith(staleWhileRevalidate(request));
});

function offlineJson() {
  return new Response(
    JSON.stringify({ error: "Offline", detail: "You are offline. This feature needs a connection to the ReForm server." }),
    { status: 503, headers: { "Content-Type": "application/json" } }
  );
}
