// ReForm service worker: keeps the app, the AI models and the recycler list available offline.
const CACHE = "reform-web-v2";
const PRECACHE = [
  "/",
  "/manifest.webmanifest",
  "/data/bundle.json",
  "/data/recyclers.json",
  "/models/stage0/model.json",
  "/models/stage0/group1-shard1of2.bin",
  "/models/stage0/group1-shard2of2.bin",
  "/models/stage1/model.json",
  "/models/stage1/group1-shard1of2.bin",
  "/models/stage1/group1-shard2of2.bin",
];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => Promise.all(PRECACHE.map((u) => c.add(u).catch(() => {})))));
  self.skipWaiting();
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)))),
  );
  self.clients.claim();
});

self.addEventListener("fetch", (e) => {
  const req = e.request;
  const url = new URL(req.url);
  if (req.method !== "GET" || url.origin !== location.origin) return;

  // Pages: network first so updates show, cached copy when offline.
  if (req.mode === "navigate") {
    e.respondWith(
      fetch(req)
        .then((res) => {
          const copy = res.clone();
          caches.open(CACHE).then((c) => c.put("/", copy));
          return res;
        })
        .catch(() => caches.match("/")),
    );
    return;
  }

  // Everything else (build assets, models, data): cache first, fill the cache as we go.
  e.respondWith(
    caches.match(req).then(
      (hit) =>
        hit ||
        fetch(req).then((res) => {
          if (res.ok) {
            const copy = res.clone();
            caches.open(CACHE).then((c) => c.put(req, copy));
          }
          return res;
        }),
    ),
  );
});
