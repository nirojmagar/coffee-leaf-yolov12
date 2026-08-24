// App-shell cache. Model files are cached separately by the Cache API in
// modelLoader, because they are large and versioned independently.
const SHELL_PREFIX = 'coffee-leaf-shell-';
const CACHE = `${SHELL_PREFIX}v1`;

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(['./', './index.html'])));
  self.skipWaiting();
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    // Only clean up OLD VERSIONS OF THIS SHELL CACHE. modelLoader keeps its
    // own differently-named cache ('coffee-leaf-models-v1') in the same
    // Cache Storage namespace; a blanket "delete anything that isn't my
    // current cache name" here would silently evict already-downloaded
    // models on every SW update, forcing a multi-hundred-MB re-download and
    // defeating offline use — so the filter is scoped to this prefix only.
    caches.keys().then((keys) =>
      Promise.all(
        keys.filter((k) => k.startsWith(SHELL_PREFIX) && k !== CACHE).map((k) => caches.delete(k))
      )
    )
  );
  self.clients.claim();
});

// ignoreVary: this app never varies a response by request headers — every
// cached asset is byte-identical for every caller. Vite preview emits
// `Vary: Origin` from its own CORS scaffolding, which otherwise makes the
// module-script request miss its own cache entry and fall through to the
// index.html substitution, breaking offline reload.
self.addEventListener('fetch', (e) => {
  const url = new URL(e.request.url);
  if (url.origin !== self.location.origin) return;       // never intercept HF
  e.respondWith(
    caches.match(e.request, { ignoreVary: true }).then((hit) => hit || fetch(e.request).then((res) => {
      const copy = res.clone();
      caches.open(CACHE).then((c) => c.put(e.request, copy));
      return res;
    }).catch(() => caches.match('./index.html', { ignoreVary: true })))
  );
});
