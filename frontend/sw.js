// Precache only the public web UI. Never cache jobs, downloads or desktop tokens.
const CACHE = 'pixelforge-v5';
const SHELL = [
  '/',
  '/manifest.webmanifest',
  '/icons/icon-192.png',
  '/icons/icon-512.png',
  '/icons/icon-maskable.png',
  '/static/app.css',
  '/static/app.js',
  '/static/icons.js',
  '/vendor/forge.woff2',
  '/vendor/valley.png',
  '/vendor/inter.css',
  '/vendor/fonts/inter-400-UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa1ZL7.woff2',
  '/vendor/fonts/inter-400-UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa25L7SUc.woff2',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(CACHE)
      .then((cache) => cache.addAll(SHELL))
      .then(() => self.skipWaiting()),
  );
});
self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((key) => key.startsWith('pixelforge-') && key !== CACHE)
            .map((key) => caches.delete(key)),
        ),
      )
      .then(() => self.clients.claim()),
  );
});
self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url);
  if (
    event.request.method !== 'GET' ||
    url.origin !== self.location.origin ||
    !SHELL.includes(url.pathname)
  )
    return;
  // Always prefer the current HTML. Updates must never reload an active queue.
  event.respondWith(
    (async () => {
      const cache = await caches.open(CACHE);
      if (url.pathname === '/') {
        try {
          return await fetch(event.request);
        } catch {
          return (await cache.match('/')) || Response.error();
        }
      }
      return (await cache.match(url.pathname)) || fetch(event.request);
    })(),
  );
});
