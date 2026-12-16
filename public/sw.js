const CACHE_NAME = 'joints-giggles-shell-v6';
const REQUIRED_URLS = ['/', '/manifest.webmanifest'];
const OPTIONAL_URLS = [
  '/icons/icon.svg',
  '/icons/icon-192.png',
  '/icons/icon-512.png',
  '/icons/icon-512-maskable.png',
  '/icons/apple-touch-icon.png'
];

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE_NAME);
    await cache.addAll(REQUIRED_URLS);
    await Promise.allSettled(
      OPTIONAL_URLS.map(async (url) => {
        const res = await fetch(url, { cache: 'no-cache' });
        if (res.ok) await cache.put(url, res);
      })
    );

    try {
      const response = await fetch('/', { cache: 'no-cache' });
      if (response.ok) {
        const html = await response.clone().text();
        const assets = new Set();
        for (const match of html.matchAll(/(?:src|href)=["']([^"']+\.(?:js|css)(?:\?[^"']*)?)["']/gi)) {
          const url = new URL(match[1], self.location.origin);
          if (url.origin === self.location.origin) assets.add(url.href);
        }
        await Promise.allSettled([...assets].map(async (url) => {
          const asset = await fetch(url, { cache: 'no-cache' });
          if (asset.ok) await cache.put(url, asset);
        }));
      }
    } catch { /* App shell remains installable even if optional pre-cache fails. */ }
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(
      keys
        .filter((key) => (key.startsWith('rehabrise-shell-') || key.startsWith('joints-giggles-shell-')) && key !== CACHE_NAME)
        .map((key) => caches.delete(key))
    );
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', (event) => {
  const request = event.request;
  const url = new URL(request.url);
  if (request.method !== 'GET' || url.origin !== self.location.origin || url.pathname.startsWith('/api/') || url.pathname === '/sw.js') return;

  if (request.mode === 'navigate') {
    event.respondWith((async () => {
      try {
        const response = await fetch(request);
        if (response.ok) {
          const cache = await caches.open(CACHE_NAME);
          await cache.put('/', response.clone());
        }
        return response;
      } catch {
        return (await caches.match('/')) || Response.error();
      }
    })());
    return;
  }

  if (!['script', 'style', 'font', 'image', 'manifest'].includes(request.destination)) return;
  event.respondWith((async () => {
    try {
      const response = await fetch(request);
      if (response.ok) {
        const cache = await caches.open(CACHE_NAME);
        await cache.put(request, response.clone());
      }
      return response;
    } catch {
      return (await caches.match(request)) || Response.error();
    }
  })());
});
