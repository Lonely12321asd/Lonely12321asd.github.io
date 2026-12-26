// 晚风 · Service Worker：缓存界面静态文件，让“添加到主屏幕”后断网也能打开界面
const CACHE = 'wanfeng-shell-v1';
const ASSETS = [
  './',
  './index.html',
  './style.css',
  './app.js',
  './transformers.min.js',
  './ort-wasm-simd-threaded.jsep.mjs',
  './ort-wasm-simd-threaded.jsep.wasm',
  './icon-192.png',
  './icon-512.png',
  './favicon.ico',
  './manifest.webmanifest',
];

self.addEventListener('install', (e) => {
  e.waitUntil(
    caches.open(CACHE).then((c) => c.addAll(ASSETS)).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  // 只处理本站的静态资源；模型文件（HF / hf-mirror）交给 transformers.js 自己的缓存
  if (url.origin !== self.location.origin) return;
  if (/\.(exe|apk)$/i.test(url.pathname)) return;
  e.respondWith(
    caches.match(req, { ignoreSearch: true }).then((hit) => hit || fetch(req))
  );
});