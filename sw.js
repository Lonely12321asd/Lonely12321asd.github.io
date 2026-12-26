// 晚风 · Service Worker：缓存界面静态文件，让“添加到主屏幕”后断网也能打开界面
const CACHE = 'wanfeng-shell-v7';
const ASSETS = [
  './',
  './index.html',
  './style.css',
  './app.js',
  './dict_zi.json',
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

// 页面 / 脚本 / 样式 / manifest 走“网络优先”：线上更新后用户刷新就能拿到新版本，断网再退回缓存
const TEXT_RE = /\.(html|js|mjs|css|webmanifest|json)$/i;

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  // 只处理本站的静态资源；模型文件（HF / hf-mirror）交给 transformers.js 自己的缓存
  if (url.origin !== self.location.origin) return;
  if (/\.(exe|apk)$/i.test(url.pathname)) return;

  const isHTML = req.mode === 'navigate' || url.pathname === '/' || /\/$/.test(url.pathname) || /\.html$/i.test(url.pathname);
  const isText = isHTML || TEXT_RE.test(url.pathname);

  if (isText) {
    e.respondWith(
      fetch(req)
        .then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(CACHE).then((c) => c.put(req, copy)).catch(() => {});
          }
          return res;
        })
        .catch(() => caches.match(req, { ignoreSearch: true }).then((hit) => hit || caches.match('./index.html')))
    );
    return;
  }

  // 图片 / wasm 这类不变的二进制资源走缓存优先
  e.respondWith(
    caches.match(req, { ignoreSearch: true }).then((hit) => hit || fetch(req).then((res) => {
      if (res && res.ok) {
        const copy = res.clone();
        caches.open(CACHE).then((c) => c.put(req, copy)).catch(() => {});
      }
      return res;
    }))
  );
});