// 晚风 · Service Worker
// 设计目标：
//   1. 第一次打开：把界面、库文件、字典缓存到本机；模型（约 600MB）由 transformers.js 缓存到
//      本机 Cache Storage 的 "transformers-cache" 里，只下载一次。
//   2. 之后再打开：直接读本机缓存，不重新下载。
//   3. 版本更新：只替换界面文件（wanfeng-shell-*），
//      “transformers-cache”（模型）、wanfeng-libs-*（wasm/transformers 库）、wanfeng-data-*（字典）
//      都保留，所以更新时不需要重新下载模型和大文件。
const SHELL = 'wanfeng-shell-v21';
const LIBS = 'wanfeng-libs-v1';
const DATA = 'wanfeng-data-v1';

// 会随版本更新的界面文件（走网络优先，更新后刷新即可拿到新版）
const SHELL_ASSETS = [
  './',
  './index.html',
  './style.css',
  './app.js',
  './local-worker.js',
  './manifest.webmanifest',
  './icon-192.png',
  './icon-512.png',
  './favicon.ico',
];

// 不常变的大文件（第一次下载后一直保留，更新版本也不会重新下载）
const LIB_ASSETS = [
  './transformers.min.js',
  './ort-wasm-simd-threaded.jsep.mjs',
  './ort-wasm-simd-threaded.jsep.wasm',
];

// 字典（先读本机缓存，后台顺手更新）
const DATA_ASSETS = ['./dict_zi.json'];

async function addMissing(cacheName, assets) {
  const c = await caches.open(cacheName);
  for (const u of assets) {
    const hit = await c.match(u);
    if (!hit) {
      try { await c.add(u); } catch (e) { /* 单个资源失败不影响安装 */ }
    }
  }
}

self.addEventListener('install', (e) => {
  e.waitUntil(
    Promise.all([
      caches.open(SHELL).then((c) => c.addAll(SHELL_ASSETS)),
      addMissing(LIBS, LIB_ASSETS),
      addMissing(DATA, DATA_ASSETS),
    ])
      .then(() => self.skipWaiting())
      .catch(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) =>
        Promise.all(
          keys
            // 只清理旧版本的界面缓存；模型缓存 transformers-cache、库缓存、字典缓存一律保留
            .filter((k) => k.startsWith('wanfeng-shell-') && k !== SHELL)
            .map((k) => caches.delete(k))
        )
      )
      .then(() => self.clients.claim())
  );
});

// 页面 / 脚本 / 样式 / manifest 走“网络优先”：线上更新后用户刷新就能拿到新版本，断网再退回缓存
const TEXT_RE = /\.(html|js|css|webmanifest)$/i;

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  // 模型文件（HF / hf-mirror）是跨域的，交给 transformers.js 自己的 "transformers-cache" 缓存，SW 不碰
  if (url.origin !== self.location.origin) return;
  if (/\.(exe|apk)$/i.test(url.pathname)) return;

  // 字典 zi 文件：先秒开本机缓存，同时后台更新
  if (/dict_zi\.json$/i.test(url.pathname)) {
    e.respondWith(
      caches.open(DATA).then(async (c) => {
        const hit = await c.match(req, { ignoreSearch: true });
        const net = fetch(req)
          .then((res) => {
            if (res && res.ok) c.put(req, res.clone()).catch(() => {});
            return res;
          })
          .catch(() => null);
        if (hit) return hit;
        const res = await net;
        return res || Response.error();
      })
    );
    return;
  }

  // 其他词典 json（词库/成语库，体积大）：不拦截，让浏览器自己缓存
  if (/\.json$/i.test(url.pathname)) return;

  const isHTML = req.mode === 'navigate' || url.pathname === '/' || /\/$/.test(url.pathname) || /\.html$/i.test(url.pathname);
  const isText = isHTML || TEXT_RE.test(url.pathname);

  if (isText) {
    e.respondWith(
      fetch(req)
        .then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(SHELL).then((c) => c.put(req, copy)).catch(() => {});
          }
          return res;
        })
        .catch(() => caches.match(req, { ignoreSearch: true }).then((hit) => hit || caches.match('./index.html')))
    );
    return;
  }

  // 库文件 / wasm / 图片等不常变的资源走缓存优先，并且放进持久缓存 LIBS（更新版本不删除）
  e.respondWith(
    caches.match(req, { ignoreSearch: true }).then((hit) => {
      if (hit) return hit;
      return fetch(req).then((res) => {
        if (res && res.ok) {
          const copy = res.clone();
          caches.open(LIBS).then((c) => c.put(req, copy)).catch(() => {});
        }
        return res;
      });
    })
  );
});