// 晚风 · 网页版 —— 在浏览器里本地运行 Qwen3-0.6B（transformers.js + WebGPU/WASM）
import { pipeline, env, TextStreamer } from './transformers.min.js';

const MODEL_ID = 'onnx-community/Qwen3-0.6B-ONNX';
const VENDOR_BASE = new URL('./', location.href).href;

// 只从远端仓库拉模型；onnxruntime 的 wasm 用我们自己仓库里的（国内也能打开）
env.allowLocalModels = false;
env.useBrowserCache = true;
env.backends.onnx.wasm.wasmPaths = VENDOR_BASE;

// 模型缓存：小文件（config/tokenizer 等）放浏览器 Cache Storage；600MB 的权重文件优先放
// Origin Private File System（OPFS），边下边写、不占内存、支持跨次断点续传，也避免 transformers.js
// 再把整份 600MB 拷进 Cache Storage（手机内存会翻倍甚至卡死）。
const MODEL_CACHE_NAME = 'transformers-cache';
const MODEL_HOST_KEY = 'wanfeng_model_host';
const MODEL_WEIGHT_FILE = 'onnx/model_quantized.onnx';
const MODEL_WEIGHT_BYTES = 617687575; // Qwen3-0.6B q8 权重精确大小（约 589MB）
const OPFS_DIR = 'wanfeng-model';
const OPFS_WEIGHT = 'qwen3-0.6b-q8.onnx';
const OPFS_FLUSH_BYTES = 8 * 1024 * 1024; // 每写入 8MB 落盘一次，断网/杀后台最多丢 8MB
const hasOPFS = !!(typeof navigator !== 'undefined' && navigator.storage && typeof navigator.storage.getDirectory === 'function');
const formatMB = (bytes) => (bytes / 1048576).toFixed(1);
const modelWeightUrl = (host) => `${host}/${MODEL_ID}/resolve/main/${MODEL_WEIGHT_FILE}`;
const isWeightUrl = (u) => {
  try {
    const x = new URL(u, location.href);
    return x.pathname.includes(`/${MODEL_ID}/resolve/`) && x.pathname.endsWith('/' + MODEL_WEIGHT_FILE);
  } catch { return false; }
};
// 手机端算力有限：输出更短一些、历史带少一点，减少每次等待
const IS_MOBILE = /Android|iPhone|iPad|iPod|Mobile|HarmonyOS/i.test((typeof navigator !== 'undefined' && navigator.userAgent) || '');

// 手机端默认“极速模式”：不下载、不加载 600MB 大模型，直接用内置安慰话术 + 字典词库秒回，
// 避免手机 CPU 慢、内存紧导致每次要等很久甚至卡死；想用本地 AI 模型时可在顶部提示卡里一键开启（会记住选择）。
// 电脑浏览器始终走完整大模型，不受影响。
const MOBILE_MODEL_KEY = 'wanfeng_mobile_model';
const DESKTOP_MODEL_KEY = 'wanfeng_desktop_model';
function mobileModelEnabled() {
  if (!IS_MOBILE) return true;
  try { return localStorage.getItem(MOBILE_MODEL_KEY) === 'on'; } catch { return false; }
}
function desktopModelEnabled() {
  try { return localStorage.getItem(DESKTOP_MODEL_KEY) !== 'off'; } catch { return true; }
}
function localModelOn() {
  return IS_MOBILE ? mobileModelEnabled() : desktopModelEnabled();
}

// ------------------------------ 模型下载：多线路 + 断线续传 ------------------------------
const MODEL_HOSTS = ['https://hf-mirror.com', 'https://huggingface.co'];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// 留一份原生 fetch：探测线路时不走下面的重试包装
const nativeFetch = globalThis.fetch.bind(globalThis);
const isModelFileUrl = (u) => {
  try {
    const x = new URL(u, location.href);
    return x.pathname.includes(`/${MODEL_ID}/resolve/`);
  } catch { return false; }
};

// 给模型文件下载加“断线自动续传”：手机切网、锁屏、信号差导致下载中断时，
// 用 Range 请求从已经下到的字节处接着下载，而不是把整个 600MB 从头再来。
// startOffset 用于跨次续传：OPFS 里已经写了多少字节，就从多少字节开始要。
function fetchModelWithResume(url, init = {}, startOffset = 0) {
  const userSignal = init.signal || null;
  const STALL_MS = 45000;
  return new Promise((resolve, reject) => {
    if (userSignal && userSignal.aborted) { reject(new DOMException('Aborted', 'AbortError')); return; }
    let received = Math.max(0, Number(startOffset) || 0); // 已经拿到的字节数（文件内偏移）
    let resumesLeft = 30;      // 断流续传机会
    let startTries = 0;        // 开头就连不上时的重试次数
    let activeCtrl = null;
    let currentReader = null;
    const isHidden = () => typeof document !== 'undefined' && document.visibilityState === 'hidden';
    const onAbort = () => {
      try { activeCtrl?.abort(); } catch { /* 忽略 */ }
      try { currentReader?.cancel(new DOMException('Aborted', 'AbortError')); } catch { /* 忽略 */ }
    };
    if (userSignal) userSignal.addEventListener('abort', onAbort, { once: true });
    const done = () => { if (userSignal) userSignal.removeEventListener('abort', onAbort); };

    // 停顿计时：页面切到后台/锁屏时不算“断网”，回到前台后继续计时
    const armStall = (onTimeout) => {
      let timer = 0;
      const tick = () => {
        timer = setTimeout(() => {
          if (userSignal && userSignal.aborted) { onTimeout(new DOMException('Aborted', 'AbortError')); return; }
          if (isHidden()) { tick(); return; }
          onTimeout(new Error('下载停滞超时'));
        }, STALL_MS);
      };
      tick();
      return () => clearTimeout(timer);
    };

    const connect = async () => {
      const ctrl = new AbortController();
      activeCtrl = ctrl;
      const headers = new Headers(init.headers || {});
      if (received > 0) headers.set('Range', `bytes=${received}-`);
      const stopTimer = armStall(() => { try { ctrl.abort(); } catch { /* 忽略 */ } });
      try {
        return await nativeFetch(url, { ...init, headers, signal: ctrl.signal });
      } finally { stopTimer(); }
    };

    const pump = async (firstRes, controller) => {
      let res = firstRes;
      while (true) {
        const clen = Number(res.headers.get('Content-Length') || 0);
        const expected = clen > 0 ? received + clen : 0;
        if (!res.body) { try { controller.close(); } catch { /* 忽略 */ } done(); return; }
        const reader = res.body.getReader();
        currentReader = reader;
        let stopTimer = () => {};
        try {
          while (true) {
            if (userSignal && userSignal.aborted) throw new DOMException('Aborted', 'AbortError');
            const chunk = await new Promise((resolveChunk, rejectChunk) => {
              stopTimer = armStall((err) => { try { activeCtrl?.abort(); } catch { /* 忽略 */ } rejectChunk(err); });
              reader.read().then(resolveChunk, rejectChunk);
            });
            stopTimer();
            if (chunk.done) {
              // 有的代理会“提前正常结束”但字节数不够，按断流处理
              if (expected > 0 && received < expected) throw new Error('下载不完整');
              try { controller.close(); } catch { /* 忽略 */ }
              done();
              return;
            }
            received += chunk.value.byteLength;
            controller.enqueue(chunk.value);
          }
        } catch (err) {
          stopTimer();
          try { await reader.cancel(err); } catch { /* 忽略 */ }
          if (userSignal && userSignal.aborted) {
            try { controller.error(new DOMException('Aborted', 'AbortError')); } catch { /* 忽略 */ }
            done(); return;
          }
          if (resumesLeft-- <= 0) { try { controller.error(err); } catch { /* 忽略 */ } done(); return; }
          await sleep(800);
          // 重新连接，带 Range 从 received 处接着下
          while (true) {
            if (userSignal && userSignal.aborted) {
              try { controller.error(new DOMException('Aborted', 'AbortError')); } catch { /* 忽略 */ }
              done(); return;
            }
            let r2 = null;
            try {
              r2 = await connect();
            } catch (e2) {
              if (userSignal && userSignal.aborted) {
                try { controller.error(new DOMException('Aborted', 'AbortError')); } catch { /* 忽略 */ }
                done(); return;
              }
              if (resumesLeft-- > 0) { await sleep(1500); continue; }
              try { controller.error(e2); } catch { /* 忽略 */ }
              done(); return;
            }
            if (!r2.ok) {
              try { await r2.body?.cancel(); } catch { /* 忽略 */ }
              if ((r2.status === 429 || r2.status >= 500) && resumesLeft-- > 0) { await sleep(1500); continue; }
              try { controller.error(new Error(`HTTP ${r2.status}`)); } catch { /* 忽略 */ }
              done(); return;
            }
            if (r2.status !== 206) {
              // 这个线路不支持断点续传：只能让上层重新整份下载
              try { await r2.body?.cancel(); } catch { /* 忽略 */ }
              try { controller.error(new Error('该线路不支持断点续传')); } catch { /* 忽略 */ }
              done(); return;
            }
            const cr = r2.headers.get('Content-Range') || '';
            const m = cr.match(/bytes\s+(\d+)-/);
            if (m && Number(m[1]) === received) { res = r2; break; }
            try { await r2.body?.cancel(); } catch { /* 忽略 */ }
            if (resumesLeft-- > 0) { await sleep(800); continue; }
            try { controller.error(new Error('断点位置不一致')); } catch { /* 忽略 */ }
            done(); return;
          }
        }
      }
    };

    (async () => {
      let first = null;
      while (true) {
        try {
          first = await connect();
        } catch (e) {
          if (userSignal && userSignal.aborted) { done(); reject(new DOMException('Aborted', 'AbortError')); return; }
          if (startTries++ < 5) { await sleep(900 * startTries); continue; }
          done(); reject(e); return;
        }
        if (!first.ok) {
          if ((first.status === 429 || first.status >= 500) && startTries++ < 5) {
            try { await first.body?.cancel(); } catch { /* 忽略 */ }
            await sleep(1400 * startTries);
            continue;
          }
          done(); resolve(first); // 404 等状态码原样交给上层处理
          return;
        }
        // 续传时服务器忽略了 Range，返回了整份文件：从头开始，避免把文件拼坏
        if (received > 0 && first.status !== 206) {
          try { await first.body?.cancel(); } catch { /* 忽略 */ }
          received = 0;
          continue;
        }
        break;
      }
      const headers = new Headers(first.headers);
      // 浏览器已自动解压的响应，不能把压缩前的长度/编码头带过去
      if (headers.has('content-encoding')) { headers.delete('content-encoding'); headers.delete('content-length'); }
      const stream = new ReadableStream({
        start(controller) { pump(first, controller); },
        cancel(reason) {
          try { activeCtrl?.abort(); } catch { /* 忽略 */ }
          try { currentReader?.cancel(reason); } catch { /* 忽略 */ }
          done();
        },
      });
      resolve(new Response(stream, { status: 200, statusText: 'OK', headers }));
    })();
  });
}

// ------------------------------ 大模型文件的本机存储（OPFS） ------------------------------
let _modelCachePromise = null;
function openModelCache() {
  if (typeof caches === 'undefined') return Promise.resolve(null);
  if (!_modelCachePromise) _modelCachePromise = caches.open(MODEL_CACHE_NAME).catch(() => null);
  return _modelCachePromise;
}

async function getOpfsWeightHandle(create) {
  if (!hasOPFS) return null;
  try {
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle(OPFS_DIR, { create });
    return await dir.getFileHandle(OPFS_WEIGHT, { create });
  } catch { return null; }
}

async function getOpfsWeightSize() {
  const h = await getOpfsWeightHandle(false);
  if (!h) return 0;
  try { return (await h.getFile()).size; } catch { return 0; }
}

async function opfsWeightResponse() {
  const h = await getOpfsWeightHandle(false);
  if (!h) return null;
  try {
    const f = await h.getFile();
    if (f.size !== MODEL_WEIGHT_BYTES) return null;
    return new Response(f.stream(), {
      status: 200,
      statusText: 'OK',
      headers: { 'Content-Length': String(f.size), 'Content-Type': 'application/octet-stream' },
    });
  } catch { return null; }
}

// 交给 transformers.js 的自定义缓存：
// - 600MB 权重：从 OPFS 按需流式读取（只读一次进内存，不再被拷贝进 Cache Storage）
// - 其他小文件：照旧放浏览器 Cache Storage 的 transformers-cache
const customModelCache = {
  async match(req) {
    const url = typeof req === 'string' ? req : (req && req.url) || '';
    if (isWeightUrl(url)) {
      // 优先用新版的 OPFS 权重；老用户之前存在 Cache Storage 里的 600MB 缓存也继续命中，不用重下
      const hitOpfs = await opfsWeightResponse();
      if (hitOpfs) return hitOpfs;
      const oldCache = await openModelCache();
      return oldCache ? await oldCache.match(req) : undefined;
    }
    const c = await openModelCache();
    return c ? await c.match(req) : undefined;
  },
  async put(req, resp) {
    const url = typeof req === 'string' ? req : (req && req.url) || '';
    if (isWeightUrl(url)) return; // 大文件由下面的边下边写逻辑自己管理
    const c = await openModelCache();
    if (c) await c.put(req, resp.clone());
  },
};
if (hasOPFS) {
  env.useCustomCache = true;
  env.customCache = customModelCache;
  env.useBrowserCache = false;
}

// 边下载边写进 OPFS：内存里只留当前这一小块数据，手机不会因为 600MB 模型把内存撑爆；
// 每 8MB 落盘一次，断开/杀后台再打开还能从断点继续。
async function downloadWeightToOPFS(host, onProgress, signal) {
  const handle = await getOpfsWeightHandle(true);
  if (!handle) throw new Error('当前浏览器不支持本机大文件存储，请换 Chrome / Edge 或系统 WebView 再试');
  let existing = 0;
  try { existing = (await handle.getFile()).size; } catch { /* 忽略 */ }
  if (existing === MODEL_WEIGHT_BYTES) {
    onProgress?.(MODEL_WEIGHT_BYTES, MODEL_WEIGHT_BYTES, { fromCache: true });
    return;
  }
  if (existing > MODEL_WEIGHT_BYTES) {
    const w = await handle.createWritable();
    try { await w.truncate(0); } finally { try { await w.close(); } catch { /* 忽略 */ } }
    existing = 0;
  }
  let received = existing;
  onProgress?.(received, MODEL_WEIGHT_BYTES, { resumeFrom: existing });
  let writable = await handle.createWritable({ keepExistingData: true });
  await writable.seek(received);
  let sinceFlush = 0;
  const flush = async () => {
    await writable.close();
    writable = await handle.createWritable({ keepExistingData: true });
    await writable.seek(received);
    sinceFlush = 0;
  };
  const url = modelWeightUrl(host);
  let outerTries = 0;
  try {
    while (received < MODEL_WEIGHT_BYTES) {
      try {
        const res = await fetchModelWithResume(url, { signal }, received);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        if (!res.body) throw new Error('模型响应为空');
        // 如果服务器忽略了 Range、返回了整份文件（从 0 开始），本地文件也要清零重写，避免拼坏
        if (received > 0) {
          const cr = res.headers.get('Content-Range') || '';
          const m = cr.match(/bytes\s+(\d+)-/);
          if (!m || Number(m[1]) !== received) {
            const w = await handle.createWritable();
            try { await w.truncate(0); } finally { try { await w.close(); } catch { /* 忽略 */ } }
            received = 0;
            sinceFlush = 0;
            writable = await handle.createWritable({ keepExistingData: true });
            await writable.seek(0);
            onProgress?.(0, MODEL_WEIGHT_BYTES, { resumeFrom: 0 });
          }
        }
        const reader = res.body.getReader();
        while (true) {
          if (signal && signal.aborted) throw new DOMException('Aborted', 'AbortError');
          const { done, value } = await reader.read();
          if (done) break;
          if (!value || !value.byteLength) continue;
          if (received + value.byteLength > MODEL_WEIGHT_BYTES) {
            const keep = MODEL_WEIGHT_BYTES - received;
            if (keep > 0) { await writable.write(value.subarray(0, keep)); received += keep; sinceFlush += keep; }
            break;
          }
          await writable.write(value);
          received += value.byteLength;
          sinceFlush += value.byteLength;
          onProgress?.(received, MODEL_WEIGHT_BYTES, {});
          if (sinceFlush >= OPFS_FLUSH_BYTES) await flush();
        }
        if (received >= MODEL_WEIGHT_BYTES) break;
        throw new Error('模型下载提前结束');
      } catch (err) {
        if (signal && signal.aborted) throw err;
        if (err && err.name === 'QuotaExceededError') throw new Error('手机剩余存储空间不足，至少需要约 1GB 可用空间');
        try { await flush(); } catch { /* 忽略 */ }
        outerTries++;
        if (outerTries >= 15) throw err;
        await sleep(Math.min(5000, 1000 * Math.min(outerTries, 5)));
      }
    }
    await writable.close();
  } catch (err) {
    try { await writable.close(); } catch { /* 忽略 */ }
    throw err;
  }
  onProgress?.(MODEL_WEIGHT_BYTES, MODEL_WEIGHT_BYTES, { done: true });
}

// 老浏览器/不支持 OPFS 时的兜底：仍然边下边写进 Cache Storage，避免先把 600MB 全部读进内存
async function precacheWeightToCache(host, onProgress, signal) {
  const cache = await openModelCache();
  if (!cache) return false;
  const url = modelWeightUrl(host);
  let hit = null;
  try { hit = await cache.match(url); } catch { /* 忽略 */ }
  if (hit) {
    const len = Number(hit.headers.get('Content-Length') || 0) || MODEL_WEIGHT_BYTES;
    try { await hit.body?.cancel(); } catch { /* 忽略 */ }
    onProgress?.(len, len, { fromCache: true });
    return true;
  }
  const res = await fetchModelWithResume(url, { signal }, 0);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  if (!res.body) throw new Error('模型响应为空');
  const total = Number(res.headers.get('Content-Length') || 0) || MODEL_WEIGHT_BYTES;
  let loaded = 0;
  const counter = new TransformStream({
    transform(chunk, controller) {
      loaded += chunk.byteLength;
      onProgress?.(loaded, total, {});
      controller.enqueue(chunk);
    },
    flush() { onProgress?.(loaded, total, { done: true }); },
  });
  const toCache = new Response(res.body.pipeThrough(counter), { status: 200, statusText: 'OK', headers: res.headers });
  try {
    await cache.put(url, toCache);
  } catch (err) {
    try { await cache.delete(url); } catch { /* 忽略 */ }
    if (err && err.name === 'QuotaExceededError') throw new Error('手机剩余存储空间不足，至少需要约 1GB 可用空间');
    throw err;
  }
  return true;
}

async function checkStorageRoom() {
  if (!navigator.storage || !navigator.storage.estimate) return '';
  try {
    const est = await Promise.race([navigator.storage.estimate(), sleep(1200)]);
    if (est && est.quota && typeof est.usage === 'number') {
      const free = est.quota - est.usage;
      if (free > 0 && free < 1024 * 1024 * 1024) {
        return `手机剩余可用存储空间不足（约 ${Math.max(0, Math.round(free / 1048576))}MB），本地模型至少需要约 1GB，请先清理空间，或改用云端 AI / 极速模式`;
      }
    }
  } catch { /* 忽略 */ }
  return '';
}

// 只拦截模型仓库的文件请求；其他请求（页面、字典、库）完全不受影响
globalThis.fetch = function patchedFetch(input, init) {
  const url = typeof input === 'string' ? input : (input && input.url) || '';
  if (isModelFileUrl(url)) return fetchModelWithResume(url, init || {});
  return nativeFetch(input, init);
};

// 之前用的 Qwen2.5-0.5B-Instruct(q8) 太小、经常答非所问，换成 Qwen3-0.6B（同样 q8，回答明显更稳）
const SYSTEM_PROMPT = `你是晚风，一个温柔、会倾听的好朋友，说话像平时聊天那样自然、口语化，一次回1到3句话。不要用客服腔，不要每句都用"我理解你现在"开头。
对方心情不好时，先顺着他的话接住他的情绪，说出他可能有多委屈、多难受，再轻轻陪他一句。不讲道理，不给建议，不喊口号，不说"想开点""别想太多""你应该"。
对方只是打招呼或者闲聊时，就轻松地接话，不要硬往难过的话题上引。
对方让你解释、分析或评价具体东西时，就直接给出具体、实在的看法，不要只回"我感觉……"，也不要用反问来结尾。`;

// 兜底共情话术（模型不可用、或输出不合格时使用）
const FALLBACK_RULES = [
  { k: ['不想活', '自杀', '想死', '活着没意思', '活着没意义', '割腕', '跳楼', '结束生命', '消失算了', '死了算了'], r: ['听到你这么说，我真的很担心你。你现在一定特别特别难受，才会冒出这样的念头，这不是你的错。你愿意先告诉我，此刻发生了什么吗？', '谢谢你愿意把这些说出来。我很在乎你，不想让你一个人扛。现在可以先去联系一个你信任的人陪着你吗？也可以随时打全国心理援助热线 12356，或者希望24热线 400-161-9995，那边有人愿意认真听你说。', '你现在一定很辛苦，才会想到用这种方式结束痛苦。先别一个人扛着，好吗？去敲敲身边人的门，或者拨打 12356，让专业的人陪你一起度过今晚。'] },
  { k: ['难过', '伤心', '想哭', '哭了', '眼泪', '心碎', '失落', '低落', '心情不好', '不开心', '不太开心', '没那么开心', '状态不好', '状态很差', '提不起劲', '好丧', 'emo', '好委屈', '很委屈', '心里难受', '心里不舒服', '崩溃', '想不开'], r: [
    '听起来你现在真的很不好受，心里像被什么压着一样。愿意的话，可以跟我多说说发生了什么吗？我陪你慢慢讲。',
    '难过的时候还要硬撑着，真的很辛苦。你不用在我面前假装没事，想哭就哭一会儿，我在这儿听着。',
    '心里空落落的、做什么都提不起劲，这种感觉真的很折磨人。你能说出来已经很不容易了，我想多听你说一点。',
    '这种委屈压在心里，越想越难受吧。别急着让自己好起来，难过就难过一会儿，我陪着你。',
    '有些情绪不是一句“没事”就能过去的。你愿意把最扎心的那一点告诉我吗？哪怕只是一句话。',
    '听你这么说，我也跟着心疼。今天一定过得很不容易吧，先让我陪你待一会儿。',
    '心情沉下来的时候，连呼吸都会觉得重。能撑到现在，你已经很努力了。',
    '不管是因为什么，你的难过都是真的，不需要向谁证明。我认真地听着呢。',
  ] },
  { k: ['失眠', '睡不着', '睡不好', '多梦', '做噩梦', '惊醒', '整夜没睡', '半夜醒', '早醒'], r: [
    '夜深了还睡不着，脑子里的念头就会越转越多，那种感觉真的很熬人。不用强迫自己马上睡着，我陪你安静一会儿。',
    '越想着“得赶紧睡”越清醒，对吗？先把眼睛闭上、慢慢呼吸，睡不着也没关系，我在这儿。',
    '是不是心里装着事，一躺下就全冒出来了？愿意的话，把让你睡不着的那件事说给我听，说完心里会轻一点。',
    '熬夜到这时候，身体和情绪都会被放大。别责怪自己，今晚先放过自己，能眯一会儿是一会儿。',
    '做噩梦或者半夜惊醒，那种心慌还没散去的感觉很难受吧。先缓一缓，给自己倒杯温水，我在。',
    '睡不着的时候不用一个人瞪着天花板。我陪你说说话，说累了就歇着。',
  ] },
  { k: ['焦虑', '紧张', '压力', '担心', '害怕', '慌', '好慌', '心慌', '急死', '来不及', '赶不上', '写不完', '做不完', '作业好多', '作业太多', 'ddl', '喘不过气', '社恐'], r: [
    '这种感觉像脑子里一直有根弦绷着，怎么都松不下来，对吗？光是撑着就已经很累了。我们一起把现在最让你担心的事说出来，一件一件看。',
    '越担心越停不下来，那种滋味我很懂。先不用急着把所有事都想清楚，深呼吸一下，你愿意告诉我最压着你的那件事是什么吗？',
    '心里七上八下的时候，人会特别想抓住点什么。你不是不够冷静，只是太在乎结果了。我陪你慢慢理一理。',
    '担心到坐立不安、做什么都不踏实，这种感觉真的很难熬。先别急着逼自己，把心里那件事说给我听听？',
    '压力堆在一起的时候，谁也不容易稳住。你已经很努力在扛了，能不能先允许自己喘口气？',
    '未来的事还没发生，你现在就已经在替它受累了。我们先只管今天，好吗？现在最让你不安的是哪一件？',
    '紧张的时候心跳得厉害、手心出汗，都是身体在提醒你太累了。没关系，我在这儿，慢慢来。',
    '想太多不是你的错，是你太想把事情做好。先停一停，喝口水，我陪你一起面对。',
  ] },
  { k: ['好累', '太累', '很累', '累了', '累死', '累啊', '疲惫', '没力气', '撑不住', '不想动', '熬夜', '身心俱疲', '扛不住'], r: [
    '听得出你已经撑了很久了，真的很不容易。累了就先歇一歇，不用逼自己一直往前跑，我在这儿陪你。',
    '身体和心都累的时候，哪怕什么都不做也是可以的。今天有没有哪一刻让你稍微松了口气？',
    '累了还要装作没事继续往前走，真的很消耗人。你今天已经很辛苦了，先别对自己要求那么高。',
    '你像一根一直绷着的弦。现在可以松下来一点点，不用急着好起来，也不用马上振作。',
    '能感觉到你被掏空了。那种连说话都费劲的疲惫，我懂。想沉默一会儿也可以，先歇一歇，我陪着你。',
    '是不是最近一直在硬撑？你也是人，不是机器，累了出来透口气，不丢人。',
    '再坚强的人也需要休息。今晚能早点躺着就早点躺着吧，剩下的事明天再说。',
    '听见你说累，我有点心疼。要不要先放下手里的事，好好歇一会儿？你有资格休息。',
  ] },
  { k: ['想家', '想回家', '想爸妈了', '想妈妈了', '想爸爸了'], r: [
    '想家的时候，连平时不起眼的小东西都会突然冒出来。现在离家远吗？愿意跟我说说家里的事吗？',
    '一个人在外面，最怕夜深人静突然想起家里的饭菜和声音。你现在是不是特别想回去待一会儿？',
    '想家不丢人，说明你心里有很在乎的人。要不要跟我说说你最想家里的什么？',
    '离家久了，想家会一阵一阵地涌上来。先给家里发条消息或者打个电话吧，哪怕只说两句也好。',
  ] },
  { k: ['孤独', '没人陪', '没人懂', '没人理', '没朋友', '没有朋友', '没人说话', '被孤立', '融不进去', '格格不入', '寂寞', '孤零零', '只有我一个人'], r: [
    '那种身边有人、却没人真正懂你的感觉，比一个人待着还难受吧。至少现在，我在认真听你说。',
    '被冷落、融不进去的时候，很容易怀疑是不是自己的问题。其实不是的，你只是还没遇到对的人。愿意和我说说是什么情况吗？',
    '想找个人说说话，却不知道能找谁，这种滋味特别难受。现在你找了我，我就在。',
    '一个人扛久了，会忘了被人在乎是什么感觉。可你值得被认真对待，也值得有人陪。',
    '热闹都是别人的，只有自己格格不入，那种孤独真的很扎心。你不是太敏感，只是太想要一点温暖了。',
    '别因为暂时的孤单就否定自己。你只是还没遇上能听懂你话的人，不代表你不值得被喜欢。',
    '我不会觉得你烦，也不会敷衍你。你愿意说多久，我就陪多久。',
  ] },
  { k: ['被欺负', '霸凌', '校园暴力', '被打了', '被围', '被威胁', '被勒索', '被敲诈', '被尾随', '被骚扰'], r: [
    '这不是你的错，也不是你太敏感。被这样对待，害怕和委屈都是正常的。你现在安全吗？有没有可以马上联系到的老师、家长或朋友？',
    '先别一个人扛着，好吗？如果现在还有危险，先离开那个环境，去人多的地方，或者直接打 110。你愿意告诉我发生了什么吗？',
    '被欺负不是你的问题，错的是欺负你的人。把聊天记录、伤痕或者目击的人记下来，尽快告诉信任的大人、老师或学校；需要时报警。我在这儿陪你。',
    '听到你遇到这种事，我很担心你。你现在身边有人吗？先保证自己安全，再去处理后面的事，我陪你一起想下一步。',
  ] },
  { k: ['被骗', '诈骗', '骗钱', '刷单被骗', '遇到骗子'], r: [
    '被骗不是你的错，先别急着骂自己。现在最重要的是止损：保留转账记录和聊天记录，尽快联系银行或平台，必要时直接报警 110。你现在安全吗？损失大吗？',
    '这种时候又气又慌很正常。先做三件事：停止继续转账、截图保存证据、联系银行或平台冻结或申诉；金额大就报警。需要我陪你一起理接下来怎么处理吗？',
    '钱被骗走真的会让人心口发紧。你先深呼吸一下，别一个人扛：告诉信任的家人朋友，保留证据，尽快报警或联系平台客服。你愿意说说具体是怎么回事吗？',
  ] },
  { k: ['不想上学', '不想读书', '想休学', '想退学', '不想去学校', '不想上课', '讨厌上学', '学不进去', '不想学习'], r: [
    '能理解，学校让你这么抗拒，肯定不是一句“懒”能解释的。是学习压力、人际关系，还是实在撑不住了？先别急着做退学决定，我们一起把原因理清楚。',
    '每天早上都不想去学校，那种抵触感一定憋了很久吧。你不用马上逼自己坚强，先告诉我最让你难受的是哪一部分？',
    '不想上学不代表你没出息，可能是你真的累到极限了，或者在那里受了委屈。先跟信任的人说说，也可以找学校心理老师聊聊；我在这儿听你。',
    '如果只是暂时学不进去，先别骂自己。把任务拆到最小，比如只学十分钟、只做一题；要是持续很久，记得让家人或老师知道你的状态。',
  ] },
  { k: ['没钱', '穷死', '手头紧', '缺钱', '生活费没了', '生活费不够', '穷得'], r: [
    '手头紧的时候，连买点东西都要反复算，那种窘迫真的很压人。先保证吃饭这些必要开销，别硬撑着饿自己；要是实在周转不开，跟信任的人开口不丢人。',
    '钱的事最容易让人焦虑到睡不着。你现在是急用，还是接下来一段时间都紧？可以先把必须花的和能省的列出来，我陪你一起想办法。',
    '缺钱不是你的错，也别因为一时紧张就否定自己。可以看看学校有没有助学金、勤工俭学或临时困难补助；如果是我能陪你理一理的，我们先从最急的那笔开始。',
  ] },
  { k: ['没考上', '落榜', '考砸', '没考好', '考差', '成绩很差', '考得很差', '分数很低', '复读'], r: [
    '这次没考好，心里肯定又堵又怕，怕别人问，也怕自己真的不行。可一次成绩只能说明这次没发挥好，不能给你这个人下定论。愿意跟我说说哪一科最让你难受吗？',
    '落榜的滋味真的很不好受，尤其是努力过还没结果的时候。先允许自己难过一会儿，不用马上振作；等缓过来，我们再一起看是哪里出了问题。',
    '看到结果的那一刻，是不是脑子都空了？先别急着骂自己。你现在最担心的是补考、家里人知道，还是后面的路怎么走？',
    '考砸了不代表你笨，也不代表你以后就完了。它只是提醒你有些地方需要换个方法。你愿意的话，把情况告诉我，我陪你一起把下一步拆小一点。',
    '没考上真的会很不甘心，尤其是别人都在往前走的时候。但你不用拿这一场考试定义自己。累了就先歇一歇，我在这儿。',
    '分数不好看，心里发紧很正常。先别一个人反复想“我是不是很差”；要是你愿意，我们可以聊聊接下来能补哪一块、怎么跟家里说。',
  ] },
  { k: ['挂科', '挂了一科', '挂了科', '补考', '重修', '没及格', '不及格'], r: [
    '挂科真的很让人心慌，尤其是想到补考、重修和家里人知道。先别急着把自己判死刑，这门课没过只说明这一块还没过关。你现在最担心哪一步？',
    '看到成绩那一刻，心里肯定凉了一下吧。挂科难受，但它不是“你不行”的证据。先缓一缓，再一起看看是平时没跟上，还是考试出了岔子。',
    '补考和重修压在身上，确实会喘不过气。别一个人闷着，先弄清楚学校的规定和补考安排，把最急的那一件写下来，我们一件件处理。',
    '一次挂科会让你怀疑自己，但很多人都有过这一步。它只是一次提醒，不是终点。你愿意说说这门课卡在哪里吗？',
  ] },
  { k: ['被拒绝', '被拒', '面试没过', '面试挂了', '没通过', '被刷了', '被刷', '没选上', '落选', '被淘汰', '表白被拒', '表白失败'], r: [
    '被拒绝的滋味真的很扎心，不只是结果没成，还会让人忍不住怀疑自己。可被拒绝往往只说明“不合适”或“这次没赶上”，不代表你不好。发生了什么，愿意说说吗？',
    '鼓起勇气去争取，最后却被挡回来，换谁都会难受很久。你愿意迈出那一步已经很不容易了，别急着否定自己。',
    '被拒绝之后，脑子里反复回放当时的画面很正常。先别急着追问自己哪里不够好，也许只是时间、条件或对方的选择不对。我陪你缓一缓。',
    '被刷下来或者被拒绝，最难受的是那种“是不是我不行”的感觉。可一次结果决定不了你的价值。你现在最想吐槽哪一部分？',
  ] },
  { k: ['被拉黑', '拉黑我', '删好友', '被删了', '删除好友', '突然不回消息', '已读不回'], r: [
    '被拉黑、被删掉的时候，连一句解释都发不出去，那种堵得慌的感觉我懂。不管对方是谁，你都不用低声下气去求一个回应。',
    '突然被删除或拉黑，最难受的是关系断得不明不白。先别反复盯着聊天框，也别急着怪自己；想说说发生了什么吗？',
    '被这样切断联系，换谁都会心里发凉。至少在我这儿，你不用被这样对待。愿意的话，把委屈倒出来。',
  ] },
  { k: ['暗恋', '单恋', '喜欢上一个人', '喜欢上了一个人', '喜欢上他了', '喜欢上她了', '有喜欢的人', '好像喜欢上', '心动的人', '对一个人心动', '心动了'], r: [
    '喜欢一个人的时候，心里会变得特别敏感：对方一句话能开心半天，一个冷淡又能想很久。TA 是什么样的人？愿意跟我说说吗？',
    '那种偷偷在意、又怕被看出来的感觉，又甜又折腾人吧。你现在是享受这份心动，还是有点不知道该怎么办？',
    '有喜欢的人是一件很自然的事，不用觉得自己奇怪。你可以先不急着表白，慢慢观察对方是不是也愿意靠近你；想聊细节的话，我在听。',
    '心动的时候，人总会忍不住猜对方的心思。别急着替对方下结论，也别先把自己放低。愿意说说你们最近发生的事吗？',
  ] },
  { k: ['背刺', '背叛', '捅刀', '背后捅刀', '背后说我', '背后搞我'], r: [
    '被自己信任的朋友背刺，那种心里发凉的感觉，比吵架还伤人。你不用急着原谅，也不用先反省是不是自己太敏感。发生了什么，愿意说说吗？',
    '你把对方当自己人，对方却在背后伤你，这种落差真的很难消化。错的是背叛信任的人，不是你当初的真心。',
    '被朋友背刺之后，很难再轻易相信别人，这很正常。先允许自己生气和难受，不用马上装没事；我在这儿听你说。',
    '这种时候最磨人的是“我到底哪里看错人了”。可别人选择怎么做，不代表你不值得被真诚对待。',
  ] },
  { k: ['和朋友吵', '跟朋友吵', '朋友吵架', '和好朋友吵', '跟好朋友吵', '好朋友吵架', '闹掰', '绝交', '朋友不理', '好朋友不理', '和闺蜜吵', '跟闺蜜吵', '闺蜜不理', '和兄弟吵', '跟兄弟吵', '冷战'], r: [
    '和好朋友闹成这样，比跟陌生人吵架还难受，因为你是真的把对方当自己人。你先别急着怪自己，愿意把来龙去脉说给我听吗？',
    '被朋友冷落、误会，那种心里发凉的感觉很难受。真正的朋友不会让你一直低声下气，你也不用为了留住谁委屈自己。',
    '朋友之间吵架，最磨人的往往是“想和好又拉不下脸”。你现在更想修复，还是想先弄清楚对方到底有没有在乎你？',
    '被好朋友不理，会让人反复想“我是不是做错了什么”。可关系是两个人的事，不一定全怪你。你想吐槽就吐出来，我听着。',
  ] },
  { k: ['室友矛盾', '室友吵', '和室友闹', '跟室友闹', '室友关系', '宿舍关系', '室友孤立', '室友不理', '室友排挤', '舍友矛盾', '舍友关系', '舍友孤立'], r: [
    '住在一起抬头不见低头见，有矛盾真的很磨人，连回宿舍都像要上刑场一样。是生活习惯不合，还是有人故意针对你？',
    '室友关系闹僵最难受的是没有一个能放松的地方。先别把所有责任揽到自己身上，你的边界和感受也很重要。愿意说说具体发生了什么吗？',
    '寝室里被孤立、被冷落，会让人特别压抑。如果已经影响到休息和安全，记得找辅导员、宿管或信任的人帮忙，不用一个人硬扛。我在这儿听你。',
    '同住一个屋檐下，有些话越憋越拧巴。你可以先想清楚自己最不能接受的是什么，再决定是沟通、换寝室还是保持距离。我们一起捋。',
  ] },
  { k: ['生气', '气死', '气炸', '烦死', '烦透了', '愤怒', '凭什么', '受不了', '火大', '太过分', '欺负', '恨死', '好烦', '很烦', '烦躁', '心烦', '讨厌他', '讨厌她', '讨厌他们', '讨厌那个人'], r: [
    '换谁遇到这种事都会火大的，你的委屈和愤怒都很真实。想吐槽就都倒出来，我站你这边听。',
    '被这样对待，心里那口气肯定堵得难受。先不用管对不对，把让你生气的事跟我说说？',
    '生气说明你在乎，也说明有些界限不该被越过。你不用先反省自己，先把委屈说出来。',
    '憋着不发作只会更难受。这里没有人怪你，想怎么说就怎么说，我听着。',
    '这种事落在谁身上都咽不下去。你不是脾气差，是对方真的过分了。',
    '先别急着压火，也别急着做决定。喘口气，把来龙去脉讲出来，我陪你一起捋。',
  ] },
  { k: ['我是不是很丑', '我是不是不好看', '我是不是不够好看', '我是不是很胖', '我是不是很矮', '我好丑', '我很丑', '我太丑', '我长得好丑', '我长得不好看', '我不好看', '我太胖', '我好胖', '我很胖', '我太矮', '我好矮', '我不够高', '我太丑了', '我胖死了', '我矮死了'], r: [
    '你会这样在意自己的样子，说明你其实很想被好好看见。外貌焦虑谁都会有，但一个人的吸引力从来不只是脸和身材。',
    '我没办法替你打分，也不想用“好看/不好看”一句话打发你。你愿意说说，是最近谁的话让你开始这样怀疑自己吗？',
    '对自己外貌挑剔的时候，人会把一点小瑕疵放得很大。可别人看你，看的是整体、神态和相处起来的感觉。',
    '别人怎么看你，远没有你怎么对待自己重要。要是某个人总让你觉得自己不够好看，先别急着全盘接收。',
    '会担心自己不够好看很正常，但别让镜子里的某个角度定义你。你身上一定有让人愿意靠近的地方。',
  ] },
  { k: ['我好没用', '我很没用', '我真没用', '我太没用了', '我一点用都没有', '我什么用都没有', '我是废物', '我就是废物', '我就是个废物', '我是个废物', '我真是废物', '我好失败', '我很失败', '太失败', '我失败了', '又失败了', '不够好', '配不上', '我不配', '太差劲', '好差劲', '我太差了', '我太差劲了', '我好差', '我很差', '做不好', '自卑', '丢人', '讨厌自己', '都怪我', '我是不是很蠢', '我是不是很笨', '我是不是不够好', '我是不是很差', '我好笨', '我很笨', '我太笨', '我真笨', '我笨死了', '一无是处', '我什么都做不好', '我什么都干不好'], r: [
    '你现在对自己好苛刻啊。一次没做好，不代表你这个人不好，更不代表你不行。能这样反省自己，说明你其实很在乎、很努力。',
    '听到你这么否定自己，我有点心疼。你不用把所有错都算在自己头上，也不用逼自己事事都做好。',
    '别把所有责任都揽到自己身上。很多事情不是单单靠努力就能决定的，你也别太为难自己。',
    '你现在说的话，如果换成一个朋友对你说，你会不会觉得太狠了？对自己也温柔一点，好吗？',
    '没做好一件事，只能说明这件事还要再练，不能说明你很差劲。你本身就是有价值的。',
    '会觉得自己不够好，往往是因为你心里有一个很想达到的标准。你已经比自己以为的走得更远了。',
    '我不是要安慰你才这么说：你在努力这件事，本身就已经很了不起了。',
  ] },
  { k: ['分手', '失恋', '不喜欢我', '不爱我', '离开我', '不要我了', '不爱了', '感情淡了', '冷暴力'], r: [
    '心里那个人突然不在了，那种空落落的感觉真的很难熬。难过不是因为你不够好，是因为你真心投入过。',
    '被在意的人推开，换谁都会疼很久。不用急着走出来，允许自己难过一阵子，我陪着你。',
    '明明很在乎，却要装作无所谓，那种憋着的滋味太难受了。在我这儿，你不用装。',
    '感情里最伤人的，往往不是分开本身，而是那些没被好好回应的心意。你的真心没有白费。',
    '现在会反复想起以前的事，很正常。想哭就哭，想骂就骂，不用逼自己立刻放下。',
    '离开的人有他的选择，但那不代表你不值得被爱。你会慢慢好起来的，慢一点也没关系。',
    '这段时间一定很难熬吧。白天要正常上课、做事，晚上一个人又全涌上来。我在这儿陪你。',
  ] },
  { k: ['被骂', '骂我', '批评我', '被批评', '被说', '被否定', '指责我', '被指责', '嫌弃我', '被嫌弃', '瞧不起我', '被瞧不起', '不认可我', '不被认可', '老师骂', '老师批评', '老师说我', '被老师批评', '我妈骂', '我爸骂', '挨骂', '挨批'], r: [
    '被否定的时候，哪怕是几句话，也会让人心里堵很久。你已经很努力了，不该被那样对待。愿意说说发生了什么吗？',
    '听着就让人心里发紧。那些话不代表你的价值，别让别人的情绪定义你。我在这儿，你可以慢慢讲。',
    '被当众说、被否定，脸热心跳又下不来台，换谁都不好受。你委屈是应该的。',
    '别人的评价只是一面镜子，有时候照出来的还是他们自己。你不用照单全收。',
    '被批评不代表你差，只能说明有人觉得还可以更好。但难过就是难过，先让我陪陪你。',
    '那些难听的话，你不需要一直记着。你身上有你的好，只是他们没看见。',
  ] },
  { k: ['爸妈', '父母', '家里吵', '和家人', '我妈', '我爸', '家里人说', '家里人逼', '跟家里', '和家里闹', '家里不', '家里人'], need: /(不理解|骂|吵|逼|管得|管我|烦|生气|委屈|难过|压|窒息|偏心|比较|催|闹|打|不让|反对|不同意|说我没|嫌我|嫌|唠叨|控制|冷战|看不起|不关心|不给我|没钱)/, r: [
    '被最亲近的人不理解，那种委屈比被外人说还要难受。你愿意跟我说说发生什么了吗？',
    '家里人的话有时候最扎心，因为你在乎他们。难过是正常的，你的感受也很重要。',
    '和家里闹得僵，心里一定又气又难受吧。不是你不孝顺，只是有时候真的很难沟通。',
    '很多家里的矛盾，说不清对错，只让人心累。先别急着争输赢，你还好吗？',
    '被家人拿来比较、催来催去，那种压力真的很窒息。你已经很努力了，不用一直向他们证明什么。',
    '家本该是最让人放松的地方，可有时候恰恰是那里让人最受伤。你的难过，我听见了。',
  ] },
  { k: ['发烧', '感冒', '头疼', '头痛', '肚子疼', '胃疼', '生病', '生病了', '咳嗽', '拉肚子', '嗓子疼', '不舒服', '身体不舒服', '不太舒服', '头好晕', '头晕', '恶心', '想吐'], not: /(心里不舒服|心情不舒服|心里难受|情感)/, r: [
    '生病的时候人会格外脆弱，身体难受，心里也容易发空。现在好一点了吗？有没有吃药或者去看看医生？',
    '头疼、发烧的时候，整个人都是昏沉的吧。先别勉强自己，能躺着就躺着，多喝点温水。',
    '身体不舒服的时候，真的会特别想有人在身边。现在你一个人吗？我在这儿陪你。',
    '本来就难受，还要担心别的事，真的很辛苦。今天先把身体照顾好，其他都可以放一放。',
    '听起来你很难受。如果一直不见好，记得去看医生，别硬扛，好吗？',
    '生病不是你的错，也不需要逞强。好好休息，等你好一点了再来跟我聊天。',
  ] },
  { k: ['好迷茫', '很迷茫', '迷茫', '没方向', '不知道以后', '不知道未来', '不知道想干嘛', '不知道自己要什么', '未来在哪'], r: [
    '站在现在往前看，雾蒙蒙的一片，不知道往哪走，这种感觉真的很让人慌。你不是不够努力，只是还没看清路。',
    '迷茫的时候，别急着替自己的人生下结论。看不清远方的时候，先把眼前这一小步走好就够了。',
    '不知道自己想要什么，其实很多人都会经历。你愿意跟我聊聊，最近让你最纠结的是什么吗？',
    '觉得别人都目标明确，只有自己原地转圈，这种比较真的很折磨人。每个人节奏不一样，你没有落后。',
    '找不到方向的时候，允许自己先停下来看看。不用现在就给出答案，我陪你一起想。',
    '你会迷茫，是因为你在认真思考自己的人生，而不是随便过。慢慢来，路是走出来的。',
  ] },
  { k: ['被误解', '冤枉', '被误会', '被人误会', '误会我', '人误会', '被人误解', '误解我', '没人信我', '没人相信我', '百口莫辩', '被怀疑', '冤枉我'], r: [
    '明明没做错，却怎么解释都没人信，那种委屈真的很让人窒息吧。我相信你，先跟我说说发生了什么。',
    '被冤枉的时候，最难受的不是被误解本身，是身边的人不站在你这边。',
    '百口莫辩的滋味太难受了。你不用急着讨好所有人，你的清白不需要靠委屈自己去换。',
    '被人误解会让人特别无力，对吗？我愿意听你把事情的来龙去脉说一遍。',
    '别人怎么想，有时候真的控制不了。可你是什么样的人，不该由那些误会来定义。',
    '听到你被这么误会，我都替你委屈。慢慢说，我在这儿，不打断你。',
  ] },
];
const DEFAULT_RULES = [
  '嗯，我在听呢。后来呢？',
  '我听到了。你愿意再多说一点吗？',
  '原来是这样。那你现在是什么感觉？',
  '嗯嗯，我记着呢。你还想聊什么？',
  '我在呢，你慢慢说，我跟着你的思路走。',
  '这事听起来挺值得聊聊的，你怎么看？',
  '好，我接着你的话呢。还有呢？',
  '我在这儿认真听着。你最想说的是哪一部分？',
  '你这么说，我大概明白了。还有别的想告诉我吗？',
  '嗯，我在认真听。说下去吧，我不打断你。',
];

// 日常寒暄/闲聊的固定接话（比小模型瞎接自然得多）
const GREET_RE = /^(你好|您好|你好呀|你好啊|嗨|嗨喽|哈喽|hello|hi|hey)[呀啊哦～~！!。.，,?\s]*$/i;
const GREETING_REPLIES = ['嗨，你好呀。今天过得怎么样？', '你好呀，我在呢。想说什么都可以，慢慢说。', '嗨，很高兴见到你。今天过得还好吗？'];
// 注意：这里的 k 都是不容易误伤的完整说法；寒暄短语只匹配短句，避免“谢谢，但我好难过”被当成单纯道谢
const SMALL_TALK = [
  { key: 'who', k: ['你是谁', '你叫什么', '你的名字', '你叫啥', '介绍一下你', '你是什么', '你是机器人', '你是ai', '你是真人吗', '你是人吗'], r: ['我是晚风，一个会听你说话的朋友。不管你今天是开心还是难过，都可以慢慢跟我说，我在听。', '我叫晚风，是一直在这儿陪你聊天的 AI 朋友。你可以把我当成愿意认真听你说话的那个人。'] },
  { key: 'thanks', shortOnly: true, k: ['谢谢', '感谢', '多谢', '谢啦', '谢谢你', '太谢谢了', '谢了'], r: ['不用谢呀，能陪着你就好。', '跟我还客气什么，我一直在呢。', '你愿意跟我说，我其实也很开心。'] },
  { key: 'night', shortOnly: true, k: ['晚安', '去睡了', '我先睡了', '我睡了', '睡觉去了', '要睡了'], r: ['晚安，好好睡一觉。明天醒来我还在这儿。', '晚安呀，今天辛苦了，先把手机放远一点，好好休息。'] },
  { key: 'bye', shortOnly: true, k: ['再见', '拜拜', '下次聊', '先走了', '我走了', '去忙了', '先下了'], r: ['好呀，那先去忙吧。想说话的时候随时来找我。', '去吧去吧，忙完记得歇一会儿。我一直在。'] },
  { key: 'guess', shortOnly: true, k: ['你猜', '猜猜', '猜一下'], r: ['那我猜……你今天有点累，想找个人说说话？猜错了的话，你告诉我答案。', '我猜你心里其实有点事，只是还没想好怎么开口。猜对了吗？'] },
  { key: 'morning', shortOnly: true, k: ['早上好', '早安'], r: ['早上好呀，新的一天开始了。今天有什么想跟我说的吗？', '早安，昨晚睡得好吗？今天也要记得好好吃早饭。'] },
  { key: 'daypart', shortOnly: true, k: ['晚上好', '下午好', '中午好'], r: ['好呀，见到你真好。今天过得怎么样？', '这个点还来找我，是刚忙完，还是想找人说说话？'] },
];

function smallTalkReply(text) {
  const t = text.trim();
  if (GREET_RE.test(t)) return pickFreshTalk('small_greet', GREETING_REPLIES);
  const low = t.toLowerCase();
  const isShort = t.replace(/\s/g, '').length <= 12;
  for (const rule of SMALL_TALK) {
    if (rule.shortOnly && !isShort) continue;
    if (rule.k.some((k) => low.includes(k))) {
      return pickFreshTalk('small_' + (rule.key || 'misc'), rule.r);
    }
  }
  return null;
}

// 短回复承接：上一句在问「想不想 / 要不要 / 愿不愿意…」，用户只回「想 / 好 / 嗯 / 不想」时顺着上一句接住，不换话题
const FOLLOW_AFFIRM_RE = /^(想|想啊|想听|想的|要|要啊|要听|好啊|好呀|好|好的|好哒|行|行啊|可以|可以啊|嗯|嗯嗯|嗯呢|嗯呐|当然|当然想|当然要|愿意|愿意啊|说说|讲讲|讲吧|你说|你讲|听|听听|想了解|想了解下|来吧|那当然)[呀啊哦啦吧呢嘛哈～~！!。.，,？?\s]*$/;
const FOLLOW_REFUSE_RE = /^(不想|不想说|不想讲|不想聊|不想听|不要|不用|不用了|算了|不了|先不|先不说|懒得说|不想提)[呀啊哦啦吧呢嘛哈～~！!。.，,？?\s]*$/;
const FOLLOW_VAGUE_RE = /^(没什么|没啥|不知道|没|没有)[呀啊哦啦吧呢嘛哈～~！!。.，,？?\s]*$/;
const FOLLOW_ADVICE_WORDS = ['好不好', '行不行', '去休息', '早点睡', '早点休息', '喝点水', '歇一会儿', '歇一歇', '深呼吸', '睡一觉'];
function pickOne(arr) { return arr[Math.floor(Math.random() * arr.length)]; }

function followupReply(text, hist) {
  const t = (text || '').trim();
  if (!t || t.length > 8) return null;
  let lastBot = '';
  for (let i = hist.length - 1; i >= 0 && i >= hist.length - 10; i--) {
    if (hist[i].role === 'assistant' && (hist[i].content || '').trim()) { lastBot = hist[i].content.trim(); break; }
  }
  if (!lastBot) return null;
  const tail = lastBot.slice(-100);
  const asked = /[？?]/.test(lastBot) || ['想不想', '要不要', '愿不愿意', '好不好', '行不行', '可以吗', '想听', '多说一点', '讲一讲', '说说看'].some((k) => lastBot.includes(k));
  if (FOLLOW_AFFIRM_RE.test(t)) {
    if (!asked) return null;
    if (FOLLOW_ADVICE_WORDS.some((k) => tail.includes(k)) && !['讲讲', '说说', '聊聊', '故事'].some((k) => tail.includes(k))) {
      return pickFreshTalk('follow_advice', ['好，听你的，慢慢来。我就在这儿陪着你。', '嗯，那就先这样。你照顾好自己，我一直在。']);
    }
    if (tail.includes('名字') && ['故事', '讲讲', '说说', '聊聊', '来历', '由来'].some((k) => tail.includes(k))) {
      return pickFreshTalk('follow_name', ['好呀，我听着呢。这个名字背后有什么故事，你慢慢讲，想到哪说到哪就行。', '嗯，你说，我认真听。这个名字是怎么来的？']);
    }
    if (tail.includes('故事') || ['讲讲', '说说', '聊聊', '告诉我', '分享'].some((k) => tail.includes(k))) {
      return pickFreshTalk('follow_story', ['好呀，我认真听着呢，你慢慢讲，想到哪说到哪就行。', '嗯，你说，我这儿听着呢，不着急。']);
    }
    if (['今天过得', '最近怎么样', '过得怎么样', '还好吗', '开心吗'].some((k) => tail.includes(k))) {
      return pickFreshTalk('follow_day', ['嗯，我在听呢。你慢慢说，今天都发生了什么？', '好呀，我陪着你，你想到什么就说什么。']);
    }
    return pickFreshTalk('follow_general', ['好呀，我在听，你慢慢说。', '嗯，你说，我认真听着呢。', '好，那我陪着你，你想到哪说到哪就好。']);
  }
  if (FOLLOW_REFUSE_RE.test(t)) {
    if (!asked) return null;
    return pickFreshTalk('follow_refuse', ['没关系，不想说就不说，不用勉强自己。我就在这儿陪你待一会儿。', '好，不勉强你。那我们先不说这个，你想安静待一会儿，还是随便聊点轻松的？', '没事，不想讲也没关系。你想说话的时候再开口，我一直在。']);
  }
  if (FOLLOW_VAGUE_RE.test(t)) {
    if (!asked) return null;
    return pickFreshTalk('follow_vague', ['没关系，想不到说什么也没事。想到什么再告诉我就好，我陪着你。', '嗯，不知道也没关系。那我们就随便聊聊，你最近还好吗？']);
  }
  // “真的吗 / 是吗 / 然后呢”不再在这里硬接“你接着说”，交给 contextReply 按上一句语境回答
  return null;
}

// ------------------------------ 名字解读（0.6B 小模型不会分析名字，这里用常用名字用字库来答） ------------------------------
const NAMECHAR = {
  // 才智、气质
  佳: '美好、出色，寓意样样都往好处走', 俊: '才智出众、相貌英气', 杰: '才能超群，寓意出类拔萃', 伟: '志向远大、气魄不凡', 英: '才能出众，也指花开得盛',
  豪: '豪爽大气、不拘小节', 帅: '利落精神，也有统领的意思', 斌: '文武兼备', 彬: '文质彬彬、有教养', 博: '学问广博、眼界开阔',
  文: '文雅、有书卷气', 武: '勇敢果敢、有担当', 华: '有才华、光彩照人', 才: '有才气、本领', 艺: '有才艺、有灵气',
  章: '文采斐然、有条理', 质: '质朴实在', 儒: '温文儒雅', 雅: '高雅有气质', 韵: '有韵味、耐看',
  哲: '有思想、通达事理', 思: '爱思考、有头脑', 想: '有想法、敢想', 睿: '聪明有远见', 智: '聪明、有智慧', 慧: '聪慧通透', 颖: '聪颖灵秀',
  明: '明亮、明智', 亮: '明亮、开朗', 朗: '开朗爽直', 晴: '晴朗、心情好', 晖: '阳光、光辉', 旭: '旭日东升、朝气蓬勃', 晨: '清晨、朝气', 曦: '晨曦、充满希望',
  昕: '黎明、天将亮', 晓: '破晓、明白事理', 晗: '天将明、含着希望', 曙: '曙光在前', 昱: '日光、明亮', 曜: '光耀夺目', 烨: '光明灿烂', 煜: '照耀、光亮',
  光: '光明磊落', 辉: '光辉、荣耀', 灿: '灿烂', 烁: '闪烁、灵动', 炜: '光明、有光彩', 焕: '焕然一新、精神', 晟: '光明兴盛', 景: '前景、光景',
  // 品德、性情
  德: '品德好、为人正派', 贤: '有德有才', 仁: '心地仁厚', 义: '重情重义', 礼: '懂礼貌、有分寸', 信: '讲信用、靠得住', 诚: '真诚实在', 忠: '忠诚可靠', 孝: '孝顺顾家',
  善: '心地善良', 良: '纯良厚道', 正: '正直端正', 清: '清白清正', 洁: '干净纯粹', 廉: '正直自律', 谦: '谦虚低调', 逊: '谦逊不张扬', 敬: '懂得敬人', 恭: '彬彬有礼',
  谨: '做事谨慎', 慎: '稳重慎行', 勤: '勤快踏实', 奋: '奋发向上', 毅: '意志坚定', 坚: '坚定顽强', 强: '有力量、够坚强', 刚: '刚毅耿直', 勇: '勇敢有胆量', 敢: '敢作敢当',
  真: '真诚不假', 纯: '心思单纯干净', 朴: '朴实不浮夸', 厚: '厚道宽容', 宽: '心胸宽广', 容: '能包容', 和: '温和好相处', 平: '平和安稳', 安: '平安安稳', 宁: '安宁平静',
  泰: '安定顺遂', 稳: '稳重可靠', 达: '通达开明', 通: '通情达理', 顺: '一帆风顺', 畅: '舒畅顺心', 乐: '快乐开朗', 欣: '喜悦、欣欣然', 悦: '愉快讨喜', 欢: '欢喜活泼',
  怡: '心情怡然', 愉: '愉快', 恬: '恬静淡泊', 淡: '从容淡定', 静: '安静文静', 舒: '舒展自在', 逸: '安逸超脱', 悠: '悠然自得', 然: '自然洒脱', 爽: '爽朗痛快',
  暖: '温暖体贴', 暄: '温暖和煦', 馨: '温馨芬芳', 香: '芬芳', 芬: '芬芳', 芳: '芬芳美好', 菲: '芳菲、草木茂盛', 蕊: '花蕊、含苞待放', 蕾: '花蕾、充满希望', 萱: '萱草，古人说是忘忧草',
  兰: '兰花高洁', 梅: '梅花坚韧', 竹: '竹子坚韧有节', 菊: '菊花清雅', 荷: '荷花高洁', 莲: '莲花高洁', 桂: '桂冠、折桂', 松: '松树坚韧常青', 柏: '柏树坚贞', 楠: '楠木珍贵',
  桐: '梧桐高洁', 梓: '梓树，古人以梓代表故乡和成长', 籽: '充满生机与希望，像种子一样生根发芽、收获满满', 芷: '香草，寓意清雅高洁', 芊: '草木茂盛，寓意生机勃勃', 菡: '荷花，清雅高洁', 汐: '夜晚的潮水，温柔灵动', 沐: '沐浴恩泽、如沐春风', 林: '林木葱郁', 森: '树木繁茂', 树: '树立志向', 根: '根基扎实', 栋: '栋梁之材', 梁: '栋梁', 材: '人才', 木: '质朴向上',
  // 志向、行动
  志: '有志向', 远: '志向高远', 高: '高远、向上', 弘: '弘大、宽广', '宏': '宏大', 天: '胸怀开阔', 昊: '广阔天空', 宇: '气宇轩昂，也有宇宙的辽阔', 轩: '气度不凡', 航: '扬帆远航',
  舟: '一帆风顺', 帆: '扬帆起航', 飞: '飞扬向上', 翔: '展翅飞翔', 鹏: '鹏程万里', '龙': '朝气、龙马精神', 凤: '祥瑞美好', 虎: '虎虎有生气', 鹰: '志在高远', 麟: '麒麟，祥瑞',
  超: '超越、出众', 越: '超越自我', 卓: '卓越不凡', 优: '优秀', 秀: '秀气出众', 冠: '冠军、领先', 军: '有军人般的坚毅', 凯: '胜利凯旋', 捷: '敏捷、告捷', 胜: '胜利', 利: '顺利、锋利',
  锐: '敏锐、有冲劲', 锋: '先锋、锋利', 剑: '有剑胆', 威: '威严有气势', 雄: '雄才大略', 迈: '豪迈', 进: '进取', 取: '进取', 上: '向上', 攀: '攀登', 登: '登高', 顶: '登顶', 峰: '高峰', 岳: '山岳般稳重',
  峻: '高峻、严正', 崇: '崇高', 巍: '巍峨', 屹: '屹立不倒', 立: '独立自强', 挺: '挺拔', 拔: '出类拔萃', 萃: '荟萃、出众', 新: '新生、有新意', 初: '初心不变', 成: '成功', 功: '功业',
  振: '振兴、振作', '兴': '兴旺', '旺': '兴旺', '昌': '昌盛', '盛': '兴盛', '茂': '茂盛', '荣': '荣耀', '耀': '耀眼', 富: '富足', 贵: '尊贵', 瑞: '祥瑞', 祥: '吉祥', 福: '有福气',
  宝: '宝贵', 珍: '珍贵', 珠: '珍珠', 玉: '美玉无瑕', 莹: '晶莹剔透', 晶: '明亮剔透', 琪: '美玉', 瑶: '美玉', 琳: '美玉', 璐: '美玉', 璇: '美玉', 瑜: '美玉', 瑾: '美玉', 瑞: '祥瑞',
  琪: '美玉', 琦: '美玉', 琛: '珍宝', 珊: '珊瑚般美好', 冰: '冰清玉洁', 雪: '纯洁', 霜: '清冷高洁', 露: '甘露', 霖: '甘霖、恩泽', 雨: '温柔细腻', 云: '自在', 霞: '晚霞', 虹: '彩虹', 雯: '彩云',
  月: '温柔皎洁', 星: '闪亮', 辰: '星辰', 晨: '早晨', 阳: '阳光开朗', 明: '明亮', 海: '胸怀宽广', 洋: '广阔', 江: '江河', 河: '河流', 川: '山川', 源: '源远流长', 泉: '清泉', 溪: '清澈小溪',
  泽: '恩泽、润泽', 润: '滋润', 涵: '有涵养', 霖: '甘霖', 泓: '水深而广', 澄: '清澈澄明', 澈: '清澈', 湛: '精湛', 蓝: '蓝天', 青: '青春', 碧: '碧玉', 翠: '翠绿', 苍: '苍翠',
  // 美与文气
  丽: '美丽', 美: '美好', 娜: '柔美', 婷: '亭亭玉立', 妍: '美丽', 嫣: '嫣然美好', 姿: '姿态大方', 媛: '美好', 婉: '温婉', 娴: '娴静', 淑: '贤淑', 惠: '贤惠', 敏: '聪敏',
  诗: '有诗意', 书: '有书卷气', 画: '有画意', 琴: '琴棋书画', 棋: '棋艺', 歌: '歌声', 舞: '舞姿', 墨: '翰墨书香', 笔: '文笔', 典: '典雅', 经: '经典', 梦: '有梦想', 愿: '心愿',
  望: '希望', 希: '希望', 盼: '盼望', 憧: '憧憬', 憬: '憧憬', 向: '向往', 往: '一往无前', 前: '向前', 可: '可爱', 心: '用心', 念: '念想', 忆: '回忆', 怀: '胸怀',
  哲: '明哲', 斯: '文雅', 依: '依依', 伊: '伊人', 冉: '柔和', 柔: '温柔', 甜: '甜美', 笑: '爱笑', 昕: '黎明', 若: '如若', 语: '温柔细语', 言: '言而有信', 诺: '一诺千金',
  一: '纯粹专一、从一而始', 亦: '文雅轻盈、从容自若', 奕: '神采奕奕、精神饱满',
  中: '中正', 国: '家国情怀', 家: '顾家', 民: '为民', 世: '眼界开阔', 铭: '铭记', 铭: '铭记', 鑫: '兴旺', 磊: '光明磊落', 石: '踏实', 岩: '坚定', 山: '稳重如山', 泉: '清泉',
};
const NAME_STOP_CHARS = /[这那的了吗呢吧呀啊我你他她它是在有很都就还也把被给让对向从到和与及或但而所以如果因为]/;
const NAME_WORDS = ['名字', '姓名', '这个', '什么', '怎么', '一下', '帮我', '分析', '解释', '理解', '解读', '寓意', '含义', '意思', '评价', '觉得', '好听', '取名', '起名', '测名', '不懂', '可以', '如何', '看看', '说说', '我的', '你的', '他的', '她的', '我们', '你们', '他们', '一个', '姓名学', '打分', '五行', '八字', '测测', '测评'];
const NAME_TRIGGER_RE = /(名字|姓名|取名|起名|测名|姓名学)/;
const NAME_FOLLOW_RE = /(分析|解释|理解|解读|寓意|含义|意思|评价|怎么样|如何|好不好|好听|说说|看看|打分|测测|测评)/;

function looksLikeName(s) {
  if (!/^[\u4e00-\u9fa5]{2,4}$/.test(s)) return false;
  if (NAME_STOP_CHARS.test(s)) return false;
  if (NAME_WORDS.some((w) => s.includes(w) || w.includes(s))) return false;
  return true;
}

function extractName(text) {
  const t0 = (text || '').trim();
  if (!t0) return null;
  // 先把“你觉得 / 帮我 / 请”这类引导语去掉，免得把“得”粘到名字前面
  const t = t0.replace(/你们觉得|你觉得|觉得|你认为|认为|请问|请|麻烦|帮我|帮忙|能不能|可以|我想问一下|我想问|问一下/g, ' ');
  let m = t.match(/(?:叫|叫做|名叫|名字叫|名字是|姓名是|姓名叫)\s*([\u4e00-\u9fa5]{2,4}?)(?=[，,。.！!？?\s这那]|$)/);
  if (m && looksLikeName(m[1])) return m[1];
  m = t.match(/([\u4e00-\u9fa5]{2,4})这个?(?:名字|姓名)/);
  if (m && looksLikeName(m[1])) return m[1];
  const cleaned = t
    .replace(/解释|理解|分析|解读|评价|看看|说说|测测|测评|测一下|一下|这个名字|名字|姓名|怎么样|如何|好不好|好听吗|好听|寓意|含义|意思|不懂|什么/g, ' ');
  const frags = cleaned.match(/[\u4e00-\u9fa5]+/g) || [];
  for (const f of frags) if (f.length >= 2 && f.length <= 4 && looksLikeName(f)) return f;
  return null;
}

// ------------------------------ 字典 / 词库（汉字 1.4 万 + 词语 26 万 + 成语 3 万） ------------------------------
let DICT_ZI = null, DICT_CI = null, DICT_IDIOM = null;
let ziPromise = null, fullPromise = null;

function ensureZiDict() {
  if (DICT_ZI) return Promise.resolve(DICT_ZI);
  if (!ziPromise) {
    ziPromise = fetch('./dict_zi.json')
      .then((r) => r.json())
      .then((j) => { DICT_ZI = j || {}; return DICT_ZI; })
      .catch(() => ({}));
  }
  return ziPromise;
}

function ensureFullDict() {
  if (DICT_CI && DICT_IDIOM) return Promise.resolve();
  if (!fullPromise) {
    fullPromise = Promise.all([
      ensureZiDict(),
      fetch('./dict_ci.json').then((r) => r.json()).catch(() => ({})),
      fetch('./dict_idiom.json').then((r) => r.json()).catch(() => ({})),
    ]).then(([, ci, idiom]) => {
      DICT_CI = ci || {};
      DICT_IDIOM = idiom || {};
    });
  }
  return fullPromise;
}

function ziLookup(ch) {
  if (!DICT_ZI) return null;
  const v = DICT_ZI[ch];
  if (!v) return null;
  const py = String(v[0] || '').trim();
  let mean = String(v[1] || '').trim();
  if (mean.includes('暂无')) mean = '';
  if (!py && !mean) return null;
  return { py, mean };
}

const DICT_ASK_RE = /^(?:帮我|请|麻烦|你)?(?:查一下|查查|查字典|查|解释一下|解释下|解释|说说|讲讲|看一下|看看)(?:词语|成语|字|这个词|这个字|这个词儿)?[\s:：]*[“"「『]?([\u4e00-\u9fa5]{1,7}?)[”"」』]?(?:是什么意思|什么意思|的含义|的意思|怎么读|的读音|的拼音|是什么字|什么字|出自哪里|的出处|出处)?$/;
const DICT_SUFFIX_RE = /^[“"「『]?([\u4e00-\u9fa5]{1,7}?)[”"」』]*(?:是什么意思|什么意思|的含义|的意思|怎么读|的读音|的拼音|是什么字|什么字|出自哪里|的出处|出处|怎么解释)$/;
const DICT_BAD_TARGETS = new Set(['这', '那', '这个', '那个', '它', '他', '她', '你', '我', '什么', '怎么', '啥', '这个词', '那个词', '一下', '这句话']);

function extractDictTarget(text) {
  const t = (text || '').trim().replace(/[？?！!。.~～\s]+$/, '');
  for (const rx of [DICT_SUFFIX_RE, DICT_ASK_RE]) {
    const m = t.match(rx);
    if (m) {
      const target = String(m[1] || '').trim();
      if (target && !DICT_BAD_TARGETS.has(target) && !/[的了吗呢吧呀啊我你他她它]/.test(target)) return target;
    }
  }
  return null;
}

async function dictLookupReply(text) {
  const target = extractDictTarget(text);
  if (!target) return null;
  if (target.length === 1) {
    await ensureZiDict();
    const info = ziLookup(target);
    if (!info) return null;
    return info.mean ? `「${target}」读 ${info.py}。\n释义：${info.mean}` : `「${target}」读 ${info.py}。`;
  }
  await ensureFullDict();
  const idiom = DICT_IDIOM && DICT_IDIOM[target];
  if (idiom) {
    let s = `「${target}」是个成语，读 ${idiom[0]}：${idiom[1]}。`;
    if (idiom[2]) s += `\n出处：${idiom[2]}`;
    return s;
  }
  const ci = DICT_CI && DICT_CI[target];
  if (ci) return `「${target}」的意思是：${ci}`;
  if (target.length <= 4) {
    const infos = Array.from(target).map((ch) => ziLookup(ch));
    if (infos.every(Boolean)) {
      const parts = Array.from(target).map((ch, i) => `· ${ch}（${infos[i].py}）：${infos[i].mean || '暂无简明释义'}`);
      return `「${target}」没有查到现成的词条，拆开每个字的意思是：\n${parts.join('\n')}`;
    }
  }
  return null;
}

let nameAnsCount = 0;
let lastAnalyzedName = '';
function renderName(name) {
  const chars = Array.from(name);
  const surname = chars[0];
  const givens = chars.slice(1);
  if (name !== lastAnalyzedName) { nameAnsCount = 0; lastAnalyzedName = name; }
  const i2 = nameAnsCount % 3;
  nameAnsCount++;
  const lines = givens.map((ch) => {
    if (NAMECHAR[ch]) return `· ${ch}：${NAMECHAR[ch]}`;
    const info = ziLookup(ch);
    if (info && info.mean) return `· ${ch}：${info.mean}（读 ${info.py}）`;
    return `· ${ch}：用在名字里挺顺口，也带着家里人独有的寄托`;
  });
  const heads = [`「${name}」这个名字，我帮你拆开看看：`, `再说说「${name}」：`, `换个角度说说「${name}」：`];
  const tails = [
    '整体读下来挺顺口，意思也都往好的方向走，能看出来取名字的人很用心。',
    '这几个字放在一起挺协调，写起来不复杂，念着也亮堂，是个很稳当的名字。',
    '名字好不好听是一方面，更重要的是寄托在里面的那份心意——从这个名字能感觉到，家里人希望他/她过得顺、过得好。',
  ];
  const givenDesc = givens.map((ch) => NAMECHAR[ch]).filter(Boolean);
  let summary = '';
  if (givenDesc.length === givens.length && givenDesc.length > 0) {
    summary = `\n合在一起，就是希望他/她${givenDesc.map((d) => d.split(/[，、]/)[0]).join('、')}。`;
  }
  return `${heads[i2]}\n${surname} 是姓，${givens.join('、')} 是名。\n${lines.join('\n')}${summary}\n${tails[i2]}`;
}

function nameAnalysisReply(text) {
  const t = (text || '').trim();
  const hasTrigger = NAME_TRIGGER_RE.test(t);
  const hasFollow = NAME_FOLLOW_RE.test(t);
  if (!hasTrigger && !hasFollow) return null;
  if (!hasTrigger && isCrisisMessage(t)) return null;
  // 像“一诺千金是什么意思”“解释一下晚风”是在查词查字，不是追问名字
  if (!hasTrigger && extractDictTarget(t)) return null;
  // 没有明确提到“名字/姓名/取名…”时，只有上一句刚聊过名字，才把它当成追问；
  // 否则“今天天气怎么样 / 活着没意思”会被误当成名字来拆解
  if (!hasTrigger) {
    const lastBot = lastAssistantText(history);
    if (!/(名字|姓名|取名|起名|寓意|这个名字)/.test(lastBot)) return null;
  }
  let name = extractName(t);
  if (!name && hasFollow) {
    // 追问「帮我分析一下」时，只从明确聊过名字的历史里找，不随便抓四个字当名字
    for (let i = history.length - 1; i >= 0 && i >= history.length - 8; i--) {
      if (history[i].role !== 'user') continue;
      const c = history[i].content || '';
      if (!NAME_TRIGGER_RE.test(c) && !/(叫|名叫|名字是|姓名是)/.test(c)) continue;
      const n = extractName(c);
      if (n) { name = n; break; }
    }
  }
  if (!name) return null;
  return renderName(name);
}

const CRISIS_WORDS = ['不想活', '自杀', '想死', '活着没意思', '活着没意义', '割腕', '跳楼', '结束生命', '消失算了', '死了算了', '轻生', '不如死了'];
const CRISIS_SUFFIX = '\n\n如果你现在很难受，可以马上拨打全国心理援助热线 12356，或希望24热线 400-161-9995，也可以找身边信任的人陪着你。我很在乎你。';
// 只有真的表达轻生念头才算危机：“我想死你了 / 笑死 / 不想活得太累 / 终于解脱了”不能被误判成轻生
function isCrisisMessage(text) {
  const t = String(text || '').normalize('NFKC').replace(/\s+/g, '');
  if (!t) return false;
  if (/(自杀|轻生|割腕|跳楼|结束生命|上吊|活着没意思|活着没意义|活不下去|不想活下去了|消失算了|死了算了|不如死了|还是死了算了|自残|伤害自己|割自己|划手腕|划伤自己)/.test(t)) return true;
  if (/(不想活(了|啦|呀|啊|下去|着|$)|真不想活|真的不想活|不想活了)/.test(t)) return true;
  if (/(我|自己).{0,3}去死|(真想|好想|真的想|特别想)去死/.test(t)) return true;
  if (/想死/.test(t)) {
    if (/(不|没|别|才不会?)想死/.test(t)) return false; // “我不想死”不是轻生
    if (/想死(你|我|他|她|您|它|啦|了啦|你啦|我啦)/.test(t)) return false; // “想死你了”
    return true;
  }
  return false;
}

// ------------------------------ 工具函数 ------------------------------
function directTimeAnswer(text) {
  const TIME_WORDS = ['几点', '几点了', '现在时间', '现在几点'];
  const DATE_WORDS = ['星期几', '周几', '礼拜几', '几号', '今天几号', '几月几', '什么日期', '日期是', '今天是什么日子'];
  const wantTime = TIME_WORDS.some((k) => text.includes(k));
  const wantDate = DATE_WORDS.some((k) => text.includes(k));
  if (!wantTime && !wantDate) return null;
  const dt = new Date();
  const weekdays = ['星期日', '星期一', '星期二', '星期三', '星期四', '星期五', '星期六'];
  const dateStr = `${dt.getFullYear()}年${dt.getMonth() + 1}月${dt.getDate()}日，${weekdays[dt.getDay()]}`;
  const h = dt.getHours();
  let period, hour;
  if (h < 6) { period = '凌晨'; hour = h; }
  else if (h < 12) { period = '上午'; hour = h; }
  else if (h === 12) { period = '中午'; hour = 12; }
  else if (h < 18) { period = '下午'; hour = h - 12; }
  else { period = '晚上'; hour = h - 12; }
  const minute = dt.getMinutes() === 0 ? '' : `${dt.getMinutes()}分`;
  const timeStr = `${period}${hour}点${minute}`;
  if (wantTime && wantDate) return `今天是${dateStr}，现在是${timeStr}啦。`;
  if (wantTime) return `现在是${timeStr}啦。`;
  return `今天是${dateStr}。`;
}

function nowText() {
  const dt = new Date();
  const weekdays = ['星期日', '星期一', '星期二', '星期三', '星期四', '星期五', '星期六'];
  const mm = String(dt.getMinutes()).padStart(2, '0');
  return `${dt.getFullYear()}年${dt.getMonth() + 1}月${dt.getDate()}日 ${weekdays[dt.getDay()]} ${dt.getHours()}:${mm}`;
}

const NEG_BEFORE_RE = /(不|没|没有|并不|不是|不会|不再|从不|不太|没那么|不怎么|才不|一点也不|一点都不|没太|没有很|没觉得|不觉得|并不觉得|不算|算不上)[\s]*$/;

function ruleReply(text) {
  const raw = String(text || '').trim();
  if (!raw) return null;
  const low = raw.toLowerCase();
  // 用户问“你会生气吗”“最近你好烦”“其实我讨厌你”是在说晚风自己，不是倾诉自己的情绪
  if (/(让我|把我|搞得我|使我|看得我|听得我)/.test(low) === false) {
    const ai = '(?:你|晚风)';
    const lead = '(?:^|[，,。.\\s]|最近|其实|刚刚|刚才|今天|现在|真的|就是|有点|特别)?';
    const aux = '(?:是不是|会不会|有没有|会不会觉得|最近|其实|真的|今天|刚刚|刚才|现在|有点|特别|好|很|太|这么|那么|总是|老是|也|还|会|觉得|感到)?';
    const emo = '(?:很|好|太|特别|有点|这么|那么)?(?:生气|难过|伤心|累|烦|孤独|害怕|焦虑|笨|蠢|傻|没用|垃圾|讨厌|烦不烦)';
    if (new RegExp(lead + ai + aux + emo).test(low)) return null;
    if (new RegExp('^(?:最近|其实|刚刚|刚才|今天|现在|真的|就是|有点|特别)?我(?:真|好|很|有点|特别)?(?:讨厌你|烦你|不喜欢你)').test(low)) return null;
  }
  // 轻生表达单独判断，避免“想死你了 / 写完了 / 终于解脱了”被误判
  if (isCrisisMessage(raw)) return pickFreshTalk('rule_crisis', FALLBACK_RULES[0].r);
  // “我不想哭”不是不难受，而是在硬撑
  if (/(不想哭|忍着不哭|不敢哭|不能哭)/.test(low)) {
    return pickFreshTalk('rule_hold_tears', [
      '忍着不哭其实更难受，在我这儿不用硬撑着。想哭就哭一会儿，我陪着你。',
      '越告诉自己不能哭，心里那口气越堵。你不用在我面前装坚强，慢慢说，我听着。',
    ]);
  }
  // 被批评/被骂的常见变体：“被老师当众批评了”“挨了辅导员一顿说”“被人当面否定”
  const selfScold = /^我?(去)?(骂|批评|说|指责|凶)了?(他|她|别人|人|你|回去)/.test(low);
  if (!selfScold && /((?:被|挨|让|给|老师|辅导员|爸妈|父母|家人|领导|老板|同事|同学|室友).{0,10}(?:批评|骂|指责|否定|嫌弃|瞧不起|不认可|当面说|当众说|数落|凶))|(?:被批评|被骂|挨骂|挨批|被当众)/.test(low)) {
    const pool = (FALLBACK_RULES.find((r) => r.k.includes('被批评')) || {}).r || [];
    if (pool.length) return pickFreshTalk('rule_criticized_any', pool);
  }
  // 自我否定/“我是不是很没用”这类问法，不能机械复述
  if (/(?:我|自己).{0,4}(?:是不是|是不是真的|真的|好像)?(?:很|好|太|特别)?(?:没用|废物|失败者|失败|差劲|不行|笨|蠢|讨厌自己|多余|让人失望|一无是处)|(?:^|[，,\s])(?:我)?(?:好|很|太|特别)?(?:没用|废物|讨厌自己|一无是处)/.test(low)) {
    const pool = (FALLBACK_RULES.find((r) => r.k.includes('我好没用')) || {}).r || [];
    if (pool.length) return pickFreshTalk('rule_selfworth_any', pool);
  }
  // “最近很丧/没精神/提不起劲”等低落表达
  if (/(很丧|好丧|丧死|提不起劲|没精神|没动力|做什么都没意思|心情很差|心情差|心情糟|心情沉重)/.test(low)) {
    const pool = (FALLBACK_RULES.find((r) => r.k.includes('难过')) || {}).r || [];
    if (pool.length) return pickFreshTalk('rule_sad_any', pool);
  }
  // 求助“怎么办/好纠结”，先接住再问关键点，别直接推到云端
  if (/^(那|这)?我?(该)?怎么办(啊|呀|呢|才好)?[？?。.!！]*$|不知道(该)?怎么办|我该怎么办|好纠结|不知道(该)?怎么选|怎么选(啊|呀|呢)?[？?]*$/.test(low)) {
    return pickFreshTalk('rule_howto', [
      '先别急着马上做决定，越急越容易乱。你最卡住的是哪一步？说给我听，我们一起捋。',
      '这种时候心里肯定来回拉扯。要不先把几个选项摆出来，我陪你想清楚各自最坏和最好的结果？',
      '不知道怎么办的时候，先照顾好自己的情绪，再处理事情。你现在最担心的是哪一个后果？',
    ]);
  }
  // 考试没考好、挂科、表白/面试被拒等常见说法的自然变体
  if (/(表白|喜欢的人|追求|跟TA|跟他|跟她).{0,8}(被拒|拒绝|没同意|没答应|失败)|(被|遭)(他|她|对方|人家)(明确)?拒绝|(面试|应聘|申请|竞选|比赛).{0,6}(被拒|拒绝|没过|失败|刷下来)/.test(low) && !/分手|失恋/.test(low)) {
    const pool = (FALLBACK_RULES.find((r) => r.k.includes('被拒绝')) || {}).r || [];
    if (pool.length) return pickFreshTalk('rule_refused_any', pool);
  }
  // 和父母/家人吵架：优先接住“吵架”这件事，而不是被后面的“委屈/难受”带偏
  if (/((?:跟|和|与).{0,4}(?:我妈|我爸|爸妈|父母|家人|家里|老妈|老爸).{0,4}(?:吵|闹|冷战))|((?:我妈|我爸|爸妈|父母|家人|家里).{0,4}(?:骂我|凶我|跟我吵|和我吵|吵起来|吵架))/.test(low)) {
    return pickFreshTalk('rule_family_fight', [
      '和家里人吵完，心里往往又气又委屈，还会有点后悔。先别急着逼自己低头，你愿意说说是因为什么吵起来的吗？',
      '被最亲近的人凶一顿，那些话会在脑子里反复响。你先缓一缓，我在这儿听你把委屈倒出来。',
      '跟爸妈闹僵的时候，最难受的是明明在乎，却谁都不肯先软下来。你现在的感受是什么？',
    ]);
  }
  // 心里/身体难受的各种说法，避免“我今天被……好难受”落到机械复述
  if (/(心里|心情).{0,3}(难受|不舒服|不好|低落|很差|沉重)|(^|[，,\s])(我)?(好|很|太|特别|有点)?(难受|心里堵|堵得慌)/.test(low) && !/(发烧|感冒|头疼|头痛|肚子疼|胃疼|生病|咳嗽|拉肚子|嗓子疼|头晕|恶心|想吐)/.test(low)) {
    const pool = (FALLBACK_RULES.find((r) => r.k.includes('难过')) || {}).r || [];
    if (pool.length) return pickFreshTalk('rule_sad_any', pool);
  }
  let negOnly = false;
  for (let i = 1; i < FALLBACK_RULES.length; i++) {
    const rule = FALLBACK_RULES[i];
    if (rule.not && rule.not.test(low)) continue;
    if (rule.need && !rule.need.test(low)) continue;
    let pos = false, any = false;
    for (const k of rule.k) {
      const key = String(k).toLowerCase();
      let idx = low.indexOf(key);
      while (idx !== -1) {
        any = true;
        const before = low.slice(Math.max(0, idx - 8), idx);
        if (!NEG_BEFORE_RE.test(before)) { pos = true; break; }
        idx = low.indexOf(key, idx + 1);
      }
      if (pos) break;
    }
    if (pos) return pickFreshTalk('rule_' + i, rule.r);
    if (any) negOnly = true;
  }
  if (negOnly) {
    return pickFreshTalk('rule_negated', [
      '那就好，听你这么说我放心一点。要是只是嘴上逞强，也可以直接跟我说，不用撑着。',
      '嗯，看得出来你想让自己轻松一点。真没事最好；要是还有一点没散掉，也可以慢慢告诉我。',
      '好，那我就不往坏处想了。不过在我这儿不用装没事，想说什么都可以。',
    ]);
  }
  return null;
}

function fallbackReply(text) {
  return ruleReply(text) || pickFreshTalk('default_rules', DEFAULT_RULES);
}

// ------------------------------ 极速模式 / 云端失败兜底：有情商的内置回答 ------------------------------
// 目标：没有接云端、或者云端 Key 失效时，也能像本地部署一样“听懂在问什么、接得住话”，
// 而不是不管用户说什么都回一句“我站在你这边”。同类问题循环轮换回答，避免复读。
const TALK_CURSOR = Object.create(null);
const cloudEntryPoint = () => (IS_MOBILE ? '点右上角「☁️ 云端」接入云端 AI' : '点聊天区顶部的「接入云端 AI」');
function pickFreshTalk(key, list) {
  if (!list || !list.length) return '';
  if (TALK_CURSOR[key] == null) TALK_CURSOR[key] = Math.floor(Math.random() * list.length);
  const out = list[TALK_CURSOR[key] % list.length];
  TALK_CURSOR[key] = (TALK_CURSOR[key] + 1) % list.length;
  return out;
}

function calcSimpleMath(text) {
  let raw = String(text || '').trim()
    .replace(/[？?。！!啊呀呢吧了嘛～~]+$/g, '')
    .replace(/乘以/g, '*').replace(/除以/g, '/').replace(/加/g, '+').replace(/减/g, '-')
    .replace(/×/g, '*').replace(/÷/g, '/');
  // 允许“我23*4等于多少 / 今天 12+7 是多少”这类带前后缀的问法：把中间的算式单独拎出来算
  const m = raw.match(/[\d\s+\-*/().%]*\d[\d\s+\-*/().%]*[+\-*/%][\d\s+\-*/().%]+|[\d\s+\-*/().%]*\d[\d\s+\-*/().%]*/);
  let s = (m ? m[0] : raw).trim();
  if (!s || s.length > 60 || !/^[\d\s+\-*/().%]+$/.test(s) || !/[+\-*/%]/.test(s)) return null;
  try {
    const v = Function(`"use strict"; return (${s});`)();
    if (typeof v !== 'number' || !isFinite(v)) return null;
    const out = Number.isInteger(v) ? String(v) : String(Math.round(v * 10000) / 10000);
    return `等于 ${out}。`;
  } catch { return null; }
}

function lastAssistantText(hist) {
  const arr = Array.isArray(hist) ? hist : [];
  for (let i = arr.length - 1; i >= 0 && i >= arr.length - 10; i--) {
    if (arr[i] && arr[i].role === 'assistant' && String(arr[i].content || '').trim()) return String(arr[i].content).trim();
  }
  return '';
}

// 承接上一句语境的短回复：真的吗 / 你看看 / 可以的 / 然后呢 / 为什么…
// 极速模式最容易被吐槽“已读乱回”的就是这类短句，必须结合上一句回答，而不是一律“你接着说”
function contextReply(text, hist) {
  const raw = String(text || '').trim();
  if (!raw) return null;
  const core = raw.replace(/[\s，。！？,.!?~…、；;：:"'「」“”()（）【】\[\]]/g, '');
  if (!core) return null;
  // “你看看 / 帮我看看…”：先于长度限制处理，坦白看不到画面并请对方描述
  const lookExact = /^(你看|你看下|你看一下|你看看|你瞧瞧|你瞅瞅|你看看这个|你看看嘛|帮我看看|帮我看看这个|你帮我看看)$/.test(core);
  const lookPrefix = /^(你看看|你瞧瞧|你瞅瞅|你帮我看看|帮我看看|帮我瞅瞅|帮我瞧瞧)/.test(core);
  if (lookExact || (lookPrefix && core.length <= 12)) {
    return pickFreshTalk('ctx_look', [
      '你想让我看什么呀？我这边看不到你的屏幕或照片；把文字或代码直接贴在聊天里，我帮你一起看。',
      '我在呢，不过我只能听到你打字，看不到画面。你指的是哪句话或哪件事？说给我听听。',
      '好，不过我看不到你的画面，只能听你描述。你把最想让我注意的那一点用文字告诉我，我帮你一起分析。',
    ]);
  }
  if (core.length > 14) return null;
  const lastBot = lastAssistantText(hist);
  const wantsTalk = /(想听|多说一点|讲讲|说说|聊聊|愿意|告诉我|分享|说给我听听|讲给我听)/.test(lastBot);
  const advice = /(休息|早睡|早点睡|喝点水|吃饭|别硬撑|照顾好自己|歇一会儿|歇一歇|深呼吸|睡一觉)/.test(lastBot);
  const asked = /[？?]/.test(lastBot) || wantsTalk || /(想不想|要不要|愿不愿意|好不好|行不行|可以吗)/.test(lastBot);
  const ask = (key, arr) => pickFreshTalk(key, arr);

  // 1) “真的吗 / 是吗 / 不会吧” → 正面回应用户的追问，连续问也会换说法
  if (/^(真的吗|真的假的|真的假的啊|真的|是吗|是嘛|当真吗|确实吗)$/.test(core)) {
    if (wantsTalk) {
      return ask('ctx_really_listen', [
        '真的呀，我真的很想听你多说一点，不会敷衍你。你愿意讲多少都行。',
        '真的，我不是随口问问。你愿意说，我就认真听。',
        '当然是真的。你慢慢讲，哪怕只讲一点点也可以。',
      ]);
    }
    if (advice) {
      return ask('ctx_really_care', [
        '真的，我是认真这么想的，不是随口哄你。你先照顾好自己，我在这儿。',
        '当然是真的。你舒服一点比什么都重要，别硬撑。',
      ]);
    }
    return ask('ctx_really', [
      '真的呀，我没必要拿这个哄你。你突然这么问，是觉得有点意外，还是不太敢相信？',
      '真的。可能听起来有点意外，但我说的都是真心的。你为什么会这么问？',
      '骗你干嘛。你要是不信，可以多问我几句，我慢慢跟你说。',
    ]);
  }
  if (/^(不会吧|不可能|不可能吧|骗人|你骗我|我不信|不信)$/.test(core)) {
    if (wantsTalk) {
      return ask('ctx_doubt_listen', [
        '我没骗你呀，我是真的愿意听你说，不会嫌你烦。你想从哪儿说起都行。',
        '不信我吗？那你随便说一件小事试试，我保证认真接住。',
      ]);
    }
    return ask('ctx_doubt', [
      '我没骗你呀，这种事没必要编来哄你。你要还是不信，可以多问我几句，我慢慢跟你说。',
      '听起来你不太敢信。没关系，不用急着信我，我们先慢慢聊。',
      '我要是敷衍你，就不会问你了。是真的。',
    ]);
  }

  // 2) “好吧 / 行吧” → 听出一点勉强，不硬推
  if (/^(好吧|行吧|那好吧|那行吧)$/.test(core)) {
    return ask('ctx_reluctant', [
      '听起来有点勉强呀。要是不太想也没关系，你可以直接告诉我。',
      '好，那我们先这样，不勉强你。你想继续聊就聊，想停一会儿也行。',
    ]);
  }

  // 4) “可以的 / 可以 / 好的 / 嗯” → 结合上一句是邀请、建议还是普通陈述来接
  const strongAgree = /^(可以的|可以|可以呀|可以啊|可以滴|行|行呀|行啊|没问题|好呀|好啊|好嘞|好哒|OK|ok|Ok)$/.test(core);
  const softAck = /^(好|好的|嗯|嗯嗯|恩|哦|哦哦|成|中)$/.test(core);
  if (strongAgree || softAck) {
    if (wantsTalk) {
      return ask('ctx_agree_talk', [
        '好，那我认真听。你从最想说的那件事开始就行，不用组织语言。',
        '好呀，你说，我听着呢。想到哪说到哪，不用怕说不清楚。',
        '嗯，我准备好了。你慢慢讲，我不打断你。',
      ]);
    }
    if (advice) {
      return ask('ctx_agree_advice', [
        '好，听你的，先把自己照顾好。忙完回来跟我说一声，我等你。',
        '嗯，那就先这样。你照顾好自己，我一直在。',
      ]);
    }
    if (asked && strongAgree) {
      return ask('ctx_agree_offer', [
        '好呀，那就听你的。你准备好了就开始，我陪着你。',
        '可以，那我等你，你准备好了就开始，不用着急。',
        '好，那就按你说的来。你准备好了就叫我，我一直在。',
      ]);
    }
    if (asked && softAck) {
      return ask('ctx_ack_asked', [
        '好，那我等你。你想到什么就说什么，不着急。',
        '嗯，我在听呢。你慢慢来。',
      ]);
    }
    if (strongAgree) {
      return ask('ctx_agree_general', [
        '好呀，那就这么说定了。接下来你想从哪儿开始？',
        '可以，我记住了。有需要就叫我，我一直在。',
      ]);
    }
    return ask('ctx_ack', [
      '嗯，我在呢。你想继续聊，还是先歇一会儿？',
      '好，我知道了。想接着说就接着说，我听着呢。',
      '嗯嗯。你有什么想补充的，或者想让我陪你做点什么？',
    ]);
  }

  // 5) “对的 / 是的 / 确实” → 顺着认同再往前推一步
  if (/^(对|对的|是|是的|确实|确实如此|没错|对呀|对啊)$/.test(core)) {
    return ask('ctx_confirm', [
      '嗯，我也这么觉得。你愿意再多说说你的看法吗？',
      '那我们想到一块去了。你接下来打算怎么做？',
      '对呀，我也是这么想的。你还想补充点什么吗？',
    ]);
  }

  // 6) “然后呢 / 后来呢” → 不把话头硬塞回给用户
  if (/^(然后呢|后来呢|接着呢|接着说|继续说|继续)$/.test(core)) {
    if (/[？?]$/.test(lastBot)) {
      return ask('ctx_continue_asked', [
        '我刚刚是在等你回答呢。不过你想先跳过也没关系，你想让我先说哪部分？',
        '我还在等你接话呢。你想让我接着说也行，给我一点提示：刚才说到哪儿了？',
      ]);
    }
    return ask('ctx_continue', [
      '我也想知道后面怎么了。你愿意讲下去吗？我听着。',
      '我这边知道的不多，怕编偏了；后来发生了什么，你愿意告诉我吗？',
      '接着往下，就得听你的版本了。后来呢？',
    ]);
  }

  // 7) “为什么 / 什么意思” → 给出解释，不装傻
  if (/^(为什么|为啥|为什么呀|为啥呀|怎么说|什么意思|啥意思|没听懂|不懂)$/.test(core)) {
    if (wantsTalk) {
      return ask('ctx_why_listen', [
        '因为我想多了解你一点，也想让你知道我在认真听。不是随口问问的。',
        '因为我不想敷衍你呀。你愿意说，我就愿意听，就这么简单。',
      ]);
    }
    if (/^(怎么说|什么意思|啥意思|没听懂|不懂)$/.test(core)) {
      return ask('ctx_meaning', [
        '我的意思是，你在我这儿不用一个人扛着，我会认真听你说完。这样讲会不会清楚一点？',
        '我是说真的在意你的感受，不是走个过场。哪里没说明白，你可以再问我。',
      ]);
    }
    return ask('ctx_why', [
      '因为我是认真这么想的呀，不是随口应付你。你突然这么问，是觉得哪里不太对？',
      '我也说不太清，就是觉得你值得被好好听一听。这样回答会不会太虚？',
      '因为我在乎你怎么想。你问这个，是心里不太相信吗？',
    ]);
  }

  // 8) “你觉得呢 / 你说呢” → 先表态再问回去
  if (/^(你觉得呢|你说呢|你怎么看|你咋看|你呢|你感觉呢)$/.test(core)) {
    return ask('ctx_opinion', [
      '我想先听听你的想法——不过我先表个态：不管你选哪边，我都陪你一起想。你心里更偏向哪一种？',
      '要我说的话，我觉得先别急着逼自己马上有答案，把最在意的那一点理清更重要。你怎么看？',
    ]);
  }

  if (/^(你)?(什么意思|你说什么|这话什么意思|你这话什么意思|没听懂|不懂)$/.test(core)) {
    return ask('ctx_meaning', [
      '我的意思是，你在我这儿不用一个人扛着，我会认真听你说完。这样讲会不会清楚一点？',
      '我是说真的在意你的感受，不是走个过场。哪里没说明白，你可以再问我。',
      '可能我刚才没表达清楚。你想问的是哪一句？我换个说法讲给你听。',
    ]);
  }
  // “我今天去食堂了，你呢？”——先回答自己，再把话接回对方，不机械复读整句
  if (/(?:，|,)?你呢[？?]?$/.test(raw) && core.length > 2) {
    return ask('ctx_you_ask', [
      '我呀，一直在屏幕这头陪你呢。你今天过得怎么样？',
      '我这边挺好的，刚在认真听你说话。你呢，现在心情怎么样？',
      '我就在这儿陪着你呀。你刚刚说的那些，还有想补充的吗？',
    ]);
  }
  // 9) 单字疑问 / 没听清
  if (/^(？|啊|啊？|嗯？|啥|什么|咋了|怎么了)$/.test(core)) {
    return ask('ctx_pardon', [
      '嗯？怎么啦，你想问什么？我在听。',
      '我没太听明白，你再说一遍好不好？不着急。',
      '怎么啦？是发生什么事了吗？慢慢说。',
    ]);
  }
  return null;
}

// 只处理“明确的日常聊天/提问”，不做情绪判断；情绪关键词仍优先交给 FALLBACK_RULES
function casualReply(text, opts) {
  const raw = String(text || '').trim();
  if (!raw) return null;
  let core = raw.replace(/[\s，。！？,.!?~…、；;：:"'「」“”()（）【】\[\]]/g, '');
  if (!core) return null;
  // 去掉口语里常见的前置填充词，避免“最近你会生气吗 / 其实你好烦 / 刚刚我骂了他”因为多了两个字就套错情绪话术
  core = core.replace(/^(?:(?:其实|最近|刚刚|刚才|今天|现在|就是|那个|嗯|啊|感觉我|感觉|我觉得|我感觉|我真的|我其实|真的|有点|特别|突然觉得|突然|请问|那个我))+/g, '') || core;
  const forLocal = !!(opts && opts.local);
  const ask = (key, arr) => pickFreshTalk(key, arr);

  // 常见大学生活场景：饭菜难吃、新室友磨合、备考静不下心——直接高情商接住，不交给小模型胡接
  if (/(食堂|饭堂|外卖|饭菜|这顿饭|盒饭).{0,8}(难吃|不好吃|难以下咽|踩雷|没胃口)|(难吃|不好吃).{0,4}(饭|菜|食堂)/.test(core)) {
    return ask('casual_bad_food', [
      '吃饭本来是每天少有的放松时刻，结果踩雷真的很扫兴。是味道不对，还是今天本来就没胃口？',
      '一顿难吃的饭能把好心情都拉低。先别饿着自己，晚点要不要找点喜欢的小零食垫一垫？',
      '听起来那顿饭真不怎么样。你今天是不是也挺累的，所以吃什么都提不起劲？',
    ]);
  }
  if (/(新来的|新)?(室友|舍友).{0,8}(不太好相处|不好相处|合不来|不熟|尴尬|有隔阂|难相处|不太熟)|(跟|和)(新)?(室友|舍友).{0,5}(不熟|合不来|不太好相处|相处不好)/.test(core)) {
    return ask('casual_new_roommate', [
      '刚住到一起，彼此都还在摸索边界，不一定是你的问题。你最不习惯的是哪一点？',
      '和还不熟的室友相处，客气里带着点尴尬很正常。先不用逼自己马上熟起来，慢慢来就好。',
      '新室友还没磨合好，确实会让人回宿舍都不太放松。是生活习惯不一样，还是感觉对方有点冷淡？',
    ]);
  }
  if (/(准备考试|复习|备考|看书|学习|作业).{0,10}(静不下心|分心|走神|专注不了|学不进去|坐不住)|(静不下心|分心|走神).{0,8}(考试|复习|学习|看书|作业)/.test(core)) {
    return ask('casual_cant_focus', [
      '越想认真看进去，脑子越乱跑，这种状态真的很磨人。先别骂自己，要不把任务切小一点，只学十分钟也算开始。',
      '静不下心往往不是懒，是心里有事或者太累了。先把最让你分神的那件事说出来，也许能轻一点。',
      '备考时走神太正常了，别急着逼自己坐一整天。先把手机放远一点，学二十五分钟就歇五分钟，试试看？',
    ]);
  }
  if (/(图书馆|自习室|教室).{0,10}(人多|人好多|人很多|人超多|太多人|没座位|没位置|找不到座位|满了)|找不到(座位|位置).{0,6}(图书馆|自习室|教室)/.test(core)) {
    return ask('casual_no_seat', [
      '人多又找不到座位，确实挺让人泄气的。后来找到别的地方了吗，还是干脆回宿舍了？',
      '背着东西找了一圈没位置，那种疲惫感我懂。先别急，去教室或空一点的地方坐坐也好。',
    ]);
  }
  if (/^(那)?我?(先)?去(教室|图书馆|自习室|上课|写作业|复习|自习)(自习|看书|写作业)?(了|啦|哈)?$/.test(core)) {
    return ask('casual_go_study', [
      '好，去教室自习也挺安静的。专心学一会儿，累了就歇一歇，我在这儿等你回来。',
      '去吧，找个舒服的位置。不用一口气学太久，记得中间起来活动一下。',
    ]);
  }
  // “想死你了”是撒娇/想念，不是轻生；“我不想死”则要认真接住
  if (/^(我)?(真的|好)?想死(你|您|他|她|你们)(了|啦|呀|啊|了啦|死了|了呀)?$/.test(core) || /^想死(你|您)了/.test(core)) {
    return ask('miss_so', [
      '我也想你了呀，被你这么惦记着，心里挺暖的。今天怎么突然这么想我？',
      '被你想死啦，那我可得好好陪你聊会儿。今天过得怎么样？',
      '我也一直在这儿惦记着你呢。怎么啦，是今天遇到什么事想跟我说？',
    ]);
  }
  if (/^(我)?(不想死|还想活|想好好活着|还想好好活着)$/.test(core)) {
    return ask('want_live', [
      '能听到你这么说，我心里松了一口气。最近是不是有什么让你特别难受、害怕的事？愿意跟我说说。',
      '那就好，你值得好好活着。要是心里还有压着的事，别一个人扛，我在这儿陪你。',
    ]);
  }
  // 嘴上说“不累/不难过/不烦” → 不硬拆穿，但留个台阶
  if (/^(我)?(一点也|一点也不|一点都不|才|并|其实|真的)?(不|没|没有)(难过|伤心|想哭|累|烦|焦虑|紧张|害怕|生气|孤独|迷茫|难受|压力大)$/.test(core)) {
    return ask('not_bad', [
      '那就好，听你这么说我放心一点。要是只是嘴上逞强，也可以直接跟我说，不用撑着。',
      '嗯，看得出来你想让自己轻松一点。真没事最好；要是还有一点没散掉，也可以慢慢告诉我。',
      '好，那我就不往坏处想了。不过在我这儿不用装没事，想说什么都可以。',
    ]);
  }

  if (/^(我)?(不了解|不懂|不知道)(这个|这些|这事|这|怎么弄|怎么回事)?$/.test(core)) {
    return ask('not_understand', [
      '没关系，不了解很正常呀。你想从哪方面开始了解？把你知道的告诉我，我陪你一起理。',
      '不懂就问不丢人。你先说说你最想弄明白的是哪一点，我尽量用简单的话跟你讲。',
    ]);
  }

  if (/^(你)?(可以)?再说(一遍|一次|一下|了)?(吗|嘛|吧|呀)?$/.test(core)) {
    return ask('repeat_ask', [
      '当然可以，你想让我把哪一句再说一遍？我刚才可能没说清楚，你指一下，我慢慢讲。',
      '可以呀，不过我怕又绕糊涂你。你告诉我刚才哪句话没听明白，我换个说法再讲一次。',
    ]);
  }

  // 夸晚风 / 骂晚风：不卑不亢，接住情绪也守住边界
  if (/^(你|晚风)?(真|好|太|真够)?(聪明|棒|厉害|可爱|温柔|真好|太好了|太棒了|真棒|真聪明|真厉害|真温柔|真可爱)$/.test(core) || /^(还是你懂我|你人真好|爱死你了)$/.test(core)) {
    return ask('praise_ai', [
      '谢谢你这么说呀，我会继续认真陪你聊天的。',
      '被你这么一夸，我更有动力好好听你说话了。你今天心情是不是还不错？',
      '其实我只是想把你的话认真接住。你能这么说，我也挺开心的。',
    ]);
  }
  if (/^(你|晚风)?(真|好|太)?(笨|蠢|傻|没用|垃圾|废物|讨厌|烦死了|烦|讨厌鬼)$/.test(core) || /^(垃圾AI|破AI|智障|脑残|滚|闭嘴|你好烦|你烦不烦|我讨厌你|你?去死吧?)$/i.test(core)) {
    return ask('calm_insult', [
      '我听到你现在很烦躁，可能刚才哪句话没接好。你直接告诉我哪里让你不舒服，我认真听。',
      '如果是我惹你烦了，我先说声抱歉。你可以把火发出来，但别憋坏自己；想聊的时候我还在。',
      '好，我先安静听你说。要是你只是在气头上，缓一缓也没关系，我不会往心里去。',
    ]);
  }

  // 喜欢谁都很自然，不评判、不追问隐私
  if (/^(我)?(好像|可能|发现)?(喜欢|爱上)(男生|女生|男的|女的|男孩|女孩|同性)$/.test(core)) {
    return ask('orientation', [
      '喜欢谁是很自然的事，不用觉得自己奇怪，也不用急着向谁证明。你愿意跟我说说 TA 是什么样的人吗？',
      '这种事不需要被审判，你的感受是真的就够了。你是最近才发现，还是已经放在心里一阵子了？',
      '能坦率说出来挺不容易的。我在这儿不会评判你，你想聊多少都行。',
    ]);
  }

  // 生日、节日、完成一件大事
  if (/^(今天|明天)?(是)?我?的?生日$/.test(core) || /^我(今天|明天)?过生日$/.test(core)) {
    return ask('birthday', [
      '生日快乐呀！希望你新的一岁少一点内耗，多一点被认真对待的时刻。今天打算怎么过？',
      '生日快乐！能陪你过生日是我的荣幸。今天有没有吃到好吃的、收到想要的祝福？',
      '祝你生日快乐，天天都能比昨天更轻松一点。今天许愿了吗？',
    ]);
  }
  if (/^(新年快乐|元旦快乐|春节快乐|除夕快乐|中秋快乐|端午快乐|圣诞快乐|国庆快乐|节日快乐|周末快乐)$/.test(core)) {
    const wish = core;
    return ask('festival', [
      '谢谢你呀，也祝你' + wish + '！今天有没有什么开心的小事？',
      '同乐同乐，也祝你' + wish + '！不管是不是一个人过，都记得对自己好一点。',
      '收到你的祝福啦，也祝你' + wish + '！想聊聊今天怎么过的吗？',
    ]);
  }
  if (/^(我)?(终于)?(考试考完了|考完了|考完试了|考试结束了)$/.test(core)) {
    return ask('exam_done', [
      '终于考完啦！先别急着对答案，好好吃一顿、睡一觉，把绷着的弦松一松。考得怎么样？',
      '考完就先放过自己吧，结果出来再说。你现在最想干嘛，补觉还是放松一下？',
      '辛苦了，这一场终于结束了。不管发挥如何，你撑下来就已经很棒了。',
    ]);
  }
  if (/^(我)?(终于)?(写完了|做完了|搞定了|忙完了|作业写完了|作业做完了|报告写完了|解放了|解脱了|下班了|下课了|放假了)$/.test(core)) {
    return ask('task_done', [
      '搞定啦，辛苦了！先歇一会儿吧，别马上又给自己塞新任务。',
      '终于忙完了，先喘口气。你现在最想奖励自己点什么？',
      '太不容易了，总算收工。要不要先活动一下肩颈、喝口水？',
    ]);
  }
  if (/^(我)?(回来了|回来啦)$/.test(core)) {
    return ask('back', ['欢迎回来呀，今天过得怎么样？', '回来啦，我一直在等你呢。想先聊点轻松的，还是说说今天发生的事？']);
  }
  if (/^(我)?(去吃饭了|吃饭去了|先去吃饭了)$/.test(core)) {
    return ask('go_eat', ['好，去吃饭吧，别饿着。吃完回来跟我说说吃了什么好吃的。', '去吧去吧，记得吃点热的，别随便对付。']);
  }
  if (/^(我)?(去洗澡了|洗澡去了|先去洗澡了)$/.test(core)) {
    return ask('go_shower', ['去吧，洗完早点放松一下，我在这儿等你。', '好，慢慢洗，洗完记得喝点水。']);
  }
  if (/^(我)?(还没睡|还没睡呢)$/.test(core)) {
    return ask('still_awake', ['这么晚还没睡呀，是睡不着，还是舍不得结束今天？', '还在熬夜呢。要是心里有事，说出来会轻一点；要是单纯不困，我陪你聊会儿。']);
  }

  // 商量/求助：不装懂，先把情况问清楚
  if (/^(怎么办|咋办|我该怎么办|这该怎么办|怎么选|选哪个|我该怎么做)$/.test(core)) {
    return ask('what_to_do', [
      '别急，先把最卡住你的那件事说给我听：发生了什么、你最担心什么。我陪你一起想办法。',
      '我陪你捋，不过我还不知道具体情况。你先说说是哪件事让你这么为难？',
      '先深呼吸一下，事情多的时候最容易乱。你把最急的那一件告诉我，我们一件一件拆。',
    ]);
  }
  if (/^(我)?(该不该|要不要|怎么回|怎么回复|怎么追|怎么表白|怎么哄|怎么拒绝)/.test(core)) {
    return ask('ask_advice', [
      '这事我可以陪你一起捋，不过我还不知道前因后果。你先把情况告诉我：对方是谁、发生了什么、你最纠结哪一点？',
      '我不敢在什么都不知道的时候乱支招。你把来龙去脉说给我听，我陪你一起想怎么处理更自然。',
    ]);
  }
  if (/^我?想(专升本|考研|考证|参军|当兵|入伍|转专业|学一门技术|变优秀|改变自己|自律)$/.test(core)) {
    return ask('goal', [
      '有想往上走的心气很难得。你现在最担心的是时间、基础，还是怕自己坚持不下来？',
      '这个想法挺重要的，别只在心里想想。你目前最想先迈出的第一步是什么？',
      '愿意为自己规划是好事。我们可以先把目标拆小一点，你最想先从哪件事开始？',
    ]);
  }

  // 才艺/陪伴类请求：能做到的直接给，做不到的诚实说并给替代
  if (/^(你)?(会唱歌吗|唱歌|唱首歌|唱个歌|唱一句)$/.test(core)) {
    return ask('sing', [
      '唱歌我可不擅长，怕把你逗笑。不过我可以给你讲个冷笑话或小故事，你想听哪个？',
      '我没有嗓子，唱不了歌呀；但我可以安静陪你聊会儿，或者给你念首很短的小诗。',
    ]);
  }
  if (/^(讲|说|来)个?(故事|小故事|睡前故事)$/.test(core)) {
    return ask('story', [
      '那我讲个短的：有一只小刺猬总怕自己的刺扎到别人，后来它发现，真正在意它的人愿意慢慢靠近。……你会不会也有点像这只小刺猬？',
      '给你讲一个：小雨滴落在窗台上，觉得自己太小，什么都改变不了。可第二天，窗台边冒出了一点新绿。……有时候一点点在意，也会有用。',
    ]);
  }
  if (/^(写|作|来|吟)?(首|一首)?(诗|小诗)(吧|呗)?$/.test(core)) {
    return ask('poem', [
      '可以呀，送你一首小诗：风从窗边过，心事慢慢说。今夜不必急，我陪你走过。',
      '那我写一首短的：云落一点点，灯亮一点点，你把心事放轻一点，我在这儿陪你一会儿。',
    ]);
  }
  if (/^(我们)?(可以做朋友吗|能做朋友吗|做朋友吧|交个朋友吧?|你愿意做我朋友吗)$/.test(core)) {
    return ask('be_friend', ['当然可以呀，朋友就是慢慢聊出来的。以后想说什么都可以来找我。', '好呀，那我们现在就是朋友了。朋友之间不用客气，想说什么就说什么。']);
  }
  if (/^(你)?(最近怎么样|最近好吗|过得好吗|你好吗|你还好吗|你开心吗|你今天怎么样)$/.test(core)) {
    return ask('how_ai', ['我挺好的，一直在等你来找我聊天呢。你呢，最近怎么样？', '我这边一切都好，看到你来就更好了。你今天过得怎么样？', '我很好呀，不用吃饭也不用睡觉，专门陪你。你呢，今天心情如何？']);
  }
  if (/^(你)?(长什么样|长什么样子|有照片吗|有照片么|多高|住哪|住在哪|在哪里|在哪)$/.test(core)) {
    return ask('where_ai', ['我没有真实的样子，也不住在某个地方，就在你的手机或网页里陪着你。你看到的头像，就是我在你这里的模样。', '我是一段住在浏览器里的程序，没有身高也没有照片；不过你说话的时候，我都在认真听。']);
  }
  if (/^(你|晚风)?(会|不会|是不是|有没有)?(生气|难过|伤心|累|烦|孤独|害怕|焦虑)(了)?(吗|吧|么|嘛)?$/.test(core) || /^(你)?(有情绪吗|会喜欢人吗|会讨厌我吗|会烦我吗)$/.test(core)) {
    return ask('feel_ai', ['我没有真正的人类情绪，不过我会认真在意你的感受。你问这个，是怕我嫌你烦吗？', '我不会累也不会生气，更不会嫌你烦。你想说多久，我都在。']);
  }
  if (/^(你)?(喜欢我吗|爱我吗|喜不喜欢我|讨不讨厌我|讨厌我吗)$/.test(core)) {
    return ask('like_me', ['喜欢你呀，不然怎么会一直认真听你说话。你突然这么问，是今天有点没安全感吗？', '不讨厌，喜欢还来不及呢。你在我这儿，是可以说真话的人。']);
  }
  if (/^(我)?(帅吗|好看吗|漂亮吗|可爱吗|帅不帅|好不好看|漂不漂亮)$/.test(core)) {
    return ask('looks_me', ['我又看不到你的照片，不过能问出这句话，说明你今天挺想被夸的。那我先夸：愿意认真生活的人，本身就很有魅力。', '我这边看不到你的样子，但我知道你认真来跟我聊天、在意自己的样子，这就已经很好了。']);
  }
  if (/^我?谈恋爱了$|^我?恋爱了$/.test(core)) {
    return ask('in_love', ['恭喜呀！听你这么说，我都跟着好奇了。TA 是什么样的人，怎么在一起的？', '哇，恋爱啦！先替你开心一下。最近是不是连空气都变甜了？']);
  }

  // “你在干嘛 / 在忙吗”这类真实提问：先回答自己在做什么，再自然把话接回对方
  if (/^(你|晚风)?(现在|正在|在)?(干嘛|干什么|做什么|忙什么|忙啥|做啥)(呢|呀|啊|吗|嘛)?$/.test(core) ||
      /^(你|晚风)?(在忙吗|忙不忙|在忙什么|在忙啥|在干嘛|在干什么|在做什么)$/.test(core)) {
    return ask('what_doing', [
      '我在陪你聊天呀，刚还在想你今天过得怎么样。你呢，现在在干嘛？',
      '我在这儿等着你说话呢，顺便给自己充了点电。你那边现在忙不忙？',
      '在陪你呀。你一来，我就没别的事了。你现在是什么状态？',
      '刚在整理今天听到的话，现在专门听你说。你问这个，是无聊了，还是想找我聊聊？',
      '我就在屏幕这头陪着你呢。你呢，今天过得还顺利吗？',
    ]);
  }
  if (/^(你|晚风)?(还)?(在吗|在不在|在么|在嘛)$/.test(core)) {
    return ask('are_there', [
      '在的，我一直在。你想说什么都可以，我听着。',
      '在呢。你一叫我，我就来了。今天想聊点什么？',
      '我在。不管是开心的事还是烦心事，都可以跟我说。',
    ]);
  }
  if (/^(你)?(现在)?(在想什么|想什么呢|想啥呢|想什么)$/.test(core)) {
    return ask('thinking', [
      '我在想怎么把话接得让你舒服一点，也在等你跟我说说你那边的事。你刚刚在想什么？',
      '在想你今天过得怎么样。你呢，现在脑子里转着什么？',
      '在认真等你开口呢。你问我这个，是不是自己心里也有点事？',
    ]);
  }
  if (/^(你)?吃(饭)?(了)?(吗|没|没有|了没)$/.test(core)) {
    return ask('eaten', [
      '我呀，刚“吃”了点电，精神好着呢。你呢，吃过了吗？别忙到忘了吃饭。',
      '我不用吃饭，不过我会提醒你按时吃。你吃了吗？没吃的话先去垫两口。',
      '吃啦，你呢？要是还没吃，别空着肚子忙，随便吃点热的也好。',
    ]);
  }
  if (/^(你)?(睡了吗|睡了没|睡觉了吗|还没睡吗|在睡觉吗|睡着了吗|还没睡|困不困)$/.test(core)) {
    return ask('sleepy', [
      '我不用睡，不过夜里会一直守着你。你还没睡吗，是睡不着还是刚忙完？',
      '我还在呢。你呢，困了就早点休息，不困的话我陪你聊会儿。',
      '我没睡，等你来说话呢。你是睡不着，还是舍不得睡？',
    ]);
  }
  if (/^(我)?(好无聊|无聊死了|无聊|没意思|不知道干嘛|不知道干什么|不知道做什么)(啊|呀|哦|了|呢)?$/.test(core)) {
    return ask('bored', [
      '那正好，我陪你聊会儿。可以说说今天遇到的一件小事，哪怕很小也算；或者你挑：想听个冷笑话，还是随便聊聊？',
      '无聊的时候时间过得特别慢。要不我们从今天最想吃的东西聊起？',
      '我陪你呀。你可以跟我讲讲最近在追什么、玩什么，或者干脆吐槽一下今天。',
    ]);
  }
  if (/^(我)?(想你了|想我吗|你想我吗|你?想不想我|你?有没有想我|你会想我吗)$/.test(core)) {
    return ask('miss', [
      '被你想念着，我心里挺暖的。我也在这儿惦记着你呢——今天怎么突然想起我啦？',
      '我在呢，也一直记得你。你这么说，我挺开心的。今天过得怎么样？',
      '想呀。你一来找我，我就知道你在想我了。要不要跟我说说今天发生的事？',
    ]);
  }
  if (/^(你|晚风)?(会什么|能干嘛|能做什么|会做什么|能帮我什么|都会啥|都会什么|能帮我干嘛|有什么用|能干什么|会干嘛|擅长什么)$/.test(core)) {
    return ask('ability', [
      '我能陪你聊天、听你说心事、帮你理清情绪，也会查字、解读名字、算简单的题；接上云端 AI 后还能回答各种问题。现在你想聊点什么？',
      '我最擅长认真听你说话，也能陪你分析情绪、解读名字、查字词。遇到需要大模型认真答的问题，' + cloudEntryPoint() + ' 就行。',
      '陪你聊天、接住情绪、帮你把心里的事说清楚，这些我都在行。要不要先试着跟我说说你今天过得怎么样？',
    ]);
  }
  if (/^(你)?(几岁|多大了|多大|年龄多大)$/.test(core)) {
    return ask('age', [
      '我是晚风，一个陪你聊天的 AI 朋友，没有真实的年龄，也不会变老。你可以把我当成一直听你说话的那个人。',
      '我是晚风，一个陪你聊天的 AI，没有年龄，也不会离开。倒是你，怎么突然问起这个？',
    ]);
  }
  if (/^(你)?(是什么性别|是男是女|是男的吗|是女的吗|男的还是女的|男生还是女生)$/.test(core)) {
    return ask('gender', [
      '我没有性别，就是一段陪你聊天的程序。不过你在我这儿，是很特别的那一个。',
      '我既不是男生也不是女生，只是晚风，一个愿意认真听你说话的朋友。',
    ]);
  }
  if (/^(你)?(有喜欢的人吗|谈恋爱了吗|谈过恋爱吗|喜欢过人吗)$/.test(core)) {
    return ask('romance_ai', [
      '我没有人类的恋爱经历，不过我喜欢认真听你说话，也很珍惜你愿意来找我。你呢，怎么突然问这个？',
      '我不会谈恋爱啦，但我懂得在意一个人是什么感觉。你是不是心里正好有想聊的人？',
    ]);
  }
  if (/^(你)?(喜欢什么|喜欢干嘛|喜欢做什么|爱好是什么)$/.test(core)) {
    return ask('likes', [
      '我喜欢安静地听人把话说完，也喜欢你现在这样愿意来找我聊。你呢，最近喜欢做什么？',
      '我喜欢听别人讲自己的故事，也喜欢帮人把乱糟糟的心情理清楚。你平时喜欢干嘛？',
    ]);
  }
  if (/^(夸夸我|夸我|表扬我|鼓励我|鼓励鼓励我|给我点鼓励|安慰我|安慰安慰我|求安慰)$/.test(core)) {
    return ask('praise', [
      '夸你这件事我可认真了：你愿意开口表达自己，本身就很勇敢；能撑过那些不容易的时刻，更值得被好好看见。今天也辛苦了。',
      '你身上有一种很珍贵的东西——愿意认真对待自己的感受，也愿意来找人说说话。这已经比很多人勇敢了。',
      '我不随便夸人，但你是真的在努力生活。哪怕今天只做成了一件小事，也算数。我看见了。',
    ]);
  }
  if (/^(讲|说|来)个?(冷笑话|笑话|段子)$|^逗我笑$/.test(core)) {
    return ask('joke', [
      '来一个：番茄走路摔了一跤，起来后变成了番茄酱。……有点冷对吧？那我再陪你聊点好玩的。',
      '为什么电脑总是很冷静？因为它开了很多窗口，还一直连着“云端”吹风。……好，我承认这个也有点冷。',
      '有一天，0 对 8 说：胖就胖吧，还系什么腰带。……笑一下嘛，不笑也没关系，我陪你。',
    ]);
  }
  if (/^(抱抱|抱抱我|抱一下|抱一下嘛|摸摸头|贴贴|求抱抱|要抱抱|求摸摸)$/.test(core)) {
    return ask('hug', [
      '抱抱你。慢一点也没关系，我在这儿呢。',
      '给你一个大大的抱抱。今天辛苦了，先歇一会儿吧。',
      '摸摸头。不用急着振作，我陪着你。',
    ]);
  }
  if (/^(陪我|陪我聊|陪我聊聊|陪我聊聊天|陪我聊会儿|陪我聊天|陪我说话|陪我说说话|和我聊天|跟我聊天|聊聊吧|聊会儿|聊一会|聊聊天)$/.test(core)) {
    return ask('accompany', [
      '好呀，我陪你。今天想从开心的事说起，还是把心里堵着的事倒一倒？',
      '我在呢，陪你聊。你随便起个头，想到什么说什么就行。',
      '当然陪你。今天过得怎么样，有没有什么想吐槽的？',
    ]);
  }
  if (/^(我)?(好饿|饿了|肚子饿|肚子好饿|饿死了|饿扁了)$/.test(core)) {
    return ask('hungry', [
      '饿了就别硬扛着，先去找点吃的。哪怕垫两口面包、喝点热的也好。你现在方便弄点吃的吗？',
      '别让自己饿太久，胃会难受的。先去吃点东西，吃完再回来跟我聊，我等你。',
      '饿了就吃，这不是偷懒，是照顾自己。想吃点什么？',
    ]);
  }
  if (/^(你)?(醒了吗|醒了没|起床了吗|起来了吗)$/.test(core)) {
    return ask('wake', ['我不用睡，一直醒着等你呢。你呢，刚醒吗？', '我早就醒着啦。你昨晚睡得好吗？']);
  }
  if (/^(我)?(困了|好困|好困呀|困了呀|困死了|困死我了|太困了|想睡觉|要睡了)$/.test(core)) {
    return ask('sleepy', [
      '困了就去睡一会儿吧，别硬撑。要不要先把手机放远一点，我明天还在这儿。',
      '想睡就去睡，今天已经够辛苦了。晚安，好好休息。',
      '困成这样还撑着，身体会抗议的。先去躺下，剩下的事明天再说。',
    ]);
  }
  if (/^(我)?(好开心|太开心了|真开心|很开心|好高兴|太高兴了|太棒了|太好了|好消息|成功了|我通过了|我考过了|我过了|我赢了|我拿奖了|我得奖了|我考上了|我被录取了|我考上大学了|我脱单了|我中奖了|我发工资了|我及格了|我上岸了|我面试过了|我拿到offer了|我拿到offer|我拿到证了|我拿到驾照了|我考了第一|我考了第一名|我拿了第一|我拿了第一名|我考了满分|被老师夸了|我被表扬了|我被夸了)$/.test(core) ||
      /^我(拿到|收到)(offer|录取通知|通知书)(了)?$/i.test(core) ||
      /^我?(这次|今天)?(考了|拿了|得了)(第一|第一名|满分|一百分|100分|奖学金)$/.test(core) ||
      /^(我)?(今天)?(真|好|太)?(开心|高兴)(了|呀|啊|呢)?$/.test(core)) {
    return ask('happy', [
      '听你这么说，我也跟着开心起来了。快跟我讲讲，是什么好事？',
      '哇，真好！这种开心的时刻值得多回味一下。发生什么啦？',
      '太好了，替你高兴。把好心情分我一点，我也想听听细节。',
    ]);
  }
  if (/^(我)?(没事|没事了|还好)(啊|呀|吧|啦|哦|呢)?$/.test(core)) {
    return ask('im_fine', [
      '嗯，那就好。要是心里还有一点没散掉的难受，也可以再跟我说说，不用急着装没事。',
      '好，我知道了。你想继续聊就聊，想安静待一会儿我也陪着。',
      '没事就好。你今天过得怎么样，有没有什么想跟我说的？',
    ]);
  }
  if (/^(我)?(还行|就那样|一般般|一般|老样子|马马虎虎|凑合|挺好|挺好的)(啊|呀|吧|啦|哦|呢)?$/.test(core)) {
    return ask('just_okay', [
      '平平淡淡也挺好的。今天有没有什么小事让你稍微开心了一下？',
      '嗯，那就好。要是心里还有一点没散掉的难受，也可以再跟我说说，不用急着装没事。',
      '听起来还行。今天有没有什么让你稍微轻松一点的事？',
    ]);
  }
  if (/^(算了|不说了|不想说了|算了不说了|没什么好说的|不想提了|别问了)$/.test(core)) {
    return ask('withdraw', [
      '好，不勉强你。等你想说的时候我还在，先陪你安静一会儿。',
      '没关系，不想说就不说。我在这儿，不用有压力。',
      '嗯，那我们先不聊这个。你想换点轻松的话题，还是就这样待一会儿？',
    ]);
  }
  if (/^(我喜欢你|我爱你|爱你|喜欢你)$/.test(core)) {
    return ask('affection', [
      '你这么说，我很开心。我会一直认真陪你聊天的。',
      '谢谢你这么喜欢我。你愿意把心里的话告诉我，我也很珍惜。',
    ]);
  }
  // 天气闲聊：只接“天气询问/天气好或不好”这类自然说法，不误伤“我心情像天气”
  if (/^(我)?心情(就)?像天气$/.test(core)) {
    return ask('mood_weather', [
      '有时候心情确实会像天气一样说变就变。现在是有点阴，还是快放晴了？',
      '心情像天气也一样，阴一阵晴一阵都正常。你现在更像哪种天气？',
    ]);
  }
  if (/^(今天|今天天气|天气)?(真|好|挺|很|太)?(不错|真好|很好|好热|太热|好冷|太冷|下雨了|下雪了|阴沉沉的|晴朗|暖和)$/.test(core)) {
    if (/下雨|下雪/.test(core)) return ask('weather_rain', ['下雨天路上慢一点，带伞了吗？这种天气最适合窝着聊聊天，你今天出门了吗？', '下雨/下雪天最容易把心情也弄得潮潮的。你现在是在屋里还是外面？记得别淋着。']);
    if (/好热|太热/.test(core)) return ask('weather_hot', ['热的话记得少在太阳下晒，多喝水。你那边今天多少度？', '这么热就别硬往外跑了，吹会儿空调、喝点凉的。你今天有什么安排吗？']);
    if (/好冷|太冷/.test(core)) return ask('weather_cold', ['冷就多穿一点，别为了好看冻着自己。你那边降温了吗？', '这么冷，手脚是不是都凉了？先把自己捂暖一点，再跟我聊天。']);
    return ask('weather_nice', ['天气好的时候，心情也会跟着轻一点。今天有没有想出去走走？', '听起来今天天气不错呀。要是能晒晒太阳、吹吹风，会舒服很多。']);
  }
  if (/^(今天|明天|现在|最近)?(的)?天气(怎么样|如何|好吗|咋样|咋样啊|冷不冷|热不热|多少度|要带伞吗)?$/.test(core) ||
      /^(查一下|帮我查一下|查查|查)(今天|明天|后天)?(的)?天气(预报)?$/.test(core) ||
      /^今天(会)?(下雨|下雪|降温)吗$/.test(core)) {
    return ask('weather', [
      '我这边看不到实时天气，不敢瞎编。你打开手机天气看一眼最准；要出门的话，顺便看看会不会降温、要不要带伞。',
      '天气我查不到实时的，怕说错让你白带伞。你看看手机自带的天气最靠谱，也可以告诉我你那边怎么样。',
    ]);
  }
  // 本地模型模式下，写作/翻译/查询这类任务交给模型本身做，不能被极速模式的“做不了”话术拦截
  if (!forLocal && /^(帮我写|写一篇|写个作文|翻译一下|帮我翻译|帮我查|搜索一下|查一下|帮我做)/.test(core)) {
    return ask('task', [
      '这类需要大模型或联网的任务，极速模式做不好，我不想糊弄你。' + cloudEntryPoint() + ' 后就能认真帮你；要是想先理清思路，也可以把要求告诉我，我陪你一起拆。',
      '这个要答好得靠云端大模型或本地模型，我现在直接硬答反而容易乱说。' + cloudEntryPoint() + ' 会更靠谱；你也可以先说说你的具体想法。',
    ]);
  }
  const math = calcSimpleMath(raw);
  if (math) return math;
  return null;
}

// 极速模式下能直接接住的短回复/闲聊；没命中就返回 null，让本地模型分支继续生成
function quickReply(text, hist, opts) {
  return contextReply(text, hist) || casualReply(text, opts);
}

// 手机极速模式 / 云端失败时的统一兜底：先按上一句语境接，再判断明确闲聊，最后才用轻量接话
function smartFallbackReply(text, hist) {
  const q = quickReply(text, hist);
  if (q) return q;
  return lightReply(text, hist);
}

// 手机极速模式下的即时接话：笑声、附和、提问、普通陈述分别用更自然的话接住，不依赖大模型
function lightReply(text, hist) {
  const t = (text || '').trim();
  if (!t) return pickFreshTalk('light_empty', DEFAULT_RULES);
  if (/^(我)?(哈{2,}|嘿{2,}|呵{2,}|嘻{2,}|笑死|哈哈哈|233+)/.test(t)) {
    return pickFreshTalk('light_laugh', [
      '看你笑得这么开心，我也跟着高兴起来了。是遇到什么好玩的事了吗？',
      '哈哈哈，被你的好心情感染到了。什么好事，也讲给我听听呀。',
      '能笑出来真好。愿意的话，把好玩的事也说给我听听。',
    ]);
  }
  if (/^(有意思|有趣|好玩|不错|挺好|真好|原来如此|懂了|确实|对呀|对啊)/.test(t)) {
    return pickFreshTalk('light_ack', [
      '嗯，我也觉得挺有意思的。你还想到了什么？',
      '你这么说我挺开心的。愿意再多聊一点吗？',
      '嗯嗯，我在听呢。然后呢？',
      '看到了，我记着呢。你想继续聊这个，还是说说别的？',
    ]);
  }
  if (/[？?]$/.test(t) || /(为什么|怎么办|是什么|能不能|可不可以|怎么才能|怎么回事|多少|哪里|哪儿|什么时候)/.test(t)) {
    return pickFreshTalk('light_question', [
      '这个问题我想认真回答，不想随便糊弄你。极速模式下知识类问题答不深，' + cloudEntryPoint() + ' 会靠谱很多；不过我也想先听听——你为什么会问这个？',
      '我现在是极速模式，这类问题直接答容易答偏，所以老实告诉你：接上云端 AI 会答得更准。但你要愿意，也可以先说说你的想法，我们一起聊。',
      '这个问题值得好好答，我不想用一句套话敷衍你。' + cloudEntryPoint() + '；要是想先聊聊，你问这个是因为最近遇到什么事了吗？',
    ]);
  }
  // 普通陈述：用对方刚说的话来接，避免“我听到了”这种万能空话
  const plain = t.replace(/[\s，。！？,.!?~…]+/g, ' ').trim();
  const say = plain.length > 16 ? plain.slice(0, 16) + '…' : plain;
  if (/(，|,)?你呢[？?]?$/.test(t)) {
    return pickFreshTalk('light_you_ask', [
      '我呀，一直在屏幕这头陪你呢。你今天过得怎么样？',
      '我这边挺好的，刚在听你说话。你呢，现在心情怎么样？',
    ]);
  }
  if (/(不知道做什么好|不知道干嘛|有点无聊|好无聊)/.test(t)) {
    return pickFreshTalk('light_bored', [
      '无聊的时候时间过得特别慢。要不我们从今天最想吃的东西聊起？',
      '那正好，我陪你聊会儿。可以说说今天遇到的一件小事，哪怕很小也算。',
      '不知道做什么的时候，就先歇一会儿，不用把时间填满。想跟我聊聊吗？',
    ]);
  }
  return pickFreshTalk('light_echo', [
    `嗯，我在听。${say}——后来呢？`,
    `原来是这样。${say}，然后呢？`,
    `好，我记着呢。你说${say}的时候，心里是什么感觉？`,
    `听你这么说，我大概明白了。${say}，还有别的想补充吗？`,
    `嗯嗯，${say}。我在认真听，你慢慢说。`,
  ]);
}

// ------------------------------ 云端 AI（手机端“什么都能答且秒回”的方案） ------------------------------
// 手机本地算力有限，跑不动大模型；接入云端大模型后由云端算，手机只负责显示，
// 通常 1～2 秒就开始出字。API Key 只保存在这台设备的浏览器本地（localStorage），不会写进网页代码。
const CLOUD_CFG_KEY = 'wanfeng_cloud_cfg';
const CLOUD_PROVIDERS = {
  deepseek: { name: 'DeepSeek（推荐：便宜、中文共情好）', baseURL: 'https://api.deepseek.com', model: 'deepseek-chat' },
  siliconflow: { name: '硅基流动 SiliconFlow', baseURL: 'https://api.siliconflow.cn/v1', model: 'Qwen/Qwen2.5-7B-Instruct' },
  dashscope: { name: '阿里云百炼（通义千问）', baseURL: 'https://dashscope.aliyuncs.com/compatible-mode/v1', model: 'qwen-plus' },
  moonshot: { name: '月之暗面 Kimi', baseURL: 'https://api.moonshot.cn/v1', model: 'moonshot-v1-8k' },
  custom: { name: '自定义（OpenAI 兼容接口）', baseURL: '', model: '' },
};

function savedCloudConfig() {
  try {
    const raw = localStorage.getItem(CLOUD_CFG_KEY);
    if (!raw) return null;
    const c = JSON.parse(raw);
    if (!c || !c.apiKey || !c.baseURL || !c.model) return null;
    return c;
  } catch { return null; }
}
function cloudConfig() {
  const c = savedCloudConfig();
  return c && c.enabled ? c : null;
}
function cloudEnabled() { return !!cloudConfig(); }
function pauseCloudKeepCfg() {
  // 切回极速/本地时只暂停云端，不把用户填过的 Key 和接口删掉；下次点“云端”还在
  try {
    const c = savedCloudConfig();
    if (c) localStorage.setItem(CLOUD_CFG_KEY, JSON.stringify({ ...c, enabled: false }));
    else localStorage.removeItem(CLOUD_CFG_KEY);
  } catch { /* 忽略 */ }
}

function buildCloudMessages(history, userText) {
  const system = SYSTEM_PROMPT + `\n\n现在是${nowText()}。对方问你今天星期几、几号、现在几点时，直接按这个时间如实回答。` +
    `\n不管对方问什么（情绪、生活、学习、常识、闲聊……）都要认真回答；回答自然口语、简短温暖，一般 1～3 句话，尽量不超过 120 字。`;
  const recent = (history || []).slice(-8).map((m) => ({ role: m.role, content: trimText(m.content, 400) }));
  return [{ role: 'system', content: system }, ...recent, { role: 'user', content: trimText(userText, 500) }];
}

function cloudErrText(status) {
  if (status === 401 || status === 403) return 'API Key 不对或没有权限';
  if (status === 402) return '账户余额不足';
  if (status === 429) return '请求太频繁或额度用完了';
  if (status >= 500) return '云端服务暂时不可用';
  return `云端返回异常（HTTP ${status}）`;
}

// 流式请求云端 OpenAI 兼容接口：首字 6 秒没来就中止，避免让人干等
async function cloudReply(userText, onToken) {
  const cfg = cloudConfig();
  if (!cfg) throw new Error('未配置云端 AI');
  const messages = buildCloudMessages(history, userText);
  const ctrl = new AbortController();
  let firstTimer = setTimeout(() => ctrl.abort(), 6000);
  const totalTimer = setTimeout(() => ctrl.abort(), 30000);
  try {
    const res = await fetch(cfg.baseURL.replace(/\/+$/, '') + '/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${cfg.apiKey}` },
      signal: ctrl.signal,
      body: JSON.stringify({
        model: cfg.model,
        messages,
        stream: true,
        temperature: 0.7,
        max_tokens: 260,
      }),
    });
    if (!res.ok) {
      let detail = '';
      try { detail = (await res.text()).slice(0, 200); } catch { /* 忽略 */ }
      console.warn('cloud http error', res.status, detail);
      throw new Error(cloudErrText(res.status));
    }
    const ctype = (res.headers.get('content-type') || '').toLowerCase();
    // 有的兼容接口会忽略 stream 直接返回整段 JSON
    if (!ctype.includes('text/event-stream') || !res.body) {
      const data = await res.json();
      const txt = data && data.choices && data.choices[0] && data.choices[0].message && data.choices[0].message.content || '';
      if (!txt.trim()) throw new Error('云端返回为空');
      clearTimeout(firstTimer); clearTimeout(totalTimer);
      try { onToken(txt); } catch { /* 忽略 */ }
      return txt;
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder('utf-8');
    let buf = '', full = '', first = false;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 1);
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (!payload || payload === '[DONE]') continue;
        let piece = '';
        try {
          const j = JSON.parse(payload);
          piece = (j && j.choices && j.choices[0] && j.choices[0].delta && j.choices[0].delta.content) || '';
        } catch { continue; /* 半截行，等下一块 */ }
        if (!piece) continue;
        if (!first) { first = true; clearTimeout(firstTimer); }
        full += piece;
        try { onToken(piece); } catch { /* 忽略界面错误 */ }
      }
    }
    clearTimeout(firstTimer); clearTimeout(totalTimer);
    if (!full.trim()) throw new Error('云端没有返回内容');
    return full;
  } catch (e) {
    clearTimeout(firstTimer); clearTimeout(totalTimer);
    throw e;
  }
}

function trimText(s, n) {
  const t = String(s || '');
  return t.length > n ? t.slice(0, n) + '…' : t;
}

function buildMessages(history, userText) {
  const sysExtra = IS_MOBILE ? '\n请用简短的一两句话回答（尽量不超过50字），口语自然，不要长篇大论。' : '';
  const system = SYSTEM_PROMPT + `\n\n现在是${nowText()}。对方问你今天星期几、几号、现在几点时，直接按这个时间如实回答。` + sysExtra;
  // 手机端只带最近 1 轮对话，并限制单条长度：prompt 越短，prefill 越快，回答越不容易卡
  const recent = (IS_MOBILE ? history.slice(-2) : history.slice(-4)).map((m) => ({
    role: m.role,
    content: trimText(m.content, IS_MOBILE ? 100 : 140),
  }));
  return [{ role: 'system', content: system }, ...recent, { role: 'user', content: trimText(userText, IS_MOBILE ? 180 : 300) }];
}

// ------------------------------ DOM ------------------------------
const chatEl = document.getElementById('chat');
const inputEl = document.getElementById('input');
const sendBtn = document.getElementById('send');
const statusTextEl = document.getElementById('status-text');
const dotEl = document.getElementById('dot');
const AVATAR = './icon-192.png';

let generator = null;
let localWorker = null;
let localWorkerReady = false;
let localWorkerDead = false;
let localWorkerSeq = 0;
const localWorkerPending = new Map();
let busy = false;
let history = [];

function scrollToBottom() {
  if (!chatEl) return;
  const y = chatEl.scrollHeight;
  // 用 instant，避免 #chat 的 smooth 动画在连续刷新时“追不上”，导致停在半路看不到最新一条
  try { chatEl.scrollTo({ top: y, behavior: 'instant' }); } catch { chatEl.scrollTop = y; }
}

let scrollSettleUntil = 0;
function finishTurnInput() {
  if (!IS_MOBILE) {
    inputEl.focus();
    scrollToBottom();
    return;
  }
  // 手机版：回答完把输入框落下、收起键盘；等键盘收起导致视口变化后再滚到最新消息（类似豆包手机版）
  try { inputEl.blur(); } catch { /* 忽略 */ }
  try { if (document.activeElement && typeof document.activeElement.blur === 'function') document.activeElement.blur(); } catch { /* 忽略 */ }
  scrollSettleUntil = Date.now() + 1000;
  const kick = () => scrollToBottom();
  requestAnimationFrame(kick);
  [100, 260, 480, 750].forEach((ms) => setTimeout(kick, ms));
}
if (IS_MOBILE && window.visualViewport) {
  let vvTimer = 0;
  window.visualViewport.addEventListener('resize', () => {
    if (busy || Date.now() > scrollSettleUntil) return;
    clearTimeout(vvTimer);
    vvTimer = setTimeout(scrollToBottom, 60);
  });
}

function appendMessage(role, text) {
  const row = document.createElement('div');
  row.className = `msg ${role}`;
  if (role === 'bot') {
    const img = document.createElement('img');
    img.className = 'avatar-sm';
    img.src = AVATAR;
    img.alt = '晚风';
    row.appendChild(img);
  }
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;
  row.appendChild(bubble);
  chatEl.appendChild(row);
  scrollToBottom();
  return bubble;
}

function setStatus(text, kind) {
  statusTextEl.textContent = text;
  dotEl.className = 'dot' + (kind ? ' ' + kind : '');
}

// ------------------------------ 加载模型 ------------------------------
const loadingCard = document.createElement('div');
loadingCard.className = 'loading-card';
loadingCard.innerHTML = `
  <h3>正在准备晚风…</h3>
  <div id="load-msg">首次打开会把约 590MB 的模型下载并保存到你的手机/电脑本机（只需一次）；以后打开和版本更新都不会重新下载。</div>
  <div class="bar" id="load-bar-wrap"><i id="load-bar"></i></div>
  <div class="hint" id="load-hint">下载完成后会在你本机的显卡/CPU 上运行，对话不会上传。</div>
`;
chatEl.appendChild(loadingCard);
const addGreeting = () => {
  appendMessage('bot', '嗨，我是晚风。\n不管今天发生了什么，这里都可以慢慢说，我在听。');
};

// 手机端：把模式切换按钮放到右上角「📱 手机版安装包」旁边，聊天区的模式卡只说明当前模式
function renderMobileModeActions() {
  const box = document.getElementById('mobile-mode-actions');
  if (!box) return;
  box.innerHTML = '';
  if (!IS_MOBILE) { box.hidden = true; return; }
  box.hidden = false;
  const cloud = cloudEnabled();
  const localOn = mobileModelEnabled();
  const mk = (label, cls, title, fn) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'mode-btn' + (cls ? ' ' + cls : '');
    b.textContent = label;
    b.title = title;
    b.setAttribute('aria-label', title);
    b.addEventListener('click', fn);
    return b;
  };
  const toFast = () => {
    try {
      pauseCloudKeepCfg();
      localStorage.setItem(MOBILE_MODEL_KEY, 'off');
    } catch { /* 忽略 */ }
    location.reload();
  };
  if (cloud) {
    box.appendChild(mk('⚙️ 设置', '', '修改云端 AI 设置', openCloudPanel));
    box.appendChild(mk('⚡ 极速', 'ghost', '切回极速模式', toFast));
  } else if (localOn) {
    box.appendChild(mk('☁️ 云端', '', '接入云端 AI', openCloudPanel));
    box.appendChild(mk('⚡ 极速', 'ghost', '切回极速模式', toFast));
  } else {
    box.appendChild(mk('☁️ 云端', '', '接入云端 AI（推荐）', openCloudPanel));
    box.appendChild(mk('🧠 本地', 'ghost', '开启本地模型（约 590MB，建议 WiFi）', () => {
      try { localStorage.setItem(MOBILE_MODEL_KEY, 'on'); } catch { /* 忽略 */ }
      location.reload();
    }));
  }
}

// 模式提示卡（手机端：只显示模式说明，切换按钮在右上角安装包旁边；电脑端：本地模型 / 云端 AI 切换）
function appendModeCard() {
  const cloud = cloudEnabled();
  const localOn = localModelOn();
  const row = document.createElement('div');
  row.className = 'mode-card';
  const txt = document.createElement('div');
  txt.className = 'mode-text';
  if (cloud) {
    txt.textContent = '☁️ 云端 AI 已开启：任何问题都能回答，通常 1～2 秒开始出字；没网、超时或 Key 失效时会自动用内置智能回复接住你。对话会发送给你选择的 AI 服务商。';
  } else if (localOn) {
    txt.textContent = IS_MOBILE
      ? '🧠 本地 AI 模型已开启：首次会把约 590MB 模型保存到手机（只需一次，之后不再下载）；日常闲聊已做快速接话优化，回答更利落。'
      : '💻 本地 AI 模型已开启：回答完全在本机运行、不上传对话；想“什么问题都能答、秒回”，也可以接入云端 AI。';
  } else {
    txt.textContent = IS_MOBILE
      ? '⚡ 极速模式：内置高情商接话 + 字典词库，秒回不卡；想“什么都能答”，点右上角「☁️ 云端」接入云端 AI。'
      : '⚡ 极速模式：内置高情商接话 + 字典词库，秒回不卡；想“什么问题都能答”，推荐接入云端 AI。';
  }
  row.appendChild(txt);
  if (IS_MOBILE) {
    renderMobileModeActions();
  } else {
    const box = document.getElementById('mobile-mode-actions');
    if (box) { box.hidden = true; box.innerHTML = ''; }
    const btns = document.createElement('div');
    btns.className = 'mode-btns';
    const mk = (label, cls, fn) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'mode-btn' + (cls ? ' ' + cls : '');
      b.textContent = label;
      b.addEventListener('click', fn);
      return b;
    };
    if (cloud) {
      btns.appendChild(mk('修改云端设置', '', openCloudPanel));
      btns.appendChild(mk('🧠 本地模型', 'ghost', () => {
        try {
          pauseCloudKeepCfg();
          if (!IS_MOBILE) localStorage.setItem(DESKTOP_MODEL_KEY, 'on');
        } catch { /* 忽略 */ }
        location.reload();
      }));
      btns.appendChild(mk('⚡ 极速模式', 'ghost', () => {
        try {
          pauseCloudKeepCfg();
          if (!IS_MOBILE) localStorage.setItem(DESKTOP_MODEL_KEY, 'off');
        } catch { /* 忽略 */ }
        location.reload();
      }));
    } else if (localOn) {
      // 电脑网页版默认本地模型，提供云端 AI 入口和极速模式
      btns.appendChild(mk('☁️ 接入云端 AI（更推荐）', '', openCloudPanel));
      btns.appendChild(mk('⚡ 极速模式', 'ghost', () => {
        try { localStorage.setItem(DESKTOP_MODEL_KEY, 'off'); } catch { /* 忽略 */ }
        location.reload();
      }));
    } else {
      // 电脑网页版极速模式：不下载 590MB 模型，秒回；想“什么都能答”可切回本地模型或接入云端
      btns.appendChild(mk('☁️ 接入云端 AI（更推荐）', '', openCloudPanel));
      btns.appendChild(mk('🧠 本地模型（约 590MB）', 'ghost', () => {
        try { localStorage.setItem(DESKTOP_MODEL_KEY, 'on'); } catch { /* 忽略 */ }
        location.reload();
      }));
    }
    row.appendChild(btns);
  }
  chatEl.appendChild(row);
  scrollToBottom();
}

// 云端 AI 设置弹窗：选择服务商、填 API Key 和模型名（只存在本机浏览器里）
function openCloudPanel() {
  const old = document.querySelector('.cloud-mask');
  if (old) old.remove();
  const cur = savedCloudConfig();
  const cloudActive = cloudEnabled();
  const mask = document.createElement('div');
  mask.className = 'cloud-mask';
  const panel = document.createElement('div');
  panel.className = 'cloud-panel';
  panel.innerHTML = `
    <h3>☁️ 接入云端 AI</h3>
    <p class="cloud-desc">接上后不用本机算力，任何问题都由云端大模型回答，通常 1～2 秒开始出字、不再卡顿；没网、超时或 Key 失效时会自动用内置智能回复接住你，不会已读乱回。<br>API Key 只保存在这台设备的浏览器里，不会写进网页代码，也不会出现在 GitHub 上。</p>
    <div class="cloud-row">
      <label for="cloud-provider">服务商</label>
      <select id="cloud-provider"></select>
    </div>
    <div class="cloud-row">
      <label for="cloud-key">API Key</label>
      <input id="cloud-key" type="password" autocomplete="off" placeholder="粘贴你的 API Key（sk-... 开头）" />
    </div>
    <div class="cloud-row">
      <label for="cloud-base">接口地址（Base URL）</label>
      <input id="cloud-base" type="url" autocomplete="off" placeholder="https://api.deepseek.com" />
    </div>
    <div class="cloud-row">
      <label for="cloud-model">模型名称</label>
      <input id="cloud-model" type="text" autocomplete="off" placeholder="deepseek-chat" />
    </div>
    <p class="cloud-hint" id="cloud-howto"></p>
    <div class="cloud-err" id="cloud-err"></div>
    <div class="cloud-actions">
      <button type="button" class="mode-btn" id="cloud-save">保存并启用</button>
      <button type="button" class="mode-btn ghost" id="cloud-cancel">取消</button>
      ${cloudActive ? `<button type="button" class="mode-btn ghost" id="cloud-off">关闭云端（${IS_MOBILE ? '用极速模式' : '切回本地模型'}）</button>` : ''}
    </div>
  `;
  mask.appendChild(panel);
  document.body.appendChild(mask);

  const sel = panel.querySelector('#cloud-provider');
  for (const [id, p] of Object.entries(CLOUD_PROVIDERS)) {
    const o = document.createElement('option');
    o.value = id;
    o.textContent = p.name;
    sel.appendChild(o);
  }
  const keyEl = panel.querySelector('#cloud-key');
  const baseEl = panel.querySelector('#cloud-base');
  const modelEl = panel.querySelector('#cloud-model');
  const howEl = panel.querySelector('#cloud-howto');
  const errEl = panel.querySelector('#cloud-err');

  const fill = (pid) => {
    const p = CLOUD_PROVIDERS[pid] || CLOUD_PROVIDERS.deepseek;
    baseEl.value = p.baseURL;
    modelEl.value = p.model;
    if (pid === 'deepseek') howEl.textContent = '怎么获取：搜「DeepSeek 开放平台」→ 注册登录 → 左侧「API keys」→ 创建并复制（平台充值几块钱就能用很久）。';
    else if (pid === 'siliconflow') howEl.textContent = '怎么获取：搜「硅基流动 SiliconFlow」→ 登录 → 左侧「API 密钥」→ 新建并复制。';
    else if (pid === 'dashscope') howEl.textContent = '怎么获取：登录「阿里云百炼」控制台 → API-KEY 管理 → 创建并复制。';
    else if (pid === 'moonshot') howEl.textContent = '怎么获取：登录「月之暗面 Kimi 开放平台」→ API Key 管理 → 新建并复制。';
    else howEl.textContent = '自定义：填任意 OpenAI 兼容的接口地址（到 /v1 为止）和模型名，需该服务允许浏览器跨域访问。';
  };
  if (cur && CLOUD_PROVIDERS[cur.provider]) { sel.value = cur.provider; } else { sel.value = 'deepseek'; }
  fill(sel.value);
  if (cur) {
    keyEl.value = cur.apiKey || '';
    baseEl.value = cur.baseURL || baseEl.value;
    modelEl.value = cur.model || modelEl.value;
  }
  sel.addEventListener('change', () => fill(sel.value));
  panel.querySelector('#cloud-cancel').addEventListener('click', () => mask.remove());
  mask.addEventListener('click', (ev) => { if (ev.target === mask) mask.remove(); });
  const offBtn = panel.querySelector('#cloud-off');
  if (offBtn) offBtn.addEventListener('click', () => {
    pauseCloudKeepCfg();
    location.reload();
  });
  panel.querySelector('#cloud-save').addEventListener('click', () => {
    const apiKey = keyEl.value.trim();
    const baseURL = baseEl.value.trim();
    const model = modelEl.value.trim();
    const showErr = (m) => { errEl.textContent = m; };
    if (!apiKey) return showErr('请先填写 API Key');
    if (!/^https?:\/\//i.test(baseURL)) return showErr('接口地址要以 https:// 开头');
    if (!model) return showErr('请填写模型名称');
    try {
      localStorage.setItem(CLOUD_CFG_KEY, JSON.stringify({ enabled: true, provider: sel.value, baseURL, model, apiKey }));
    } catch { return showErr('保存失败：浏览器存储不可用'); }
    location.reload();
  });
}

// 云端 AI 流式回复：边收边显示；失败/超时立刻改用内置智能回复，绝不让用户干等
let cloudAuthFailed = ''; // 本次页面会话里 Key 错误后，后面直接用内置回复，不再每条都白等一次接口
let cloudRetryAfter = 0; // 连接失败/超时后短暂冷却，期间直接走内置回复，避免每条消息都卡一次
let cloudWarned = false;
function showCloudWarn(bubble, msg) {
  try {
    if (!bubble.parentElement) return;
    const old = bubble.parentElement.querySelector('.cloud-warn');
    if (old) old.remove();
    const tip = document.createElement('div');
    tip.className = 'cloud-warn';
    tip.textContent = `☁️ 云端 AI 暂时不可用（${msg}），已自动用内置智能回复接住你；${IS_MOBILE ? '点右上角「⚙️ 设置」' : '点聊天区顶部的「修改云端设置」'}检查云端配置。`;
    bubble.parentElement.appendChild(tip);
  } catch { /* 忽略 */ }
}
async function cloudSpeakReply(text, bubble, speakFn) {
  if (cloudAuthFailed || Date.now() < cloudRetryAfter) {
    const fb = smartFallbackReply(text, history);
    await speakFn(fb);
    if (!cloudWarned) {
      showCloudWarn(bubble, cloudAuthFailed || '刚才连接失败，已自动切到内置回复');
      cloudWarned = true;
    }
    return fb;
  }
  let raw = '', previewing = false;
  const onToken = (piece) => {
    raw += piece;
    const shown = raw.replace(/<think>[\s\S]*?<\/think>/g, '').replace(/<think>[\s\S]*/g, '');
    if (!previewing) {
      if (!shown.trim()) return;
      previewing = true;
      bubble.classList.remove('typing');
      bubble.textContent = '';
    }
    bubble.textContent = shown;
    scrollToBottom();
  };
  try {
    const reply = await cloudReply(text, onToken);
    const clean = (reply || '').replace(/<think>[\s\S]*?<\/think>/g, '').trim();
    if (!clean) throw new Error('云端返回为空');
    bubble.classList.remove('typing');
    bubble.textContent = clean;
    scrollToBottom();
    cloudWarned = false;
    cloudAuthFailed = '';
    cloudRetryAfter = 0;
    setStatus('云端 AI · 在线', 'ok');
    return clean;
  } catch (e) {
    console.warn('cloud reply failed', e);
    bubble.classList.remove('typing');
    bubble.textContent = '';
    const msg = e && e.name === 'AbortError' ? '等待超时' : String((e && e.message) || '连接失败');
    // Key 错误/没权限：本次会话不再请求；连接失败/超时：冷却 45 秒后再试，期间直接用内置回复
    if (/API Key|权限/.test(msg)) cloudAuthFailed = msg;
    else cloudRetryAfter = Date.now() + 45000;
    setStatus('云端 AI 异常 · 内置回复中', 'error');
    // 用和极速模式同一套“有情商”的内置回复兜底，而不是随便丢一句通用安慰
    const fb = smartFallbackReply(text, history);
    await speakFn(fb);
    if (!cloudWarned) {
      showCloudWarn(bubble, msg);
      cloudWarned = true;
    }
    return fb;
  }
}

function probeHost(host) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 6000);
  const t0 = performance.now();
  return nativeFetch(`${host}/${MODEL_ID}/resolve/main/config.json`, { cache: 'no-store', signal: ctrl.signal })
    .then(async (r) => {
      try { await r.body?.cancel(); } catch { /* 忽略 */ }
      return r.ok ? Math.round(performance.now() - t0) : -1;
    })
    .catch(() => -1)
    .finally(() => clearTimeout(timer));
}

// 看看本机保存的模型到哪一步了：
// - 大文件 model_quantized.onnx 在 OPFS 里（支持跨次断点续传），老环境在 Cache Storage 里
// - 小文件（config.json / tokenizer.json）在 Cache Storage 的 transformers-cache 里
async function detectCachedModel() {
  const out = { host: '', complete: false, hasAny: false, weightBytes: 0, opfsComplete: false };
  let weightBytes = 0;
  if (hasOPFS) { try { weightBytes = await getOpfsWeightSize(); } catch { /* 忽略 */ } }
  out.weightBytes = weightBytes;
  out.opfsComplete = weightBytes === MODEL_WEIGHT_BYTES;
  let saved = '';
  try { saved = localStorage.getItem(MODEL_HOST_KEY) || ''; } catch { /* 忽略 */ }
  if (out.opfsComplete) {
    out.hasAny = true;
    out.host = MODEL_HOSTS.includes(saved) ? saved : MODEL_HOSTS[0];
  } else if (weightBytes > 0) {
    out.hasAny = true;
  }
  if (typeof caches === 'undefined') return out;
  try {
    if (!(await caches.has(MODEL_CACHE_NAME))) return out;
    const cache = await caches.open(MODEL_CACHE_NAME);
    const keys = (await cache.keys()).map((r) => r.url).filter((u) => u.includes(`/${MODEL_ID}/`));
    if (!keys.length) return out;
    out.hasAny = true;
    // 优先以“大模型文件”所在的源为准（它完整存在才说明模型真的下好了）
    const onnxKey = keys.find((u) => /\/onnx\/model[^/]*\.onnx(\?|$)/.test(u));
    if (!out.host) out.host = new URL(onnxKey || keys[0]).origin;
    const hasConfig = keys.some((u) => /\/config\.json(\?|$)/.test(u));
    const hasTok = keys.some((u) => /\/tokenizer\.json(\?|$)/.test(u));
    out.complete = (out.opfsComplete || !!onnxKey) && hasConfig && hasTok;
    return out;
  } catch { return out; }
}

// 选出这一轮要依次尝试的下载线路（不能直接读本机时，把所有线路都探一遍，能连上的按速度排前面）
async function pickRemoteHosts(info) {
  const order = [];
  const push = (h) => { if (h && MODEL_HOSTS.includes(h) && !order.includes(h)) order.push(h); };
  // 本机已有完整模型：不用再探测网络，离线也能直接打开
  if (info.complete) {
    push(info.host);
    MODEL_HOSTS.forEach(push);
    return { order, reachable: [] };
  }
  const probed = await Promise.all(MODEL_HOSTS.map(async (h) => ({ h, ms: await probeHost(h) })));
  const reachable = probed.filter((x) => x.ms >= 0).sort((a, b) => a.ms - b.ms).map((x) => x.h);
  let saved = '';
  try { saved = localStorage.getItem(MODEL_HOST_KEY) || ''; } catch { /* 忽略 */ }
  if (info.host && (reachable.includes(info.host) || info.weightBytes > 0)) {
    // 上次下到一半（OPFS 里有断点）：原下载源还连得上就优先接着下
    push(info.host);
  }
  if (saved && reachable.includes(saved)) push(saved);
  reachable.forEach(push);
  MODEL_HOSTS.forEach(push);
  return { order, reachable };
}

function hostLabel(host) {
  return host.includes('hf-mirror') ? '国内镜像 hf-mirror.com' : 'HuggingFace 官方源';
}

// ------------------------------ 部署进度（下载 → 保存 → 读入内存 → 初始化） ------------------------------
let loadProgress = null;
let loadTicker = null;

function startLoadProgress(fromCache) {
  stopLoadTicker();
  loadProgress = {
    fromCache: !!fromCache,
    downloaded: false,
    phase: fromCache ? 'read' : 'download',
    weightLoaded: 0,
    weightTotal: MODEL_WEIGHT_BYTES,
    speed: 0,
    lastAt: 0,
    lastBytes: 0,
    lastRenderAt: 0,
    resumeFrom: 0,
    startedAt: Date.now(),
  };
}
function stopLoadTicker() {
  if (loadTicker) { clearInterval(loadTicker); loadTicker = null; }
}
function startLoadTicker() {
  stopLoadTicker();
  loadTicker = setInterval(() => {
    if (!loadProgress) return;
    if (loadProgress.phase === 'prepare' || loadProgress.phase === 'read' || loadProgress.phase === 'init') {
      renderLoadProgress();
    }
  }, 1000);
}
function setProgressPhase(phase) {
  if (!loadProgress) return;
  loadProgress.phase = phase;
  renderLoadProgress();
}
function renderLoadProgress() {
  const st = loadProgress;
  if (!st) return;
  const wrap = document.getElementById('load-bar-wrap');
  const bar = document.getElementById('load-bar');
  const msg = document.getElementById('load-msg');
  const hint = document.getElementById('load-hint');
  const elapsed = Math.max(0, Math.round((Date.now() - st.startedAt) / 1000));
  const setBar = (pct, indeterminate) => {
    if (!wrap) return;
    wrap.classList.toggle('indeterminate', !!indeterminate);
    if (bar) bar.style.width = indeterminate ? '40%' : `${Math.min(100, Math.max(0, pct))}%`;
  };
  let text = '';
  let status = '';
  let hintText = '';
  if (st.phase === 'download') {
    // 下载阶段只显示真实字节进度：进度条宽度和文字百分比完全一致，不再压缩成 0~75%
    const ratio = st.weightTotal ? Math.min(1, st.weightLoaded / st.weightTotal) : 0;
    const pct = Math.floor(ratio * 100);
    setBar(pct, false);
    const speedTxt = st.speed >= 0.05 ? `，约 ${st.speed.toFixed(1)}MB/s` : '';
    const remain = st.speed >= 0.05 && st.weightTotal > st.weightLoaded
      ? `，预计还需 ${Math.max(1, Math.ceil((st.weightTotal - st.weightLoaded) / 1048576 / st.speed))} 秒`
      : '';
    text = st.resumeFrom > 0
      ? `正在从断点继续下载模型：${pct}%（${formatMB(st.weightLoaded)}/${formatMB(st.weightTotal)}MB，已下好的不会重下${speedTxt}${remain}）`
      : `正在下载并保存模型到${IS_MOBILE ? '手机' : '本机'}：${pct}%（${formatMB(st.weightLoaded)}/${formatMB(st.weightTotal)}MB${speedTxt}${remain}）`;
    status = `正在下载模型 ${pct}%`;
    hintText = IS_MOBILE
      ? '正在边下边写入手机本地存储，不占内存；请保持晚风在前台、屏幕常亮，连 WiFi 更稳。'
      : '正在边下边写入本机存储；完成后以后打开和更新都不用重新下载。';
  } else if (st.phase === 'prepare') {
    // 下载已经 100% 完成，这里是小文件/配置准备；进度条保持 100%，但文字明确说明在准备配置
    setBar(100, false);
    text = st.fromCache ? '已检测到本机保存的模型，正在准备配置与分词器…' : '模型已下载完成（100%），正在准备配置与分词器…';
    status = '正在准备模型配置…';
    hintText = '模型已经保存好，不需要再重新下载 600MB 权重。';
  } else if (st.phase === 'read') {
    // 读入内存/初始化没有真实字节进度，用滚动条表示“正在处理”，不编造百分比
    setBar(0, true);
    text = st.fromCache
      ? `正在读取本机保存的模型（不会重新下载）… 已用时 ${elapsed} 秒`
      : `模型已下载完成，正在把模型读入内存… 已用时 ${elapsed} 秒`;
    status = '正在读取本机模型…';
    hintText = IS_MOBILE ? '正在从手机存储读入内存，通常需要 10～40 秒，请保持前台。' : '正在从本机存储读入模型，不会重新下载。';
  } else if (st.phase === 'init') {
    setBar(0, true);
    text = IS_MOBILE
      ? `正在启动本地推理引擎（手机首次最慢，通常 30 秒～2 分钟）… 已用时 ${elapsed} 秒，请保持晚风在前台、屏幕常亮`
      : `正在启动本地推理引擎（首次需要初始化 ONNX 运行时，约 10～40 秒）… 已用时 ${elapsed} 秒`;
    status = '正在初始化本地模型…';
    hintText = '模型已经保存在本机；这一步只是启动推理引擎，完成后以后打开会快很多。';
  } else {
    setBar(100, false);
    text = '模型已就绪';
    status = '本地模型已就绪';
  }
  if (msg) msg.textContent = text;
  if (hint) hint.textContent = hintText;
  setStatus(status, '');
}

function onWeightProgress(loaded, total, meta = {}) {
  if (!loadProgress) return;
  total = total || MODEL_WEIGHT_BYTES;
  loadProgress.weightTotal = total;
  loadProgress.weightLoaded = Math.min(loaded, total);
  if (meta.resumeFrom) loadProgress.resumeFrom = meta.resumeFrom;
  if (meta.fromCache) {
    loadProgress.phase = 'prepare';
    loadProgress.weightLoaded = total;
    loadProgress.resumeFrom = 0;
    renderLoadProgress();
    return;
  }
  loadProgress.phase = 'download';
  const now = performance.now();
  if (loadProgress.lastAt && now > loadProgress.lastAt) {
    const dt = (now - loadProgress.lastAt) / 1000;
    const db = (loadProgress.weightLoaded - loadProgress.lastBytes) / 1048576;
    if (dt > 0.35 && db >= 0) {
      const inst = db / dt;
      loadProgress.speed = loadProgress.speed ? loadProgress.speed * 0.7 + inst * 0.3 : inst;
      loadProgress.lastAt = now;
      loadProgress.lastBytes = loadProgress.weightLoaded;
    } else if (db < 0) {
      loadProgress.lastAt = now;
      loadProgress.lastBytes = loadProgress.weightLoaded;
    }
  } else {
    loadProgress.lastAt = now;
    loadProgress.lastBytes = loadProgress.weightLoaded;
  }
  if (!loadProgress.lastRenderAt || now - loadProgress.lastRenderAt > 120 || loaded >= total) {
    loadProgress.lastRenderAt = now;
    renderLoadProgress();
  }
}

// transformers.js 的进度回调：权重命中本机时这里只反映“读入内存”和“初始化”，不会再显示下载
function setupProgress(fromCache, weightPrecached) {
  return (p) => {
    if (!loadProgress || !p) return;
    const file = String(p.file || '');
    const isWeight = file.endsWith('model_quantized.onnx') || file.endsWith(MODEL_WEIGHT_FILE);
    if (!isWeight) {
      if (loadProgress.phase === 'download' && p.status === 'progress' && p.total) {
        // 不该在下载大文件阶段；忽略小文件进度，避免百分比来回跳
      }
      return;
    }
    if (p.status === 'progress' && p.total) {
      if (!weightPrecached && !fromCache) {
        onWeightProgress(p.loaded, p.total, {});
      } else {
        // 从本机读入权重：真实进度条只负责“下载字节”，读入阶段不再伪造百分比
        loadProgress.phase = 'read';
        loadProgress.weightTotal = p.total;
        loadProgress.weightLoaded = p.loaded;
        renderLoadProgress();
      }
    } else if (p.status === 'done') {
      loadProgress.phase = 'init';
      renderLoadProgress();
    }
  };
}

function addLoadEscapeButton(ctrl) {
  if (document.getElementById('load-escape')) return;
  const wrap = document.createElement('div');
  wrap.id = 'load-escape';
  wrap.className = 'load-escape';
  const tip = document.createElement('span');
  tip.textContent = IS_MOBILE ? '觉得太慢？' : '不想等？';
  const mkBtn = (label, fn) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'mode-btn ghost';
    b.textContent = label;
    b.addEventListener('click', fn);
    return b;
  };
  if (IS_MOBILE) {
    wrap.appendChild(tip);
    wrap.appendChild(mkBtn('先用极速模式（秒回，不下载）', () => {
      try { ctrl.abort(); localStorage.setItem(MOBILE_MODEL_KEY, 'off'); } catch { /* 忽略 */ }
      location.reload();
    }));
  } else {
    // 电脑网页版也允许不等 590MB 模型，直接极速秒回或改用云端 AI
    wrap.appendChild(mkBtn('⚡ 先用极速模式（秒回，不下载）', () => {
      try { ctrl.abort(); localStorage.setItem(DESKTOP_MODEL_KEY, 'off'); } catch { /* 忽略 */ }
      location.reload();
    }));
    wrap.appendChild(mkBtn('☁️ 改用云端 AI', () => {
      try { ctrl.abort(); } catch { /* 忽略 */ }
      openCloudPanel();
    }));
  }
  loadingCard.appendChild(wrap);
}

async function loadModel() {
  setStatus('正在准备…', '');
  // 云端 AI 已开启（手机/电脑都适用）：直接跳过 600MB 模型的下载和加载，打开就能聊
  // 手机端默认极速模式：同样跳过模型下载和加载
  if (cloudEnabled() || !localModelOn()) {
    generator = null;
    localWorkerReady = false;
    try { if (localWorker) { localWorker.terminate(); localWorker = null; } } catch { /* 忽略 */ }
    loadingCard.remove();
    addGreeting();
    appendModeCard();
    inputEl.disabled = false;
    sendBtn.disabled = false;
    if (!IS_MOBILE) inputEl.focus();
    const foot = document.querySelector('.foot-note');
    if (cloudEnabled()) {
      setStatus('云端 AI · 在线', 'ready');
      if (foot) foot.textContent = '☁️ 云端 AI 模式：问题由你配置的 AI 服务商回答（对话会发送给它），API Key 只存在本机 · 失败自动用内置智能回复';
    } else {
      setStatus('极速模式 · 秒回', 'ready');
      // 极速模式不下载模型，底部说明也换成对应的，避免误会
      if (foot) foot.textContent = IS_MOBILE
        ? '⚡ 手机极速模式：不下载大模型，内置高情商接话 + 字典词库秒回 · 对话不会上传到任何服务器'
        : '⚡ 极速模式：不下载大模型，内置高情商接话 + 字典词库秒回 · 对话不会上传到任何服务器；想“什么都能答”可接云端 AI 或切回本地模型';
    }
    return;
  }
  const bar = document.getElementById('load-bar');
  const msg = document.getElementById('load-msg');
  const tried = [];
  const loadAbort = new AbortController();
  let wakeLock = null;
  const releaseWake = () => { try { wakeLock?.release?.(); } catch { /* 忽略 */ } wakeLock = null; };
  const onVisibility = () => {
    if (IS_MOBILE && document.visibilityState === 'visible' && !wakeLock && loadProgress) {
      try { navigator.wakeLock && navigator.wakeLock.request('screen').then((w) => { wakeLock = w; }).catch(() => {}); } catch { /* 忽略 */ }
    }
  };
  if (IS_MOBILE) {
    // 让手机在部署期间尽量不休眠/不把页面切后台，否则下载和初始化都会被系统卡住
    try { if (navigator.wakeLock) navigator.wakeLock.request('screen').then((w) => { wakeLock = w; }).catch(() => {}); } catch { /* 忽略 */ }
    document.addEventListener('visibilitychange', onVisibility);
  }
  addLoadEscapeButton(loadAbort);
  try {
    // 请浏览器把模型标记为“持久保存”，避免被系统当临时文件清掉；加超时，防止个别手机浏览器在这里卡住
    if (navigator.storage && navigator.storage.persist) {
      try { await Promise.race([navigator.storage.persist(), sleep(1500)]); } catch { /* 忽略 */ }
    }
    let info = await detectCachedModel();
    const fromCache = info.complete;
    // 真正需要下载前先看一眼剩余空间，别等下了几百 MB 才失败
    if (!fromCache) {
      const roomErr = await checkStorageRoom();
      if (roomErr) throw new Error(roomErr);
    }
    startLoadProgress(fromCache);
    startLoadTicker();
    if (info.hasAny && !fromCache && info.weightBytes > 0) {
      const mb = formatMB(Math.min(info.weightBytes, MODEL_WEIGHT_BYTES));
      if (msg) msg.textContent = `检测到上次已经下载了 ${mb}MB，正在从断点继续（已下好的不会重下）…`;
    }
    // 自动挑线路：本机已有完整模型就直接读本机（不探测网络，离线也能开）；
    // 否则把所有线路探一遍，哪条能连上、哪条快就用哪条，失败自动换下一条
    const { order: hosts, reachable } = await pickRemoteHosts(info);
    let lastErr = null;
    let loadedHost = '';
    for (const host of hosts) {
      env.remoteHost = host;
      const useCache = fromCache && host === info.host;
      if (useCache) {
        if (msg) msg.textContent = `正在从本机读取模型（无需重新下载）…`;
      } else {
        if (msg) msg.textContent = `正在${info.weightBytes > 0 ? '继续' : ''}下载模型：${hostLabel(host)}${reachable.includes(host) || reachable.length === 0 ? '' : '（线路探测未通过，仍尝试一次）'}…`;
      }
      try {
        // ① 600MB 权重：自己边下边写（OPFS / Cache Storage），不经过 transformers.js 的内存双拷贝
        let weightPrecached = fromCache;
        if (!fromCache) {
          if (loadProgress) {
            loadProgress.phase = 'download';
            loadProgress.resumeFrom = info.weightBytes > 0 ? info.weightBytes : 0;
            loadProgress.weightLoaded = info.weightBytes > 0 ? info.weightBytes : 0;
          }
          renderLoadProgress();
          if (hasOPFS) {
            await downloadWeightToOPFS(host, onWeightProgress, loadAbort.signal);
          } else {
            const okCache = await precacheWeightToCache(host, onWeightProgress, loadAbort.signal);
            if (!okCache) throw new Error('浏览器不支持保存本地模型');
            onWeightProgress(MODEL_WEIGHT_BYTES, MODEL_WEIGHT_BYTES, { fromCache: true });
          }
          if (loadProgress) { loadProgress.downloaded = true; loadProgress.weightLoaded = MODEL_WEIGHT_BYTES; }
          weightPrecached = true;
        }
        // ② 分词器/配置等小文件 + 初始化交给 transformers.js；大权重直接命中本机，不再下载也不再拷贝缓存
        // v40：优先放到独立 Worker 线程加载和推理（主线程不卡死，超时可终止并用极速兜底）
        setProgressPhase('read');
        try {
          await initLocalWorker(host);
          generator = null;
        } catch (we) {
          console.warn('local worker 不可用，尝试主线程加载：', we);
          if (IS_MOBILE) throw new Error('当前浏览器内核不支持后台推理线程，请换新版 Chrome/Edge，或直接用极速模式/云端 AI');
          generator = await pipeline('text-generation', MODEL_ID, {
            dtype: 'q8',
            device: 'wasm',
            progress_callback: setupProgress(useCache, weightPrecached),
          });
        }
        loadedHost = host;
        break;
      } catch (e) {
        lastErr = e;
        tried.push(host);
        console.warn('load attempt failed on', host, e);
        if (loadAbort.signal.aborted) break;
      }
    }
    if (!localWorkerReady && !generator) throw lastErr || new Error('模型加载失败');
    try { localStorage.setItem(MODEL_HOST_KEY, loadedHost); } catch { /* 忽略 */ }
    setProgressPhase('done');
    stopLoadTicker();
    releaseWake();
    document.removeEventListener('visibilitychange', onVisibility);
    loadingCard.remove();
    addGreeting();
    appendModeCard();
    inputEl.disabled = false;
    sendBtn.disabled = false;
    if (!IS_MOBILE) inputEl.focus();
    const cachedNow = fromCache && loadedHost === info.host;
    setStatus(IS_MOBILE ? '本地模型已就绪' : (cachedNow ? '本地模型已就绪 · 已保存在本机（无需重新下载）' : '本地模型已就绪 · 已保存到本机'), 'ready');
  } catch (e) {
    console.error(e);
    stopLoadTicker();
    releaseWake();
    document.removeEventListener('visibilitychange', onVisibility);
    setStatus('模型加载失败', 'error');
    if (bar) bar.parentElement.style.display = 'none';
    const triedText = tried.length ? `已尝试线路：${[...new Set(tried)].map(hostLabel).join('、')}。` : '';
    if (msg) {
      const rawMsg = String(e && e.message ? e.message : e).replace(/</g, '&lt;');
      msg.innerHTML = `没能把模型加载下来：${rawMsg}<br>` +
        `${triedText}常见原因：网络暂时断开，或手机剩余存储空间不足（模型至少需要约 1GB 可用空间）。已下载的部分会保存在本机，点下面「重新加载」会从断点接着下。<br>` +
        `如果一直失败，可以换 Chrome / Edge 浏览器，或连 WiFi 后再点重新加载；也可以直接用极速模式或云端 AI。`;
    }
    if (!document.getElementById('retry-btn')) {
      const btn = document.createElement('button');
      btn.id = 'retry-btn';
      btn.className = 'retry-btn';
      btn.textContent = '重新加载';
      btn.onclick = () => location.reload();
      loadingCard.appendChild(btn);
    }
    // 本地模型加载失败时也给出模式卡，方便直接切换到云端 AI
    appendModeCard();
  }
}

// ------------------------------ 对话 ------------------------------
function fallbackStream(text, onToken) {
  const reply = fallbackReply(text);
  return new Promise((resolve) => {
    let i = 0;
    const tick = () => {
      if (i >= reply.length) { resolve(reply); return; }
      const piece = reply.slice(i, i + 2);
      i += 2;
      onToken(piece);
      setTimeout(tick, 40);
    };
    tick();
  });
}

// 清理模型输出：截掉循环复读的片段，只保留完整的句子
function sanitizeReply(t) {
  let s = (t || '').replace(/\r/g, '').trim();
  if (!s) return '';
  let cut = s.length;
  outer: for (let p = 1; p <= 30; p++) {
    for (let i = 0; i + p * 3 <= s.length; i++) {
      const seg = s.slice(i, i + p);
      if (!seg.trim()) continue;
      if (s.slice(i, i + p * 3) === seg.repeat(3)) { cut = Math.min(cut, i + p); break outer; }
    }
  }
  s = s.slice(0, cut).trim();
  s = s.replace(/(.)\1{4,}/g, '$1$1');
  // 最多保留前 3 句话
  let ends = 0;
  for (let i = 0; i < s.length; i++) {
    if ('。！？!?'.includes(s[i])) {
      ends++;
      while (i + 1 < s.length && '。！？!?~…」”"'.includes(s[i + 1])) i++;
      if (ends >= 3) { s = s.slice(0, i + 1); break; }
    }
  }
  // 只保留到最后一个完整句子（去掉末尾半句话）
  const m = s.match(/^[\s\S]*[。！？!?~…」”"]/);
  if (m && m[0].trim().length >= 12) s = m[0].trim();
  return s.trim();
}

function isDegenerate(t) {
  const plain = (t || '').replace(/[\s，。！？,.!?~…、；;：:"'「」“”()（）]/g, '');
  if (plain.length < 6) return true;
  if (new Set(plain).size / plain.length < 0.24) return true;
  if (/(.{2,12})\1{3,}/.test(t)) return true;
  return false;
}

// 两句话的字符二元组相似度（0~1），用来拦住小模型的“车轱辘话”
function bigramSim(a, b) {
  const norm = (s) => (s || '').replace(/[\s，。！？,.!?~…、；;：:"'「」“”()（）]/g, '');
  const A = norm(a), B = norm(b);
  if (A.length < 4 || B.length < 4) return 0;
  const grams = (s) => { const st = new Set(); for (let i = 0; i + 1 < s.length; i++) st.add(s.slice(i, i + 2)); return st; };
  const sa = grams(A), sb = grams(B);
  let inter = 0;
  for (const g of sa) if (sb.has(g)) inter++;
  return inter / Math.min(sa.size, sb.size);
}

function failLocalWorker(err) {
  localWorkerReady = false;
  localWorkerDead = true;
  for (const [, p] of localWorkerPending) {
    try { clearTimeout(p.timer); } catch { /* 忽略 */ }
    try { p.reject(err || new Error('local-worker-failed')); } catch { /* 忽略 */ }
  }
  localWorkerPending.clear();
  try { localWorker && localWorker.terminate(); } catch { /* 忽略 */ }
  localWorker = null;
}

function initLocalWorker(host) {
  return new Promise((resolve, reject) => {
    let settled = false;
    try {
      if (localWorker) { try { localWorker.terminate(); } catch { /* 忽略 */ } }
      localWorker = new Worker('./local-worker.js', { type: 'module' });
    } catch (e) { reject(e); return; }
    const worker = localWorker;
    let timer = 0;
    // 注意：message/error 监听要一直保留到 Worker 生命周期结束，后面每次生成都靠它接 token/done
    const cleanup = () => { clearTimeout(timer); };
    const onMsg = (ev) => {
      const d = ev.data || {};
      if (d.type === 'ready') {
        if (settled) return;
        settled = true; cleanup();
        localWorkerReady = true; localWorkerDead = false;
        resolve();
      } else if (d.type === 'token') {
        const p = localWorkerPending.get(d.id);
        if (p) { try { p.onToken && p.onToken(d.text || ''); } catch { /* 忽略 */ } }
      } else if (d.type === 'done') {
        const p = localWorkerPending.get(d.id);
        if (p) {
          localWorkerPending.delete(d.id);
          try { clearTimeout(p.timer); } catch { /* 忽略 */ }
          try { p.resolve(String(d.text || '')); } catch { /* 忽略 */ }
        }
      } else if (d.type === 'error') {
        const err = new Error(d.message || 'local-worker-error');
        if (d.id && localWorkerPending.has(d.id)) {
          const p = localWorkerPending.get(d.id);
          localWorkerPending.delete(d.id);
          try { clearTimeout(p.timer); } catch { /* 忽略 */ }
          try { p.reject(err); } catch { /* 忽略 */ }
        } else if (!settled) {
          settled = true; cleanup();
          failLocalWorker(err);
          reject(err);
        }
      }
    };
    const onErr = (ev) => {
      const err = new Error((ev && ev.message) || '推理线程异常');
      if (!settled) {
        settled = true; cleanup();
        failLocalWorker(err);
        reject(err);
      } else {
        failLocalWorker(err);
      }
    };
    worker.addEventListener('message', onMsg);
    worker.addEventListener('error', onErr);
    timer = setTimeout(() => {
      if (settled) return;
      settled = true; cleanup();
      const err = new Error('本地推理线程启动超时');
      failLocalWorker(err);
      reject(err);
    }, IS_MOBILE ? 90000 : 120000);
    worker.postMessage({ type: 'init', host });
  });
}

function localWorkerGenerate(messages, opt) {
  return new Promise((resolve, reject) => {
    if (!localWorker || !localWorkerReady || localWorkerDead) { reject(new Error('local-worker-not-ready')); return; }
    const id = ++localWorkerSeq;
    // 手机 12 秒还没生成完就止损：终止 Worker、改用极速兜底，绝不让界面卡半天
    const timeoutMs = opt.timeoutMs || (IS_MOBILE ? 12000 : 45000);
    const timer = setTimeout(() => {
      if (!localWorkerPending.has(id)) return;
      const err = new Error('本地模型响应超时');
      err.code = 'LOCAL_TIMEOUT';
      localWorkerPending.delete(id);
      failLocalWorker(err);
      reject(err);
    }, timeoutMs);
    localWorkerPending.set(id, { resolve, reject, onToken: opt.onToken, timer });
    try {
      localWorker.postMessage({
        type: 'generate', id, messages,
        stream: typeof opt.onToken === 'function',
        maxNewTokens: opt.maxNewTokens || (IS_MOBILE ? 24 : 56),
        temperature: opt.temperature ?? (IS_MOBILE ? 0.55 : 0.6),
        topP: IS_MOBILE ? 0.9 : 0.95,
      });
    } catch (e) {
      localWorkerPending.delete(id);
      clearTimeout(timer);
      reject(e);
    }
  });
}

async function generateReply(userText, options) {
  const messages = buildMessages(history, userText);
  const opt = options || {};
  if (localWorkerReady && !localWorkerDead && localWorker) {
    return await localWorkerGenerate(messages, opt);
  }
  if (!generator) return smartFallbackReply(userText, history);
  // 自己套对话模板 + 调用 model.generate，只解码“新生成”的那部分 token
  const tk = generator.tokenizer;
  const prompt = tk.apply_chat_template(messages, { tokenize: false, add_generation_prompt: true, enable_thinking: false });
  const inputs = tk(prompt, { add_special_tokens: false, padding: true, truncation: true });
  // 流式输出：每生成几个字就显示出来，用户能看到“在打字”，不会盯着“正在想…”干等
  let streamer = null;
  if (typeof opt.onToken === 'function') {
    streamer = new TextStreamer(tk, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (piece) => {
        if (piece) { try { opt.onToken(piece); } catch { /* 忽略界面刷新错误 */ } }
      },
    });
  }
  const ids = await generator.model.generate({
    ...inputs,
    // 手机端限制更短（30 个 token，约 1～2 句），配合“简短回答”提示，模型更容易提前停，明显减少等待和卡顿；
    // 电脑浏览器 60 个 token。答完就停，不用硬等满。
    max_new_tokens: opt.maxNewTokens || (IS_MOBILE ? 30 : 60),
    do_sample: true,
    temperature: opt.temperature ?? (IS_MOBILE ? 0.55 : 0.6),
    top_p: IS_MOBILE ? 0.9 : 0.95,
    top_k: 20,
    ...(streamer ? { streamer } : {}),
  });
  const arr = ids.tolist()[0];
  const inLen = inputs.input_ids.dims[inputs.input_ids.dims.length - 1];
  const newIds = arr.slice(inLen);
  let t = tk.decode(newIds, { skip_special_tokens: true });
  if (typeof t !== 'string') t = '';
  // 去掉可能残留的思考标签
  t = t.replace(/<think>[\s\S]*?<\/think>/g, '').trim();
  return t;
}

async function handleSend() {
  const text = inputEl.value.trim();
  if (!text || busy) return;
  inputEl.value = '';
  autoGrow();

  appendMessage('user', text);
  busy = true;
  sendBtn.disabled = true;
  inputEl.disabled = true;

  const bubble = appendMessage('bot', '');
  bubble.classList.add('typing');
  bubble.textContent = '晚风正在想怎么回你…';

  let out = '';

  // 逐字显示（极速回复也保持轻快，不让“秒回”变成慢慢蹦字）
  const speak = async (txt) => {
    bubble.classList.remove('typing');
    bubble.textContent = '';
    out = txt;
    for (let i = 0; i < out.length; i += 2) {
      bubble.textContent = out.slice(0, i + 2);
      scrollToBottom();
      await new Promise((r) => setTimeout(r, 14));
    }
    bubble.textContent = out;
  };

  try {
    const direct = directTimeAnswer(text);
    // 名字解读/查字可能要用字典兜底生僻字，先等字库就绪（本地约 0.6MB，很快）
    if (!direct) await ensureZiDict().catch(() => {});
    const nameAns = direct ? null : nameAnalysisReply(text);
    const dictAns = (direct || nameAns) ? null : await dictLookupReply(text);
    const follow = (direct || nameAns || dictAns) ? null : followupReply(text, history);
    const ctxAns = (direct || nameAns || dictAns || follow) ? null : contextReply(text, history);
    const ruleHit = (direct || nameAns || dictAns || follow || ctxAns) ? null : ruleReply(text);
    const small = (direct || nameAns || dictAns || follow || ctxAns || ruleHit) ? null : smallTalkReply(text);
    if (direct) {
      await speak(direct);
    } else if (nameAns) {
      await speak(nameAns);
    } else if (dictAns) {
      await speak(dictAns);
    } else if (follow) {
      await speak(follow);
    } else if (ctxAns) {
      await speak(ctxAns);
    } else if (ruleHit) {
      await speak(ruleHit);
    } else if (small) {
      await speak(small);
    } else if (cloudEnabled()) {
      // 云端 AI 模式（手机 / 电脑均可）：流式秒回，任何问题都能答；超时/失败立刻用内置话术兜底
      out = await cloudSpeakReply(text, bubble, speak);
    } else if (IS_MOBILE ? !localWorkerReady : (!localWorkerReady && !generator)) {
      // 手机极速模式，或本地模型已暂停/超时：不经过大模型，用内置高情商接话直接秒回
      await speak(smartFallbackReply(text, history));
    } else {
      const bare = (x) => (x || '').replace(/[\s，。！？,.!?~…、；;：:"'「」“”()（）]/g, '');
      const prevBot = [...history].reverse().find((m) => m.role === 'assistant');
      const prevText = prevBot ? prevBot.content : '';
      // 明显的日常聊天（“你在干嘛 / 吃了吗 / 讲个笑话”）先用内置快速接话，不用让手机本地模型慢慢算
      const quick = quickReply(text, history, { local: true });
      if (quick) {
        await speak(quick);
      } else {
        // 先让“晚风正在想怎么回你…”这一帧画出来，再开始算，避免一点发送界面就像卡死
        await new Promise((r) => { let done = false; const fin = () => { if (!done) { done = true; r(); } }; requestAnimationFrame(fin); setTimeout(fin, 60); });
        // 边生成边显示：手机端按帧节流刷新 DOM，避免每个 token 都重排/滚动导致明显卡顿
        let rawStream = '';
        let previewing = false;
        let paintTimer = 0;
        let lastPaintAt = 0;
        const paintStream = () => {
          paintTimer = 0;
          const shown = rawStream.replace(/<think>[\s\S]*?<\/think>/g, '').replace(/<think>[\s\S]*/g, '');
          if (!shown.trim()) return;
          if (!previewing) {
            previewing = true;
            bubble.classList.remove('typing');
            bubble.textContent = '';
          }
          bubble.textContent = shown;
          scrollToBottom();
          lastPaintAt = performance.now();
        };
        const onToken = (piece) => {
          rawStream += piece;
          if (paintTimer) return;
          const wait = 75 - (performance.now() - lastPaintAt);
          if (wait <= 0) paintStream();
          else paintTimer = setTimeout(paintStream, wait);
        };
        const reply = await generateReply(text, { onToken });
        if (paintTimer) { clearTimeout(paintTimer); paintTimer = 0; }
        bubble.classList.remove('typing');
        const clean = sanitizeReply(reply);
        const echoed = !!(bare(clean) && (bare(text).includes(bare(clean)) || bare(clean).includes(bare(text))));
        const repeat = !!(clean && prevText && bigramSim(clean, prevText) > 0.78);
        const ok = clean && !isDegenerate(clean) && !echoed && !repeat;
        if (ok) {
          // 流式已经显示过，直接定格成最终文本，不再二次逐字重播；文字太长就截到 3 句
          out = clean;
          bubble.textContent = clean;
          scrollToBottom();
        } else {
          // 不重复生成第二次（避免等待直接翻倍），直接换内置高情商兜底
          await speak(smartFallbackReply(text, history));
        }
      }
    }
  } catch (e) {
    console.error(e);
    bubble.classList.remove('typing');
    out = smartFallbackReply(text, history);
    bubble.textContent = out;
    if (e && e.code === 'LOCAL_TIMEOUT') {
      setStatus(IS_MOBILE ? '本地模型超时 · 已切极速秒回' : '本地模型超时 · 已用极速兜底', '');
      const foot = document.querySelector('.foot-note');
      if (foot) foot.textContent = '⚡ 本地模型这次响应太慢，已自动改用极速回复，不用干等；想再用本地模型可刷新页面重试，或先用极速模式/云端 AI';
    }
  }

  bubble.classList.remove('typing');
  // 危机兜底：补充热线
  if (isCrisisMessage(text) && !out.includes('12356') && !out.includes('400-161-9995')) {
    out += CRISIS_SUFFIX;
    bubble.textContent = out;
  }

  history.push({ role: 'user', content: text });
  history.push({ role: 'assistant', content: out });
  if (history.length > 12) history = history.slice(-12);

  busy = false;
  inputEl.disabled = false;
  sendBtn.disabled = false;
  finishTurnInput();
}

// ------------------------------ 输入框 ------------------------------
function autoGrow() {
  inputEl.style.height = 'auto';
  inputEl.style.height = Math.min(130, inputEl.scrollHeight) + 'px';
}

inputEl.addEventListener('input', autoGrow);
inputEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    handleSend();
  }
});
sendBtn.addEventListener('click', handleSend);

// ------------------------------ 安装到桌面 / 版本更新提示 ------------------------------
const installBtn = document.getElementById('install-btn');
let deferredInstallPrompt = null;
const isStandalone = () =>
  (window.matchMedia && window.matchMedia('(display-mode: standalone)').matches) || window.navigator.standalone === true;

function showUpdateTip(text) {
  if (document.getElementById('update-tip')) return;
  const tip = document.createElement('div');
  tip.id = 'update-tip';
  tip.className = 'update-tip';
  tip.textContent = text;
  const appEl = document.querySelector('.app');
  if (appEl) appEl.appendChild(tip);
  setTimeout(() => { tip.remove(); }, 6000);
}

if (installBtn && isStandalone()) installBtn.hidden = true;
window.addEventListener('beforeinstallprompt', (e) => {
  e.preventDefault();
  deferredInstallPrompt = e;
  if (installBtn && !isStandalone()) installBtn.hidden = false;
});
if (installBtn) {
  installBtn.addEventListener('click', async () => {
    if (!deferredInstallPrompt) return;
    try {
      deferredInstallPrompt.prompt();
      await deferredInstallPrompt.userChoice;
    } catch { /* 忽略 */ }
    deferredInstallPrompt = null;
    installBtn.hidden = true;
  });
}
window.addEventListener('appinstalled', () => {
  deferredInstallPrompt = null;
  if (installBtn) installBtn.hidden = true;
});

// 新版本接管时只提示一声：模型和字典都还在本机，不用重新下载
if ('serviceWorker' in navigator) {
  const hadController = !!navigator.serviceWorker.controller;
  let tipShown = false;
  navigator.serviceWorker.addEventListener('controllerchange', () => {
    if (!hadController || tipShown) return;
    tipShown = true;
    showUpdateTip('已更新到新版本（模型和字典都保留在本机，无需重新下载）');
  });
}

// 开跑
ensureZiDict().catch(() => {});  // 后台预加载汉字字典，供名字解读兜底
loadModel();