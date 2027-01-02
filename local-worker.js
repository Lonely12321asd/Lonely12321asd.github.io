// 晚风 · 手机/电脑网页版本地模型 Worker
// 作用：把 0.6B 模型的加载和推理放到独立线程，页面主线程只负责显示，
// 生成时不再卡死输入框和页面；主线程超时可以直接终止 Worker 并用极速兜底，不会“卡半天”。
import { pipeline, env, TextStreamer } from './transformers.min.js';

const MODEL_ID = 'onnx-community/Qwen3-0.6B-ONNX';
const MODEL_CACHE_NAME = 'transformers-cache';
const MODEL_WEIGHT_FILE = 'onnx/model_quantized.onnx';
const MODEL_WEIGHT_BYTES = 617687575;
const OPFS_DIR = 'wanfeng-model';
const OPFS_WEIGHT = 'qwen3-0.6b-q8.onnx';
const VENDOR_BASE = new URL('./', import.meta.url).href;

env.allowLocalModels = false;
env.useBrowserCache = true;
env.backends.onnx.wasm.wasmPaths = VENDOR_BASE;

const hasOPFS = !!(typeof navigator !== 'undefined' && navigator.storage && typeof navigator.storage.getDirectory === 'function');
let _cachePromise = null;
function openCache() {
  if (typeof caches === 'undefined') return Promise.resolve(null);
  if (!_cachePromise) _cachePromise = caches.open(MODEL_CACHE_NAME).catch(() => null);
  return _cachePromise;
}
function isWeightUrl(url) {
  try {
    const x = new URL(url, self.location.href);
    return x.pathname.includes(`/${MODEL_ID}/resolve/`) && x.pathname.endsWith('/' + MODEL_WEIGHT_FILE);
  } catch { return false; }
}
async function opfsWeightResponse() {
  try {
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle(OPFS_DIR, { create: false });
    const h = await dir.getFileHandle(OPFS_WEIGHT, { create: false });
    const f = await h.getFile();
    if (f.size !== MODEL_WEIGHT_BYTES) return null;
    return new Response(f.stream(), {
      status: 200,
      statusText: 'OK',
      headers: { 'Content-Length': String(f.size), 'Content-Type': 'application/octet-stream' },
    });
  } catch { return null; }
}
const customCache = {
  async match(req) {
    const url = typeof req === 'string' ? req : (req && req.url) || '';
    if (isWeightUrl(url)) {
      const hitOpfs = await opfsWeightResponse();
      if (hitOpfs) return hitOpfs;
      const old = await openCache();
      return old ? await old.match(req) : undefined;
    }
    const c = await openCache();
    return c ? await c.match(req) : undefined;
  },
  async put(req, resp) {
    const url = typeof req === 'string' ? req : (req && req.url) || '';
    if (isWeightUrl(url)) return; // 大权重由主线程下载到 OPFS，不重复写 Cache Storage
    const c = await openCache();
    if (c) await c.put(req, resp.clone());
  },
};
if (hasOPFS) {
  env.useCustomCache = true;
  env.customCache = customCache;
  env.useBrowserCache = false;
}
if (env.backends && env.backends.onnx && env.backends.onnx.wasm) {
  // 手机 WebView/WASM 下多线程不一定稳定，固定单线程更稳（0.6B 短回复足够）
  try { env.backends.onnx.wasm.numThreads = 1; } catch { /* 忽略 */ }
}

let generator = null;
let busy = false;
const queue = [];

function post(msg) { self.postMessage(msg); }

async function init(host) {
  env.remoteHost = host || env.remoteHost;
  if (!generator) {
    generator = await pipeline('text-generation', MODEL_ID, {
      dtype: 'q8',
      device: 'wasm',
      progress_callback: (p) => {
        if (p && (p.status === 'progress' || p.status === 'done')) {
          post({ type: 'progress', file: p.file || '', status: p.status, loaded: p.loaded || 0, total: p.total || 0 });
        }
      },
    });
  }
  post({ type: 'ready' });
}

async function runGenerate(job) {
  const tk = generator.tokenizer;
  const prompt = tk.apply_chat_template(job.messages, { tokenize: false, add_generation_prompt: true, enable_thinking: false });
  const inputs = tk(prompt, { add_special_tokens: false, padding: true, truncation: true });
  let streamer = null;
  if (job.stream) {
    streamer = new TextStreamer(tk, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (piece) => {
        if (piece) post({ type: 'token', id: job.id, text: piece });
      },
    });
  }
  const ids = await generator.model.generate({
    ...inputs,
    max_new_tokens: job.maxNewTokens || 30,
    do_sample: true,
    temperature: job.temperature ?? 0.55,
    top_p: job.topP ?? 0.9,
    top_k: 20,
    repetition_penalty: job.repetitionPenalty ?? 1.15,
    no_repeat_ngram_size: job.noRepeatNgramSize ?? 3,
    ...(streamer ? { streamer } : {}),
  });
  const arr = ids.tolist()[0];
  const dims = inputs.input_ids.dims;
  const inLen = dims[dims.length - 1];
  const newIds = arr.slice(inLen);
  let t = tk.decode(newIds, { skip_special_tokens: true });
  if (typeof t !== 'string') t = '';
  t = t.replace(/<think>[\s\S]*?<\/think>/g, '').trim();
  post({ type: 'done', id: job.id, text: t });
}

async function drain() {
  if (busy) return;
  const job = queue.shift();
  if (!job) return;
  busy = true;
  try {
    if (job.type === 'init') await init(job.host);
    else if (job.type === 'generate') await runGenerate(job);
  } catch (e) {
    post({ type: 'error', id: job.id || 0, type2: job.type, message: String((e && e.message) || e) });
  } finally {
    busy = false;
    if (queue.length) setTimeout(drain, 0);
  }
}

self.onmessage = (ev) => {
  const msg = ev.data || {};
  if (msg.type === 'cancel') {
    // 单线程 WASM 生成中无法中断当前一次；主线程会 terminate 本 Worker 来止损
    return;
  }
  queue.push(msg);
  drain();
};
