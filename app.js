// 晚风 · 网页版 —— 在浏览器里本地运行 Qwen3-0.6B（transformers.js + WebGPU/WASM）
import { pipeline, env } from './transformers.min.js';

const MODEL_ID = 'onnx-community/Qwen3-0.6B-ONNX';
const VENDOR_BASE = new URL('./', location.href).href;

// 只从远端仓库拉模型；onnxruntime 的 wasm 用我们自己仓库里的（国内也能打开）
env.allowLocalModels = false;
env.useBrowserCache = true;
env.backends.onnx.wasm.wasmPaths = VENDOR_BASE;

// 之前用的 Qwen2.5-0.5B-Instruct(q8) 太小、经常答非所问，换成 Qwen3-0.6B（同样 q8，回答明显更稳）
const SYSTEM_PROMPT = `你是晚风，一个温柔、会倾听的好朋友，说话像平时聊天那样自然、口语化，一次回1到3句话。不要用客服腔，不要每句都用"我理解你现在"开头。
对方心情不好时，先顺着他的话接住他的情绪，说出他可能有多委屈、多难受，再轻轻陪他一句。不讲道理，不给建议，不喊口号，不说"想开点""别想太多""你应该"。
对方只是打招呼或者闲聊时，就轻松地接话，不要硬往难过的话题上引。`;

// 兜底共情话术（模型不可用、或输出不合格时使用）
const FALLBACK_RULES = [
  { k: ['难过', '伤心', '想哭', '哭了', '眼泪', '心碎', '失落', '低落', '心情不好', '不开心', '好丧', 'emo'], r: ['听起来你现在真的很不好受，心里像被什么压着一样。愿意的话，可以跟我多说说发生了什么吗？我陪你慢慢讲。', '难过的时候还要硬撑着，真的很辛苦。你不用在我面前假装没事，想哭就哭一会儿，我在这儿听着。'] },
  { k: ['焦虑', '紧张', '压力', '担心', '害怕', '慌', '睡不着', '失眠', '考砸', '挂科', '没考好', '考差', '完了', '来不及', '怎么办'], r: ['这种感觉像脑子里一直有根弦绷着，怎么都松不下来，对吗？光是撑着就已经很累了。愿意告诉我最压着你的那件事是什么吗？', '越担心越停不下来，那种滋味真的很难熬。先不用急着把所有事都想清楚，深呼吸一下，我在这儿陪你。'] },
  { k: ['好累', '太累', '很累', '累了', '累死', '累啊', '疲惫', '没力气', '撑不住', '不想动', '熬夜', '好困', '扛不住'], r: ['听得出你已经撑了很久了，真的很不容易。累了就先歇一歇，不用逼自己一直往前跑，我在这儿陪你。', '身体和心都累的时候，哪怕什么都不做也是可以的。今天有没有哪一刻让你稍微松了口气？'] },
  { k: ['孤独', '没人陪', '没人懂', '没人理', '没朋友', '被孤立', '融不进去', '格格不入', '寂寞', '孤零零', '只有我一个人'], r: ['那种身边有人、却没人真正懂你的感觉，比一个人待着还难受吧。至少现在，我在认真听你说。', '被冷落、融不进去的时候，很容易怀疑是不是自己的问题。其实不是的，你只是还没遇到对的人。愿意和我说说是什么情况吗？'] },
  { k: ['生气', '气死', '烦死', '讨厌', '愤怒', '凭什么', '受不了', '火大', '太过分', '欺负'], r: ['换谁遇到这种事都会火大的，你的委屈和愤怒都很真实。想吐槽就都倒出来，我站你这边听。', '被这样对待，心里那口气肯定堵得难受。先不用管对不对，把让你生气的事跟我说说？'] },
  { k: ['失败', '没用', '废物', '不够好', '太差', '好差劲', '做不好', '自卑', '丢人', '讨厌自己', '都怪我', '一无是处'], r: ['你现在对自己好苛刻啊。一次没做好，不代表你这个人不好，更不代表你不行。能这样反省自己，说明你其实很在乎、很努力。', '听到你这么否定自己，我有点心疼。你已经很努力了，只是结果没如你所愿，这不叫失败，叫还在路上。'] },
  { k: ['分手', '失恋', '不喜欢我', '不爱我', '离开我', '被拒绝', '单恋', '暗恋', '拉黑', '冷暴力'], r: ['心里那个人突然不在了，那种空落落的感觉真的很难熬。难过不是因为你不够好，是因为你真心投入过。', '被在意的人推开，换谁都会疼很久。不用急着走出来，允许自己难过一阵子，我陪着你。'] },
];
const DEFAULT_RULES = ['嗯，我在听。你愿意说多少都可以，我陪你。', '听起来这件事让你心里挺不好受的。愿意再多讲一点吗？'];

// 日常寒暄/闲聊的固定接话（比小模型瞎接自然得多）
const GREET_RE = /^(你好|您好|你好呀|你好啊|嗨|嗨喽|哈喽|hello|hi|hey|在吗|在不在|在么|在嘛)[呀啊哦～~！!。.，,?\s]*$/i;
const GREETING_REPLIES = ['嗨，你好呀。今天过得怎么样？', '你好呀，我在呢。想说什么都可以，慢慢说。', '嗨，很高兴见到你。今天过得还好吗？'];
// 注意：这里的 k 都是不容易误伤的完整说法，用“包含”匹配
const SMALL_TALK = [
  { k: ['你是谁', '你叫什么', '介绍一下你', '你是什么', '你是机器人', '你是ai'], r: ['我是晚风，一个会听你说话的朋友。不管你今天是开心还是难过，都可以慢慢跟我说，我在听。'] },
  { k: ['谢谢', '感谢', '多谢', '谢啦'], r: ['不用谢呀，能陪着你就好。', '跟我还客气什么，我一直在呢。'] },
  { k: ['晚安', '睡了', '去睡了'], r: ['晚安，好好睡一觉。明天醒来我还在这儿。'] },
  { k: ['再见', '拜拜', '下次聊'], r: ['好呀，那先去忙吧。想说话的时候随时来找我。'] },
  { k: ['你猜', '猜猜', '猜一下'], r: ['那我猜……你今天有点累，想找个人说说话？猜错了的话，你告诉我答案。'] },
  { k: ['早上好', '早安'], r: ['早上好呀，新的一天开始了。今天有什么想跟我说的吗？'] },
  { k: ['晚上好', '下午好', '中午好'], r: ['好呀，见到你真好。今天过得怎么样？'] },
];

function smallTalkReply(text) {
  const t = text.trim();
  if (GREET_RE.test(t)) return GREETING_REPLIES[Math.floor(Math.random() * GREETING_REPLIES.length)];
  const low = t.toLowerCase();
  for (const rule of SMALL_TALK) {
    if (rule.k.some((k) => low.includes(k))) {
      return rule.r[Math.floor(Math.random() * rule.r.length)];
    }
  }
  return null;
}

const CRISIS_WORDS = ['不想活', '自杀', '想死', '活着没意思', '活着没意义', '割腕', '跳楼', '结束生命', '消失算了', '死了算了', '轻生', '不如死了'];
const CRISIS_SUFFIX = '\n\n如果你现在很难受，可以马上拨打全国心理援助热线 12356，或希望24热线 400-161-9995，也可以找身边信任的人陪着你。我很在乎你。';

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

function ruleReply(text) {
  for (const rule of FALLBACK_RULES) {
    if (rule.k.some((k) => text.includes(k))) {
      return rule.r[Math.floor(Math.random() * rule.r.length)];
    }
  }
  return null;
}

function fallbackReply(text) {
  return ruleReply(text) || DEFAULT_RULES[Math.floor(Math.random() * DEFAULT_RULES.length)];
}

function buildMessages(history, userText) {
  const system = SYSTEM_PROMPT + `\n\n现在是${nowText()}。对方问你今天星期几、几号、现在几点时，直接按这个时间如实回答。`;
  return [{ role: 'system', content: system }, ...history.slice(-8), { role: 'user', content: userText }];
}

// ------------------------------ DOM ------------------------------
const chatEl = document.getElementById('chat');
const inputEl = document.getElementById('input');
const sendBtn = document.getElementById('send');
const statusTextEl = document.getElementById('status-text');
const dotEl = document.getElementById('dot');
const AVATAR = './icon-192.png';

let generator = null;
let busy = false;
let history = [];

function scrollToBottom() {
  chatEl.scrollTop = chatEl.scrollHeight;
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
  <div id="load-msg">首次打开需要下载约 600MB 的模型文件（之后会缓存在你的浏览器里，再打开就很快）。</div>
  <div class="bar"><i id="load-bar"></i></div>
  <div class="hint" id="load-hint">下载完成后会在你本机的显卡/CPU 上运行，对话不会上传。</div>
`;
chatEl.appendChild(loadingCard);
const addGreeting = () => {
  appendMessage('bot', '嗨，我是晚风。\n不管今天发生了什么，这里都可以慢慢说，我在听。');
};

async function pickRemoteHost() {
  // 国内优先镜像，能直连 HuggingFace 就用官方源
  const probe = async (host) => {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 3500);
    try {
      const r = await fetch(`${host}/${MODEL_ID}/resolve/main/config.json`, { method: 'HEAD', signal: ctrl.signal });
      return r.ok;
    } catch { return false; } finally { clearTimeout(timer); }
  };
  if (await Promise.race([probe('https://huggingface.co'), new Promise((r) => setTimeout(() => r(false), 3800))])) {
    return 'https://huggingface.co';
  }
  return 'https://hf-mirror.com';
}

function setupProgress() {
  const files = new Map();
  return (p) => {
    if (p.status === 'progress' && p.total) {
      files.set(p.file, { loaded: p.loaded, total: p.total });
      let loaded = 0, total = 0;
      for (const f of files.values()) { loaded += f.loaded; total += f.total; }
      const pct = total ? Math.min(100, Math.round((loaded / total) * 100)) : 0;
      const bar = document.getElementById('load-bar');
      if (bar) bar.style.width = `${pct}%`;
      const msg = document.getElementById('load-msg');
      if (msg) msg.textContent = `正在下载模型文件… ${pct}%（${(total / 1048576).toFixed(0)}MB）`;
      setStatus(`正在下载模型 ${pct}%`, '');
    } else if (p.status === 'ready') {
      // 单个文件就绪，忽略
    }
  };
}

async function loadModel() {
  setStatus('正在准备…', '');
  const bar = document.getElementById('load-bar');
  const msg = document.getElementById('load-msg');
  try {
    const host = await pickRemoteHost();
    env.remoteHost = host;
    const hasGPU = typeof navigator !== 'undefined' && 'gpu' in navigator;
    // 小模型 q4f16 量化质量太差（容易胡言乱语），统一用 q8：精度够，CPU/WASM 也跑得动
    const attempts = [{ device: 'wasm', dtype: 'q8' }];
    void hasGPU;
    let lastErr = null;
    for (const opt of attempts) {
      try {
        if (msg) msg.textContent = `正在准备模型（${opt.device === 'webgpu' ? 'WebGPU 加速' : 'CPU 模式'}）…`;
        generator = await pipeline('text-generation', MODEL_ID, {
          dtype: opt.dtype,
          device: opt.device,
          progress_callback: setupProgress(),
        });
        break;
      } catch (e) {
        lastErr = e;
        console.warn('load attempt failed', opt, e);
      }
    }
    if (!generator) throw lastErr || new Error('模型加载失败');
    loadingCard.remove();
    addGreeting();
    inputEl.disabled = false;
    sendBtn.disabled = false;
    inputEl.focus();
    setStatus('本地模型已就绪 · 在你的浏览器里运行', 'ready');
  } catch (e) {
    console.error(e);
    setStatus('模型加载失败', 'error');
    if (bar) bar.parentElement.style.display = 'none';
    if (msg) {
      msg.innerHTML = `没能把模型加载下来：${String(e && e.message ? e.message : e).replace(/</g, '&lt;')}<br>可以检查一下网络（是否连得上 huggingface.co 或 hf-mirror.com），或者换 Chrome / Edge 再试一次。`;
    }
    if (!document.getElementById('retry-btn')) {
      const btn = document.createElement('button');
      btn.id = 'retry-btn';
      btn.className = 'retry-btn';
      btn.textContent = '重新加载';
      btn.onclick = () => location.reload();
      loadingCard.appendChild(btn);
    }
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

async function generateReply(userText) {
  const messages = buildMessages(history, userText);
  if (!generator) return fallbackReply(userText);
  // 自己套对话模板 + 调用 model.generate，只解码“新生成”的那部分 token（pipeline/TextStreamer 在对话模板下会串位）
  const tk = generator.tokenizer;
  const prompt = tk.apply_chat_template(messages, { tokenize: false, add_generation_prompt: true, enable_thinking: false });
  const inputs = tk(prompt, { add_special_tokens: false, padding: true, truncation: true });
  const ids = await generator.model.generate({
    ...inputs,
    max_new_tokens: 110,
    do_sample: true,
    temperature: 0.6,
    top_p: 0.95,
    top_k: 20,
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

  // 逐字显示
  const speak = async (txt) => {
    bubble.classList.remove('typing');
    bubble.textContent = '';
    out = txt;
    for (let i = 0; i < out.length; i += 2) {
      bubble.textContent = out.slice(0, i + 2);
      scrollToBottom();
      await new Promise((r) => setTimeout(r, 22));
    }
    bubble.textContent = out;
  };

  try {
    const direct = directTimeAnswer(text);
    const small = direct ? null : smallTalkReply(text);
    const ruleHit = (direct || small) ? null : ruleReply(text);
    if (direct) {
      await speak(direct);
    } else if (small) {
      await speak(small);
    } else if (ruleHit) {
      await speak(ruleHit);
    } else {
      const reply = await generateReply(text);
      const clean = sanitizeReply(reply);
      const bare = (x) => (x || '').replace(/[\s，。！？,.!?~…、；;：:"'「」“”()（）]/g, '');
      const echoed = !!(bare(clean) && (bare(text).includes(bare(clean)) || bare(clean).includes(bare(text))));
      const finalText = clean && !isDegenerate(clean) && !echoed ? clean : fallbackReply(text);
      await speak(finalText);
    }
  } catch (e) {
    console.error(e);
    bubble.classList.remove('typing');
    out = fallbackReply(text);
    bubble.textContent = out;
  }

  bubble.classList.remove('typing');
  // 危机兜底：补充热线
  if (CRISIS_WORDS.some((w) => text.includes(w)) && !out.includes('12356') && !out.includes('400-161-9995')) {
    out += CRISIS_SUFFIX;
    bubble.textContent = out;
  }

  history.push({ role: 'user', content: text });
  history.push({ role: 'assistant', content: out });
  if (history.length > 12) history = history.slice(-12);

  busy = false;
  inputEl.disabled = false;
  sendBtn.disabled = false;
  inputEl.focus();
  scrollToBottom();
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

// 开跑
loadModel();