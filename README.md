# 晚风 · 会安慰人的聊天机器人

> 一个温柔的 AI 倾听者：先接住你的情绪，不说教、不评判，陪你慢慢说。

在线体验（网页版）：**https://lonely12321asd.github.io/**

## 这是什么

- **网页版**（仓库根目录）：打开网址就能用。模型在你的浏览器里本地运行，第一次打开会把约 600MB 的模型下载并保存到本机（只需一次，之后打开和版本更新都不需要重新下载）；对话不会上传到任何服务器。
- **手机版**：安卓手机在网站页面点「📱 下载手机版安装包（Android）」下载 `Wanfeng-Android.apk` 安装即可，或在 Chrome 里点页面右上角「⬇ 安装到桌面」把网页版装成 PWA（两者打开的都是网页版晚风，首次需在 Wi-Fi 下下载约 600MB 模型并保存到本机）；iPhone 用 Safari 打开本页 → 分享 → 添加到主屏幕（`manifest.webmanifest` + `sw.js`，添加到主屏幕后像 App 一样全屏打开）。装好后再次打开不用再安装/部署。
- **桌面版**（Windows 安装包）：在网站页面底部点「下载 Windows 桌面版安装包」下载 `Wanfeng-Setup.exe`，安装后自动配置 Python 环境、下载 Qwen2.5-3B-Instruct 模型（约 6.2GB，支持断点续传），用本机显卡推理；源码在 `desktop/` 目录。

## 网页版怎么工作的

- 纯静态页面（`index.html` / `app.js` / `style.css`），托管在 GitHub Pages，没有后端服务器，也不需要 API Key。
- 推理用 [transformers.js](https://github.com/huggingface/transformers.js)：`transformers.min.js` 和 onnxruntime 的 wasm 文件直接放在仓库根目录，不依赖外部 CDN。
- 模型文件来自 Hugging Face 上的 `onnx-community/Qwen3-0.6B-ONNX`（q8 量化，约 600MB）；页面会自动探测：能连上 huggingface.co 就用官方源，否则用 hf-mirror.com 镜像；成功后会记住下载源，下次沿用同一地址直接命中本机缓存，不重新下载。
- 统一走 CPU（WASM）+ q8 模式（之前的 Qwen2.5-0.5B-Instruct q8 质量不稳定、容易答非所问，已换成 Qwen3-0.6B，并关闭思考模式）。
- 对话用 Qwen 的 ChatML 模板（`enable_thinking: false`），直接解码新生成的 token；输出还会经过「循环复读裁剪 + 退化检测」，检测到胡言乱语时自动切到内置共情话术兜底。
- 时间日期问题直接按本机时间回答；日常寒暄（你好、在吗、你猜、谢谢、晚安等）和常见情绪（难过、焦虑、累、失眠、失恋、生气等）走内置的高质量话术，其余话题交给本地模型生成；检测到自伤念头时追加心理援助热线。
- 内置字典与词库：`dict_zi.json`（约 1.48 万汉字，拼音+释义，页面启动后后台预加载）、`dict_ci.json`（约 26 万词语）、`dict_idiom.json`（约 3 万成语），只在查字/查词/查成语时按需加载；名字解读遇到生僻字会自动查字典兜底。
- 模型加载更稳（v24）：下载模型文件时支持断线自动续传（手机切网/锁屏/信号差断了，会从已下载的位置接着下，不用整个 600MB 重来）；hf-mirror.com 和 huggingface.co 两条线路都会探测，哪条通用哪条、失败的自动换下一条；只有模型大文件真的下完整了才算“已部署”，不会再出现上次只缓存了半截却被当成已部署、结果一直 Failed to fetch 的情况。字典词库保持原有缓存不重下。
- 手机端优化：回复改成边生成边显示（流式），不再盯着一句“正在想…”干等；手机端每次最多生成约 64 个 token、只带最近 2 轮对话（单条超长会截断），电脑浏览器 90 个 token；相似/退化回复直接走内置兜底，不再重复生成第二次。
- 短回复承接：上一句问了「想不想 / 要不要…」时，回「想 / 好 / 嗯 / 不想 / 没有」会顺着上一句接住，不会生硬换话题。
- 本地只部署一次：第一次打开会把界面、wasm 库、字典和约 600MB 模型分别存进浏览器 Cache Storage（`wanfeng-shell-*`、`wanfeng-libs-v1`、`wanfeng-data-v1`、`transformers-cache`）；之后再打开直接用本机缓存。版本更新时只清理并替换 `wanfeng-shell-*` 界面缓存，模型缓存、库缓存、字典缓存一律保留，所以更新后无需重新下载。

## 桌面版（`desktop/` 与安装包）

| 文件 | 作用 |
|---|---|
| `app.py` | tkinter 聊天窗口，流式显示回复 |
| `bot_engine.py` | 对话引擎：加载本地模型 + LoRA 适配器 + 人设提示词 + 兜底话术 |
| `train_lora.py` | QLoRA 微调脚本（4bit LoRA） |
| `train_data/comfort_dialogues.json` | 111 组安慰对话训练语料 |
| `run.bat` / `requirements.txt` | 启动脚本与依赖清单 |

桌面版安装包会：创建虚拟环境 → 安装 PyTorch / transformers / accelerate / bitsandbytes / peft → 从 ModelScope 下载 Qwen2.5-3B-Instruct → 创建桌面快捷方式并启动。仓库里不包含这些大文件。

**只部署一次**：安装包会在 `%LOCALAPPDATA%\Wanfeng` 保存运行环境和模型，并写入 `deploy_state.json`。之后双击桌面快捷方式直接启动，不会再部署；有新版本时重新运行新的安装包，脚本会检测环境和模型是否完整，完整时只更新程序文件并刷新快捷方式，不重新下载依赖库和模型。

## 隐私

网页版没有后端，所有对话都在你的浏览器里处理；桌面版完全离线运行。
如果对方流露出自伤、自杀的念头，晚风会给出求助渠道：全国心理援助热线 **12356**、希望24热线 **400-161-9995**。

## 说明

这是一个校园学习/个人项目，回复由本地小模型生成，可能不够完美，不能替代专业心理咨询。