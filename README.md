# 晚风 · 会安慰人的聊天机器人

> 一个温柔的 AI 倾听者：先接住你的情绪，不说教、不评判，陪你慢慢说。

在线体验（网页版）：**https://lonely12321asd.github.io/**

## 这是什么

- **网页版**（仓库根目录）：打开网址就能用，不需要安装。模型（Qwen2.5-0.5B-Instruct 的 4bit 量化版）在你的浏览器里本地运行，第一次打开会下载约 480MB 的模型文件，之后会被浏览器缓存；对话不会上传到任何服务器。
- **桌面版**（`desktop/` 目录）：tkinter 窗口 + 本地 Qwen2.5-3B-Instruct（4bit）+ 自己用 111 条安慰对话微调出来的 LoRA 适配器，完全离线，用本机显卡推理。

## 网页版怎么工作的

- 纯静态页面（`index.html` / `app.js` / `style.css`），托管在 GitHub Pages，没有后端服务器，也不需要 API Key。
- 推理用 [transformers.js](https://github.com/huggingface/transformers.js)（已放在 `vendor/` 里，含 onnxruntime 的 wasm 文件，不依赖外部 CDN）。
- 模型文件来自 Hugging Face 上的 `onnx-community/Qwen2.5-0.5B-Instruct`，页面会自动探测：能连上 huggingface.co 就用官方源，否则用 hf-mirror.com 镜像。
- 优先使用 WebGPU（Chrome / Edge 新版），不支持时自动退回 CPU（WASM）模式，会慢一些。
- 人设提示词、少样本示例、时间直答、危机热线兜底都和桌面版保持一致。

## 桌面版（`desktop/`）

| 文件 | 作用 |
|---|---|
| `app.py` | tkinter 聊天窗口，流式显示回复 |
| `bot_engine.py` | 对话引擎：加载本地模型 + LoRA 适配器 + 人设提示词 + 兜底话术 |
| `train_lora.py` | QLoRA 微调脚本（4bit LoRA） |
| `train_data/comfort_dialogues.json` | 111 组安慰对话训练语料 |
| `run.bat` / `requirements.txt` | 启动脚本与依赖清单 |

桌面版依赖本机的 `D:\Python\ai-venv` 虚拟环境和 `D:\Python\models` 里的模型文件，仓库里不包含这些大文件；换一台电脑跑桌面版需要自己装 PyTorch + transformers + peft + bitsandbytes 并下载 Qwen2.5-3B-Instruct。

## 隐私

网页版没有后端，所有对话都在你的浏览器里处理；桌面版完全离线运行。
如果对方流露出自伤、自杀的念头，晚风会给出求助渠道：全国心理援助热线 **12356**、希望24热线 **400-161-9995**。

## 说明

这是一个校园学习/个人项目，回复由小参数量模型生成，可能不够完美，不能替代专业心理咨询。