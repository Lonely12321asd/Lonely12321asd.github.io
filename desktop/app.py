# -*- coding: utf-8 -*-
"""
晚风 · 会安慰人的聊天机器人（桌面版）
运行：python app.py
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
import tkinter as tk
from tkinter import font as tkfont, messagebox

from bot_engine import SYSTEM_PROMPT, ComfortBot, smart_fallback_reply

APP_VERSION = "4.0.1"
_ENV_UPDATE_BASE = os.environ.get("WANFENG_UPDATE_BASE", "").strip()
_DEFAULT_UPDATE_BASES = [
    "https://api.github.com/repos/Lonely12321asd/Lonely12321asd.github.io/contents/desktop",
    "https://lonely12321asd.github.io/desktop",
    "https://raw.githubusercontent.com/Lonely12321asd/Lonely12321asd.github.io/main/desktop",
    "https://cdn.jsdelivr.net/gh/Lonely12321asd/Lonely12321asd.github.io@main/desktop",
]
UPDATE_BASES = [b.rstrip("/") for b in (_ENV_UPDATE_BASE.split(",") if _ENV_UPDATE_BASE else _DEFAULT_UPDATE_BASES) if b.strip()]
UPDATE_BASE = UPDATE_BASES[0]
UPDATE_FILES = ["app.py", "bot_engine.py", "version.json"]

# ----------------------------- 配色（柔和的暖色调） -----------------------------
BG = "#F6F1EA"          # 窗口背景：奶油米色
HEADER_BG = "#E8DDD0"   # 顶栏
USER_BG = "#CFE3F5"     # 用户气泡：淡蓝
BOT_BG = "#FFFFFF"      # 机器人气泡：白
TEXT_MAIN = "#3D3A36"   # 主文字
TEXT_SUB = "#8C857C"    # 次要文字
ACCENT = "#C99B7A"      # 点缀：暖棕
INPUT_BG = "#FFFFFF"

GREETING = "嗨，我是晚风。\n不管今天发生了什么，这里都可以慢慢说，我在听。"

# ----------------------------- 云端 AI（OpenAI 兼容接口，电脑端可选） -----------------------------
CLOUD_PROVIDERS: dict[str, dict[str, str]] = {
    "deepseek": {"name": "DeepSeek（推荐：便宜、中文共情好）", "baseURL": "https://api.deepseek.com", "model": "deepseek-chat"},
    "siliconflow": {"name": "硅基流动 SiliconFlow", "baseURL": "https://api.siliconflow.cn/v1", "model": "Qwen/Qwen2.5-7B-Instruct"},
    "dashscope": {"name": "阿里云百炼（通义千问）", "baseURL": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-plus"},
    "moonshot": {"name": "月之暗面 Kimi", "baseURL": "https://api.moonshot.cn/v1", "model": "moonshot-v1-8k"},
    "custom": {"name": "自定义（OpenAI 兼容接口）", "baseURL": "", "model": ""},
}


def _cloud_cfg_path() -> str:
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    folder = os.path.join(base, "Wanfeng")
    try:
        os.makedirs(folder, exist_ok=True)
    except Exception:
        pass
    return os.path.join(folder, "cloud_config.json")


def load_cloud_cfg() -> dict | None:
    try:
        with open(_cloud_cfg_path(), "r", encoding="utf-8") as f:
            c = json.load(f)
        if c and c.get("enabled") and c.get("apiKey") and c.get("baseURL") and c.get("model"):
            return c
    except Exception:
        pass
    return None


def save_cloud_cfg(cfg: dict | None) -> None:
    path = _cloud_cfg_path()
    if cfg is None:
        try:
            os.remove(path)
        except OSError:
            pass
        return
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


class ComfortApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("晚风 · 陪你聊聊")
        self.root.geometry("480x700")
        self.root.minsize(420, 580)
        self.root.configure(bg=BG)
        icon = os.path.join(os.path.dirname(os.path.abspath(__file__)), "晚风.ico")
        if os.path.exists(icon):
            try:
                self.root.iconbitmap(icon)
            except Exception:
                pass

        self.history: list[tuple[str, str]] = []
        self.q: "queue.Queue[tuple[str, object]]" = queue.Queue()
        self.thinking = False
        self.bot: ComfortBot | None = None
        self.ready = threading.Event()
        self._cur_label: tk.Label | None = None
        self._cur_row: tk.Frame | None = None
        self.cloud_cfg: dict | None = load_cloud_cfg()
        self._cloud_auth_failed = False
        self._cloud_retry_after = 0.0
        self._bot_ready = False
        self._load_started = time.monotonic()
        self._bot_status = "正在加载本地模型…（首次约需半分钟，请稍候）"
        self._updating = False

        self._build_fonts()
        self._build_ui()

        # 后台加载模型，避免卡住界面
        threading.Thread(target=self._load_bot, daemon=True).start()
        self._append_bubble(GREETING, "bot")
        self.root.after(50, self._poll_queue)
        self.root.after(500, self._tick_loading)
        # 启动后自动在软件内检查更新：有新版直接下载替换并重启，不用重新安装
        self.root.after(1800, lambda: self._check_update_async(manual=False))

    # ------------------------------------------------------------ 字体
    def _build_fonts(self) -> None:
        families = set(tkfont.families())
        preferred = next(
            (f for f in ("Microsoft YaHei UI", "微软雅黑", "PingFang SC", "SimHei") if f in families),
            "Segoe UI",
        )
        self.f_title = tkfont.Font(family=preferred, size=17, weight="bold")
        self.f_sub = tkfont.Font(family=preferred, size=9)
        self.f_msg = tkfont.Font(family=preferred, size=11)
        self.f_btn = tkfont.Font(family=preferred, size=11, weight="bold")
        self.f_input = tkfont.Font(family=preferred, size=11)

    # ------------------------------------------------------------ 界面
    def _build_ui(self) -> None:
        # 顶栏
        header = tk.Frame(self.root, bg=HEADER_BG, height=76)
        header.pack(side="top", fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="晚风", font=self.f_title, bg=HEADER_BG, fg=TEXT_MAIN).pack(
            anchor="w", padx=20, pady=(12, 0)
        )
        self.status_label = tk.Label(header, text="正在加载本地模型…（首次约需半分钟，请稍候）", font=self.f_sub, bg=HEADER_BG, fg=TEXT_SUB)
        self.status_label.pack(anchor="w", padx=22)
        top_btns = tk.Frame(header, bg=HEADER_BG)
        top_btns.place(relx=1.0, x=-12, y=10, anchor="ne")
        self.local_btn = tk.Button(
            top_btns, text="🧠 本地模型", command=self._use_local_model, font=self.f_sub,
            bg="#FBF8F3", fg="#6E6458", activebackground="#EFE6DA", activeforeground="#6E6458",
            bd=0, padx=9, pady=4, cursor="hand2", relief="flat",
        )
        self.local_btn.pack(side="left", padx=(0, 6))
        self.cloud_btn = tk.Button(
            top_btns, text="☁️ 云端AI", command=self._open_cloud_dialog, font=self.f_sub,
            bg="#FBF8F3", fg=ACCENT, activebackground="#EFE6DA", activeforeground=ACCENT,
            bd=0, padx=10, pady=4, cursor="hand2", relief="flat",
        )
        self.cloud_btn.pack(side="left")
        self.update_btn = tk.Button(
            top_btns, text="🔄 更新", command=lambda: self._check_update_async(manual=True), font=self.f_sub,
            bg="#FBF8F3", fg="#6E6458", activebackground="#EFE6DA", activeforeground="#6E6458",
            bd=0, padx=8, pady=4, cursor="hand2", relief="flat",
        )
        self.update_btn.pack(side="left", padx=(6, 0))
        self._refresh_status()

        # 输入区（先 pack 到底部，保证永远可见）
        bottom = tk.Frame(self.root, bg=BG)
        bottom.pack(side="bottom", fill="x", padx=12, pady=(6, 12))
        bottom.columnconfigure(0, weight=1)
        bottom.rowconfigure(0, weight=1)
        self.entry = tk.Text(
            bottom, height=2, font=self.f_input, bg=INPUT_BG, fg=TEXT_MAIN,
            bd=0, highlightthickness=1, highlightbackground="#E2D8CB",
            highlightcolor=ACCENT, padx=10, pady=8, wrap="word", relief="flat",
            width=20,
        )
        self.entry.grid(row=0, column=0, sticky="nsew")
        self.entry.bind("<Return>", self._on_enter)
        self.send_btn = tk.Button(
            bottom, text="发送", command=self._on_send, font=self.f_btn,
            bg=ACCENT, fg="#FFFFFF", activebackground="#B58564", activeforeground="#FFFFFF",
            bd=0, padx=14, pady=8, cursor="hand2", relief="flat", width=5,
        )
        self.send_btn.grid(row=0, column=1, sticky="ns", padx=(8, 0))

        # 聊天区（Canvas + Frame 气泡）
        body = tk.Frame(self.root, bg=BG)
        body.pack(side="top", fill="both", expand=True, padx=10, pady=(10, 0))
        self.canvas = tk.Canvas(body, bg=BG, bd=0, highlightthickness=0)
        scroll = tk.Scrollbar(body, command=self.canvas.yview, bd=0, width=8)
        self.canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.inner = tk.Frame(self.canvas, bg=BG)
        self._win_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win_id, width=e.width))
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)

    def _on_wheel(self, event) -> None:
        self.canvas.yview_scroll(int(-event.delta / 120), "units")

    def _set_status(self, text: str) -> None:
        self.status_label.config(text=text)

    def _tick_loading(self) -> None:
        """本地模型在后台加载时刷新已等待秒数，避免看起来像卡死。"""
        if not self._bot_ready and not self.cloud_cfg:
            sec = int(time.monotonic() - self._load_started)
            self._set_status(f"正在加载本地模型… 已等待 {sec} 秒（首次约 10～60 秒，加载完即可聊天）")
        if not self._bot_ready:
            self.root.after(500, self._tick_loading)

    def _refresh_status(self) -> None:
        """按当前模式刷新顶栏状态与右上角按钮文字。"""
        if self.cloud_cfg:
            model = self.cloud_cfg.get("model", "")
            if self._cloud_auth_failed:
                self._set_status("☁️ 云端 AI 异常（API Key 不对）· 已自动用本地/极速回复")
                self.cloud_btn.config(text="☁️ 云端AI · 异常")
            else:
                self._set_status(f"☁️ 云端 AI 已开启 · {model}（失败自动切本地）")
                self.cloud_btn.config(text="☁️ 云端AI · 已开")
            self.local_btn.config(text="🧠 本地模型")
        else:
            self._set_status(self._bot_status)
            self.cloud_btn.config(text="☁️ 云端AI")
            self.local_btn.config(text="🧠 本地模型 · 当前")

    def _use_local_model(self) -> None:
        """「本地模型」按钮：关闭云端并切回本地模型。"""
        if self.cloud_cfg:
            try:
                save_cloud_cfg(None)
            except Exception:
                pass
            self.cloud_cfg = None
        self._cloud_auth_failed = False
        self._refresh_status()

    # ------------------------------------------------------------ 云端 AI 设置
    def _open_cloud_dialog(self) -> None:
        old = getattr(self, "_cloud_win", None)
        if old is not None:
            try:
                if old.winfo_exists():
                    old.lift()
                    old.focus_force()
                    return
            except Exception:
                pass
        win = tk.Toplevel(self.root)
        self._cloud_win = win
        win.title("☁️ 接入云端 AI")
        win.geometry("440x430")
        win.minsize(420, 410)
        win.configure(bg=BG)
        win.transient(self.root)
        try:
            icon = os.path.join(os.path.dirname(os.path.abspath(__file__)), "晚风.ico")
            if os.path.exists(icon):
                win.iconbitmap(icon)
        except Exception:
            pass

        cur = self.cloud_cfg or {}
        tk.Label(win, text="☁️ 接入云端 AI", font=self.f_title, bg=BG, fg=TEXT_MAIN).pack(anchor="w", padx=18, pady=(14, 4))
        desc = (
            "接上后由云端大模型回答，任何问题都能认真答，通常 1～2 秒开始出字；"
            "没网、超时或 Key 出错会自动切回本地模型。\n"
            "API Key 只保存在这台电脑的用户目录（%APPDATA%\\Wanfeng），不会写进代码。"
        )
        tk.Label(win, text=desc, font=self.f_sub, bg=BG, fg=TEXT_SUB, justify="left", wraplength=400).pack(anchor="w", padx=18, pady=(0, 8))

        form = tk.Frame(win, bg=BG)
        form.pack(fill="x", padx=18)
        form.columnconfigure(1, weight=1)

        label_opts = [v["name"] for v in CLOUD_PROVIDERS.values()]
        key_by_name = {v["name"]: k for k, v in CLOUD_PROVIDERS.items()}
        name_by_key = {k: v["name"] for k, v in CLOUD_PROVIDERS.items()}
        prov_var = tk.StringVar(value=name_by_key.get(cur.get("provider", "deepseek"), CLOUD_PROVIDERS["deepseek"]["name"]))
        key_var = tk.StringVar(value=cur.get("apiKey", ""))
        base_var = tk.StringVar(value=cur.get("baseURL", CLOUD_PROVIDERS["deepseek"]["baseURL"]))
        model_var = tk.StringVar(value=cur.get("model", CLOUD_PROVIDERS["deepseek"]["model"]))

        def add_row(r: int, label: str) -> None:
            tk.Label(form, text=label, font=self.f_sub, bg=BG, fg=TEXT_MAIN).grid(row=r, column=0, sticky="w", pady=5, padx=(0, 8))

        add_row(0, "服务商")
        opt = tk.OptionMenu(form, prov_var, *label_opts)
        opt.config(font=self.f_sub, bg=INPUT_BG, fg=TEXT_MAIN, bd=0, highlightthickness=0, anchor="w")
        opt.grid(row=0, column=1, sticky="ew", pady=5)

        add_row(1, "API Key")
        tk.Entry(form, textvariable=key_var, show="•", font=self.f_input, bg=INPUT_BG, fg=TEXT_MAIN, bd=1, relief="solid", insertbackground=TEXT_MAIN).grid(row=1, column=1, sticky="ew", pady=5)

        add_row(2, "接口地址")
        tk.Entry(form, textvariable=base_var, font=self.f_input, bg=INPUT_BG, fg=TEXT_MAIN, bd=1, relief="solid", insertbackground=TEXT_MAIN).grid(row=2, column=1, sticky="ew", pady=5)

        add_row(3, "模型名称")
        tk.Entry(form, textvariable=model_var, font=self.f_input, bg=INPUT_BG, fg=TEXT_MAIN, bd=1, relief="solid", insertbackground=TEXT_MAIN).grid(row=3, column=1, sticky="ew", pady=5)

        hint = tk.Label(win, text="", font=self.f_sub, bg=BG, fg=TEXT_SUB, justify="left", wraplength=400)
        hint.pack(anchor="w", padx=18, pady=(6, 2))
        err = tk.Label(win, text="", font=self.f_sub, bg=BG, fg="#C0504D", justify="left", wraplength=400)
        err.pack(anchor="w", padx=18, pady=(0, 4))

        hints = {
            "deepseek": "怎么获取：搜「DeepSeek 开放平台」→ 注册登录 → 左侧「API keys」→ 创建并复制（充值几块钱能用很久）。",
            "siliconflow": "怎么获取：搜「硅基流动 SiliconFlow」→ 登录 → 左侧「API 密钥」→ 新建并复制。",
            "dashscope": "怎么获取：登录「阿里云百炼」控制台 → API-KEY 管理 → 创建并复制。",
            "moonshot": "怎么获取：登录「月之暗面 Kimi 开放平台」→ API Key 管理 → 新建并复制。",
            "custom": "自定义：填任意 OpenAI 兼容接口地址（如 https://xxx/v1）和模型名。",
        }

        def on_provider(*_args) -> None:
            pid = key_by_name.get(prov_var.get(), "deepseek")
            p = CLOUD_PROVIDERS[pid]
            if pid != "custom":
                base_var.set(p["baseURL"])
                model_var.set(p["model"])
            hint.config(text=hints.get(pid, ""))

        prov_var.trace_add("write", on_provider)
        on_provider()

        btns = tk.Frame(win, bg=BG)
        btns.pack(fill="x", padx=18, pady=(6, 12))

        def do_save() -> None:
            api_key = key_var.get().strip()
            base = base_var.get().strip().rstrip("/")
            model = model_var.get().strip()
            if not api_key:
                err.config(text="请先填写 API Key"); return
            if not (base.startswith("http://") or base.startswith("https://")):
                err.config(text="接口地址要以 https:// 开头"); return
            if not model:
                err.config(text="请填写模型名称"); return
            cfg = {
                "enabled": True,
                "provider": key_by_name.get(prov_var.get(), "custom"),
                "apiKey": api_key,
                "baseURL": base,
                "model": model,
            }
            try:
                save_cloud_cfg(cfg)
            except Exception as exc:
                err.config(text=f"保存失败：{exc}"); return
            self.cloud_cfg = cfg
            self._cloud_auth_failed = False
            self._cloud_retry_after = 0.0
            self._refresh_status()
            win.destroy()

        def do_off() -> None:
            try:
                save_cloud_cfg(None)
            except Exception:
                pass
            self.cloud_cfg = None
            self._cloud_auth_failed = False
            self._cloud_retry_after = 0.0
            self._refresh_status()
            win.destroy()

        tk.Button(btns, text="保存并启用", command=do_save, font=self.f_btn, bg=ACCENT, fg="#FFFFFF", activebackground="#B58564", activeforeground="#FFFFFF", bd=0, padx=14, pady=6, cursor="hand2", relief="flat").pack(side="left")
        if self.cloud_cfg:
            tk.Button(btns, text="关闭云端（切回本地）", command=do_off, font=self.f_sub, bg="#EFE6DA", fg=TEXT_MAIN, activebackground="#E3D6C6", bd=0, padx=10, pady=6, cursor="hand2", relief="flat").pack(side="left", padx=(8, 0))
        tk.Button(btns, text="取消", command=win.destroy, font=self.f_sub, bg="#EFE6DA", fg=TEXT_MAIN, activebackground="#E3D6C6", bd=0, padx=12, pady=6, cursor="hand2", relief="flat").pack(side="right")

    # ------------------------------------------------------------ 软件内更新（不用重新安装）
    @staticmethod
    def _ver_tuple(v: str) -> tuple:
        nums = []
        for part in str(v or "0").strip().lstrip("vV").split("."):
            try:
                nums.append(int("".join(ch for ch in part if ch.isdigit()) or 0))
            except Exception:
                nums.append(0)
        return tuple(nums)

    @staticmethod
    def _http_get(url: str, timeout: int = 8) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "WanfengDesktop/1.0", "Cache-Control": "no-cache"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()

    @classmethod
    def _fetch_from_base(cls, base: str, name: str, timeout: int = 8) -> bytes:
        if "api.github.com" in base:
            import base64
            raw = cls._http_get(f"{base}/{name}?ref=main", timeout=timeout)
            obj = json.loads(raw.decode("utf-8", "replace"))
            content = obj.get("content") or ""
            if not content:
                raise RuntimeError("GitHub API 返回缺少文件内容")
            return base64.b64decode(content)
        return cls._http_get(f"{base}/{name}?t={int(time.time())}", timeout=timeout)

    def _check_update_async(self, manual: bool = False) -> None:
        if self._updating:
            if manual:
                messagebox.showinfo("晚风更新", "正在检查或下载更新，请稍等一下。")
            return
        threading.Thread(target=self._do_check_update, args=(manual,), daemon=True).start()

    def _do_check_update(self, manual: bool = False) -> None:
        try:
            import hashlib
            self.q.put(("update_status", "正在检查更新…"))
            vinfo = None
            active_base = None
            last_exc = None
            for base in UPDATE_BASES:
                try:
                    ver_raw = self._fetch_from_base(base, "version.json", timeout=6)
                    vinfo = json.loads(ver_raw.decode("utf-8", "replace"))
                    active_base = base
                    break
                except Exception as exc:
                    last_exc = exc
                    continue
            if vinfo is None:
                raise RuntimeError(f"所有更新源均无法连接，请检查网络后重试（{last_exc}）")
            remote_ver = str(vinfo.get("version") or "").strip()
            if not remote_ver:
                raise RuntimeError("更新清单缺少版本号")
            if self._ver_tuple(remote_ver) <= self._ver_tuple(APP_VERSION):
                self.q.put(("update_status", f"已是最新版本 v{APP_VERSION} · 本地/云端/极速三模式已就绪"))
                if manual:
                    self.q.put(("update_info", f"当前已是最新版本 v{APP_VERSION}，不需要重新安装。"))
                return
            if not manual and (self.history or self.thinking):
                self.q.put(("update_status", f"发现新版本 v{remote_ver}，点右上角「🔄 更新」即可软件内更新"))
                return
            files = vinfo.get("files") or {}
            self.q.put(("update_status", f"发现新版本 v{remote_ver}，正在软件内下载更新…"))
            self._updating = True
            here = os.path.dirname(os.path.abspath(__file__))
            tmpdir = tempfile.mkdtemp(prefix="wanfeng_update_")
            downloaded: dict[str, str] = {}
            try:
                dl_exc = None
                for base in ([active_base] + [b for b in UPDATE_BASES if b != active_base]):
                    downloaded = {}
                    try:
                        for name in ("app.py", "bot_engine.py"):
                            data = self._fetch_from_base(base, name, timeout=15)
                            expect = str(files.get(name) or "").lower()
                            got = hashlib.sha256(data).hexdigest().lower()
                            if expect and expect != got:
                                raise RuntimeError(f"{name} 校验不一致，已取消更新")
                            if name == "app.py" and b"APP_VERSION" not in data:
                                raise RuntimeError("下载的 app.py 不完整，已取消更新")
                            if name == "bot_engine.py" and b"def smart_fallback_reply" not in data:
                                raise RuntimeError("下载的 bot_engine.py 不完整，已取消更新")
                            path = os.path.join(tmpdir, name)
                            with open(path, "wb") as f:
                                f.write(data)
                            downloaded[name] = path
                        dl_exc = None
                        break
                    except Exception as exc:
                        dl_exc = exc
                        downloaded = {}
                        continue
                if dl_exc is not None or len(downloaded) < 2:
                    raise RuntimeError(f"下载更新文件失败：{dl_exc}")
                for name, src in downloaded.items():
                    dst = os.path.join(here, name)
                    try:
                        os.replace(src, dst)
                    except PermissionError:
                        shutil.copyfile(src, dst)
                self.q.put(("update_done", (remote_ver, manual)))
            finally:
                try:
                    shutil.rmtree(tmpdir, ignore_errors=True)
                except Exception:
                    pass
        except Exception as exc:
            self._updating = False
            self.q.put(("update_error", (str(exc), manual)))

    def _restart_after_update(self, ver: str) -> None:
        try:
            here = os.path.dirname(os.path.abspath(__file__))
            subprocess.Popen([sys.executable, os.path.join(here, "app.py")], cwd=here, close_fds=True)
        except Exception as exc:
            messagebox.showerror("晚风更新", f"更新已下载，但自动重启失败：{exc}\n请手动重新打开晚风。")
            return
        try:
            self.root.destroy()
        except Exception:
            pass

    # ------------------------------------------------------------ 气泡
    def _append_bubble(self, text: str, who: str) -> tk.Label:
        row = tk.Frame(self.inner, bg=BG)
        row.pack(fill="x", pady=4)
        bg = USER_BG if who == "user" else BOT_BG
        lbl = tk.Label(
            row, text=text, font=self.f_msg, bg=bg, fg=TEXT_MAIN,
            wraplength=300, justify="left", padx=12, pady=8, anchor="w",
        )
        if who == "user":
            lbl.pack(side="right", padx=(60, 4))
        else:
            lbl.pack(side="left", padx=(4, 60))
        self._scroll_to_bottom()
        return lbl

    def _scroll_to_bottom(self) -> None:
        self.root.update_idletasks()
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        self.canvas.yview_moveto(1.0)

    # ------------------------------------------------------------ 发送
    def _on_enter(self, event) -> str | None:
        if event.state & 0x0001:  # Shift+回车换行
            return None
        self._on_send()
        return "break"

    def _on_send(self) -> None:
        if self.thinking:
            return
        text = self.entry.get("1.0", "end").strip()
        if not text:
            return
        self.entry.delete("1.0", "end")
        self._append_bubble(text, "user")
        self.history.append(("user", text))
        self.thinking = True
        self._cur_label = self._append_bubble("晚风正在想怎么回你…", "bot")
        self._refresh_status()
        target = self._generate if (not self.cloud_cfg or self._cloud_auth_failed or time.time() < getattr(self, "_cloud_retry_after", 0.0)) else self._cloud_generate
        threading.Thread(target=target, args=(text,), daemon=True).start()

    # ------------------------------------------------------------ 后台加载/生成
    def _load_bot(self) -> None:
        try:
            bot = ComfortBot()
            self.bot = bot
            if bot.mode == "model":
                dev = "GPU 4bit" if "cuda" in (bot.device or "") else bot.device
                trained = " · 微调版" if getattr(bot, "adapter_dir", None) else ""
                status = f"本地模型已就绪 · {dev}{trained}"
            else:
                status = "共情话术模式已就绪"
            self._bot_status = status
            self._bot_ready = True
            self.q.put(("bot_status", status))
        except Exception as exc:  # 兜底，避免线程静默失败
            self._bot_status = f"初始化异常：{exc}"
            self._bot_ready = True
            self.q.put(("bot_status", self._bot_status))
        finally:
            self.ready.set()

    # ------------------------------------------------------------ 云端生成
    def _cloud_err_text(self, status: int) -> str:
        if status in (401, 403):
            return "API Key 不对或没有权限"
        if status == 402:
            return "账户余额不足"
        if status == 429:
            return "请求太频繁或额度用完了"
        if status >= 500:
            return "云端服务暂时不可用"
        return f"云端返回异常（HTTP {status}）"

    def _cloud_stream(self, history_snapshot: list[tuple[str, str]], user_text: str):
        cfg = self.cloud_cfg
        if not cfg:
            raise RuntimeError("未配置云端 AI")
        now = datetime.now().strftime("%Y年%m月%d日 %H:%M")
        system = (
            SYSTEM_PROMPT
            + f"\n\n现在是{now}。对方问你今天星期几、几号、现在几点时，直接按这个时间如实回答。"
            + "\n不管对方问什么（情绪、生活、学习、常识、闲聊……）都要认真回答；回答自然口语、简短温暖，一般 1～3 句话，尽量不超过 120 字。"
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        for role, content in history_snapshot[-8:]:
            messages.append({"role": role, "content": str(content)[:400]})
        messages.append({"role": "user", "content": user_text[:500]})
        url = cfg["baseURL"].rstrip("/") + "/chat/completions"
        data = json.dumps({
            "model": cfg["model"],
            "messages": messages,
            "stream": True,
            "temperature": 0.7,
            "max_tokens": 260,
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {cfg['apiKey']}",
                "Accept": "text/event-stream",
            },
            method="POST",
        )
        deadline = time.time() + 40
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/event-stream" not in ctype:
                    payload = json.loads(resp.read().decode("utf-8", "replace"))
                    txt = ""
                    try:
                        txt = payload["choices"][0]["message"]["content"] or ""
                    except Exception:
                        pass
                    if not txt.strip():
                        raise RuntimeError("云端返回为空")
                    yield txt
                    return
                full = ""
                for raw in resp:
                    if time.time() > deadline:
                        raise TimeoutError("云端响应超时")
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    piece = line[5:].strip()
                    if not piece or piece == "[DONE]":
                        continue
                    try:
                        j = json.loads(piece)
                        delta = j["choices"][0].get("delta") or {}
                        token = delta.get("content") or ""
                    except Exception:
                        continue
                    if token:
                        full += token
                        yield token
                if not full.strip():
                    raise RuntimeError("云端没有返回内容")
        except urllib.error.HTTPError as exc:
            raise RuntimeError(self._cloud_err_text(exc.code)) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"网络连接失败（{getattr(exc, 'reason', exc)}）") from exc

    def _fallback_reply_text(self, user_text: str) -> str:
        """云端/模型都不可用时的统一高情商兜底，保证不会已读乱回。"""
        try:
            return smart_fallback_reply(user_text, self.history[:-1])
        except Exception:
            return "我在呢，你愿意再多说一点吗？我会认真听。"

    def _cloud_generate(self, user_text: str) -> None:
        collected: list[str] = []
        try:
            for piece in self._cloud_stream(self.history[:-1], user_text):
                collected.append(piece)
                self.q.put(("chunk", "".join(collected)))
            full = "".join(collected).strip()
            if not full:
                raise RuntimeError("云端返回为空")
            self._cloud_auth_failed = False
            self._cloud_retry_after = 0.0
            self.history.append(("assistant", full))
            self.q.put(("done", full))
        except Exception as exc:
            msg = str(exc) or "连接失败"
            if "API Key 不对" in msg or "没有权限" in msg:
                self._cloud_auth_failed = True
                self.q.put(("status", "云端 AI 异常（API Key 不对），已自动用本地/极速回复；点右上角「☁️ 云端AI」检查 Key"))
            else:
                # 网络/超时/服务异常：45 秒内直接用本地/极速回复，避免每条消息都先白等一次失败
                self._cloud_retry_after = time.time() + 45
                self.q.put(("status", f"云端 AI 暂时不可用（{msg}），已自动切回本地/极速回复（45 秒内不再反复请求）"))
            if self.bot is not None:
                self._generate(user_text, note_auth=(self._cloud_auth_failed and msg))
            else:
                fb = self._fallback_reply_text(user_text)
                self.history.append(("assistant", fb))
                self.q.put(("done", fb))

    def _generate(self, user_text: str, note_auth: bool = False) -> None:
        bot = self.bot
        if bot is None:
            fb = self._fallback_reply_text(user_text)
            self.history.append(("assistant", fb))
            self.q.put(("done", fb))
            return
        collected: list[str] = []
        try:
            for piece in bot.stream_reply(self.history[:-1], user_text):
                collected.append(piece)
                self.q.put(("chunk", "".join(collected)))
            full = "".join(collected).strip()
            if not full:
                full = self._fallback_reply_text(user_text)
            self.history.append(("assistant", full))
            self.q.put(("done", full))
        except Exception as exc:
            fb = self._fallback_reply_text(user_text)
            self.history.append(("assistant", fb))
            self.q.put(("done", fb))
            self.q.put(("status", f"本地模型刚才出了点状况，已用内置高情商回复接住（{exc}）"))

    # ------------------------------------------------------------ 消息轮询
    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "bot_status":
                    self._bot_status = str(payload)
                    self._refresh_status()
                elif kind == "status":
                    self._set_status(str(payload))
                elif kind == "chunk":
                    if self._cur_label is not None:
                        self._cur_label.config(text=str(payload))
                        self._scroll_to_bottom()
                elif kind == "done":
                    if self._cur_label is not None:
                        self._cur_label.config(text=str(payload))
                        self._cur_label = None
                        self._scroll_to_bottom()
                    self.thinking = False
                    if self._cloud_auth_failed:
                        self._refresh_status()
                elif kind == "update_status":
                    self._set_status(str(payload))
                elif kind == "update_info":
                    messagebox.showinfo("晚风更新", str(payload))
                elif kind == "update_error":
                    msg, manual = payload
                    self._updating = False
                    self._refresh_status()
                    if manual:
                        messagebox.showwarning("晚风更新", f"检查更新失败：{msg}\n（不影响当前使用；可稍后再点「🔄 更新」）")
                elif kind == "update_done":
                    ver, manual = payload
                    self._updating = False
                    self._set_status(f"已更新到 v{ver}，正在重启…")
                    try:
                        self.root.update_idletasks()
                    except Exception:
                        pass
                    self._restart_after_update(str(ver))
        except queue.Empty:
            pass
        self.root.after(60, self._poll_queue)


def main() -> None:
    root = tk.Tk()
    ComfortApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()