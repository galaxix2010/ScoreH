# ScoreH

**面向 RTX 4090 的本地大模型推理引擎 · Windows 桌面应用**

> 本仓库只包含 ScoreH 运行时代码、许可声明与精简说明。安装包请从 [Releases](https://github.com/galaxix2010/ScoreH/releases/latest) 下载。

## 简体中文

### 安装

1. 打开 [Releases](https://github.com/galaxix2010/ScoreH/releases/latest)，下载 `ScoreH-Setup-0.0.14-win64.rar`（或从官网获取），解压出安装程序。
2. 双击 `ScoreH-Setup-0.0.14-win64.exe`，按向导完成安装（默认安装到当前用户目录，无需管理员权限；安装包不含模型）。
3. 准备 Qwen4-35B-A3B 模型的两个 GGUF 分片（约 32 GB），放到 `models\qwen4-35b-a3b\`（默认安装目录：`%LOCALAPPDATA%\Programs\ScoreH\models\qwen4-35b-a3b\`）。
4. 启动 ScoreH → 点「启动服务」→ 点「打开聊天界面」。

**运行要求**：Windows 10/11 x64；NVIDIA RTX 4090（24 GB 显存推荐）；Microsoft Edge WebView2 Runtime（Windows 11 通常已自带）；模型约 32 GB（自备）。

### 产品特性

- **本地推理**：模型、提示词与对话都在本机；本地聊天和 OpenAI 兼容 API 无需登录。
- **原生 CUDA 引擎**：面向 RTX 4090 24GB 优化，支持速度档切换与显存不足自动降级。
- **长上下文**：1M 准入窗口、前缀缓存、分块预填充、KV 量化与主机内存分级。
- **OpenAI 兼容 API**：支持流式输出与工具调用，可接入支持 OpenAI 协议的本地客户端。
- **桌面控制台**：单实例、关闭窗口自动回收进程；可选 GX 账号与批量任务队列。
- **零遥测**：不埋点、不上报使用数据。
- **免费非商业许可**：源码公开可看；允许免费分发完整原样副本，**不得修改**；商业用途需事先取得书面商业许可。

### 许可与链接

- ScoreH 代码、界面与文档：Copyright (c) 2026 大连圣核科技有限公司，按 [LICENSE](LICENSE) 的《ScoreH 免费非商业许可协议 v2.1》。
- 模型与第三方组件：[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)、[LICENSES/](LICENSES/)、[NOTICE](NOTICE)。
- 官网：https://www.gx.link/ScoreH/

---

## English

### Install

1. Download `ScoreH-Setup-0.0.14-win64.rar` from [Releases](https://github.com/galaxix2010/ScoreH/releases/latest), then extract the installer.
2. Run `ScoreH-Setup-0.0.14-win64.exe` and follow the wizard (per-user install, no admin required; the installer does not include the model).
3. Prepare the two Qwen4-35B-A3B GGUF shards (~32 GB) and place them in `models\qwen4-35b-a3b\` (default: `%LOCALAPPDATA%\Programs\ScoreH\models\qwen4-35b-a3b\`).
4. Launch ScoreH, click "Start Service", then "Open Chat".

**Requirements**: Windows 10/11 x64; NVIDIA RTX 4090 (24 GB VRAM recommended); Microsoft Edge WebView2 Runtime (usually preinstalled on Windows 11); model ~32 GB (bring your own).

### Highlights

- **Local inference**: Models, prompts and conversations stay on your machine; local chat and the OpenAI-compatible API need no sign-in.
- **Native CUDA engine**: Tuned for the 24 GB RTX 4090, with speed profiles and automatic fallback when VRAM is low.
- **Long context**: 1M admission window, prefix caching, chunked prefill, KV quantization and host-memory tiering.
- **OpenAI-compatible API**: Streaming and tool calls; works with local clients that speak the OpenAI protocol.
- **Desktop console**: Single instance, process cleanup on window close, optional GX account and batch queue.
- **Zero telemetry**: No analytics, no usage reporting.
- **Free non-commercial license**: Source is publicly visible; free redistribution of complete unmodified copies is allowed; **modification is prohibited**; commercial use requires a written commercial license.

### License & links

- ScoreH code, UI and documentation: Copyright (c) 2026 DALIAN SHENGHE TECHNOLOGY CO., LTD., under the [LICENSE](LICENSE) "ScoreH Free Non-Commercial License v2.1".
- Models and third-party components: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [LICENSES/](LICENSES/), [NOTICE](NOTICE).
- Website: https://www.gx.link/ScoreH/
