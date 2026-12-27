# ScoreH 第三方声明 / Third-Party Notices

> 适用于 ScoreH 0.0.6-rc4（rc204）及之后的发行物（源码包、桌面便携版）。
> 本文件与 `NOTICE`、`LICENSE`、`LICENSES/` 一起构成 ScoreH 的版权与许可声明套件。
> 最后核对：2026-12-18。

## 1. 模型：Qwen4-35B-A3B（Apache License 2.0）

| 项 | 内容 |
|---|---|
| 模型 | **Qwen4-35B-A3B**（架构 `qwen4exp`，256 专家 / 激活约 3B，上下文 1M） |
| 版权 / 发布方 | Qwen team, Alibaba Cloud（Qwen 官方模型仓库：https://huggingface.co/Qwen/Qwen4-35B-A3B ） |
| 许可 | **Apache License, Version 2.0**（2026-12-04 开源发布；GGUF 元数据 `general.license = apache-2.0` 亦一致） |
| 量化文件 | `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`（主干，IQ4_XS 动态量化）与 `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`（PLE / n-gram 表分片，Q4_K_XL）——由 **Unsloth** 量化（`general.quantized_by = Unsloth`，`general.repo_url = https://huggingface.co/unsloth`） |
| 我们怎么用 | 只读加载做推理；**不修改** GGUF 文件内容、不改名、不二次打包权重；桌面版随 `models\qwen4-35b-a3b\` 原样分发 |
| 许可全文 | `LICENSES/Apache-2.0.txt`（原样，11544 B） |
| 模型声明 | `LICENSES/Qwen4-35B-A3B-NOTICE.txt` |

**Apache 2.0 义务对照（§4）：**

| 条款 | 要求 | ScoreH 的做法 |
|---|---|---|
| §4(a) | 向接收方提供许可证副本 | `LICENSES/Apache-2.0.txt` 随源码包 / 桌面版分发，`NOTICE` 指向它 |
| §4(b) | 修改过的文件带显著修改说明 | 我们没有修改模型文件（原样使用）；ScoreH 自研的推理实现不基于 Qwen 源码 |
| §4(c) | 保留原版权、专利、商标、署名声明 | `NOTICE` / `THIRD_PARTY_NOTICES.md` / `LICENSES/Qwen4-35B-A3B-NOTICE.txt` 保留 Qwen 版权与出处 |
| §4(d) | 若源有 NOTICE，须附可读副本与归属 | 本地 GGUF 发行未附 NOTICE 文件；我们仍提供 `NOTICE` 作为归属声明 |
| §6 | 不授予商标许可 | 明确声明：ScoreH 与 Qwen / Alibaba Cloud / Unsloth 无关联、未获背书；模型名仅作事实性说明 |
| §7 | 无担保 / 免责 | `LICENSE` 第 5、6 条；`NOTICE` 与模型声明中重复声明 |

**商标与不关联声明**：ScoreH 是独立的推理引擎，与 Qwen、Alibaba Cloud、Unsloth **没有关联、合作、
赞助或背书关系**。"Qwen"、"Qwen4"、"Qwen4-35B-A3B" 是其各自权利人的名称/商标，此处仅用于如实
说明 ScoreH 所兼容/使用的模型；不得把 Qwen 名称或标志用作 ScoreH 自身品牌（Apache-2.0 §6 不授予
商标权）。对外宣传建议措辞："for Qwen4-35B-A3B" / "兼容 Qwen4-35B-A3B"，而非暗示官方出品。

**同族模型的许可差异（重要）**：Qwen4 系列里 **Qwen4-35B-A3B 是 Apache 2.0**；但同族其它模型
（如 Flash-Next 等）可能使用 **Qwen Community License 1.0**——该许可带门槛与限制：月活 >1 亿或
月收入 >2000 万美元的商业产品须显著展示模型名；若经营 "Model as a Service" 或 "AI Work
Assistant" 业务，商用前需另行向 Qwen 取得许可。**换模型前必须核对该模型仓库的 LICENSE 与 GGUF
`general.license` 字段**，不要默认"同族 = 同许可"。本发行物默认只含 Apache-2.0 的 Qwen4-35B-A3B。

## 2. 随桌面版分发的第三方运行时与库

源码包不含以下二进制；桌面便携版 `SHdesktop\` 自带（`python\` + `app\`）。各自保留版权与许可：

| 组件 | 版本 | 许可 | 版权 / 出处 | 许可文本 |
|---|---|---|---|---|
| CPython | 3.12 | PSF License Agreement | Python Software Foundation | `LICENSES/Python-3.12-PSF-LICENSE.txt` |
| numpy | 2.3.2 | BSD-3-Clause | Copyright (c) 2005-2025, NumPy Developers | `LICENSES/numpy-2.3.2-LICENSE.txt`（含其捆绑库的声明） |
| regex | 2026.7.19 | Apache-2.0（部分源自 Secret Labs AB / CNRI 许可的 re 模块） | Matthew Barnett 等 | `LICENSES/regex-2026.7.19-LICENSE.txt` |
| cffi | 2.0.0 | MIT | Copyright (c) 2012-… Armin Rigo 及贡献者 | `LICENSES/cffi-2.0.0-LICENSE.txt` |
| pycparser | 3.0 | BSD-3-Clause | Copyright (c) 2008-2022, Eli Bendersky | `LICENSES/pycparser-3.0-LICENSE.txt` |
| clr_loader | 0.3.1 | MIT | Copyright (c) 2019-2026 Benedikt Reinartz | `LICENSES/clr_loader-0.3.1-LICENSE.txt` |
| pythonnet | 3.2.1 | MIT | Copyright (c) 2006-2021 the contributors of the Python.NET project | `LICENSES/pythonnet-3.2.1-LICENSE.txt` |
| pywebview | 6.2.1 | BSD-3-Clause | Copyright (c) 2014-2017, Roman Sirokov | `LICENSES/pywebview-6.2.1-LICENSE.txt` |
| proxy_tools | 0.1.0 | MIT（源自 Werkzeug 的 BSD 代码） | Copyright (c) 2013 Armin Ronacher；Jonathan Tushman 改编 | `LICENSES/proxy_tools-0.1.0-LICENSE.txt` |
| Tcl / Tk | 8.6（Python 自带 `tcl\`） | Tcl/Tk license（BSD 风格） | Regents of the University of California、Sun、Scriptics、ActiveState、Apple 等 | `LICENSES/tcl-tk-license.terms` |

平台组件（不随 ScoreH 打包，由系统提供，遵循各自许可）：
- **NVIDIA CUDA Runtime**：`scoreh\lib\scoreh.dll` 静态链接 cudart；© NVIDIA Corporation，
  受 NVIDIA CUDA Toolkit License Agreement / NVIDIA 驱动许可约束（运行需已装 NVIDIA 驱动）。
- **Microsoft .NET Framework 4.x**：`ScoreH.exe` 启动器用系统自带 `csc.exe` 编译，运行时由系统提供。
- **Microsoft Edge WebView2 Runtime**：桌面版 WebView 界面由系统 WebView2 提供。
- **Microsoft Visual C++ Runtime**：`python\vcruntime140*.dll`，Microsoft 可再分发组件。

> 上述依赖的完整许可文本已按原样置于 `LICENSES/`；如与上游最新版本有差异，以各上游仓库为准。
> 升级依赖版本时请同步更新本表与 `LICENSES/`。

## 3. 自研代码 / 参考与致谢

- ScoreH 自身代码、文档、界面与图标：Copyright (c) 2026 大连圣核科技有限公司（DALIAN SHENGHE TECHNOLOGY CO., LTD.），按 `LICENSE` 的免费非商业许可；商业用途需事先取得书面商业许可。
- 方法论文档与 `cankao/` 下的第三方参考资料：**不随 ScoreH 发行包分发**（源码包与桌面版均不含
  `cankao/`），各自许可证适用；ScoreH 发行物不包含其源码或二进制。
- 算法与数值细节的公开知识来源（致谢，非代码打包）：
  - ggml / llama.cpp（MIT，https://github.com/ggml-org/llama.cpp ）——量化块格式、mmvq 结构的公开实现细节；
  - 参考推理引擎的实现（MIT，https://github.com/Niko1221/Strata ）——其文档与少量数值规则（如 Q8_K / Q8_1
    取整规则）被参考/转写为 ScoreH 自研内核的规则；发行物中不包含其源码。
  - 上述项目均为独立第三方，与 ScoreH 无关联；其名称/链接仅作事实性致谢。
- 已引入的第三方源码：`scoreh/cuda/pgemm/` 的 prompt GEMM 内核（MIT，Copyright (c) 2026 Niko1221 and the Strata contributors；许可证全文 `LICENSES/MIT-pgemm.txt`）。仅作为可选的 dense prefill 加速组件（`SCOREH_PGEMM=1`）。
- 若未来引入任何第三方源码（而非仅参考算法），必须把其许可证全文加入 `LICENSES/` 并在本表登记。

## 4. 合规使用提示（非法律意见）

本文件是工程层面的合规整理，**不构成法律意见**。商业运行前建议由律师复核。要点见
`docs/LEGAL_COMPLIANCE.md`（含中国生成式 AI 内容标识、EU AI Act 透明度、商标、出口管制等清单）。
