# IntentBot

**基于 DistilBERT 的可靠任务型聊天机器人 | Reliable Intent-Based Chatbot**

![Python](https://img.shields.io/badge/Python-3.14.6-blue) ![PyTorch](https://img.shields.io/badge/Model-DistilBERT-orange) ![FastAPI](https://img.shields.io/badge/API-FastAPI-009688) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)

IntentBot 是一个非生成式英文任务型 Chatbot，使用 CLINC150 数据集微调 DistilBERT，识别 150 种用户意图，并通过置信度阈值拒绝不确定的请求。系统采用固定回复模板，而不是调用生成式大模型。此项目为 CUHK IERG4320/IEMS5726A Data Science in Practice 课程项目。

**95.24%** 已知意图测试准确率 · **95.23%** Macro-F1 · **90.30%** OOS Recall（未知意图正确拒绝率）

> 本项目是本地教学演示，不执行真实转账、预订或其他外部业务。模型可能高置信度误判。训练好的模型需单独下载；[私有模型仓库](https://huggingface.co/canaus821/IntentBot)。

![Chatbot 实际运行截图](docs/screenshots/01_Chatbot.jpg)

## 目录

- [核心功能](#features)
- [数据与预处理](#dataset)
- [模型结构与微调](#model)
- [实验结果](#results)
- [未知意图检测](#oos)
- [系统架构](#architecture)
- [项目结构](#structure)
- [环境安装](#installation)
- [模型下载](#download)
- [快速启动](#quickstart)
- [软件展示](#screenshots)
- [团队开发指南](#developer)
- [局限性与后续计划](#limitations)
- [参考资料与 AI 声明](#references)

<a id="features"></a>
## 1. Key Features｜核心功能

- 150 类英文意图识别；支持 DistilBERT 和 TF-IDF + Logistic Regression 切换。
- 显示 Top 3 意图、最大预测概率、拒绝阈值、处理状态和推理耗时。
- Maximum Class Probability 拒绝机制；固定英文回复及未实现服务提示。
- 三个 Streamlit 页面：Chatbot、Dataset Explorer、Model Evaluation。
- FastAPI 提供本地 HTTP 推理服务，不需要付费大模型 API。
- 已有项目记录显示 25 项 HTTP/异常检查与 6 项界面流程测试通过。

<a id="dataset"></a>
## 2. Dataset & Preprocessing｜数据与预处理

数据来自 [CLINC150 官方仓库](https://github.com/clinc/oos-eval)，原论文发表于 EMNLP 2019。每条样本包含文本和意图标签。

| Split | 已知意图 (ID) | 未知意图 (OOS) |
|---|---:|---:|
| Train | 15,000 | 100 |
| Validation | 3,000 | 100 |
| Test | 4,500 | 1,000 |
| Total | 22,500 | 1,200 |

![数据划分](docs/figures/01_split_sizes.png)

- 保留官方划分；分类器仅使用已知意图训练数据。OOS 验证集用于选择拒绝阈值。
- 标签映射只由训练标签拟合（0–149），OOS 使用 -1 作为数据标记，而不是模型类别。
- DistilBERT tokenizer 将文字转换为 Input IDs，Padding 与 Attention Mask 统一至 64 tokens；原始数据没有样本被截断。
- 缺失值、空文本和集合内重复文本-标签对均为零。发现 5 个跨集合重复文本，其中 4 个标签冲突；保留并记录。
- Tokenizer 原站连接失败时使用同模型镜像，已保存哈希和来源；未能与原站响应独立核对。

数据请按官方许可自行获取：[data_full.json](https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json)。从项目根目录运行 `python source_code/run_notebook.py` 可重跑第一阶段（须先安装其依赖；如官方站点不可达，参照原阶段说明配置 tokenizer）。不要在唯一的实验副本中重跑或覆盖已有输出。CLINC150 官方仓库采用 [CC BY 3.0](https://github.com/clinc/oos-eval/blob/master/LICENSE)；本仓库保留官方数据、处理后的数据及逐条实验结果，以便复现实验并让 Dataset Explorer 正常工作。数据及衍生文件均注明来源，详见 [第三方资料与许可](THIRD_PARTY_NOTICES.md)。原始 tokenizer 来自镜像，已记录哈希，未与官方站点独立核对。

<a id="model"></a>
## 3. Model Architecture & Fine-tuning｜模型结构与微调

### Baseline：TF-IDF + Logistic Regression

TF-IDF 把句子转换为词语权重特征，Logistic Regression 预测 150 个类别的概率。仅在训练集拟合向量器，比较 C=1 与 C=4 后按验证集 Macro-F1 选择 C=4。

### DistilBERT：全参数微调

使用 [distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased)，固定 revision `12040accade4e8a0f71eabdb258fecc2e7e948be`。预训练模型已经学习语言表示；在其上初始化 150 类分类头，再用 15,000 条标注样本更新全部参数（不是 LoRA）。

```mermaid
flowchart TD
    A[Text] --> B[Tokenizer: IDs and mask, length 64]
    B --> C[Embedding + 6 Transformer encoder layers]
    C --> D[First token representation: 768]
    D --> E[Linear 768 to 768 + ReLU + Dropout]
    E --> F[Linear 768 to 150 logits]
    F --> G[Softmax at inference]
```

结构依据保存的模型配置：6 层、12 个注意力头、隐藏维度 768、FFN 维度 3072、分类头 dropout 0.2、词表 30,522。流程图为根据真实配置整理的结构示意，不是模型运行截图。

| Hyperparameter | 实际设置 |
|---|---|
| Training device | Apple M5 / MPS |
| Epochs / batch size | 3 / 16 |
| Learning rate | 2e-5 |
| Optimizer / weight decay | AdamW / 0.01 |
| Loss / seed | CrossEntropyLoss / 42 |
| Max length / labels | 64 / 150 |

核心训练逻辑（从原训练脚本摘取并简化，变量由数据加载器提供）：

```python
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
for ids, mask, y in loader('train', True):
    optimizer.zero_grad(set_to_none=True)
    logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
    loss = loss_fn(logits, y.to(device))
    loss.backward()
    optimizer.step()
```

模型先做题（forward），再计算错误（loss），通过反向传播计算梯度，最后更新参数。每轮验证并以 Macro-F1 保存最佳 checkpoint；本次为第 3 轮。训练结束后重新加载最佳模型执行测试。实际代码见 `source_code/train_distilbert.py`。

<a id="results"></a>
## 4. Experimental Results｜实验结果

4,500 条已知意图官方测试集：

| Model | Accuracy | Macro Precision | Macro Recall | Macro-F1 |
|---|---:|---:|---:|---:|
| TF-IDF + LR | 90.62% | 91.07% | 90.62% | 90.56% |
| DistilBERT | **95.24%** | **95.51%** | **95.24%** | **95.23%** |

![性能对比](docs/figures/03_model_performance_comparison.png)

| Epoch | Train Loss | Validation Loss | Validation Macro-F1 |
|---|---:|---:|---:|
| 1 | 3.093339 | 1.074840 | 89.2960% |
| 2 | 0.566472 | 0.304835 | 95.0473% |
| 3 | 0.155717 | 0.206167 | 95.6326% |

![训练曲线](docs/figures/01_training_validation_loss.png)

基线参数搜索约 11.64 秒；DistilBERT 训练、验证及 checkpoint 保存约 389 秒。二者训练操作与设备不完全相同，不直接比较训练速度。相同 Apple M5 CPU、四线程、batch 16、4500 条样本、三次测量中位数：基线 0.061832 秒，DistilBERT 19.523625 秒（含预处理与预测，不含磁盘加载）。这是批量吞吐量，不是单次聊天延迟。

![CPU 批量推理](docs/figures/04_cpu_inference_comparison.png)

![局部混淆矩阵](docs/figures/distilbert_confusion_matrix_local.png)

易混淆的意图包括 todo_list / todo_list_update、calendar / calendar_update 等。排除两条与训练集重复的测试文本后，DistilBERT 准确率从 95.2444% 变为 95.2646%，约 +0.0201 个百分点；官方结果仍为主结果。

<a id="oos"></a>
## 5. Out-of-Scope Detection｜未知意图检测

150 分类器总会选一个已知类别。取最大预测概率作为置信度：DistilBERT 使用 softmax，基线使用 predict_proba。置信度低于模型专属阈值则拒绝，等于阈值则接受。OOS 是后处理，不是第 151 类。

仅用 3000 条 ID 验证数据与 100 条 OOS 验证数据，在 0–1 间以 0.001 步长搜索，最大化 binary balanced accuracy = (ID acceptance + OOS recall)/2；并列取最小阈值。固定阈值后测试，不用测试集调参。

| Model | Threshold | OOS Precision | OOS Recall | OOS F1 | AUROC | ID False Rejection |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.269 | 57.43% | 85.40% | 68.68% | 0.9206 | 14.07% |
| DistilBERT | 0.844 | 64.18% | 90.30% | 75.03% | 0.9554 | 11.20% |

![阈值分析](docs/figures/distilbert_threshold_analysis.png)

DistilBERT 正确拒绝 903/1000 条 OOS，仍错误接受 97 条；拒绝 504/4500 条已知请求。被接受的已知请求准确率为 98.72%，仅适用于接受子集，并非全流量准确率。阈值不能保证正确性，置信度未校准。

<a id="architecture"></a>
## 6. System Architecture｜系统架构

![实际系统架构图](docs/System_Architecture.png)

浏览器 → Streamlit → HTTP `/chat` → FastAPI → 缓存 ModelStore → 模型概率 → 固定阈值 → 英文回复模板。两模型启动时加载一次，CPU 四线程推理。聊天记录只在 UI session 中保存，模型每次独立处理文本。

| Endpoint | Function |
|---|---|
| GET /health | 服务与模型状态 |
| GET /models | 模型可用性和阈值 |
| POST /predict | 意图推理 |
| POST /chat | 同样的无状态推理及回复 |

<a id="structure"></a>
## 7. Project Structure｜项目结构

以下为本仓库主要路径；四个 Notebook、前后端、数据与实验结果均已包含，训练后的模型权重除外。

```text
IntentBot/
├── README.md
├── .gitignore
├── download_models.py
├── docs/                      # 架构图、实验图、真实截图
├── STAGE1_RESULTS.md ... STAGE4_RESULTS.md
├── source_code/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_distilbert.ipynb
│   ├── 04_evaluation.ipynb
│   ├── train_baseline.py
│   ├── train_distilbert.py
│   ├── stage2_common.py
│   ├── benchmark_stage2.py
│   ├── data/                  # 官方数据与处理产物
│   ├── statistics/
│   ├── figures/
│   ├── stage2_results/
│   └── stage3_results/oos_thresholds.json
├── application/
│   ├── app.py                 # Streamlit 前端
│   ├── main.py                # FastAPI 后端
│   ├── inference.py           # 模型加载、推理与拒绝
│   ├── client.py              # HTTP 客户端
│   ├── responses.json         # 回复模板
│   ├── requirements.txt
│   └── test_application.py
└── local_models/              # 本地模型，不提交 Git
```

<a id="installation"></a>
## 8. Installation｜环境安装

本仓库保留原实验环境依赖及锁定版本。若目标平台无法安装这些版本，请先记录原因，不要随意替换 scikit-learn 版本或重训模型来解决序列化问题。

原项目实际测试环境：macOS arm64 / Apple M5 / Python 3.14.6；PyTorch 2.15.0、Transformers 5.27.1、scikit-learn 1.10.0、joblib 1.6.0（来自项目保存的环境记录）。优先使用原项目 requirements 文件；尤其基线序列化版本必须匹配。Windows 尚未实机验证。CPU 为默认部署方式，训练脚本支持 CUDA/MPS/CPU 选择。

在 GitHub 仓库创建后，把下列 URL 替换为真实地址：

```bash
git clone https://github.com/canaus-lumi/IntentBot-CUHK.git IntentBot
cd IntentBot
```

macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r application/requirements.txt
```

Windows PowerShell（无需激活虚拟环境）：

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r application/requirements.txt
```

<a id="download"></a>
## 9. Model Download｜模型下载

已上传 [两个正式模型](https://huggingface.co/canaus821/IntentBot/tree/476a07cb076398331b1dbdfa1706cc2560f5b325)。需要具备该私有仓库的读取权限。请在虚拟环境中执行以下命令。

```bash
python -m pip install huggingface_hub
hf auth login
python download_models.py
```

脚本下载至临时目录，检查必需文件后复制到 `local_models/`；拒绝覆盖已有目录。没有仓库访问权限时，队友也可以从项目所有者安全获取模型文件，手动恢复如下结构：

```text
local_models/
  baseline/
    classifier.joblib
    tfidf.joblib
    label2id.json
    id2label.json
  distilbert/
    model.safetensors
    config.json
    tokenizer.json
    tokenizer_config.json
    label2id.json
    id2label.json
```

只加载可信 joblib 文件（反序列化可执行代码）。确认数据及模型许可、课程公开规则后再公开模型。应用还依赖 `source_code/stage3_results/oos_thresholds.json` 与仓库内已有的 explorer 数据、统计和图表。

<a id="quickstart"></a>
## 10. Quick Start｜快速启动

在完整项目根目录、两个终端中分别运行。macOS 使用已激活环境的 `python`；Windows 可将其换为 `.venv\Scripts\python.exe`。

```bash
python -m uvicorn application.main:app --host 127.0.0.1 --port 8000
```

```bash
python -m streamlit run application/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false --theme.base light --theme.primaryColor '#15345c'
```

- UI: http://127.0.0.1:8501
- API docs: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

通过 Swagger `/chat` 测试 `{"text":"Hello, how are you?","model":"distilbert"}`。若 503，检查模型目录与阈值文件；若前端连接失败，确认后端已启动及端口设置。若 baseline 加载失败，检查 scikit-learn 版本。只绑定本机；没有认证，不建议直接公开端口。

<a id="screenshots"></a>
## 11. Screenshots｜软件展示

### Dataset Explorer

![数据浏览页面](docs/screenshots/02_Dataset_Explorer.jpg)

### Model Evaluation

![模型评估页面](docs/screenshots/03_Model_Evaluation.jpg)

<a id="developer"></a>
## 12. Developer Guide｜团队开发与交接

建议阅读顺序：四个 STAGE 总结 → 预处理 Notebook → `train_baseline.py` 和 `train_distilbert.py` → `04_evaluation.ipynb` → `application/inference.py` → `main.py` → `client.py` → `app.py` / `responses.json`。

- 修改界面：`application/app.py`；修改固定英文回复：`application/responses.json`，保持真实意图标签与明确的未实现提示。
- 模型切换：使用网页选择器；不要把两个模型阈值互换或在测试集重调。
- 启动前后端后执行 `python application/test_application.py`。原项目记录 25 项接口与 6 项 UI 测试通过；本次仓库整理没有重新运行模型或应用。
- 如需重训，另建实验副本，先看各阶段 requirements 与 `source_code/COLAB_STAGE2.md`；原训练脚本拒绝覆盖已有完成结果。不要覆盖原始模型与指标。
- 分工建议：一人负责数据与实验解释，一人负责独立部署、界面及异常测试；共同检查报告与演示，记录真实贡献。

协作示例（在完整项目完成安全检查并有仓库权限后）：

```bash
git switch -c feature/response-templates
# 修改并检查指定文件
git add application/responses.json
git diff --cached
git commit -m "Improve response templates"
git push -u origin feature/response-templates
```

在 GitHub 创建 Pull Request 供队友 review；避免强制推送。课程评分前建议 Private 仓库。公开前审查隐私与许可，不提交带学号的报告、VeriGuide、权重、密钥及未经授权的数据。

<a id="limitations"></a>
## 13. Limitations & Future Work｜局限性与后续计划

- 单数据集、单随机种子、仅三轮训练；没有置信区间或重复试验。
- OOS 验证仅 100 条，阈值可能无法迁移到不同领域或语言；高置信度错误与标签冲突仍存在。
- 英文单轮分类，长输入可能被截断至 64 tokens；没有多轮理解、数据库或真实外部操作。
- DistilBERT CPU 批量推理成本较高；系统是本地演示，不是生产服务。
- RAG、Tool Calling、多轮对话、Agent 编排与概率校准是未来可选方向，当前未实现。

<a id="references"></a>
## 14. References｜参考资料

- Larson et al., *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction*, 2019. https://aclanthology.org/D19-1131/ · [Dataset](https://github.com/clinc/oos-eval)
- Devlin et al., *BERT*, 2019. https://arxiv.org/abs/1810.04805
- Sanh et al., *DistilBERT*, 2019. https://arxiv.org/abs/1910.01108
- [PyTorch](https://pytorch.org/) · [Transformers](https://huggingface.co/docs/transformers/) · [scikit-learn](https://scikit-learn.org/) · [FastAPI](https://fastapi.tiangolo.com/) · [Streamlit](https://docs.streamlit.io/)

## 15. AI Usage Acknowledgement｜AI 使用声明

ChatGPT 用于选题、实验设计建议、解释与文档整理；Codex 用于辅助项目代码开发、调试与实验流程执行。指标来源为项目保存的实际训练与测试记录，而非生成式示例。组员应在课程提交前根据真实使用范围核对并补充声明。

第三方资料许可与归属见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。本项目代码的对外授权由组员另行决定；尚未选定项目许可证。
