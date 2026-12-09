# DocQA · 基于 RAG 的技术文档问答助手

一个从零手写核心链路的 LLM 应用学习项目：粘贴技术文档 → 语义向量化 → ChromaDB 持久化 → 检索 Top-K → 拼结构化 Prompt → DeepSeek 生成回答 → 展示引用来源。

同时实现了 Function Calling 最小示例：模型可调用 `list_documents` 工具查询已导入文档。

## 技术栈

- 前端：React 18 + TypeScript + Vite
- 后端：FastAPI + Pydantic
- 向量库：ChromaDB `PersistentClient`
- LLM：DeepSeek Chat Completions
- Embedding：硅基流动 `BAAI/bge-m3`
- 测试：pytest；检索评测：`eval_rag.py`

Embedding 和 LLM 供应商解耦：`rag.py` 中的 `embed_texts()` 是唯一替换点。有 `SILICONFLOW_API_KEY` 时走语义向量；没有 Key 时回退到本地哈希向量，方便离线开发。

## 功能

- 前端粘贴文档并导入；
- 查看已导入文档列表、清空文档；
- RAG 提问，展示回答和引用来源；
- Function Calling 问答，展示工具调用、工具返回和最终回答；
- 资料不足时按 Prompt 约束拒答；
- 向量数据持久化到本地 `chroma_data/`；
- 9 条检索评测样例，对比哈希基线与语义向量效果。

## 本地运行

### 后端

```powershell
cd c:/Users/pc/Desktop/docQA
& "C:/Users/pc/.workbuddy/binaries/python/versions/3.14.3/python.exe" -m pip install -r requirements.txt
$env:DEEPSEEK_API_KEY="你的 DeepSeek Key"
$env:SILICONFLOW_API_KEY="你的硅基流动 Key"
& "C:/Users/pc/.workbuddy/binaries/python/versions/3.14.3/python.exe" -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

不配置 Key 也能启动：LLM 走 Mock，Embedding 走本地哈希。

### 前端

```powershell
$env:PATH = "C:\Users\pc\.workbuddy\binaries\node\versions\20.18.0.installing.11928.__extract_temp__\node-v20.18.0-win-x64;$env:PATH"
cd c:/Users/pc/Desktop/docQA/web
npm install
npm run dev
```

打开 `http://127.0.0.1:5173/`。

如果你的终端已经是 Node 20 + npm 10，可省略第一行 PATH 设置。

## 主要接口

- `POST /ingest`：导入文档，入参 `text`、`source`；
- `POST /ask`：RAG 问答，返回回答、引用来源、Prompt 和模式；
- `GET /documents`：查看已导入文档；
- `DELETE /documents`：清空文档；
- `POST /chat`：Function Calling 问答，返回工具调用、工具返回和最终回答。

Swagger 地址：`http://127.0.0.1:8000/docs`

## 测试与评测

```powershell
& "C:/Users/pc/.workbuddy/binaries/python/versions/3.14.3/python.exe" -m pytest -q
& "C:/Users/pc/.workbuddy/binaries/python/versions/3.14.3/python.exe" eval_rag.py
```

当前结果：

- `pytest`：7 passed；
- 检索评测：本地哈希基线 `8/9`，bge-m3 语义向量 `9/9`。

## 文件说明

- `rag.py`：切分、Embedding 切换、ChromaDB、检索、Prompt、DeepSeek 调用；
- `agent.py`：Function Calling 的工具定义与两轮调用；
- `api.py`：FastAPI 接口层；
- `main.py`：命令行演示脚本；
- `eval_rag.py`：最小检索评测；
- `test_rag.py` / `test_agent.py`：测试；
- `web/`：React 前端。

## 部署

项目提供 `Dockerfile` 和 `render.yaml`，可用 Render Blueprint 部署为一个 Docker Web 服务。

镜像构建分为两段：

1. Node 阶段构建 React 前端；
2. Python 阶段运行 FastAPI，并托管 `web/dist` 静态文件。

线上需要配置环境变量：

```text
DEEPSEEK_API_KEY=你的 DeepSeek Key
SILICONFLOW_API_KEY=你的硅基流动 Key
PORT=8000
```

`render.yaml` 中的 Key 使用 `sync: false`，实际值在 Render 控制台填写，不写入代码或仓库。健康检查路径为 `/health`。

Render 免费层没有持久磁盘，服务重启后 `chroma_data/` 中的文档会被清空；需要长期保存数据时，应挂载持久磁盘或改用外部向量库。

## 当前边界

- 只支持粘贴纯文本，暂不支持 PDF / Word 上传解析；
- 没有登录、多用户、权限系统；
- Render 免费层重启后向量数据会清空；
- 没有生产级日志、监控、限流和评测平台；
- 免费层 API 有额度或限速限制。

## 总结

> DocQA 是一个基于 RAG 的技术文档问答系统。文档切块后通过硅基流动 bge-m3 转成语义向量并存入 ChromaDB；提问时执行 Top-K 检索，拼成带引用约束的 Prompt 后调用 DeepSeek 生成回答。Embedding 与 LLM 供应商解耦，替换 Embedding 仅需调整 `embed_texts()`。项目内置 9 条检索评测样例，本地哈希基线为 8/9，语义向量为 9/9；同时提供 Function Calling 示例，模型可调用 `list_documents` 查询知识库状态。
