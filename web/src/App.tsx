import { useEffect, useState } from 'react'
import {
  askQuestion,
  chatWithTools,
  clearDocuments,
  ingestDocument,
  listDocuments,
  type ChatResult,
  type DocumentItem,
  type Source,
} from './api'

type NoticeKind = 'success' | 'info'

export default function App() {
  const [document, setDocument] = useState('')
  const [documentLabel, setDocumentLabel] = useState('尚未导入文档')
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [backendReady, setBackendReady] = useState(false)
  const [question, setQuestion] = useState('')
  const [answer, setAnswer] = useState('')
  const [sources, setSources] = useState<Source[]>([])
  const [mode, setMode] = useState('等待提问')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [noticeKind, setNoticeKind] = useState<NoticeKind>('success')

  const [chatQuestion, setChatQuestion] = useState('')
  const [chatResult, setChatResult] = useState<ChatResult | null>(null)
  const [chatBusy, setChatBusy] = useState(false)

  const totalChunks = documents.reduce((sum, item) => sum + item.chunks, 0)

  function showNotice(text: string, kind: NoticeKind = 'success') {
    setNotice(text)
    setNoticeKind(kind)
    setError('')
  }

  async function refreshDocuments() {
    try {
      setDocuments(await listDocuments())
      setBackendReady(true)
    } catch (err) {
      setBackendReady(false)
      setError(err instanceof Error ? err.message : '获取文档列表失败')
    }
  }

  useEffect(() => {
    void refreshDocuments()
  }, [])

  async function handleIngest() {
    const text = document.trim()
    if (!text || busy) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const result = await ingestDocument(text, 'web-doc.md')
      setDocumentLabel(`已导入：${result.chunks} 块（${result.source}）`)
      setAnswer('')
      setSources([])
      setMode('等待提问')
      await refreshDocuments()
      showNotice(`文档已导入，共切分 ${result.chunks} 块`)
    } catch (err) {
      setError(err instanceof Error ? err.message : '导入失败')
    } finally {
      setBusy(false)
    }
  }

  async function handleAsk() {
    const q = question.trim()
    if (!q || busy || documents.length === 0) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const result = await askQuestion(q, 3)
      setAnswer(result.answer)
      setSources(result.sources)
      setMode(result.mode)
      showNotice('已根据文档生成回答', 'info')
    } catch (err) {
      setError(err instanceof Error ? err.message : '提问失败')
    } finally {
      setBusy(false)
    }
  }

  async function handleChat() {
    const q = chatQuestion.trim()
    if (!q || chatBusy) return
    setChatBusy(true)
    setError('')
    setNotice('')
    try {
      setChatResult(await chatWithTools(q))
      showNotice('工具调用流程已完成', 'info')
    } catch (err) {
      setError(err instanceof Error ? err.message : '工具调用问答失败')
    } finally {
      setChatBusy(false)
    }
  }

  async function handleClearDocuments() {
    if (busy) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      await clearDocuments()
      setDocuments([])
      setDocument('')
      setDocumentLabel('尚未导入文档')
      setQuestion('')
      setAnswer('')
      setSources([])
      setMode('等待提问')
      setChatResult(null)
      await refreshDocuments()
      showNotice('知识库已清空')
    } catch (err) {
      setError(err instanceof Error ? err.message : '清空文档失败')
    } finally {
      setBusy(false)
    }
  }

  function handleReset() {
    setDocument('')
    setDocumentLabel('尚未导入文档')
    setQuestion('')
    setAnswer('')
    setSources([])
    setMode('等待提问')
    setChatResult(null)
    setError('')
    setNotice('')
  }

  return (
    <main className="page">
      <header className="hero">
        <div>
          <span className="eyebrow">DOCUMENT QUESTION ANSWERING</span>
          <h1>DocQA</h1>
          <p>把技术文档变成可检索、可引用、可追问的知识库。</p>
        </div>
        <div className="status-panel">
          <span className={`status-dot ${backendReady ? 'online' : 'offline'}`} />
          <div>
            <strong>{backendReady ? '服务运行中' : '后端未连接'}</strong>
            <small>
              {documents.length} 份文档 · {totalChunks} 个片段
            </small>
          </div>
        </div>
      </header>

      {notice && <div className={`notice ${noticeKind}`}>{notice}</div>}
      {error && <div className="notice error">{error}</div>}

      <section className="card">
        <div className="section-head">
          <span className="section-index">1</span>
          <div>
            <h2>导入文档</h2>
            <p>粘贴一段技术文档，系统会切分、向量化并写入知识库。</p>
          </div>
        </div>
        <textarea
          value={document}
          onChange={(event) => setDocument(event.target.value)}
          placeholder="在这里粘贴 Markdown、接口说明或项目文档..."
          rows={7}
        />
        <div className="row">
          <button onClick={handleIngest} disabled={busy || !document.trim()}>
            {busy ? '处理中...' : '导入文档'}
          </button>
          <span className="hint">{documentLabel}</span>
        </div>
      </section>

      <section className="card">
        <div className="section-head">
          <span className="section-index">2</span>
          <div>
            <h2>RAG 问答</h2>
            <p>基于文档片段生成回答，并展示引用来源。</p>
          </div>
        </div>
        <input
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="例如：哪个数据库存向量？"
          disabled={documents.length === 0}
        />
        <div className="row">
          <button
            onClick={handleAsk}
            disabled={busy || !question.trim() || documents.length === 0}
          >
            {busy ? '处理中...' : '提问'}
          </button>
          <button className="secondary" onClick={handleReset} disabled={busy}>
            重置输入
          </button>
          <span className="hint">
            {documents.length === 0 ? '请先导入文档' : `回答模式：${mode}`}
          </span>
        </div>
      </section>

      <section className="card">
        <div className="section-head">
          <span className="section-index">3</span>
          <div>
            <h2>Function Calling</h2>
            <p>让模型决定是否调用工具，并观察工具调用与结果回填。</p>
          </div>
        </div>
        <input
          value={chatQuestion}
          onChange={(event) => setChatQuestion(event.target.value)}
          placeholder="试试问：有哪些文档？"
        />
        <div className="row">
          <button onClick={handleChat} disabled={chatBusy || !chatQuestion.trim()}>
            {chatBusy ? '调用中...' : '工具调用问答'}
          </button>
        </div>
        {chatResult && (
          <div className="tool-steps">
            <div className="tool-step">
              <span className="step-label">01 · 工具调用</span>
              <div className="step-value">
                {chatResult.tool_calls.length > 0
                  ? chatResult.tool_calls.join(', ')
                  : '模型未选择工具'}
              </div>
            </div>
            <div className="tool-step">
              <span className="step-label">02 · 工具返回</span>
              <pre>
                {chatResult.tool_results.length > 0
                  ? chatResult.tool_results.join('\n')
                  : '无'}
              </pre>
            </div>
            <div className="tool-step">
              <span className="step-label">03 · 最终回答</span>
              <p className="answer">{chatResult.answer}</p>
            </div>
          </div>
        )}
      </section>

      <section className="card">
        <div className="section-head compact">
          <div>
            <h2>知识库状态</h2>
            <p>当前已导入的文档与切块数量。</p>
          </div>
          <span className="count-badge">{documents.length} 份</span>
        </div>
        {documents.length > 0 ? (
          <ul className="sources">
            {documents.map((item, index) => (
              <li key={`${item.source}-${index}`}>
                <strong>{item.source}</strong>
                <span className="score">{item.chunks} 块</span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="empty">暂无文档，先导入一段内容再提问。</p>
        )}
        <div className="row">
          <button
            className="secondary"
            onClick={handleClearDocuments}
            disabled={busy || documents.length === 0}
          >
            清空知识库
          </button>
        </div>
      </section>

      <section className="card result-card">
        <div className="section-head compact">
          <div>
            <h2>回答</h2>
            <p>来自 RAG 问答的最新结果。</p>
          </div>
          {answer && <span className="mode-badge">{mode}</span>}
        </div>
        {answer ? <p className="answer">{answer}</p> : <p className="empty">还没有回答</p>}
      </section>

      {sources.length > 0 && (
        <section className="card">
          <div className="section-head compact">
            <div>
              <h2>引用来源</h2>
              <p>回答所依据的文档片段。</p>
            </div>
            <span className="count-badge">Top {sources.length}</span>
          </div>
          <ul className="sources">
            {sources.map((item, index) => (
              <li key={`${item.source}-${item.chunk_index}-${index}`}>
                <strong>[{index + 1}]</strong>
                <span className="score">
                  {item.source} · score {item.score.toFixed(2)}
                </span>
                <p>{item.text}</p>
              </li>
            ))}
          </ul>
        </section>
      )}
    </main>
  )
}
