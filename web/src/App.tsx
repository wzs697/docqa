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

export default function App() {
  const [document, setDocument] = useState('')
  const [documentLabel, setDocumentLabel] = useState('尚未导入文档')
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [question, setQuestion] = useState('')
  const [answer, setAnswer] = useState('')
  const [sources, setSources] = useState<Source[]>([])
  const [mode, setMode] = useState('等待提问')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const [chatQuestion, setChatQuestion] = useState('')
  const [chatResult, setChatResult] = useState<ChatResult | null>(null)
  const [chatBusy, setChatBusy] = useState(false)

  async function refreshDocuments() {
    try {
      setDocuments(await listDocuments())
    } catch (err) {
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
    try {
      const result = await ingestDocument(text, 'web-doc.md')
      setDocumentLabel(`已导入：${result.chunks} 块（${result.source}）`)
      setAnswer('')
      setSources([])
      setMode('等待提问')
      await refreshDocuments()
    } catch (err) {
      setError(err instanceof Error ? err.message : '导入失败')
    } finally {
      setBusy(false)
    }
  }

  async function handleAsk() {
    const q = question.trim()
    if (!q || busy) return
    setBusy(true)
    setError('')
    try {
      const result = await askQuestion(q, 3)
      setAnswer(result.answer)
      setSources(result.sources)
      setMode(result.mode)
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
    try {
      setChatResult(await chatWithTools(q))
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
  }

  return (
    <main className="page">
      <header>
        <h1>DocQA</h1>
        <p>基于 RAG 的技术文档问答助手 · 已连接后端</p>
      </header>

      <section className="card">
        <h2>1. 导入文档</h2>
        <textarea
          value={document}
          onChange={(event) => setDocument(event.target.value)}
          placeholder="在这里粘贴技术文档内容..."
          rows={7}
        />
        <div className="row">
          <button onClick={handleIngest} disabled={busy}>
            {busy ? '处理中...' : '导入文档'}
          </button>
          <span className="hint">{documentLabel}</span>
        </div>
      </section>

      <section className="card">
        <h2>2. RAG 提问</h2>
        <input
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="输入你想问的问题"
        />
        <div className="row">
          <button onClick={handleAsk} disabled={busy}>
            {busy ? '处理中...' : '提问'}
          </button>
          <button className="secondary" onClick={handleReset} disabled={busy}>
            重置输入
          </button>
          <span className="hint">模式：{mode}</span>
        </div>
      </section>

      <section className="card">
        <h2>3. Function Calling 问答</h2>
        <p className="hint">试试问：“有哪些文档？”模型会调用 list_documents 工具。</p>
        <input
          value={chatQuestion}
          onChange={(event) => setChatQuestion(event.target.value)}
          placeholder="输入一个需要查工具的问题"
        />
        <div className="row">
          <button onClick={handleChat} disabled={chatBusy}>
            {chatBusy ? '调用中...' : '工具调用问答'}
          </button>
        </div>
        {chatResult && (
          <div className="tool-box">
            <p>
              <strong>工具调用：</strong>
              {chatResult.tool_calls.length > 0
                ? chatResult.tool_calls.join(', ')
                : '无'}
            </p>
            <p>
              <strong>工具返回：</strong>
            </p>
            <pre>
              {chatResult.tool_results.length > 0
                ? chatResult.tool_results.join('\n')
                : '无'}
            </pre>
            <p>
              <strong>最终回答：</strong>
            </p>
            <p className="answer">{chatResult.answer}</p>
          </div>
        )}
      </section>

      {error && <p className="error">{error}</p>}

      <section className="card">
        <h2>已导入文档</h2>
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
          <p className="empty">暂无文档</p>
        )}
        <div className="row">
          <button
            className="secondary"
            onClick={handleClearDocuments}
            disabled={busy || documents.length === 0}
          >
            清空文档
          </button>
        </div>
      </section>

      <section className="card">
        <h2>回答</h2>
        {answer ? <p className="answer">{answer}</p> : <p className="empty">还没有回答</p>}
      </section>

      {sources.length > 0 && (
        <section className="card">
          <h2>引用来源</h2>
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
