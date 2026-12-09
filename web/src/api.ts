export type Source = {
  text: string
  score: number
  source: string
  chunk_index: number
}

export type IngestResult = {
  chunks: number
  source: string
}

export type DocumentItem = {
  source: string
  chunks: number
}

export type ClearResult = {
  deleted: boolean
}

export type AskResult = {
  question: string
  answer: string
  mode: string
  sources: Source[]
  prompt: string
}

export type ChatResult = {
  answer: string
  tool_calls: string[]
  tool_results: string[]
}

const API_BASE = import.meta.env.VITE_API_BASE ?? '/api'

async function request<T>(
  path: string,
  method: 'GET' | 'POST' | 'DELETE',
  body?: unknown,
): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    method,
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })

  if (!response.ok) {
    const detail = await response.text()
    throw new Error(`请求失败 ${response.status}: ${detail}`)
  }

  return response.json() as Promise<T>
}

export function ingestDocument(text: string, source: string) {
  return request<IngestResult>('/ingest', 'POST', { text, source })
}

export function askQuestion(question: string, top_k = 3) {
  return request<AskResult>('/ask', 'POST', { question, top_k })
}

export function listDocuments() {
  return request<DocumentItem[]>('/documents', 'GET')
}

export function clearDocuments() {
  return request<ClearResult>('/documents', 'DELETE')
}

export function chatWithTools(question: string) {
  return request<ChatResult>('/chat', 'POST', { question })
}
