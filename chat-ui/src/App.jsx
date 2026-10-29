import { useState, useRef, useEffect } from 'react'
import ReactMarkdown from 'react-markdown'
import './App.css'

const API_BASE = ''

const EXAMPLES = [
  'What is the meaning of IE value 23 in ngap.radioNetwork?',
  'What are the mandatory IEs in INITIAL CONTEXT SETUP REQUEST?',
  'What is the ASN.1 definition of InitialContextSetupRequest?',
  'Provide the callflow of PDU Session Establishment',
  'List all NGAP radioNetwork cause values',
]

const TOOL_META = {
  search_specs: { label: 'Spec Search', color: '#8b5cf6' },
  lookup_table: { label: 'Table Lookup', color: '#10b981' },
  lookup_asn1: { label: 'ASN.1', color: '#e8b87a' },
  get_procedure: { label: 'Procedure', color: '#ec4899' },
  get_spec_diff: { label: 'Diff', color: '#6366f1' },
}

function App() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [toolsUsed, setToolsUsed] = useState([])
  const messagesEndRef = useRef(null)
  const inputRef = useRef(null)

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  useEffect(() => {
    inputRef.current?.focus()
  }, [])

  const sendMessage = async (text) => {
    const question = text || input
    if (!question.trim() || loading) return

    const userMsg = { role: 'user', content: question }
    const newMessages = [...messages, userMsg]
    setMessages(newMessages)
    setInput('')
    setLoading(true)
    setToolsUsed([])

    try {
      const history = []
      for (let i = 0; i < newMessages.length - 1; i += 2) {
        if (i + 1 < newMessages.length) {
          history.push([newMessages[i].content, newMessages[i + 1].content])
        }
      }

      const res = await fetch(`${API_BASE}/agent/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question,
          history: history.slice(-5),
          use_hyde: true,
        }),
      })

      const data = await res.json()

      if (data.error) {
        setMessages([...newMessages, { role: 'assistant', content: `Error: ${data.error}` }])
      } else {
        setMessages([...newMessages, {
          role: 'assistant',
          content: data.answer || 'No response.',
          tools: data.tools_used || [],
          sources: data.sources || [],
        }])
        setToolsUsed(data.tools_used || [])
      }
    } catch (err) {
      setMessages([...newMessages, { role: 'assistant', content: `Connection error: ${err.message}` }])
    } finally {
      setLoading(false)
      inputRef.current?.focus()
    }
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  const isEmpty = messages.length === 0

  return (
    <div className="app">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <div className="logo">
            <div className="logo-icon">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 2L2 7l10 5 10-5-10-5z"/>
                <path d="M2 17l10 5 10-5"/>
                <path d="M2 12l10 5 10-5"/>
              </svg>
            </div>
            <span className="logo-text">3GPP Expert</span>
          </div>
        </div>

        <button className="new-chat-btn" onClick={() => { setMessages([]); setToolsUsed([]) }}>
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/>
          </svg>
          New chat
        </button>

        {toolsUsed.length > 0 && (
          <div className="tools-section">
            <div className="tools-label">Tools used</div>
            {toolsUsed.map((t, i) => {
              const meta = TOOL_META[t] || { label: t, color: '#888' }
              return (
                <div key={i} className="tool-chip" style={{
                  background: meta.color + '18',
                  borderColor: meta.color + '40',
                  color: meta.color,
                }}>
                  <div className="tool-dot" style={{ background: meta.color }} />
                  {meta.label}
                </div>
              )
            })}
          </div>
        )}

        <div className="sidebar-footer">
          <div className="sidebar-footer-text">Powered by OpenAI + ChromaDB</div>
        </div>
      </aside>

      {/* Main */}
      <main className="main">
        <div className="messages-area">
          {isEmpty ? (
            <div className="welcome">
              <div className="welcome-icon">
                <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M12 2L2 7l10 5 10-5-10-5z"/>
                  <path d="M2 17l10 5 10-5"/>
                  <path d="M2 12l10 5 10-5"/>
                </svg>
              </div>
              <h1 className="welcome-title">What can I help with?</h1>
              <p className="welcome-sub">Ask about 3GPP specifications, IEs, cause values, procedures, ASN.1...</p>
              <div className="examples">
                {EXAMPLES.map((ex, i) => (
                  <button key={i} className="example-btn" onClick={() => sendMessage(ex)}>
                    {ex}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="messages">
              {messages.map((msg, i) => (
                <div key={i} className={`message ${msg.role}`}>
                  {msg.role === 'assistant' && (
                    <div className="avatar">
                      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                        <path d="M12 2L2 7l10 5 10-5-10-5z"/>
                        <path d="M2 17l10 5 10-5"/>
                        <path d="M2 12l10 5 10-5"/>
                      </svg>
                    </div>
                  )}
                  <div className="message-body">
                    {msg.role === 'assistant' && msg.tools && msg.tools.length > 0 && (
                      <div className="message-tools">
                        {msg.tools.map((t, j) => {
                          const meta = TOOL_META[t] || { label: t, color: '#888' }
                          return (
                            <span key={j} className="msg-tool-chip" style={{
                              background: meta.color + '18',
                              borderColor: meta.color + '40',
                              color: meta.color,
                            }}>
                              {meta.label}
                            </span>
                          )
                        })}
                      </div>
                    )}
                    <div className="message-content">
                      <ReactMarkdown>{msg.content}</ReactMarkdown>
                    </div>
                    {msg.sources && msg.sources.length > 0 && msg.sources.some(s => s.chunks && s.chunks.length > 0) && (
                      <details className="chunks-dropdown">
                        <summary className="chunks-summary">
                          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                            <polyline points="14 2 14 8 20 8"/>
                            <line x1="16" y1="13" x2="8" y2="13"/>
                            <line x1="16" y1="17" x2="8" y2="17"/>
                          </svg>
                          Retrieved Sources ({msg.sources.reduce((n, s) => n + (s.chunks ? s.chunks.length : 0), 0)} chunks)
                        </summary>
                        <div className="chunks-list">
                          {msg.sources.map((source, si) =>
                            (source.chunks || []).map((chunk, ci) => {
                              const meta = TOOL_META[source.tool] || { label: source.tool, color: '#888' }
                              return (
                                <div key={`${si}-${ci}`} className="chunk-card">
                                  <div className="chunk-header">
                                    <span className="chunk-tool-badge" style={{
                                      background: meta.color + '18',
                                      borderColor: meta.color + '40',
                                      color: meta.color,
                                    }}>{meta.label}</span>
                                    {chunk.metadata && Object.keys(chunk.metadata).length > 0 && (
                                      <span className="chunk-meta">
                                        {[chunk.metadata.docID, chunk.metadata.section, chunk.metadata.protocol, chunk.metadata.source]
                                          .filter(Boolean).join(' | ')}
                                      </span>
                                    )}
                                  </div>
                                  <pre className="chunk-content">{chunk.content}</pre>
                                </div>
                              )
                            })
                          )}
                        </div>
                      </details>
                    )}
                  </div>
                </div>
              ))}

              {loading && (
                <div className="message assistant">
                  <div className="avatar">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                      <path d="M12 2L2 7l10 5 10-5-10-5z"/>
                      <path d="M2 17l10 5 10-5"/>
                      <path d="M2 12l10 5 10-5"/>
                    </svg>
                  </div>
                  <div className="message-body">
                    <div className="typing">
                      <span /><span /><span />
                    </div>
                  </div>
                </div>
              )}

              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        {/* Input */}
        <div className="input-area">
          <div className="input-container">
            <textarea
              ref={inputRef}
              className="chat-input"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Message 3GPP Expert..."
              rows={1}
              disabled={loading}
            />
            <button
              className="send-btn"
              onClick={() => sendMessage()}
              disabled={!input.trim() || loading}
            >
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/>
              </svg>
            </button>
          </div>
          <p className="disclaimer">3GPP Expert can make mistakes. Verify critical information against the specs.</p>
        </div>
      </main>
    </div>
  )
}

export default App
