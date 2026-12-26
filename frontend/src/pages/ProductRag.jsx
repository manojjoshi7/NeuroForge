import { useEffect, useRef, useState } from 'react'
import '../styles/product-assistant.css';
import { API_BASE_URL } from "../config/api";

const EXAMPLES = [
  'show me products less than 5000',
  'laptops between 50000 and 70000',
  'cheapest mobile in stock',
  'compare iPhone 15 and Google Pixel 8a',
  'what categories do you have?',
]
async function api(path, options) {
    
  const res  = await fetch(path, options)
  const data = await res.json().catch(() => null)
  if (!res.ok || !data) throw new Error(data?.detail || 'Cannot reach the backend. Is it running on port 8000?')
  return data
}
function Products({ items }) {
  return (
    <div className="table">
      <table>
        <thead>
          <tr><th>Product</th><th>Category</th><th>Price</th><th>Stock</th></tr>
        </thead>
        <tbody>
          {items.map((p, i) => (
            <tr key={i}>
              <td><strong>{p.product}</strong><small>{p.description}</small></td>
              <td>{p.category}</td>
              <td className="price">₹{p.price.toLocaleString('en-IN')}</td>
              <td className={p.in_stock ? 'yes' : 'no'}>{p.in_stock ? 'In stock' : 'Out of stock'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function ProductRag() {
    
  const [messages, setMessages] = useState([])
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState('Connecting…')
  const end = useRef(null)

  //const showInfo = (i) => setStatus(`Trained on ${i.products} products, ${i.categories.length} categories`)
  
   const showInfo = (i) => { 
       setStatus(`Trained on ${i.products} products, ${i.categories.length} categories`)
   }

  
  useEffect(() => { 
    api(`${API_BASE_URL}/api/product-rag-info`).then(showInfo).catch((e) => setStatus(e.message)) }, [])
  
  // इस code में [messages] का मतलब है कि जब भी messages की value change होगी, तब useEffect() दोबारा execute होगा।
  
  useEffect(() => { end.current?.scrollIntoView({ behavior: 'smooth' }) }, [messages])

  async function ask(question) {
    if (!question.trim() || busy) return
    setBusy(true)

    setText('')
    
      // messages की पुरानी list में एक नया message add करना, बिना पुराने messages को delete किए।
     // ...m JavaScript में Spread Operator कहलाता है।
    // इसका काम किसी Array या Object के elements/properties को expand (फैलाना) करना है।
    setMessages((m) => [...m, { from: 'you', answer: question }])
    try {
      const data = await api(`${API_BASE_URL}/api/product-rag-ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question }), // JSON.stringify() का काम किसी JavaScript Object या Array को JSON String में convert करना होता है।
      })
      setMessages((m) => [...m, { from: 'bot', ...data }])
    } catch (e) {
      setMessages((m) => [...m, { from: 'bot', answer: e.message }])
    }
    setBusy(false)
  }

  async function upload(event) {
    const file = event.target.files[0]
    if (!file) return
    const form = new FormData()
    form.append('file', file)
    setStatus('Training…')
    try {
      showInfo(await api(`${API_BASE_URL}/api/product-rag-train`, { method: 'POST', body: form }))
      setMessages([])
    } catch (e) {
      setStatus(e.message)
    }
    event.target.value = ''
  }

  return (
    <main>
      <header>
        <div>
          <h1>Product Assistant</h1>
          <p>{status}</p>
        </div>
        <label className="upload">
          Train new CSV
          <input type="file" accept=".csv" onChange={upload} />
        </label>
      </header>

      <section className="chat">
        {messages.length === 0 && (
          <div className="examples">
            <p>Ask anything about the products, for example:</p>
            {EXAMPLES.map((q) => <button key={q} onClick={() => ask(q)}>{q}</button>)}
          </div>
        )}
        {messages.map((m, i) => (
          <div key={i} className={`msg ${m.from}`}>
            <p>{m.answer}</p>
            {m.products?.length > 0 && <Products items={m.products} />}
          </div>
        ))}
        <div ref={end} />
      </section>

      <form onSubmit={(e) => { e.preventDefault(); ask(text) }}>
        <input value={text} onChange={(e) => setText(e.target.value)} maxLength={300}
          placeholder="e.g. headphones under 10000" aria-label="Your question" />
        <button disabled={busy || !text.trim()}>{busy ? 'Searching…' : 'Ask'}</button>
      </form>
    </main>
  )


}