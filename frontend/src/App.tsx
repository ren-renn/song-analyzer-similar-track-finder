import { useState } from 'react'

type Analysis = {
  genre: string
  confidence: number
}

type Similar = {
  track_id: number
  title: string
  genre: string
  similarity: number
}

export default function App() {
  const [file, setFile] = useState<File | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<Analysis | null>(null)
  const [trackId, setTrackId] = useState<number | null>(null)
  const [similar, setSimilar] = useState<Similar[]>([])

  async function analyze() {
    if (!file) return
    setLoading(true)
    setError(null)
    setSimilar([])

    try {
      const body = new FormData()
      body.append('file', file)
      const res = await fetch('/api/analyze', { method: 'POST', body })
      if (!res.ok) {
        const data = await res.json().catch(() => ({}))
        throw new Error(data.detail ?? `Request failed (${res.status})`)
      }
      setResult(await res.json())
      setTrackId(null)
    } catch (err) {
      setResult(null)
      setError(err instanceof Error ? err.message : 'Something went wrong')
    } finally {
      setLoading(false)
    }
  }

  async function loadSimilar(id: number) {
    const res = await fetch(`/api/similar/${id}?k=5`)
    const data = await res.json()
    setSimilar(data.results ?? [])
  }

  return (
    <main className="min-h-screen bg-slate-900 text-slate-100 px-4 py-10">
      <div className="mx-auto max-w-xl space-y-8">
        <header>
          <h1 className="text-3xl font-semibold">Song Analyzer</h1>
          <p className="mt-2 text-slate-400">
            Upload a WAV clip to predict its genre and find similar tracks.
          </p>
        </header>

        <section className="space-y-4 rounded-lg border border-slate-700 p-6">
          <input
            type="file"
            accept=".wav,audio/wav"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="block w-full text-sm text-slate-300 file:mr-4 file:rounded file:border-0 file:bg-slate-700 file:px-4 file:py-2 file:text-slate-100 hover:file:bg-slate-600"
          />
          <button
            onClick={analyze}
            disabled={!file || loading}
            className="w-full rounded bg-indigo-500 px-4 py-2 font-medium hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {loading ? 'Analyzing...' : 'Analyze'}
          </button>
          {error && <p className="text-red-400">{error}</p>}
        </section>

        {result && (
          <section className="space-y-3 rounded-lg border border-slate-700 p-6">
            <h2 className="text-sm uppercase tracking-wide text-slate-400">Predicted genre</h2>
            <p className="text-2xl font-semibold capitalize">{result.genre}</p>
            <div className="h-2 w-full rounded bg-slate-700">
              <div
                className="h-2 rounded bg-indigo-500"
                style={{ width: `${(result.confidence * 100).toFixed(1)}%` }}
              />
            </div>
            <p className="text-sm text-slate-400">
              Confidence {(result.confidence * 100).toFixed(1)}%
            </p>
          </section>
        )}
      </div>
    </main>
  )
}
