import { useState } from 'react'

type Analysis = {
  genre: string
  confidence: number
  similar: Similar[]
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

  async function analyze() {
    if (!file) return
    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const body = new FormData()
      body.append('file', file)
      const res = await fetch('/api/analyze', { method: 'POST', body })
      if (!res.ok) {
        const data = await res.json().catch(() => ({}))
        throw new Error(data.detail ?? `Request failed (${res.status})`)
      }
      setResult(await res.json())
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Something went wrong')
    } finally {
      setLoading(false)
    }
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

        {result && result.similar.length > 0 && (
          <section className="space-y-3 rounded-lg border border-slate-700 p-6">
            <h2 className="text-sm uppercase tracking-wide text-slate-400">Similar tracks</h2>
            <ul className="divide-y divide-slate-700">
              {result.similar.map((track) => (
                <li key={track.track_id} className="flex items-center justify-between py-3">
                  <div>
                    <p className="font-medium">{track.title}</p>
                    <p className="text-sm capitalize text-slate-400">{track.genre}</p>
                  </div>
                  <span className="text-sm text-slate-300">
                    {(track.similarity * 100).toFixed(1)}%
                  </span>
                </li>
              ))}
            </ul>
          </section>
        )}
      </div>
    </main>
  )
}
