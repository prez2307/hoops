import { useEffect, useRef, useState, type FormEvent } from 'react'
import { addLink, putAwayLink, sendGame, useApi, type Game, type Link } from '../api'
import { didNotWork, gameName, plays, readySoFar, stepName, waitingFor } from '../words'

type Upload = { id: number; name: string; size: number; received: number; stalled: boolean; error?: string }

/** Kept by the app, not the page, so an upload goes on while the coach watches something else. */
export function useUploads(onAdded: () => void) {
  const [uploads, setUploads] = useState<Upload[]>([])
  const ids = useRef(0)
  const add = (files: Iterable<File>) => {
    for (const file of files) {
      const id = ++ids.current
      const change = (more: Partial<Upload>) =>
        setUploads((all) => all.map((u) => (u.id === id ? { ...u, ...more } : u)))
      setUploads((all) => [...all, { id, name: file.name, size: file.size, received: 0, stalled: false }])
      sendGame(file, (received, stalled) => change({ received, stalled })).then(
        () => {
          setUploads((all) => all.filter((u) => u.id !== id))
          onAdded()
        },
        (problem: Error) => change({ error: problem.message }),
      )
    }
  }
  const busy = uploads.some((u) => !u.error)
  useEffect(() => {
    if (!busy) return
    const warn = (e: BeforeUnloadEvent) => e.preventDefault()
    addEventListener('beforeunload', warn)
    return () => removeEventListener('beforeunload', warn)
  }, [busy])
  const [over, setOver] = useState(false)
  const latest = useRef(add)
  latest.current = add
  useEffect(() => {
    // Every page takes a dropped file: otherwise the browser would open the video and leave the app.
    const drag = (e: DragEvent) => {
      e.preventDefault()
      setOver(e.type === 'dragover')
      const files = e.type === 'drop' ? [...(e.dataTransfer?.files ?? [])] : []
      if (!files.length) return
      latest.current(files)
      location.hash = '#/games'
    }
    const names = ['dragover', 'dragleave', 'drop'] as const
    for (const name of names) addEventListener(name, drag)
    return () => names.forEach((name) => removeEventListener(name, drag))
  }, [])
  return { uploads, add, over, remove: (id: number) => setUploads((all) => all.filter((u) => u.id !== id)) }
}

function status(game: Game): string {
  if (game.state === 'waiting') return 'Added. Work on it starts by itself'
  if (game.state === 'ready') return `Ready, ${game.possessions === 1 ? '1 possession' : `${game.possessions} possessions`}`
  const now = game.steps.findLast((s) => s.done + s.failed < s.total)
  const part = now && now.total > 1 ? `, part ${now.done + now.failed + 1} of ${now.total}` : ''
  return `${now ? stepName(now.step) + part : 'Working on it'}. ${readySoFar(game)}`
}

/** A box for the link, and the downloads under way. The app fetches the file, so the page can be closed. */
function Links({ onAdded }: { onAdded: () => void }) {
  const [url, setUrl] = useState('')
  const [problem, setProblem] = useState('')
  const { data = [], reload } = useApi<Link[]>('/api/links', (all) => all.some((l) => !l.error))
  const busy = data.filter((l) => !l.error).length
  const before = useRef(busy)
  useEffect(() => {
    if (busy < before.current) onAdded()
    before.current = busy
  }, [busy]) // eslint-disable-line react-hooks/exhaustive-deps
  const add = (e: FormEvent) => {
    e.preventDefault()
    setProblem('')
    addLink(url).then(
      () => {
        setUrl('')
        reload()
      },
      (p: Error) => setProblem(p instanceof TypeError ? "The app isn't answering. Is it still running?" : p.message),
    )
  }
  return (
    <>
      <form className="paste" onSubmit={add}>
        <label htmlFor="link">Paste the download link from Hudl</label>
        <input id="link" type="url" required placeholder="https://" value={url} onChange={(e) => setUrl(e.target.value)} />
        <button className="btn main">Add game</button>
      </form>
      {problem && <p className="unsure" role="alert">{problem}</p>}
      <details className="how">
        <summary>Where do I find the link?</summary>
        <ol>
          <li>In Hudl, open Library and choose the game. You need to be a coach or an administrator there.</li>
          <li>Choose the three dots, then Download.</li>
          <li>Hudl emails you a link. Copy it and paste it above.</li>
        </ol>
        <p>A link to any other video file works too.</p>
      </details>
      {data.length > 0 && (
        <ul className="list">
          {data.map((l) => (
            <li key={l.id}>
              <div>
                <h2>{l.name}</h2>
                <p className={l.error ? 'unsure' : 'soft'} role={l.error ? 'alert' : undefined}>
                  {l.error ?? (l.size ? `Getting the video, ${Math.floor((100 * l.received) / l.size)}%` : `Getting the video, ${Math.round(l.received / 1e6)} MB so far`)}
                </p>
              </div>
              <div className="acts">{l.error && <button className="btn" onClick={() => putAwayLink(l.id).then(reload)}>Remove</button>}</div>
              {!l.error && <progress max={l.size ?? undefined} value={l.size ? l.received : undefined} aria-label={`Getting ${l.name}`} />}
            </li>
          ))}
        </ul>
      )}
    </>
  )
}

export function Games({ games, error, uploads, onAdded }: { games?: Game[]; error?: string; uploads: ReturnType<typeof useUploads>; onAdded: () => void }) {
  const { add, over } = uploads
  return (
    <>
      <h1>Games</h1>
      <p className="soft">Add a game. The replay, shots and stats are made by themselves.</p>
      <Links onAdded={onAdded} />
      <label className={over ? 'drop over' : 'drop'}>
        <input
          type="file"
          accept="video/*,.mkv,.mts,.ts,.avi"
          multiple
          onChange={(e) => {
            add([...(e.target.files ?? [])])
            e.target.value = ''
          }}
        />
        <b>Or drop a game video here</b>
        <span className="soft">or click to choose one</span>
      </label>
      {error && <p className="unsure" role="alert">{error}</p>}
      <ul className="list">
        {uploads.uploads.map((u) => (
          <li key={`upload ${u.id}`}>
            <div>
              <h2>{u.name}</h2>
              <p className={u.error || u.stalled ? 'unsure' : 'soft'} role={u.error ? 'alert' : undefined}>
                {u.error ??
                  (u.stalled
                    ? "The app isn't answering. Trying again"
                    : `Adding, ${Math.floor((100 * u.received) / u.size)}%. If this is interrupted, drop the same file again to carry on`)}
              </p>
            </div>
            <div className="acts">
              {u.error && <button className="btn" onClick={() => uploads.remove(u.id)}>Remove</button>}
            </div>
            {!u.error && <progress max={u.size} value={u.received} aria-label={`Adding ${u.name}`} />}
          </li>
        ))}
        {games?.map((game) => {
          const skipped = game.steps.reduce((n, s) => n + s.failed, 0)
          return (
            <li key={game.id}>
              <div>
                <h2>{gameName(game)}</h2>
                <p className="soft">{status(game)}</p>
                {game.reason && <p className="unsure">{waitingFor(game.reason)}</p>}
                {game.failed.length > 0 && <p className="unsure">{didNotWork(game.failed)}</p>}
                {game.failed.length === 0 && skipped > 0 && (
                  <p className="unsure">{skipped === 1 ? "1 part didn't work and was" : `${skipped} parts didn't work and were`} skipped</p>
                )}
              </div>
              <div className="acts">
                {game.to_check > 0 && <a className="link" href={`#/review/${game.id}`}>Check {plays(game.to_check)}</a>}
                {game.possessions > 0 && <a className="btn" href={`#/stats/${game.id}`}>See the stats</a>}
                {game.possessions + game.quick > 0 && <a className="btn main" href={`#/replay/${game.id}`}>Watch the replay</a>}
              </div>
              {game.steps.length > 0 && game.state !== 'ready' && (
                <details>
                  <summary>Show each step</summary>
                  <ul className="jobs">
                    {game.steps.map((s) => (
                      <li key={s.step}>
                        {stepName(s.step)}
                        <span className="num soft">{s.done + s.failed >= s.total ? 'Done' : `${s.done + s.failed} of ${s.total}`}</span>
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </li>
          )
        })}
      </ul>
      {games?.length === 0 && uploads.uploads.length === 0 && <p className="soft">No games yet.</p>}
    </>
  )
}
