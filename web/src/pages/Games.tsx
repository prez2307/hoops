import { useEffect, useRef, useState } from 'react'
import { sendGame, type Game } from '../api'
import { didNotWork, gameName, plays, stepName, waitingFor } from '../words'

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
  const ready = game.possessions === 1 ? '1 possession' : `${game.possessions} possessions`
  if (game.state === 'ready') return `Ready, ${ready}`
  const now = game.steps.findLast((s) => s.done + s.failed < s.total)
  const part = now && now.total > 1 ? `, part ${now.done + now.failed + 1} of ${now.total}` : ''
  return `${now ? stepName(now.step) + part : 'Working on it'}. ${ready} ready to watch so far`
}

export function Games({ games, error, uploads }: { games?: Game[]; error?: string; uploads: ReturnType<typeof useUploads> }) {
  const { add, over } = uploads
  return (
    <>
      <h1>Games</h1>
      <p className="soft">Add a game video. That's all you need to do: the replays are made by themselves.</p>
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
        <b>Drop a game video here</b>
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
                {game.possessions > 0 && <a className="btn main" href={`#/replay/${game.id}`}>Watch the replay</a>}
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
