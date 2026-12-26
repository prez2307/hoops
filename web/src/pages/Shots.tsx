import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import type { Game, Replay, StatPlay } from '../api'
import { replayPath, useApi } from '../api'
import { useFilm } from '../clock'
import { colour, floor, halfView, HEIGHT, hoops, INK, project, ORANGE, shotArc, WIDTH } from '../court'
import { feet, half, of, percent, type Dot } from '../stats'
import { clock, say, shirts, upper } from '../words'
import { Film } from './Replay'
import { toCheck, useStats } from './Stats'

const BEFORE_S = 4
const AFTER_S = 2.5

/** The video around one play, with what happened under it. It starts by itself when a play was picked. */
export function Clip({ game, play, picked = true }: { game: Game; play: StatPlay; picked?: boolean }) {
  const { data: replay } = useApi<Replay>(play.possession_id === null ? null : replayPath(game.id, { id: play.possession_id, quick: false }))
  const film = useFilm(Math.max(0, play.t - BEFORE_S), play.t + AFTER_S, () => film.pause())
  useEffect(() => {
    film.seek(picked ? Math.max(0, play.t - BEFORE_S) : play.t)
    if (picked) film.play()
  }, []) // eslint-disable-line react-hooks/exhaustive-deps
  const dot = play.type === 'shot' && play.x !== null && play.y !== null ? half(play) : null
  return (
    <div>
      <Film film={film} game={game} play={replay} follow={play.track} tag={null} />
      <div className="bar">
        <button onClick={() => { film.setRate(1); if (film.playing && film.rate === 1) film.pause(); else film.play() }}>{film.playing && film.rate === 1 ? 'Pause' : 'Play'}</button>
        <button onClick={() => { film.setRate(0.25); if (film.playing && film.rate !== 1) film.pause(); else film.play() }}>{film.playing && film.rate !== 1 ? 'Pause' : 'Slow'}</button>
        <span className="num" style={{ marginLeft: 'auto' }}>{clock(film.t)}</span>
      </div>
      <h2 className="after">{say(play, replay?.players ?? [])}</h2>
      <p className="soft">
        {upper(shirts(play.side))}{dot && play.value !== 1 && `, from ${feet(dot)} feet`}{play.assist && `, passed by #${play.assist}`}
      </p>
      {play.possession_id !== null && <a className="btn main after" href={`#/replay/${game.id}/${play.possession_id}`}>Watch the replay</a>}
    </div>
  )
}

/** Shots on one half of the court. Drag it to turn it, unless it is flat. */
export function HalfCourt({ shots, chosen, onPick, flat = false }: { shots: Dot[]; chosen: number | null; onPick: (id: number) => void; flat?: boolean }) {
  const [turn, setTurn] = useState({ yaw: 0, tilt: 0 })
  const drag = useRef<{ x: number; y: number; yaw: number; tilt: number } | null>(null)
  const view = useMemo(() => halfView(flat, turn), [flat, turn])
  const still = useMemo(() => ({ lines: floor(view, true), hoop: hoops(view)[0]! }), [view])
  const move = (e: PointerEvent) => {
    const from = drag.current
    if (from) setTurn({ yaw: from.yaw - (e.clientX - from.x) * 0.006, tilt: from.tilt + (e.clientY - from.y) * 0.004 })
  }
  const keys = (e: KeyboardEvent) => {
    const by = { ArrowLeft: [0.1, 0], ArrowRight: [-0.1, 0], ArrowUp: [0, -0.06], ArrowDown: [0, 0.06] }[e.key]
    if (!by || flat) return
    e.preventDefault()
    setTurn((now) => ({ yaw: now.yaw + by[0]!, tilt: now.tilt + by[1]! }))
  }
  return (
    <svg
      className={flat ? 'half' : 'half turns'} viewBox={`130 0 ${WIDTH - 260} ${HEIGHT}`} role="group" tabIndex={flat ? undefined : 0}
      aria-label={flat ? 'Shots on the court' : 'Shots on the court. Drag it or use the arrow keys to turn it.'} onKeyDown={keys}
      onPointerDown={(e) => {
        if (flat || (e.target as Element).closest('[role=button]')) return
        drag.current = { x: e.clientX, y: e.clientY, ...turn }
        e.currentTarget.setPointerCapture(e.pointerId)
      }}
      onPointerMove={move} onPointerUp={() => (drag.current = null)} onPointerCancel={() => (drag.current = null)}
    >
      {still.lines.map((l, i) => <path key={i} d={l.d} fill={l.filled ? '#f1f3f6' : 'none'} stroke="#b9c0ca" strokeWidth="1.5" strokeLinejoin="round" />)}
      {!flat && shots.map((s) => (
        <path key={s.id} d={shotArc(view, s.x, s.y)} fill="none" stroke={colour(s.side)} strokeWidth={s.id === chosen ? 4 : 1.8} opacity={s.id === chosen ? 1 : 0.4} strokeDasharray={s.made ? undefined : '7 6'} />
      ))}
      {still.hoop.drop && <path d={still.hoop.drop} stroke={INK} strokeWidth="2.5" />}
      <path d={still.hoop.board} fill="none" stroke={INK} strokeWidth="2.5" />
      <path d={still.hoop.rim} fill="none" stroke={ORANGE} strokeWidth="3" />
      {shots.map((s) => {
        const [x, y] = project(view, s.x, s.y)
        return (
          <g
            key={s.id} role="button" tabIndex={0} aria-label={s.label} aria-pressed={s.id === chosen} transform={`translate(${x.toFixed(1)} ${y.toFixed(1)})`}
            onClick={() => onPick(s.id)} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onPick(s.id) } }}
          >
            {s.id === chosen && <circle r="12" fill="none" stroke={INK} strokeWidth="3" />}
            <circle className="ring" r="16" />
            <circle r="7.5" fill={s.made ? colour(s.side) : '#fff'} stroke={colour(s.side)} strokeWidth="3" />
          </g>
        )
      })}
    </svg>
  )
}

const KINDS = [
  ['All shots', () => true],
  ['Makes', (p: StatPlay) => p.result === 'make'],
  ['Misses', (p: StatPlay) => p.result === 'miss'],
  ['Threes', (p: StatPlay) => p.value === 3],
] as const

export function Shots({ game }: { game: Game }) {
  const { data, error } = useStats(game)
  const [flat, setFlat] = useState(false)
  const [who, setWho] = useState('all') // a team, as "away", or a player, as "away-13"
  const [kind, setKind] = useState(0)
  const [chosen, setChosen] = useState<number | null>(null)
  if (!data) return <p className="soft">{error ?? 'Loading'}</p>
  const all = data.plays.filter((p) => p.type === 'shot' && p.value !== 1)
  if (all.length === 0) {
    return (
      <>
        <h1>Shots</h1>
        <p className="soft">{game.state === 'ready' ? 'No shots were found that count in the stats.' : 'Shots show up here as the video is worked through.'}</p>
        {toCheck(game, data.to_check)}
      </>
    )
  }
  const by = (id: string) => all.filter((p) => id === 'all' || id === p.side || id === `${p.side}-${p.number}`)
  const theirs = by(who)
  const shown = theirs.filter(KINDS[kind]![1])
  const placed = shown.filter((p) => p.x !== null && p.y !== null)
  const play = shown.find((p) => p.id === chosen) ?? shown[0]
  const made = theirs.filter((p) => p.result === 'make')
  const threes = theirs.filter((p) => p.value === 3)
  const threesMade = made.filter((p) => p.value === 3).length
  const last = Math.max(...data.plays.map((p) => p.t))
  const first = Math.min(...data.plays.map((p) => p.t))
  const people = data.teams.flatMap((t) => [
    { id: t.side as string, label: upper(shirts(t.side)), team: true },
    ...t.players.filter((p) => p.number !== null && p.fg_tried > 0).map((p) => ({ id: `${t.side}-${p.number}`, label: `#${p.number}`, team: false })),
  ])
  return (
    <>
      <div className="shots">
        <div>
          <div className="tools">
            <div className="seg">
              <button aria-pressed={flat} onClick={() => setFlat(true)}>2D</button>
              <button aria-pressed={!flat} onClick={() => setFlat(false)}>3D</button>
            </div>
            <span className="soft" style={{ marginRight: 'auto' }}>Filled is a make, open is a miss{!flat && '. The arcs only join each spot to the rim'}</span>
          </div>
          <HalfCourt key={String(flat)} shots={placed.map(half)} chosen={play?.id ?? null} onPick={setChosen} flat={flat} />
          {shown.length > placed.length && <p className="soft">{shown.length - placed.length} of {shown.length} shots aren't on the court because we don't know the exact place. They are on the line below.</p>}
        </div>
        {play ? <Clip key={play.id} game={game} play={play} picked={chosen === play.id} /> : <p className="soft">No shots like that.</p>}
        <div className="who" role="group" aria-label="Whose shots">
          {[{ id: 'all', label: 'Everyone', team: true }, ...people].map(({ id, label, team }) => (
            <button key={id} className={team ? 'team' : undefined} aria-pressed={who === id} onClick={() => { setWho(id); setChosen(null) }}>
              {label}<span className="num">{by(id).length}</span>
            </button>
          ))}
        </div>
      </div>
      <div className="line">
        {shown.map((p) => (
          <button
            key={p.id} aria-label={`${clock(p.t)}. ${say(p, [])}`} title={`${clock(p.t)}. ${say(p, [])}`} aria-pressed={p.id === play?.id} onClick={() => setChosen(p.id)}
            style={{ left: `${last > first ? (100 * (p.t - first)) / (last - first) : 0}%`, borderColor: colour(p.side), background: p.result === 'make' ? colour(p.side) : '#fff' }}
          />
        ))}
      </div>
      <div className="ends num soft"><span>{clock(first)}</span><span>{clock(last)}</span></div>
      <div className="foot">
        <div className="filters">
          {KINDS.map(([name, is], i) => <button key={name} aria-pressed={kind === i} onClick={() => { setKind(i); setChosen(null) }}>{name} {theirs.filter(is).length}</button>)}
        </div>
        <dl>
          {[
            [made.reduce((n, p) => n + p.value!, 0), 'Points from the floor'],
            [of(made.length, theirs.length), 'Field goals'],
            [of(threesMade, threes.length), 'Threes'],
            [percent(made.length + 0.5 * threesMade, theirs.length), 'Effective FG'],
          ].map(([value, name]) => <div key={name}><dt>{name}</dt><dd className="num">{value}</dd></div>)}
        </dl>
      </div>
      {toCheck(game, data.to_check)}
    </>
  )
}
