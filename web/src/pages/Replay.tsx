import { memo, useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import { replayPath, useApi, videoUrl, type Game, type Possession, type Replay as Play } from '../api'
import { at, ballAt, playerAt, useFilm } from '../clock'
import {
  BLUE, GUESS, HEIGHT, INK, ORANGE, RED, WIDTH,
  attacksLeft, colour, flat, floor, holds, hoops, project, roleOf, routes, viewOf, type CameraName,
} from '../court'
import { clock, nameOf, quickNote, say, shirts, upper } from '../words'

const YELLOW = '#ffd23e'
const CAMERAS: [CameraName, string][] = [
  ['video', 'Same as video'], ['above', 'Above'], ['basket', 'Behind the basket'], ['sideline', 'Sideline'],
]

/** The followed player goes on top of the others. */
const last = <T,>(all: T[], on: (item: T) => boolean) => [...all].sort((a, b) => Number(on(a)) - Number(on(b)))

/** The game video, with each player's tag at their feet. */
export function Film({ film: { video, picture, t }, game, play, follow, tag }: {
  film: Pick<ReturnType<typeof useFilm>, 'video' | 'picture' | 't'>
  game: Game
  play?: Play
  follow: number | null
  tag: ((player: Play['players'][number]) => string) | null
}) {
  const [width, height] = play?.size ?? [WIDTH, HEIGHT]
  const unit = width / WIDTH // positions are in the original video's pixels, tags are not
  return (
    <div className="pane">
      <video ref={video} src={game.has_video ? videoUrl(game.id) : undefined} muted playsInline preload="auto" />
      <canvas ref={picture} role="img" aria-label="Game video" />
      <svg className="overlay" viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
        {tag && last(play?.players ?? [], (p) => p.track === follow).map((player) => {
          const spot = playerAt(player.path, t)
          if (!spot?.img) return null
          const on = follow === player.track
          const c = colour(player.side)
          const label = tag(player)
          const half = label.length > 2 ? 16 : 12
          return (
            <g key={player.track} data-tag={player.track} transform={`translate(${spot.img.join(' ')}) scale(${unit})`} opacity={spot.unsure ? GUESS : 1}>
              <ellipse rx="19" ry="7" fill="none" stroke={on ? YELLOW : c} strokeWidth={on ? 4 : 3} strokeDasharray={spot.unsure ? '4 4' : undefined} />
              <rect x={-half} y="7" width={2 * half} height="17" rx="4" fill={c} />
              <text className="num" y="20" textAnchor="middle" fontSize="13.5" fontWeight="700" fill="#fff">{label}</text>
            </g>
          )
        })}
      </svg>
      {!game.has_video && <div className="none"><p>The video is still being prepared.</p></div>}
    </div>
  )
}

function Diagram({ play, t, camera, follow, onFollow }: {
  play: Play
  t: number
  camera: CameraName
  follow: number | null
  onFollow: (track: number) => void
}) {
  const [turn, setTurn] = useState({ yaw: 0, tilt: 0 })
  const drag = useRef<{ x: number; y: number; yaw: number; tilt: number } | null>(null)
  const left = useMemo(() => attacksLeft(play), [play])
  const view = useMemo(() => viewOf(camera, left, turn), [camera, left, turn])
  const still = useMemo(() => ({ lines: floor(view), hoops: hoops(view) }), [view])

  const move = (e: PointerEvent) => {
    const from = drag.current
    if (from) setTurn({ yaw: from.yaw - (e.clientX - from.x) * 0.006, tilt: from.tilt + (e.clientY - from.y) * 0.004 })
  }
  const keys = (e: KeyboardEvent) => {
    const by = { ArrowLeft: [0.1, 0], ArrowRight: [-0.1, 0], ArrowUp: [0, -0.06], ArrowDown: [0, 0.06] }[e.key]
    if (!by) return
    e.preventDefault()
    setTurn((now) => ({ yaw: now.yaw + by[0]!, tilt: now.tilt + by[1]! }))
  }

  const marks = play.players
    .flatMap((player) => {
      const spot = playerAt(player.path, t)
      if (!spot) return []
      const [x, y, near] = project(view, spot.x, spot.y)
      return [{ player, x, y, near, unsure: spot.unsure, role: roleOf(player.side, play.offense), attacks: player.side === play.offense }]
    })
    .sort((a, b) => Number(a.attacks) - Number(b.attacks) || a.near - b.near)
  const ball = ballAt(play.ball, t)
  const holder = ball && marks.find((m) => m.player.track === ball.holder)
  const above = ball && project(view, ball.x, ball.y, ball.z ?? 0)
  const under = ball && project(view, ball.x, ball.y)

  return (
    <svg
      id="court" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="group" tabIndex={0}
      aria-label="Coach's diagram, in time with the video. Drag it or use the arrow keys to turn it."
      onKeyDown={keys}
      onPointerDown={(e) => {
        if ((e.target as Element).closest('[role=button]')) return
        drag.current = { x: e.clientX, y: e.clientY, ...turn }
        e.currentTarget.setPointerCapture(e.pointerId)
      }}
      onPointerMove={move}
      onPointerUp={() => (drag.current = null)}
      onPointerCancel={() => (drag.current = null)}
    >
      {still.lines.map((l, i) => (
        <path key={i} d={l.d} fill={l.filled ? '#f6f7f9' : 'none'} stroke="#aab2bf" strokeWidth="1.4" strokeLinejoin="round" />
      ))}
      {routes(view, play, t, follow).map((r, i) => (
        <path key={i} data-route={r.kind} d={r.d} fill="none" stroke={r.colour} strokeWidth={r.width} opacity={r.opacity} strokeDasharray={r.dash} strokeLinejoin="round" strokeLinecap={r.dash ? 'butt' : 'round'} />
      ))}
      {last(marks, (m) => m.player.track === follow).map(({ player, x, y, unsure, role, attacks }) => {
        const on = follow === player.track
        const c = colour(player.side)
        const number = player.number ?? '?'
        // An X's number goes on the side away from the nearest attacker.
        const nearest = attacks ? undefined : marks
          .filter((m) => m.attacks)
          .sort((a, b) => Math.hypot(a.x - x, a.y - y) - Math.hypot(b.x - x, b.y - y))[0]
        const flip = nearest !== undefined && nearest.x > x
        const select = () => onFollow(player.track)
        return (
          <g
            key={player.track} data-track={player.track} data-role={role} role="button" tabIndex={0} aria-pressed={on} opacity={unsure ? GUESS : 1}
            aria-label={`Follow ${nameOf(play.players, player.track, player.side)}, ${role === 'unknown' ? 'not sure if on offense' : role}, ${shirts(player.side)}${unsure ? ', position is a guess' : ''}`}
            onClick={select}
            onKeyDown={(e) => {
              if (e.key !== 'Enter' && e.key !== ' ') return
              e.preventDefault()
              select()
            }}
          >
            <circle className="ring" cx={x} cy={y} r="23" />
            <circle cx={x} cy={y} r={on ? 20 : 17} fill={on ? YELLOW : '#fff'} opacity={on ? 1 : role === 'defense' ? 0 : 0.9} />
            {attacks ? (
              <>
                <circle cx={x} cy={y} r="14" fill={c} />
                <text className="num" x={x} y={y + 5} textAnchor="middle" fontSize="14.5" fontWeight="700" fill="#fff">{number}</text>
              </>
            ) : role === 'unknown' ? (
              <>
                <circle cx={x} cy={y} r="13" fill="#fff" stroke={c} strokeWidth="2" strokeDasharray="4 3" />
                <text className="num" x={x} y={y + 5} textAnchor="middle" fontSize="14.5" fontWeight="700" fill={c}>{number}</text>
              </>
            ) : (
              <>
                <path d={`M${x - 9} ${y - 9}l18 18M${x + 9} ${y - 9}l-18 18`} stroke={c} strokeWidth="4" strokeLinecap="round" />
                <text className="num" x={flip ? x - 13 : x + 13} y={y - 7} textAnchor={flip ? 'end' : 'start'} fontSize="14.5" fontWeight="700" fill={c} stroke="#fff" strokeWidth="3" paintOrder="stroke">{number}</text>
              </>
            )}
          </g>
        )
      })}
      {still.hoops.map((h, i) => (
        <g key={i} fill="none">
          <path d={h.board} fill={h.drop ? '#ffffffa0' : 'none'} stroke="#5b6475" strokeWidth={h.drop ? 1.6 : 2.5} />
          {h.drop && <path d={h.drop} stroke="#aab2bf" strokeDasharray="2 4" />}
          <path d={h.rim} stroke={ORANGE} strokeWidth="2.5" />
        </g>
      ))}
      {ball && above && under && (holder ? (
        <circle data-ball="held" cx={holder.x - 14} cy={holder.y + 12} r="7" fill="#ec7a24" stroke="#fff" strokeWidth="2" opacity={ball.unsure ? 0.5 : 1} />
      ) : (
        <g data-ball={ball.z === null ? 'floor' : 'air'} opacity={ball.unsure ? 0.5 : 1}>
          {ball.z !== null && !flat(view) && <path d={`M${under[0]} ${under[1]}L${above[0]} ${above[1]}`} stroke={ORANGE} strokeDasharray="2 4" />}
          <circle cx={above[0]} cy={above[1]} r="8" fill={ball.z === null ? '#fff' : '#ec7a24'} stroke={ball.z === null ? ORANGE : '#fff'} strokeWidth="2" strokeDasharray={ball.z === null ? '4 3' : undefined} />
        </g>
      ))}
    </svg>
  )
}

const Key = memo(function Key({ offense }: { offense: Play['offense'] }) {
  const known = roleOf('home', offense) !== 'unknown'
  const defense = offense === 'away' ? 'home' : 'away'
  const hollow = (side: 'home' | 'away') => <circle cx="25" cy="8" r="6" stroke={colour(side)} strokeDasharray="4 3" />
  const item = (label: string, drawing: React.ReactNode) => (
    <span><svg width="34" height="16" viewBox="0 0 34 16" fill="none" stroke={INK} strokeWidth="2" aria-hidden="true">{drawing}</svg>{label}</span>
  )
  return (
    <div className="key">
      {known ? (
        <>
          {item(`Offense, ${shirts(offense)}`, <circle cx="25" cy="8" r="7" fill={colour(offense)} stroke="none" />)}
          {item(`Defense, ${shirts(defense)}`, <path d="M19 2l12 12M31 2L19 14" stroke={colour(defense)} strokeWidth="3" />)}
        </>
      ) : (
        <>
          <span className="unsure">Not sure who's on offense</span>
          {item('Light shirts', hollow('home'))}
          {item('Dark shirts', hollow('away'))}
        </>
      )}
      {item('Cut', <path d="M0 8h32" />)}
      {item('Dribble', <path d="M0 8l4-5 6 10 6-10 6 10 6-10 4 5" />)}
      {item('Pass', <path d="M0 8h34" strokeDasharray="6 4" />)}
      {item('Shot', <path d="M1 15Q16-10 32 13" stroke={ORANGE} strokeWidth="2.5" />)}
      {item('Faded is a guess', <circle cx="25" cy="8" r="7" fill={known ? colour(offense) : INK} stroke="none" opacity={GUESS} />)}
    </div>
  )
})

type End = 'both' | 'home' | 'away'

/** What the address calls it. Quick views count on their own. */
const named = (p: Possession) => (p.quick ? `q${p.id}` : String(p.id))

/** Every possession of the game. Kept out of the drawing of each frame: there can be 200 of them. */
const Strip = memo(function Strip({ all, chosen, end, onOpen }: {
  all: Possession[]
  chosen: string
  end: End
  onOpen: (possession: Possession) => void
}) {
  const strip = useRef<HTMLDivElement>(null)
  useEffect(() => {
    strip.current?.querySelector('[aria-pressed=true]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }, [chosen])
  return (
    <div className="strip" ref={strip}>
      {all.map((p, i) => (
        <button
          key={named(p)} aria-pressed={named(p) === chosen} className={[p.quick && 'quick', end !== 'both' && p.offense !== end && 'dim'].filter(Boolean).join(' ') || undefined}
          style={{ flex: `${Math.max(1, p.end - p.start)} 0 0`, '--c': p.offense === 'away' ? BLUE : p.offense === 'home' ? RED : '#566074' } as React.CSSProperties}
          aria-label={p.quick ? `Quick view at ${clock(p.start)}` : `Possession at ${clock(p.start)}, ${roleOf('home', p.offense) === 'unknown' ? "not sure who's on offense" : `${shirts(p.offense)} on offense`}`}
          onClick={() => onOpen(p)}
        >
          <span className="num">{i % 3 === 0 || p.quick || named(p) === chosen ? clock(p.start) : ''}</span>
          {p.quick && ' Quick view'}
        </button>
      ))}
    </div>
  )
})

/** What is not known at this moment, in words. */
function unsureNow(play: Play, t: number): string {
  const guesses = play.players.filter((p) => playerAt(p.path, t)?.unsure)
  const numbered = guesses.filter((p) => p.number !== null).map((p) => nameOf(play.players, p.track, p.side))
  const others = guesses.length - numbered.length
  if (others) numbered.push(others === 1 ? '1 player without a number' : `${others} players without a number`)
  const parts = []
  if (numbered.length) parts.push(`where ${new Intl.ListFormat('en').format(numbered)} ${guesses.length === 1 ? 'is' : 'are'}`)
  const ball = ballAt(play.ball, t)
  if (ball?.unsure) parts.push(ball.z === null ? 'how high the ball is' : 'where the ball is')
  return parts.length ? `Not sure right now: ${parts.join(', and ')}.` : ''
}

function followed(play: Play, track: number, quick: boolean): string {
  const player = play.players.find((p) => p.track === track)!
  let feet = 0
  const { path } = player
  const [first, last] = [Math.max(play.start, path[0]![0]), Math.min(play.end, path.at(-1)![0])]
  for (let t = first; t < last; t += 0.25) {
    const [a, b] = [at(path, t), at(path, Math.min(t + 0.25, last))]
    feet += Math.hypot(b[0] - a[0], b[1] - a[1])
  }
  const far = `${upper(shirts(player.side))}, ${player.number === null ? 'number not readable yet' : `#${player.number}`}: moved about ${Math.round(feet)} feet`
  if (quick) return `${far}.` // it does not know who has the ball
  const had = holds(play.ball, track).reduce((sum, [from, to]) => sum + to - from, 0)
  return `${far}, had the ball for ${had.toFixed(1)} seconds.`
}

export function Replay({ game, wanted }: { game: Game; wanted: string | null }) {
  // Asked for again while the game is being worked on: possessions appear as they finish.
  const list = useApi<Possession[]>(`/api/games/${game.id}/possessions`, () => game.state !== 'ready')
  // Once more when it is ready: the last possessions came after the list was last asked for.
  const { reload } = list
  useEffect(reload, [reload, game.state])
  // A quick view stays while it is watched, though its finished possession has taken its place in
  // the list: the video must not jump by itself.
  const watched = useRef<{ wanted: string | null; now?: Possession }>({ wanted })
  if (!list.data) return <p className="soft">{list.error ?? 'Loading'}</p>
  const before = watched.current.wanted === wanted ? watched.current.now : undefined
  const now = before?.quick ? before : (list.data.find((p) => named(p) === wanted) ?? list.data[0])
  watched.current = { wanted, now }
  if (!now) return <p className="soft">No possessions are ready yet. They appear here as they finish.</p>
  return <Room game={game} all={list.data} now={now} />
}

function Room({ game, all, now }: { game: Game; all: Possession[]; now: Possession }) {
  const { data: play, error } = useApi<Play>(replayPath(game.id, now))
  const [camera, setCamera] = useState<CameraName>('video')
  const [turns, setTurns] = useState(0) // a new number puts a dragged court back
  const [chosen, setChosen] = useState<number | null>(null)
  const [end, setEnd] = useState<End>('both')
  const [tags, setTags] = useState(true)
  const [keep, setKeep] = useState(false)

  const film = useFilm(now.start, now.end, () => {
    const next = keep && all.find((p) => p.start >= now.end - 0.01 && p !== now && (end === 'both' || p.offense === end))
    if (next) open(next)
    else film.pause()
  })
  const { t, seek } = film
  const open = (p: Possession) => location.replace(`#/replay/${game.id}/${named(p)}`)
  const { video } = film
  const choose = useCallback((p: Possession) => {
    video.current?.pause()
    location.replace(`#/replay/${game.id}/${named(p)}`)
  }, [video, game.id])

  // The video goes wherever the chosen possession is, unless it is just running on into it.
  const shown = useRef(t)
  shown.current = t
  useEffect(() => {
    setChosen(null)
    const inside = shown.current >= now.start && shown.current < now.start + 0.25
    if (!inside || film.video.current?.paused) seek(now.start)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [named(now)])

  const here = t >= now.start - 0.05 && t <= now.end + 0.25
  const follow = play?.players.some((p) => p.track === chosen) ? chosen : null
  const steps = [
    { t: now.start, text: now.quick ? 'Start of this part' : 'Start of the possession', unsure: false },
    ...(play?.events ?? []).map((e) => ({ t: e.t, text: say(e, play!.players), unsure: e.status === 'needs_review' })),
  ]
  const moment = film.aim ?? t
  const current = steps.findLastIndex((s) => s.t <= moment + 0.04) // a frame's worth of slack
  const seconds = Math.max(0, Math.min(now.end, moment) - now.start)
  // Taken over, in full or up to a later start.
  const finished = now.quick && !all.some((p) => p.quick && p.id === now.id && p.start === now.start)
  const noMap = play && play.players.length === 0

  return (
    <>
      <div className="tools">
        <div className="seg" role="group" aria-label="View">
          {CAMERAS.map(([name, label]) => (
            <button key={name} aria-pressed={camera === name} onClick={() => { setCamera(name); setTurns(turns + 1) }}>{label}</button>
          ))}
        </div>
        <Key offense={now.offense} />
      </div>
      <div className="pair">
        <Film film={film} game={game} play={play} follow={follow} tag={tags ? (p) => p.number ?? '?' : null} />
        <div className="pane board">
          {play && here && !noMap && (
            <Diagram key={turns} play={play} t={t} camera={camera} follow={follow} onFollow={(id) => setChosen(id === chosen ? null : id)} />
          )}
          {(noMap || (!play && error)) && (
            <div className="none"><p>{noMap ? "We couldn't find the court in this part, so there's only the video." : error}</p></div>
          )}
        </div>
      </div>
      <div className="trans">
        <button className="btn main" style={{ width: 86 }} disabled={!game.has_video} onClick={film.playing ? film.pause : film.play}>
          {film.playing ? 'Pause' : 'Play'}
        </button>
        <div className="seg" role="group" aria-label="Speed">
          {([[0.25, '¼ speed'], [0.5, '½'], [1, 'Full']] as const).map(([rate, label]) => (
            <button key={rate} aria-pressed={film.rate === rate} aria-label={rate === 0.5 ? '½ speed' : rate === 1 ? 'Full speed' : undefined} onClick={() => film.setRate(rate)}>{label}</button>
          ))}
        </div>
        <input
          type="range" min={0} max={now.end - now.start} step="any" value={seconds}
          aria-label="Time in this possession. Left and right arrow keys move one frame." aria-valuetext={`${seconds.toFixed(1)} seconds`}
          onChange={(e) => { film.pause(); seek(now.start + Number(e.target.value)) }}
          onKeyDown={(e) => {
            if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return
            e.preventDefault()
            film.step(e.key === 'ArrowRight' ? 1 : -1)
          }}
        />
        <span className="num">{seconds.toFixed(1)} s</span>
      </div>
      <ol className="stepsrow">
        {steps.map((s, i) => (
          <li key={i}>
            <button aria-current={i === current ? 'step' : undefined} onClick={() => { film.pause(); seek(s.t) }}>
              <span className="num">{(s.t - now.start).toFixed(1)} s</span>
              {s.text}{s.unsure && <span className="unsure"> (not sure)</span>}
            </button>
          </li>
        ))}
      </ol>
      {now.quick && <p className="soft">{quickNote(finished, game.state)}</p>}
      <div className="info">
        <p className="soft">{play && follow !== null ? followed(play, follow, now.quick) : 'Click a player to follow only them. Drag the court to turn it.'}</p>
        <p className="unsure">{play && here && unsureNow(play, t)}</p>
      </div>
      <div className="poss">
        <div className="head">
          <b>Every possession</b>
          <div className="filters" role="group" aria-label="Which possessions">
            {([['both', 'Both ends'], ['home', 'Light shirts on offense'], ['away', 'Dark shirts on offense']] as const).map(([side, label]) => (
              <button key={side} aria-pressed={end === side} onClick={() => setEnd(side)}>{label}</button>
            ))}
          </div>
          <label style={{ marginLeft: 'auto' }}><input type="checkbox" checked={tags} onChange={(e) => setTags(e.target.checked)} /> Numbers on the video</label>
          <label><input type="checkbox" checked={keep} onChange={(e) => setKeep(e.target.checked)} /> Keep playing</label>
        </div>
        <Strip all={all} chosen={named(now)} end={end} onOpen={choose} />
      </div>
    </>
  )
}
