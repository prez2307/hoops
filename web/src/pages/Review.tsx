import { Fragment, useEffect, useRef, useState } from 'react'
import { Refused, saveFix, useApi, type EventToCheck, type Fix, type Game, type GameDetail, type Replay } from '../api'
import { playerAt, useFilm } from '../clock'
import { clock, plays, say, shirts, upper } from '../words'
import { Film } from './Replay'

const BEFORE_S = 3
const AFTER_S = 2.5

/** The keyboard goes on from the heading when a new question replaces the one just answered. */
function Heading({ focus, children }: { focus: boolean; children: string }) {
  const heading = useRef<HTMLHeadingElement>(null)
  useEffect(() => {
    if (focus) heading.current!.focus()
  }, []) // eslint-disable-line react-hooks/exhaustive-deps
  return <h1 ref={heading} tabIndex={-1}>{children}</h1>
}

export function Review({ game, onSaved }: { game: Game; onSaved: () => void }) {
  const { data, error, reload } = useApi<GameDetail>(`/api/games/${game.id}`)
  const [index, setIndex] = useState(0)
  const [moved, setMoved] = useState(false)
  const [note, setNote] = useState('')
  if (!data) return <p className="soft">{error ?? 'Loading'}</p>
  const next = (say: string) => {
    setMoved(true)
    setNote(say)
  }
  const refresh = () => {
    reload()
    onSaved()
  }
  const total = data.review.length
  const event = data.review[index % total]
  if (!event) {
    return (
      <>
        <Heading key="none" focus={moved}>Nothing to check</Heading>
        {note && <p className="unsure" role="status">{note}</p>}
        <p className="soft">When a play isn't clear on the video, it shows up here. You never have to answer: unsure plays are just left out of the stats.</p>
      </>
    )
  }
  return (
    <Question
      key={event.id} game={game} event={event} place={`${(index % total) + 1} of ${plays(total)} to check in this game`}
      focus={moved} note={note}
      onSkip={total > 1 ? () => { next(''); setIndex((index % total) + 1) } : null}
      onSaved={() => { next(''); refresh() }}
      onGone={() => { next('The last play was worked out again while you were looking, so your answer was not saved.'); refresh() }}
    />
  )
}

function ask(event: EventToCheck): string {
  if (event.type !== 'shot') return 'What happened here?'
  if (event.track === null && event.number === null) return 'Who took this shot?'
  if (event.result === null) return 'Did this shot go in?'
  return 'Did we get this shot right?'
}

const KINDS = [['pass', 'Pass'], ['steal', 'Steal'], ['shot', 'Shot'], ['rebound', 'Rebound'], ['turnover', 'Turnover'], ['whistle', 'Whistle'], ['none', 'None of these']] as const

function Question({ game, event, place, focus, note, onSkip, onSaved, onGone }: {
  game: Game
  event: EventToCheck
  place: string
  focus: boolean
  note: string
  onSkip: (() => void) | null
  onSaved: () => void
  onGone: () => void
}) {
  const { data: replay } = useApi<Replay>(event.possession_id === null ? null : `/api/possessions/${event.possession_id}/replay`)
  // Only what is known starts out chosen. What isn't chosen isn't saved.
  const [answer, setAnswer] = useState<Fix>(() => ({
    type: event.type,
    ...(event.track !== null && { track: event.track }),
    ...(event.result !== null && { result: event.result }),
    ...(event.value !== null && { value: event.value as Fix['value'] }),
  }))
  const [problem, setProblem] = useState('')
  const [saving, setSaving] = useState(false)
  const film = useFilm(Math.max(0, event.t - BEFORE_S), event.t + AFTER_S, () => film.pause())
  useEffect(() => film.seek(event.t), []) // eslint-disable-line react-hooks/exhaustive-deps

  const players = replay?.players ?? []
  // A player whose number can't be read gets a letter, on the video and on the button.
  const letters = new Map(players.filter((p) => p.number === null).map((p, i) => [p.track, String.fromCharCode(65 + i)]))
  // Both teams, because the team can be wrong too. The guessed one comes first.
  const teams = (event.side === 'away' ? ['away', 'home'] as const : ['home', 'away'] as const)
    .map((side) => ({ side, there: players.filter((p) => p.side === side && playerAt(p.path, event.t)) }))
    .filter((team) => team.there.length > 0)
  const shot = answer.type === 'shot'

  const save = () => {
    setSaving(true)
    setProblem('')
    const { type, track, result, value } = answer
    const fix: Fix = type === 'none' ? { type } : { type, ...(track !== undefined && { track }) }
    if (shot && result !== undefined) fix.result = result
    if (shot && value !== undefined) fix.value = value
    saveFix(event.id, fix).then(onSaved, (e: Error) => {
      setSaving(false)
      if (e instanceof Refused && e.status === 404) onGone()
      else setProblem(e.message)
    })
  }
  const choice = (label: string, on: boolean, change: Fix) => (
    <button key={label} aria-pressed={on} onClick={() => setAnswer({ ...answer, ...change })}>{label}</button>
  )

  return (
    <>
      <Heading focus={focus}>{ask(event)}</Heading>
      <p className="soft">{place}</p>
      {note && <p className="unsure" role="status">{note}</p>}
      <div className="rev">
        <div>
          <Film film={film} game={game} play={replay} follow={answer.track ?? null} tag={(p) => p.number ?? letters.get(p.track)!} />
          <div className="bar">
            <button onClick={() => { film.setRate(1); if (film.playing && film.rate === 1) film.pause(); else film.play() }}>{film.playing && film.rate === 1 ? 'Pause' : 'Play'}</button>
            <button onClick={() => { film.setRate(0.25); if (film.playing && film.rate !== 1) film.pause(); else film.play() }}>{film.playing && film.rate !== 1 ? 'Pause' : 'Slow'}</button>
            <button onClick={() => film.step(-1)}>Previous frame</button>
            <button onClick={() => film.step(1)}>Next frame</button>
            <button onClick={() => { film.pause(); film.seek(event.t) }}>Back to the moment</button>
            <span className="num" style={{ marginLeft: 'auto' }}>{clock(film.t)}</span>
          </div>
        </div>
        <div>
          <div className="claim">
            <b>Our best guess</b>
            {say(event, players)}.{event.confidence !== null && ` We're ${Math.round(event.confidence * 100)}% sure.`}
          </div>
          {event.type === 'shot' ? null : (
            <fieldset className="choices">
              <legend>What happened</legend>
              {KINDS.map(([type, label]) => choice(label, answer.type === type, { type }))}
            </fieldset>
          )}
          {answer.type !== 'none' && answer.type !== 'whistle' && (
            <fieldset className="choices">
              <legend>{shot ? 'Shooter' : 'Player'}</legend>
              {teams.map(({ side, there }) => (
                <Fragment key={side}>
                  <p className="team">{upper(shirts(side))}</p>
                  {there.map((p) => (
                    <button
                      key={p.track} aria-pressed={answer.track === p.track}
                      aria-label={`${p.number === null ? `Player ${letters.get(p.track)}` : `#${p.number}`}, ${shirts(side)}`}
                      onClick={() => setAnswer({ ...answer, track: p.track })}
                    >
                      {p.number === null ? `Player ${letters.get(p.track)}` : `#${p.number}`}
                    </button>
                  ))}
                </Fragment>
              ))}
              {choice('Not sure', answer.track === null, { track: null })}
            </fieldset>
          )}
          {(shot || event.type === 'shot') && (
            <fieldset className="choices">
              <legend>Result</legend>
              {choice('Make', shot && answer.result === 'make', { type: 'shot', result: 'make' })}
              {choice('Miss', shot && answer.result === 'miss', { type: 'shot', result: 'miss' })}
              {event.type === 'shot' && choice('Not a shot', answer.type === 'none', { type: 'none' })}
            </fieldset>
          )}
          {shot && (
            <fieldset className="choices">
              <legend>Worth</legend>
              {choice('2 points', answer.value === 2, { value: 2 })}
              {choice('3 points', answer.value === 3, { value: 3 })}
            </fieldset>
          )}
          <div className="acts">
            <button className="btn main" disabled={saving} onClick={save}>{onSkip ? 'Save and go to next' : 'Save'}</button>
            {onSkip && <button className="btn" onClick={onSkip}>Skip</button>}
          </div>
          {problem && <p className="unsure" role="alert">{problem}</p>}
        </div>
      </div>
    </>
  )
}
