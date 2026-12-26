import { useApi, type Game, type GameStats, type StatPlay } from '../api'
import { colour } from '../court'
import { half, likely, of, percent, zones } from '../stats'
import { clock, gameName, plays as count, say, shirts, upper } from '../words'
import { Clip, HalfCourt } from './Shots'
import { useState } from 'react'

type Team = GameStats['teams'][number]
type Line = Team['players'][number]

export const useStats = (game: Game) =>
  useApi<GameStats>(`/api/games/${game.id}/stats`, () => game.state !== 'ready')

const COLUMNS: [name: string, long: string, value: (l: Team | Line) => string | number][] = [
  ['PTS', 'Points', (l) => l.points],
  ['FG', 'Field goals made and tried', (l) => of(l.fg, l.fg_tried)],
  ['3PT', 'Threes made and tried', (l) => of(l.threes, l.threes_tried)],
  ['FT', 'Free throws made and tried', (l) => of(l.ft, l.ft_tried)],
  ['OREB', 'Offensive rebounds', (l) => l.off_rebounds],
  ['DREB', 'Defensive rebounds', (l) => l.def_rebounds],
  ['AST', 'Assists', (l) => l.assists],
  ['STL', 'Steals', (l) => l.steals],
  ['TO', 'Turnovers', (l) => l.turnovers],
]

const effective = (l: Team | Line) => percent(l.fg + 0.5 * l.threes, l.fg_tried)

const shooting = (made: number, tried: number) => (tried ? `${of(made, tried)}, ${percent(made, tried)}` : 'None')

const COMPARED: [name: string, value: (t: Team) => string | number][] = [
  ['Field goals', (t) => shooting(t.fg, t.fg_tried)],
  ['Threes', (t) => shooting(t.threes, t.threes_tried)],
  ['Effective FG', effective],
  ['Free throws', (t) => shooting(t.ft, t.ft_tried)],
  ['Rebounds', (t) => `${t.off_rebounds + t.def_rebounds}, ${t.off_rebounds} offensive`],
  ['Assists', (t) => t.assists],
  ['Turnovers', (t) => t.turnovers],
  ['Possessions', (t) => t.possessions],
  ['Points per possession', (t) => (t.possessions ? (t.points / t.possessions).toFixed(2) : 'None yet')],
]

export function toCheck(game: Game, n: number) {
  if (!n) return null
  return (
    <p className="unsure">
      {count(n)} left out because we aren't sure. <a className="link" href={`#/review/${game.id}`}>Check {n === 1 ? 'it' : 'them'}</a>
    </p>
  )
}

/** `chosen` is a player, as "away-13", or the place of a finding, as "find-0". */
export function Stats({ game, chosen }: { game: Game; chosen: string | null }) {
  const { data, error } = useStats(game)
  if (!data) return <p className="soft">{error ?? 'Loading'}</p>
  const [kind, which] = chosen?.split('-') ?? []
  const finding = kind === 'find' ? data.findings[Number(which)] : undefined
  if (finding) {
    const mine = data.plays.filter((p) => finding.events.includes(p.id))
    return <Plays key={chosen} game={game} title={finding.title} text={finding.text} plays={mine} />
  }
  const team = data.teams.find((t) => t.side === kind)
  const line = team?.players.find((p) => p.number !== null && p.number === which)
  if (team && line) return <Player key={chosen} game={game} team={team} line={line} plays={data.plays} />
  if (data.plays.length === 0) {
    return (
      <>
        <h1>{gameName(game)}</h1>
        <p className="soft">{game.state === 'ready' ? 'No plays were found that count in the stats.' : 'The stats fill in here as the video is worked through.'}</p>
        {toCheck(game, data.to_check)}
      </>
    )
  }
  const [home, away] = data.teams as [Team, Team]
  return (
    <>
      <div className="score">
        {[home, away].map((t) => (
          <div key={t.side} style={{ '--c': colour(t.side) } as React.CSSProperties}>
            <b className="num">{t.points}</b>
            <span>{upper(shirts(t.side))}</span>
          </div>
        ))}
        <div className="notes">
          {game.state !== 'ready' && <p className="soft">So far. More comes in as the video is worked through.</p>}
          {data.to_check > 0 && <p className="soft">These points come only from the plays we're sure of, so they can be lower than the real score.</p>}
          {toCheck(game, data.to_check)}
        </div>
      </div>
      <div className="twocol">
        <section>
          <h2>Team against team</h2>
          <table className="versus">
            <thead><tr><td /><th scope="col">Light</th><th scope="col">Dark</th></tr></thead>
            <tbody>
              {COMPARED.map(([name, value]) => (
                <tr key={name}><th scope="row">{name}</th><td className="num">{value(home)}</td><td className="num">{value(away)}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
        <section>
          <h2>What stands out</h2>
          {data.findings.length === 0 && <p className="soft">Not enough plays yet to point anything out.</p>}
          {data.findings.map((f, i) => (
            <div className="finding" key={f.title}>
              <h3>{f.title}</h3>
              <p>{f.text}</p>
              <a className="link" href={`#/stats/${game.id}/find-${i}`}>Watch {f.events.length === 1 ? 'the play' : `the ${f.events.length} plays`}</a>
            </div>
          ))}
        </section>
      </div>
      {[home, away].map((t) => <Box key={t.side} game={game} team={t} />)}
    </>
  )
}

function Box({ game, team }: { game: Game; team: Team }) {
  return (
    <section className="box">
      <h2>{upper(shirts(team.side))}</h2>
      <table>
        <thead>
          <tr><th scope="col">Player</th>{COLUMNS.map(([name, long]) => <th scope="col" key={name}><abbr title={long}>{name}</abbr></th>)}<th scope="col"><abbr title="Effective field goal percentage: a three counts one and a half times">eFG</abbr></th></tr>
        </thead>
        <tbody>
          {team.players.map((p) => (
            <tr key={p.number ?? 'none'}>
              <th scope="row">{p.number === null ? <span className="soft">Player not known</span> : <a className="link" href={`#/stats/${game.id}/${team.side}-${p.number}`}>#{p.number}</a>}</th>
              {COLUMNS.map(([name, , value]) => <td className="num" key={name}>{value(p)}</td>)}
              <td className="num">{effective(p)}</td>
            </tr>
          ))}
        </tbody>
        <tfoot>
          <tr><th scope="row">Team</th>{COLUMNS.map(([name, , value]) => <td className="num" key={name}>{value(team)}</td>)}<td className="num">{effective(team)}</td></tr>
        </tfoot>
      </table>
    </section>
  )
}

/** A list of plays with the video beside it. */
function Plays({ game, title, text, plays }: { game: Game; title: string; text: string; plays: StatPlay[] }) {
  const [at, setAt] = useState(0)
  const play = plays[at]
  return (
    <>
      <a className="link" href={`#/stats/${game.id}`}>All stats</a>
      <h1 className="after">{title}</h1>
      <p className="soft">{text}</p>
      <div className="rev">
        {play ? <Clip key={play.id} game={game} play={play} /> : <p className="soft">These plays were just worked out again.</p>}
        <PlayList plays={plays} at={at} onPick={setAt} />
      </div>
    </>
  )
}

function PlayList({ plays, at, onPick }: { plays: StatPlay[]; at: number; onPick: (i: number) => void }) {
  return (
    <ol className="plays">
      {plays.map((p, i) => (
        <li key={p.id}>
          <button aria-current={i === at ? 'true' : undefined} onClick={() => onPick(i)}>
            <span className="num">{clock(p.t)}</span>{say(p, [])}{p.assist && `, from #${p.assist}`}
          </button>
        </li>
      ))}
    </ol>
  )
}

function Player({ game, team, line, plays }: { game: Game; team: Team; line: Line; plays: StatPlay[] }) {
  const mine = plays.filter((p) => p.side === team.side && (p.number === line.number || p.assist === line.number))
  const shots = mine.filter((p) => p.type === 'shot' && p.number === line.number)
  const [at, setAt] = useState(0)
  const play = mine[at]
  const placed = shots.filter((p) => p.zone)
  const tried = shots.filter((p) => p.value !== 1).length
  return (
    <>
      <a className="link" href={`#/stats/${game.id}`}>All stats</a>
      <h1 className="after">#{line.number}, {shirts(team.side)}</h1>
      <p className="soft">
        {line.points} points, {line.off_rebounds + line.def_rebounds} rebounds, {line.assists} assists, {line.steals} steals, {line.turnovers} turnovers
      </p>
      <div className="twocol">
        <HalfCourt shots={placed.map(half)} chosen={play?.id ?? null} onPick={(id) => setAt(mine.findIndex((p) => p.id === id))} flat />
        <section>
          <h2>Where the shots come from</h2>
          <table className="zones">
            <thead><tr><th scope="col">Zone</th><th scope="col">Made</th><th scope="col">Percent</th><th scope="col">Likely true range</th></tr></thead>
            <tbody>
              {zones(placed).map(({ name, made, tried: all }) => {
                const [low, high] = likely(made, all)
                return (
                  <tr key={name}>
                    <th scope="row">{name}</th>
                    <td className="num">{made} of {all}</td>
                    <td className="num"><b>{percent(made, all)}</b></td>
                    <td>
                      <div className="range" aria-hidden="true"><i style={{ left: `${low}%`, width: `${high - low}%`, background: colour(team.side) }} /><b style={{ left: `${(100 * made) / all}%`, background: colour(team.side) }} /></div>
                      <span className="num soft">{low}% to {high}%</span>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          <p className="soft">
            {placed.length ? "A wide bar means there aren't enough shots to be sure yet." : 'No shots with a known place yet.'}
            {tried > placed.length && ` ${tried - placed.length} more without a known place.`}
          </p>
        </section>
      </div>
      <h2 className="gap">Every play</h2>
      <div className="rev">
        {play && <Clip key={play.id} game={game} play={play} />}
        <PlayList plays={mine} at={at} onPick={setAt} />
      </div>
    </>
  )
}
