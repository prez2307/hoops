// The words on the screen, the way a coach would say them.
import type { Game, PlayEvent, Replay } from './api'

type Side = Replay['offense']

// The lighter shirts are "home" in the data, whoever is really at home, so say what is visible.
export const shirts = (side: Side) => (side === 'away' ? 'dark shirts' : side === 'home' ? 'light shirts' : 'team not known')
export const upper = (text: string) => text.charAt(0).toUpperCase() + text.slice(1)

/** `shirt` is the number Astra read in the video. It counts before the one of the circle. */
export function nameOf(players: Replay['players'], track: number | null, side: Side, shirt: string | null = null): string {
  const player = players.find((p) => p.track === track)
  const on = player?.side ?? side
  const team = on === 'away' ? 'dark' : 'light'
  const number = shirt ?? player?.number
  if (!number) return on === 'home' || on === 'away' ? `a ${team}-shirt player` : 'a player'
  const twice = players.some((p) => p.number === number && p.side !== on)
  return twice ? `${upper(team)} #${number}` : `#${number}`
}

export function say(event: PlayEvent, players: Replay['players']): string {
  const who = upper(nameOf(players, event.track, event.side, event.number))
  const shot = event.value === null ? 'a shot' : event.value === 1 ? 'a free throw' : `a ${event.value}-pointer`
  switch (event.type) {
    case 'shot':
      if (event.result === null) return `${who} shoots. We can't tell if it went in`
      return `${who} ${event.result === 'make' ? 'makes' : 'misses'} ${shot}`
    case 'pass':
      return event.to_track === null && event.to_number === null ? `${who} passes` : `${who} passes to ${nameOf(players, event.to_track, event.side, event.to_number)}`
    case 'steal':
      return `${who} steals it`
    case 'rebound':
      return `${who} gets the rebound`
    case 'turnover':
      return `${who} turns it over`
    case 'whistle':
      return 'Whistle'
    case 'none':
      return 'Nothing happened'
  }
}

/** Seconds of video as 1:02:05. */
export function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds))
  const two = (n: number) => String(n).padStart(2, '0')
  const hours = Math.floor(s / 3600)
  return `${hours ? `${hours}:${two(Math.floor(s / 60) % 60)}` : Math.floor(s / 60)}:${two(s % 60)}`
}

const STEPS: Record<string, string> = {
  prepare: 'Getting the video ready',
  plays: 'Finding when the game is played',
  detect: 'Finding players and the ball',
  court: 'Finding the court',
  camera: 'Following the camera',
  quick: 'Drawing quick views',
  anchors: 'Checking who is where',
  track: 'Following each player and the ball',
  log: 'Writing down each play',
  game: 'Finding passes and shots',
  checks: 'Looking again at close calls',
  replay: 'Drawing the replays',
}
export const stepName = (step: string) => STEPS[step] ?? upper(step)

/** Why part of the work stands still. Nothing is lost, and it goes on by itself. */
export const waitingFor = (reason: string) =>
  reason.includes('.env')
    ? 'Waiting: there is a .env file in the Codex folder on this computer, and a paid API key in it could be used. Move or delete the file. The work then goes on by itself'
    : /no answer/.test(reason)
    ? 'Waiting: Astra does not answer. The internet may be down. The work then goes on by itself'
    : /sign|not found/i.test(reason)
    ? 'Waiting: Codex has to be installed and signed in with ChatGPT on this computer. The work then goes on by itself'
    : 'Waiting until the ChatGPT plan can be used again. The work then goes on by itself'

/** The parts of the video where a step failed. */
export const didNotWork = (parts: Game['failed']) =>
  `${parts.map(([start, end]) => `${clock(start)} to ${clock(end)}`).join(' and ')} of the video didn't work. It is tried again the next time the app starts`

export const gameName = (game: Game) =>
  game.opponent ? `vs. ${game.opponent}` : game.name.replace(/\.[a-z0-9]{2,4}$/i, '')
export const plays = (n: number) => (n === 1 ? '1 play' : `${n} plays`)

export function readySoFar(game: Pick<Game, 'possessions' | 'quick'>): string {
  const ready = game.possessions === 1 ? '1 possession' : `${game.possessions} possessions`
  const quick = game.quick === 1 ? '1 quick view' : `${game.quick} quick views`
  return `${game.quick ? `${ready} and ${quick}` : ready} ready to watch so far`
}

/** Under a quick view, in place of what happened. `finished`: its possession has come meanwhile. */
export const quickNote = (finished: boolean, state: Game['state']) =>
  finished
    ? 'Quick view. This part is finished now: choose it below to see names, passes and shots.'
    : state === 'ready'
      ? "Quick view. Names, passes and shots couldn't be worked out for this part."
      : 'Quick view. Names, passes and shots are still being worked out.'
