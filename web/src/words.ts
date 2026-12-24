// The words on the screen, the way a coach would say them.
import type { Game, PlayEvent, Replay } from './api'

type Side = Replay['offense']

// The lighter shirts are "home" in the data, whoever is really at home, so say what is visible.
export const shirts = (side: Side) => (side === 'away' ? 'dark shirts' : side === 'home' ? 'light shirts' : 'team not known')
export const upper = (text: string) => text.charAt(0).toUpperCase() + text.slice(1)

export function nameOf(players: Replay['players'], track: number | null, side: Side): string {
  const player = players.find((p) => p.track === track)
  const on = player?.side ?? side
  const team = on === 'away' ? 'dark' : 'light'
  if (!player?.number) return on === 'home' || on === 'away' ? `a ${team}-shirt player` : 'a player'
  const twice = players.some((p) => p.number === player.number && p.side !== player.side)
  return twice ? `${upper(team)} #${player.number}` : `#${player.number}`
}

export function say(event: PlayEvent, players: Replay['players']): string {
  const who = upper(nameOf(players, event.track, event.side))
  const shot = event.value === null ? 'a shot' : event.value === 1 ? 'a free throw' : `a ${event.value}-pointer`
  switch (event.type) {
    case 'shot':
      if (event.result === null) return `${who} shoots. We can't tell if it went in`
      return `${who} ${event.result === 'make' ? 'makes' : 'misses'} ${shot}`
    case 'pass':
      return event.to_track === null ? `${who} passes` : `${who} passes to ${nameOf(players, event.to_track, event.side)}`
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
  detect: 'Finding players and the ball',
  court: 'Finding the court',
  camera: 'Following the camera',
  anchors: 'Checking who is where',
  track: 'Following each player',
  identity: 'Reading shirt numbers',
  ball: 'Following the ball',
  log: 'Writing down each play',
  events: 'Finding passes and shots',
  checks: 'Looking again at close calls',
  replay: 'Drawing the replays',
}
export const stepName = (step: string) => STEPS[step] ?? upper(step)

export const gameName = (game: Game) =>
  game.opponent ? `vs. ${game.opponent}` : game.name.replace(/\.[a-z0-9]{2,4}$/i, '')
export const plays = (n: number) => (n === 1 ? '1 play' : `${n} plays`)
