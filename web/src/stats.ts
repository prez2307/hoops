// Arithmetic for the Stats and Shots pages. The counting itself is done in film/domain/stats.py.
import type { StatPlay } from './api'

export const of = (made: number, tried: number) => `${made}/${tried}`
export const percent = (made: number, tried: number) => (tried ? `${Math.round((100 * made) / tried)}%` : '–')

/** The range the true percentage is likely in, 9 times in 10 (Wilson). */
export function likely(made: number, tried: number): [low: number, high: number] {
  const z = 1.645
  const p = made / tried
  const middle = (p + (z * z) / (2 * tried)) / (1 + (z * z) / tried)
  const wide = (z / (1 + (z * z) / tried)) * Math.sqrt((p * (1 - p)) / tried + (z * z) / (4 * tried * tried))
  return [Math.round(100 * (middle - wide)), Math.round(100 * (middle + wide))]
}

const ZONES: [name: string, zones: StatPlay['zone'][]][] = [
  ['Rim', ['rim']],
  ['Paint and midrange', ['paint', 'midrange']],
  ['Corner threes', ['corner3']],
  ['Other threes', ['arc3']],
]

export const zones = (shots: StatPlay[]) =>
  ZONES.map(([name, which]) => {
    const there = shots.filter((s) => which.includes(s.zone))
    return { name, tried: there.length, made: there.filter((s) => s.result === 'make').length }
  }).filter((z) => z.tried > 0)

export type Dot = { id: number; x: number; y: number; made: boolean; side: string | null; label: string }

/** Every shot at one basket: those at the right end are turned half round. */
export function half(shot: StatPlay): Dot {
  const [x, y] = [shot.x!, shot.y!]
  const right = x > 42
  const made = shot.result === 'make'
  return {
    id: shot.id, x: right ? 84 - x : x, y: right ? 50 - y : y, made, side: shot.side,
    label: `${shot.number ? `#${shot.number}` : 'A player'}, ${made ? 'made' : 'missed'} ${shot.value}-pointer`,
  }
}

/** Feet from the middle of the rim. */
export const feet = (dot: Dot) => Math.round(Math.hypot(dot.x - 5.25, dot.y - 25))
