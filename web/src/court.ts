// The coach's diagram: camera angles, court lines, routes and colours, from the approved mockup.
// Court is in feet: x 0 to 84 along it, y 0 (far side) to 50 (near side), z up.
import type { Replay } from './api'
import { at, ballAt, guessed, hole, type BallRow, type PathRow } from './clock'

export const WIDTH = 854
export const HEIGHT = 480
export const RED = '#b3183c'
export const BLUE = '#1d5fb8'
export const INK = '#1a2233'
export const ORANGE = '#d9560b'
export const GUESS = 0.35 // how strongly a guess is drawn
const FLAT = 1.35 // looking down more steeply than this, height cannot be seen
const RIM_Z = 10

export const colour = (side: string | null) => (side === 'away' ? BLUE : RED)

/** Both teams are unknown when nobody knows who has the ball. */
export function roleOf(side: string, offense: string | null): 'offense' | 'defense' | 'unknown' {
  if (offense !== 'home' && offense !== 'away') return 'unknown'
  return side === offense ? 'offense' : 'defense'
}

export type CameraName = 'video' | 'above' | 'basket' | 'sideline'
export type View = { x: number; y: number; yaw: number; pitch: number; scale: number; cy: number }
type Point = readonly [x: number, y: number, z?: number]

/** left: the basket being attacked is the one at x = 5.25. turn is what the coach dragged. */
export function viewOf(name: CameraName, left: boolean, turn = { yaw: 0, tilt: 0 }): View {
  const view = {
    above: { x: 42, y: 25, yaw: 0, pitch: Math.PI / 2, scale: 8.9, cy: 240 },
    basket: { x: left ? 16 : 68, y: 25, yaw: left ? -Math.PI / 2 : Math.PI / 2, pitch: 0.78, scale: 12.2, cy: 245 },
    sideline: { x: left ? 27 : 57, y: 25, yaw: 0, pitch: 0.72, scale: 12.4, cy: 262 },
    video: { x: left ? 14 : 70, y: 23, yaw: left ? 0.62 : -0.62, pitch: 0.6, scale: 15.5, cy: 262 },
  }[name]
  return { ...view, yaw: view.yaw + turn.yaw, pitch: Math.max(0.3, Math.min(Math.PI / 2, view.pitch + turn.tilt)) }
}

export const flat = (view: View) => view.pitch > FLAT

/** Court feet to screen, and how near the camera it is (larger is nearer). */
export function project(view: View, x: number, y: number, z = 0): [x: number, y: number, near: number] {
  const dx = x - view.x
  const dy = y - view.y
  const across = dx * Math.cos(view.yaw) - dy * Math.sin(view.yaw)
  const toward = dx * Math.sin(view.yaw) + dy * Math.cos(view.yaw)
  const down = toward * Math.sin(view.pitch) - z * Math.cos(view.pitch)
  const near = toward * Math.cos(view.pitch) + z * Math.sin(view.pitch)
  const k = (view.scale * 120) / Math.max(40, 120 - near)
  return [WIDTH / 2 + across * k, view.cy + down * k, near]
}

const join = (points: (readonly number[])[]) => 'M' + points.map((p) => `${p[0]!.toFixed(1)} ${p[1]!.toFixed(1)}`).join('L')
const line = (view: View, points: Point[], closed = false) =>
  join(points.map(([x, y, z]) => project(view, x, y, z))) + (closed ? 'Z' : '')

const arc = (x: number, y: number, r: number, from: number, to: number, n = 40): [number, number][] =>
  Array.from({ length: n + 1 }, (_, i) => {
    const a = from + ((to - from) * i) / n
    return [x + r * Math.cos(a), y + r * Math.sin(a)]
  })
const circle = (x: number, y: number, r: number) => arc(x, y, r, 0, 2 * Math.PI)

/** Half the court with the basket at the top, for shots. */
export function halfView(top: boolean, turn = { yaw: 0, tilt: 0 }): View {
  const pitch = top ? Math.PI / 2 : Math.max(0.3, Math.min(Math.PI / 2, 0.75 + turn.tilt))
  return { x: 21, y: 25, yaw: Math.PI / 2 + (top ? 0 : turn.yaw - 0.35), pitch, scale: top ? 10.2 : 8.4, cy: top ? 240 : 265 }
}

/** From the shooter's hands to the rim. The height in between is only drawn that way, not measured. */
export function shotArc(view: View, x: number, y: number): string {
  const rise = 3 + 0.25 * Math.hypot(x - 5.25, y - 25)
  return line(view, Array.from({ length: 25 }, (_, i) => {
    const u = i / 24
    return [x + (5.25 - x) * u, y + (25 - y) * u, 7 + (RIM_Z - 7) * u + 4 * rise * u * (1 - u)] as const
  }))
}

/** The painted lines, of the left half only if asked. The lanes are filled. */
export function floor(view: View, half = false): { d: string; filled: boolean }[] {
  const far = half ? 42 : 84
  const lines = [
    { d: line(view, [[0, 0], [far, 0], [far, 50], [0, 50]], true), filled: false },
    { d: line(view, [[42, 0], [42, 50]]), filled: false },
    { d: line(view, half ? arc(42, 25, 6, Math.PI / 2, 1.5 * Math.PI) : circle(42, 25, 6), !half), filled: false },
  ]
  for (const end of [(x: number) => x, (x: number) => 84 - x].slice(0, half ? 1 : 2)) {
    const place = (points: [number, number][]) => points.map(([x, y]) => [end(x), y] as const)
    const three = arc(5.25, 25, 19.75, -Math.PI / 2, Math.PI / 2)
    lines.push(
      { d: line(view, place([[0, 19], [19, 19], [19, 31], [0, 31]]), true), filled: true },
      { d: line(view, place([[0, 5.25], ...three, [0, 44.75]])), filled: false },
      { d: line(view, place(circle(19, 25, 6)), true), filled: false },
    )
  }
  return lines
}

export function hoops(view: View) {
  const top = flat(view)
  return [5.25, 78.75].map((x) => {
    const board = x + (x > 42 ? 1.25 : -1.25)
    return {
      board: top
        ? line(view, [[board, 22], [board, 28]])
        : line(view, [[board, 22, 9.5], [board, 28, 9.5], [board, 28, 13], [board, 22, 13]], true),
      drop: top ? null : line(view, [[x, 25, 0], [x, 25, RIM_Z]]),
      rim: line(view, circle(x, 25, 0.75).map(([a, b]) => [a, b, top ? 0 : RIM_Z]), true),
    }
  })
}

/** Which basket is attacked: where the shot was, or else where the ball ended up. */
export function attacksLeft(replay: Replay): boolean {
  const shot = replay.events.findLast((e) => e.type === 'shot' && e.x !== null)
  const last = shot?.x ?? replay.ball.at(-1)?.[1] ?? replay.players[0]?.path.at(-1)?.[1] ?? 0
  return last < 42
}

/** A dribble: a point every 8 pixels along the way, left and right of it in turn. */
function zigzag(points: (readonly number[])[]): string {
  const out = [points[0]!]
  let walked = 0
  let side = 1
  points.slice(1).forEach((b, i) => {
    const a = points[i]!
    const dx = b[0]! - a[0]!
    const dy = b[1]! - a[1]!
    const length = Math.hypot(dx, dy)
    for (let next = 8 - walked; next <= length; next += 8) {
      out.push([a[0]! + (dx * next - dy * 5 * side) / length, a[1]! + (dy * next + dx * 5 * side) / length])
      side = -side
    }
    walked = (walked + length) % 8
  })
  return join([...out, points.at(-1)!])
}

export type Stroke = {
  kind: 'cut' | 'dribble' | 'ball'
  d: string
  colour: string
  width: number
  opacity: number
  dash?: string
}

/** Splits a list into runs with the same label. Neighbouring runs share a point. */
function runs<R>(rows: R[], label: (a: R, b: R) => string): { label: string; rows: R[] }[] {
  const out: { label: string; rows: R[] }[] = []
  rows.slice(1).forEach((b, i) => {
    const a = rows[i]!
    const name = label(a, b)
    if (out.at(-1)?.label === name) out.at(-1)!.rows.push(b)
    else out.push({ label: name, rows: [a, b] })
  })
  return out
}

/** Each stretch of time with the ball in this player's hands. */
export function holds(ball: readonly BallRow[], track: number): [from: number, to: number][] {
  const out: [number, number][] = []
  ball.slice(1).forEach((next, i) => {
    const row = ball[i]!
    if (row[5] !== track) return
    if (out.at(-1)?.[1] === row[0]) out.at(-1)![1] = next[0]
    else out.push([row[0], next[0]])
  })
  return out
}

/** Points up to t, ten a second: drawing all thirty of a long possession is too slow to keep up. */
function thinned(path: readonly PathRow[], t: number): PathRow[] {
  const out: PathRow[] = []
  for (const row of path) {
    if (row[0] > t) break
    if (!out.length || row[0] - out.at(-1)![0] > 0.095) out.push(row)
  }
  return out
}

const atRim = ([, x, y, z]: BallRow) =>
  z !== null && Math.abs(z - RIM_Z) < 1.5 && Math.min(Math.hypot(x - 5.25, y - 25), Math.hypot(x - 78.75, y - 25)) < 1

/** Everything that has happened up to t: cuts, dribbles, passes and shots. */
export function routes(view: View, replay: Replay, t: number, follow: number | null): Stroke[] {
  const out: Stroke[] = []
  for (const player of replay.players) {
    const had = holds(replay.ball, player.track)
    const past = thinned(player.path, t)
    const last = past.at(-1)
    if (!last) continue
    const now = Math.min(t, player.path.at(-1)![0]) // the line always reaches the mark
    if (last[0] < now) past.push([now, ...at(player.path, now), last[3], last[4], null, null])
    const offense = roleOf(player.side, replay.offense) === 'offense'
    const on = follow === player.track
    const base = follow !== null && !on ? 0.12 : offense || on ? 0.85 : 0.45
    const parts = runs(past, (a, b) => {
      const middle = (a[0] + b[0]) / 2
      const dribble = had.some(([from, to]) => from <= middle && middle < to)
      return `${dribble ? 'dribble' : 'cut'} ${guessed(a) || guessed(b) || hole(a, b)}`
    })
    for (const part of parts) {
      const [kind, unsure] = part.label.split(' ') as ['cut' | 'dribble', string]
      const points = part.rows.map((row) => project(view, row[1], row[2]))
      out.push({
        kind,
        d: kind === 'dribble' ? zigzag(points) : join(points),
        colour: colour(player.side),
        width: on ? 4 : offense ? 2.4 : 1.6,
        opacity: unsure === 'true' ? base * GUESS : base,
      })
    }
  }

  const past = replay.ball.filter((row) => row[0] <= t)
  const now = ballAt(replay.ball, t)
  const last = past.at(-1)
  if (now && last && last[0] < t && t <= replay.ball.at(-1)![0])
    past.push([t, now.x, now.y, now.z, now.state, now.holder, !now.unsure])
  let rimmed = false // one shot goes to the rim; what it does there is not a route
  for (const part of runs(past, (a, b) => {
    if (a[4] !== 'shot') rimmed = false
    if (a[4] === 'shot' && atRim(a)) rimmed = true
    if ((a[4] !== 'pass' && a[4] !== 'shot') || rimmed) return ''
    return `${a[4]} ${!a[6] || hole(a, b)} ${a[3] === null || b[3] === null}`
  })) {
    if (!part.label) continue
    const [state, unsure, flatPath] = part.label.split(' ')
    const shot = state === 'shot'
    const points = part.rows.map(([, x, y, z]) => [x, y, flatPath === 'true' ? 0 : (z ?? 0)] as const)
    const opacity = unsure === 'true' || flatPath === 'true' ? 0.5 : 1
    const dash = flatPath === 'true' ? '2 6' : shot ? undefined : '9 6'
    out.push({ kind: 'ball', d: line(view, points), colour: shot ? ORANGE : INK, width: shot ? 3 : 2.4, opacity, dash })
    const [x, y, z] = points[0]!
    if (shot && z > 0 && !flat(view))
      out.push({ kind: 'ball', d: line(view, [[x, y, 0], [x, y, z]]), colour: ORANGE, width: 1.3, opacity, dash: '2 4' })
  }
  return out
}
