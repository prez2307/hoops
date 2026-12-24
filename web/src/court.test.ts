import { expect, test } from 'vitest'
import traced from '../../tests/fixtures/hazen_352.json'
import type { Replay } from './api'
import { HEIGHT, WIDTH, holds, project, roleOf, routes, viewOf, type CameraName } from './court'

const distance = (a: number[], b: number[]) => Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!)

test('above view keeps court proportions', () => {
  const view = viewOf('above', true)
  const [far, right, near, left] = [[0, 0], [84, 0], [84, 50], [0, 50]].map(([x, y]) => project(view, x!, y!))
  for (const [long, short] of [[distance(far!, right!), distance(right!, near!)], [distance(near!, left!), distance(left!, far!)]]) {
    expect(Math.abs(long! / short! / (84 / 50) - 1)).toBeLessThan(0.01)
  }
})

test('the basket in play is on the screen from every side, and higher is further up', () => {
  for (const name of ['video', 'above', 'basket', 'sideline'] as CameraName[])
    for (const left of [true, false]) {
      const view = viewOf(name, left)
      const [x, y] = project(view, left ? 5.25 : 78.75, 25, 10)
      expect(x > 0 && x < WIDTH && y > 0 && y < HEIGHT, `${name} ${left}`).toBe(true)
      if (name !== 'above') expect(project(view, 40, 25, 10)[1]).toBeLessThan(project(view, 40, 25, 0)[1])
    }
})

const line = (rows: [number, number, boolean][]): Replay['players'][number]['path'] =>
  rows.map(([t, x, seen]) => [t, x, 25, 0, seen, null, null])
const replay: Replay = {
  start: 0, end: 4, offense: 'home', size: [854, 480], events: [],
  players: [{ track: 1, number: '5', side: 'home', path: line([[0, 40, true], [1, 30, true], [2, 25, true], [3, 20, false]]) }],
  ball: [
    [0, 40, 25, 3, 'held', 1, true],
    [1, 30, 25, 5, 'pass', null, true],
    [2, 20, 10, 5, 'held', 2, true],
    [2.5, 20, 10, null, 'shot', null, true],
    [3, 10, 20, null, 'loose', null, true],
  ],
}
const above = viewOf('above', true)

test('a dribble is a zigzag, a cut is a line, and a guess is faded', () => {
  const [dribble, cut, guess] = routes(above, replay, 3, null).filter((s) => s.kind !== 'ball')
  expect(dribble!.kind).toBe('dribble')
  expect(dribble!.d.split('L').length).toBeGreaterThan(5)
  expect(cut!.kind).toBe('cut')
  expect(guess!.opacity).toBeLessThan(cut!.opacity)
})

test('routes stop at the moment on the screen', () => {
  const seen = routes(above, replay, 0.5, null)
  expect(seen).toHaveLength(1)
  const [x] = project(above, 35, 25)
  expect(seen[0]!.d.split('L').at(-1)).toMatch(new RegExp(`^${x.toFixed(1)} `))
})

test('a shot of unknown height runs along the floor, faded', () => {
  const ball = routes(viewOf('sideline', true), replay, 2.9, null).filter((s) => s.kind === 'ball')
  const [x, y] = project(viewOf('sideline', true), 20, 10, 0)
  expect(ball).toHaveLength(2) // the pass and the shot, and no drop line from a made-up height
  expect(ball[1]!.d).toMatch(new RegExp(`^M${x.toFixed(1)} ${y.toFixed(1)}L`))
  expect(ball[1]!.opacity).toBeLessThan(ball[0]!.opacity)
})

test('the traced shot is drawn to the rim and not while it bounces there', () => {
  const ball = traced.ball.map((b) => [b.t, b.x, b.y, b.z, b.state, b.holder, b.seen] as Replay['ball'][number])
  const shot = (t: number) => routes(above, { ...replay, players: [], ball }, t, null).find((s) => s.kind === 'ball')!.d
  expect(shot(4)).toBe(shot(2.5))
  expect(shot(2.1)).not.toBe(shot(2.5))
})

test('time with the ball is counted in stretches', () => {
  expect(holds(replay.ball, 1)).toEqual([[0, 1]])
  const again = [0, 1, 2, 3, 4].map((t) => [t, 0, 0, 3, 'held', t === 2 ? 2 : 1, true]) as Replay['ball']
  expect(holds(again, 1)).toEqual([[0, 2], [3, 4]])
})

test('a one-minute possession is drawn fast enough to stay in time', () => {
  const path = (k: number): Replay['players'][number]['path'] =>
    Array.from({ length: 1800 }, (_, i) => [i / 30, 40 + 30 * Math.sin(i / 200 + k), 25 + 20 * Math.cos(i / 90 + k), 0, true, 1, 1])
  const long: Replay = {
    ...replay,
    end: 60,
    players: Array.from({ length: 10 }, (_, k) => ({ track: k, number: '1', side: k < 5 ? 'home' : 'away', path: path(k) })),
    ball: Array.from({ length: 1800 }, (_, i) => [i / 30, 1, 1, 3, 'held', Math.floor(i / 200) % 5, true]),
  }
  const began = performance.now()
  for (let i = 0; i < 20; i++) routes(above, long, 59 + i / 30, null)
  expect((performance.now() - began) / 20).toBeLessThan(10) // about 3 on a laptop
})

test('when nobody knows who is on offense, nobody is drawn as offense', () => {
  expect([roleOf('home', 'home'), roleOf('away', 'home')]).toEqual(['offense', 'defense'])
  expect([roleOf('home', null), roleOf('away', null), roleOf('home', 'other')]).toEqual(['unknown', 'unknown', 'unknown'])
  const both = [replay.players[0]!, { ...replay.players[0]!, track: 9, side: 'away' as const }]
  const styles = (offense: Replay['offense']) =>
    routes(above, { ...replay, offense, players: both, ball: [] }, 1, null).map((r) => `${r.width} ${r.opacity}`)
  expect(new Set(styles(null)).size).toBe(1)
  expect(new Set(styles('home')).size).toBe(2)
})
