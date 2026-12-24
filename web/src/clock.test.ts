import { expect, test } from 'vitest'
import { at, ballAt, playerAt, type BallRow, type PathRow } from './clock'

test('position follows the video time', () => {
  expect(at([[1, 0, 0], [2, 10, 0]], 1.5)).toEqual([5, 0])
  expect(at([[1, 0, 0], [2, 10, 0]], 9)).toEqual([10, 0])
  expect(at([[1, 0, 0], [2, 10, 0]], -9)).toEqual([0, 0])
})

test('uneven frame times are followed, not frame counts', () => {
  const path = [[0, 0, 0], [0.033, 1, 2], [0.1, 3, 6], [0.133, 4, 8]] as const
  expect(at(path, 0.1)).toEqual([3, 6])
  expect(at(path, 0.0665)[0]).toBeCloseTo(2)
})

const row = (t: number, x: number, more: Partial<{ err: number; seen: boolean; img: number | null }> = {}): PathRow => {
  const { err = 0, seen = true, img = x } = more
  return [t, x, 0, err, seen, img, img]
}

test('a guess is unsure: not seen, or more than 3 feet of error', () => {
  expect(playerAt([row(0, 0), row(1, 10)], 0.4)).toEqual({ x: 4, y: 0, unsure: false, img: [4, 4] })
  expect(playerAt([row(0, 0), row(1, 10, { seen: false })], 0.6)?.unsure).toBe(true)
  expect(playerAt([row(0, 0, { err: 3 })], 0)?.unsure).toBe(false)
  expect(playerAt([row(0, 0, { err: 3.1 })], 0)?.unsure).toBe(true)
})

test('nothing is drawn on the video when the player is not in the picture', () => {
  expect(playerAt([row(0, 0), row(1, 10, { img: null })], 0.2)?.img).toBeNull()
})

test('a player is not drawn before they were first found or after they were lost', () => {
  const path = [row(5, 0), row(6, 10)]
  expect(playerAt(path, 4)).toBeNull()
  expect(playerAt(path, 7)).toBeNull()
  expect(playerAt([], 1)).toBeNull()
})

test('a long hole in the track is a guess, and is not marked on the video', () => {
  expect(playerAt([row(0, 0), row(6, 10)], 0.1)).toMatchObject({ unsure: true, img: null })
})

test('ball height stays unknown when either side of it is', () => {
  const ball: BallRow[] = [[0, 0, 0, 4, 'pass', null, true], [1, 10, 0, null, 'loose', null, true], [2, 10, 0, 6, 'held', 3, true]]
  expect(ballAt(ball, 0.5)).toEqual({ x: 5, y: 0, z: null, state: 'pass', holder: null, unsure: true })
  expect(ballAt(ball, 0)).toMatchObject({ z: 4, unsure: false })
  expect(ballAt(ball, 2)).toMatchObject({ holder: 3, z: 6 })
})

test('just outside the track is a guess', () => {
  const path = [row(5, 0), row(6, 10)]
  expect(playerAt(path, 4.8)).toMatchObject({ x: 0, unsure: true })
  expect(playerAt(path, 6.2)).toMatchObject({ x: 10, unsure: true })
  expect([5, 6].map((t) => playerAt(path, t)?.unsure)).toEqual([false, false])
  const ball: BallRow[] = [[1, 0, 0, 4, 'held', 1, true]]
  expect([0.8, 1, 1.2].map((t) => ballAt(ball, t)?.unsure)).toEqual([true, false, true])
})
