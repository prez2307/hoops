import { expect, test } from 'vitest'
import type { StatPlay } from './api'
import { feet, half, likely } from './stats'

const shot = (x: number, y: number) => ({ id: 1, x, y, result: 'make', side: 'home', number: '3', value: 2 }) as StatPlay

test('a shot at either basket lands on the same half court', () => {
  expect(half(shot(80, 10))).toMatchObject({ x: 4, y: 40 })
  expect(half(shot(4, 40))).toMatchObject({ x: 4, y: 40 })
  expect(feet(half(shot(78.75, 21)))).toBe(4)
})

test('few shots leave a wide range', () => {
  expect(likely(0, 1)).toEqual([0, 73])
  const [low, high] = likely(40, 68)
  expect([low, high]).toEqual([49, 68])
})
