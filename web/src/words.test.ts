import { expect, test } from 'vitest'
import type { PlayEvent, Replay } from './api'
import { clock, didNotWork, nameOf, quickNote, readySoFar, say, shirts, waitingFor } from './words'

const player = (track: number, number: string | null, side: 'home' | 'away') => ({ track, number, side, path: [] })
const players: Replay['players'] = [player(1, '23', 'home'), player(2, null, 'home'), player(3, '12', 'away'), player(4, '12', 'home')]
const event = (more: Partial<PlayEvent>): PlayEvent => ({
  id: 1, t: 0, type: 'shot', side: 'home', track: 1, result: 'make', value: 2,
  x: null, y: null, to_track: null, number: null, to_number: null, confidence: 1, status: 'auto', ...more,
})

test('events read the way a coach says them', () => {
  expect(say(event({}), players)).toBe('#23 makes a 2-pointer')
  expect(say(event({ result: 'miss', value: 3 }), players)).toBe('#23 misses a 3-pointer')
  expect(say(event({ type: 'pass', to_track: 2 }), players)).toBe('#23 passes to a light-shirt player')
  expect(say(event({ type: 'rebound', track: 2 }), players)).toBe('A light-shirt player gets the rebound')
  expect(say(event({ type: 'turnover', track: null, side: 'away' }), players)).toBe('A dark-shirt player turns it over')
  expect(say(event({ type: 'whistle', track: null, side: null }), players)).toBe('Whistle')
})

test('what is not known is said, not guessed', () => {
  expect(say(event({ track: null, result: null, value: null }), players)).toBe("A light-shirt player shoots. We can't tell if it went in")
  expect(say(event({ value: null }), players)).toBe('#23 makes a shot')
})

test('the shirt Astra read counts, with a circle or without', () => {
  expect(say(event({ track: null, number: '30' }), players)).toBe('#30 makes a 2-pointer')
  expect(say(event({ type: 'pass', track: 2, number: '5', to_number: '12' }), players)).toBe('#5 passes to Light #12')
})

test('the same number on both teams is told apart', () => {
  expect(nameOf(players, 3, 'away')).toBe('Dark #12')
  expect(nameOf(players, 4, 'home')).toBe('Light #12')
})

test('video time', () => {
  expect([clock(0), clock(65.9), clock(3725)]).toEqual(['0:00', '1:05', '1:02:05'])
})

test('an unknown team is not called light shirts', () => {
  expect(shirts(null)).toBe('team not known')
  expect(nameOf(players, null, null)).toBe('a player')
  expect(nameOf(players, null, 'other')).toBe('a player')
})

test('what the work waits for', () => {
  expect(waitingFor('Codex says to sign in with ChatGPT again')).toMatch(/signed in with ChatGPT/)
  expect(waitingFor('the codex program was not found')).toMatch(/installed/)
  expect(waitingFor('the ChatGPT plan is used up')).toMatch(/plan can be used again/)
  expect(waitingFor('Astra gives no answer')).toMatch(/internet/)
  expect(waitingFor('/home/me/.codex/.env exists and could hold a paid API key')).toMatch(/\.env file/)
})

test('which minutes failed', () => {
  expect(didNotWork([[90, 150]])).toBe("1:30 to 2:30 of the video didn't work. It is tried again the next time the app starts")
  expect(didNotWork([[0, 30], [3600, 3630]])).toMatch(/^0:00 to 0:30 and 1:00:00 to 1:00:30 of the video/)
})

test('what a quick view lacks', () => {
  expect(readySoFar({ possessions: 1, quick: 0 })).toBe('1 possession ready to watch so far')
  expect(readySoFar({ possessions: 0, quick: 2 })).toBe('0 possessions and 2 quick views ready to watch so far')
  expect(quickNote(false, 'working')).toMatch(/still being worked out/)
  expect(quickNote(true, 'working')).toMatch(/finished now/)
  expect(quickNote(false, 'ready')).toMatch(/couldn't be worked out/)
})
