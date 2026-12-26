// Talking to the app's own server. schema.ts is made from its OpenAPI file by `npm run types`.
import { useCallback, useEffect, useState } from 'react'
import type { components } from './schema'

type Schemas = components['schemas']
export type Game = Schemas['GameSummary']
export type GameDetail = Schemas['GameDetail']
export type Possession = Schemas['PossessionSummary']
export type Replay = Schemas['Replay']
export type PlayEvent = Schemas['ReplayEvent']
export type EventToCheck = Schemas['EventToCheck']
export type GameStats = Schemas['GameStats']
export type StatPlay = Schemas['Play']
export type Link = Schemas['Fetch']
export type Fix = Partial<Schemas['EventFix']>

const PIECE = 8 * 1024 * 1024
const AGAIN_MS = 5000

async function read<T>(answer: Response): Promise<T> {
  if (answer.ok) return answer.json()
  const body = await answer.json().catch(() => null)
  throw new Refused(body?.detail ?? 'Something went wrong in the app.', answer.status)
}

export class Refused extends Error {
  constructor(message: string, readonly status: number) {
    super(message)
  }
}

export const videoUrl = (game: number) => `/api/games/${game}/video`

export const replayPath = (game: number, play: Pick<Possession, 'id' | 'quick'>) =>
  play.quick ? `/api/games/${game}/quick/${play.id}/replay` : `/api/possessions/${play.id}/replay`

export const saveFix = (event: number, fix: Fix) =>
  fetch(`/api/events/${event}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(fix),
  }).then((answer) => read<PlayEvent>(answer))

export const addLink = (url: string) =>
  fetch('/api/links', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ url }) }).then((answer) =>
    read<Link>(answer),
  )

export const putAwayLink = (id: number) => fetch(`/api/links/${id}`, { method: 'DELETE' })

/** Data for a path, asked for again on failure, and every few seconds while `watch` is true. */
export function useApi<T>(path: string | null, watch: (data: T) => boolean = () => false) {
  const [got, setGot] = useState<{ path: string; data?: T; error?: string } | null>(null)
  const [asked, setAsked] = useState(0)
  const mine = got?.path === path ? got : null // never another possession's data
  useEffect(() => {
    if (path === null) return
    let current = true
    fetch(path)
      .then((answer) => read<T>(answer))
      .then((data) => current && setGot({ path, data }))
      .catch((problem: Error) => {
        const error = problem instanceof TypeError ? "The app isn't answering. Is it still running?" : problem.message
        if (current) setGot((old) => ({ path, data: old?.path === path ? old.data : undefined, error }))
      })
    return () => {
      current = false
    }
  }, [path, asked])
  const again = mine !== null && (mine.error !== undefined || (mine.data !== undefined && watch(mine.data)))
  const reload = useCallback(() => setAsked((n) => n + 1), [])
  useEffect(() => {
    if (!again) return
    const timer = setTimeout(reload, AGAIN_MS)
    return () => clearTimeout(timer)
  }, [again, got, reload])
  return { data: mine?.data, error: mine?.error, reload }
}

/**
 * Sends a game in pieces. The server says how much it has, so a lost connection, a closed browser
 * or the same file dropped again all carry on from there.
 */
export async function sendGame(file: File, onProgress: (received: number, stalled: boolean) => void): Promise<number> {
  let offset = 0
  let piece = new ArrayBuffer(0) // the first request only asks what has arrived
  for (;;) {
    const query = new URLSearchParams({
      name: file.name,
      size: String(file.size),
      modified: String(file.lastModified),
      offset: String(offset),
    })
    let answer: Response
    try {
      answer = await fetch(`/api/games?${query}`, { method: 'POST', body: piece })
    } catch {
      onProgress(offset, true)
      await new Promise((done) => setTimeout(done, 3000))
      continue
    }
    const { received, game_id } = await read<Schemas['UploadState']>(answer)
    if (game_id !== null) return game_id
    offset = received
    onProgress(offset, false)
    piece = await file
      .slice(offset, offset + PIECE)
      .arrayBuffer()
      .catch(() => {
        throw new Error("The file can't be read any more. Was it moved?")
      })
  }
}
