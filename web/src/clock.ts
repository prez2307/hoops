// Where everything is at one moment, and the clock that says which moment is on the screen.
import { useEffect, useRef, useState } from 'react'
import { flushSync } from 'react-dom'
import type { Replay } from './api'

export type PathRow = Replay['players'][number]['path'][number]
export type BallRow = Replay['ball'][number]
type Row = readonly [t: number, x: number, y: number, ...rest: unknown[]]

const SURE_FT = 3 // a position further off than this is shown as a guess
const HOLE_S = 1 // so is anything between two points this far apart
const EDGE_S = 0.5 // drawn as a guess this long before the first and after the last point, then not at all

const mix = (a: number, b: number, u: number) => a + (b - a) * u
/** Unknown on either side is unknown between them. */
const known = (a: number | null, b: number | null, u: number) =>
  u === 0 ? a : a === null || b === null ? null : mix(a, b, u)

/** The points on each side of a time, and how far between them it is. Never past the ends. */
function around<R extends Row>(path: readonly R[], t: number): [R, R, number] {
  let lo = 0
  let hi = path.length
  while (lo < hi) {
    const middle = (lo + hi) >> 1
    if (path[middle]![0] <= t) lo = middle + 1
    else hi = middle
  }
  const b = path[Math.min(lo, path.length - 1)]!
  const a = path[Math.max(lo - 1, 0)]!
  return [a, b, b[0] > a[0] ? (t - a[0]) / (b[0] - a[0]) : 0]
}

const between = <R extends Row>([a, b, u]: [R, R, number]): [number, number] => [mix(a[1], b[1], u), mix(a[2], b[2], u)]

/** Court position at a time. */
export const at = (path: readonly Row[], t: number) => between(around(path, t))

const covers = (path: readonly Row[], t: number) =>
  path.length > 0 && t >= path[0]![0] - EDGE_S && t <= path.at(-1)![0] + EDGE_S

const outside = (path: readonly Row[], t: number) => t < path[0]![0] || t > path.at(-1)![0]

export const guessed = (row: PathRow) => !row[4] || row[3] > SURE_FT
export const hole = (a: Row, b: Row) => b[0] - a[0] > HOLE_S

export function playerAt(path: readonly PathRow[], t: number) {
  if (!covers(path, t)) return null
  const spot = around(path, t)
  const [a, b, u] = spot
  const [x, y] = between(spot)
  const lost = u > 0 && hole(a, b)
  const across = known(a[5], b[5], u)
  const down = known(a[6], b[6], u)
  const img: [number, number] | null = lost || across === null || down === null ? null : [across, down]
  return { x, y, unsure: lost || outside(path, t) || guessed(u < 0.5 ? a : b), img }
}

export function ballAt(path: readonly BallRow[], t: number) {
  if (!covers(path, t)) return null
  const spot = around(path, t)
  const [a, b, u] = spot
  const [x, y] = between(spot)
  const z = known(a[3], b[3], u)
  return { x, y, z, state: a[4], holder: a[5], unsure: !a[6] || z === null || outside(path, t) || (u > 0 && hole(a, b)) }
}

// Frame times are rounded, so aim just inside a frame and never just before it.
const INSIDE_S = 0.001
const TRIES = 3

/**
 * Plays start to end of a video. `t` is the time of the frame that is on the screen.
 *
 * The coach sees `picture`, a canvas, and not the video itself. Chrome often calls back one screen
 * refresh after a video element has moved on, so a drawing beside it was a frame late a fifth of
 * the time. Copying the frame and drawing from that frame's own time puts both in the same paint.
 *
 * Checked in Chrome: for a file whose first frame is at 0.5 s, mediaTime and currentTime are both
 * the file's own times and need no shift. `duration` is not: it is the length, so it ends 0.5 s too
 * early, and the first jump past it stops short. After that Chrome knows better, so jump again.
 */
export function useFilm(start: number, end: number, onEnd: () => void) {
  const video = useRef<HTMLVideoElement>(null)
  const picture = useRef<HTMLCanvasElement>(null)
  const [t, setT] = useState(start)
  const [aim, setAim] = useState<number | null>(null) // where a jump is going, until it arrives
  const [playing, setPlaying] = useState(false)
  const [rate, setRate] = useState(1)
  const jump = useRef<{ to: number; tries: number } | null>(null)
  const stepping = useRef<{ from: number; add: number } | null>(null)

  const seek = (to: number) => {
    const v = video.current
    if (!v) return
    jump.current = { to: to + INSIDE_S, tries: 0 }
    setAim(to)
    // While one jump is under way only the latest wish is kept, so dragging still shows pictures.
    if (!v.seeking) v.currentTime = to + INSIDE_S
  }

  const frame = (now: number) => {
    // At once, so the drawing is painted together with the picture.
    flushSync(() => setT(now))
    const step = stepping.current
    if (step && now === step.from && step.add < 0.5) {
      step.add += 1 / 60
      seek(step.from + step.add)
    } else {
      stepping.current = null
    }
    if (!video.current?.paused && jump.current === null && now >= end) onEnd()
  }

  const latest = useRef({ frame, onEnd })
  latest.current = { frame, onEnd }

  useEffect(() => {
    const v = video.current!
    let id = 0
    const next: VideoFrameRequestCallback = () => {
      id = v.requestVideoFrameCallback(next)
      const shot = new VideoFrame(v)
      const canvas = picture.current!
      if (canvas.width !== shot.displayWidth || canvas.height !== shot.displayHeight) {
        canvas.width = shot.displayWidth
        canvas.height = shot.displayHeight
      }
      canvas.getContext('2d')!.drawImage(shot, 0, 0)
      shot.close()
      // The same number as the callback's mediaTime, or a later one if this ran late and the
      // video had already moved on: always the time of the picture just copied.
      latest.current.frame(shot.timestamp / 1e6)
    }
    id = v.requestVideoFrameCallback(next)
    const arrived = () => {
      const wish = jump.current
      if (wish && Math.abs(v.currentTime - wish.to) > INSIDE_S / 2 && wish.tries < TRIES) {
        wish.tries += 1
        v.currentTime = wish.to
        return
      }
      jump.current = null
      setAim(null)
    }
    const listeners = {
      seeked: arrived,
      play: () => setPlaying(true),
      pause: () => setPlaying(false),
      ended: () => latest.current.onEnd(),
    }
    for (const [name, run] of Object.entries(listeners)) v.addEventListener(name, run)
    return () => {
      v.cancelVideoFrameCallback(id)
      for (const [name, run] of Object.entries(listeners)) v.removeEventListener(name, run)
    }
  }, [])

  useEffect(() => {
    video.current!.playbackRate = rate
  }, [rate])

  const pause = () => video.current?.pause()
  const play = () => {
    stepping.current = null
    if (video.current?.ended || t >= end - 0.05 || t < start - 0.05) seek(start)
    // Rejected only when something else pauses it first.
    video.current?.play().catch(() => {})
  }
  /** One real frame on or back, whatever the frame rate is. */
  const step = (by: 1 | -1) => {
    pause()
    stepping.current = by === 1 ? { from: t, add: 1 / 60 } : null
    seek(by === 1 ? t + 1 / 60 : Math.max(start, t - 3 * INSIDE_S))
  }
  const go = (to: number) => {
    stepping.current = null
    seek(to)
  }
  return { video, picture, t, aim, playing, rate, setRate, play, pause, step, seek: go }
}
