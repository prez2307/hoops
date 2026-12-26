import { StrictMode, useSyncExternalStore } from 'react'
import { createRoot } from 'react-dom/client'
import { useApi, type Game } from './api'
import { Games, useUploads } from './pages/Games'
import { Replay } from './pages/Replay'
import { Review } from './pages/Review'
import { Shots } from './pages/Shots'
import { Stats } from './pages/Stats'
import './style.css'
import { gameName } from './words'

// Pages are #/games, #/replay/<game>/<possession, or q and a quick view>, #/shots/<game>,
// #/stats/<game>/<player or finding> and #/review/<game>.
const onHash = (changed: () => void) => {
  addEventListener('hashchange', changed)
  return () => removeEventListener('hashchange', changed)
}

function App() {
  const hash = useSyncExternalStore(onHash, () => location.hash)
  const games = useApi<Game[]>('/api/games', (all) => all.some((g) => g.state !== 'ready'))
  const uploads = useUploads(games.reload)
  const [, asked, gameId, possessionId] = hash.split('/')
  const list = games.data ?? []
  const game = list.find((g) => g.id === Number(gameId)) ?? list.find((g) => g.possessions + g.quick > 0) ?? list[0]
  // Replay opens first, once there is something to replay.
  const page = asked === 'games' || asked === 'replay' || asked === 'shots' || asked === 'stats' || asked === 'review' ? asked : game && game.possessions + game.quick > 0 ? 'replay' : 'games'
  const tab = (name: string, href: string, label: string) => (
    <a href={href} aria-current={page === name ? 'page' : undefined}>{label}</a>
  )
  return (
    <>
      <header>
        <strong>Film room</strong>
        <nav aria-label="Main">
          {tab('games', '#/games', 'Games')}
          {tab('replay', `#/replay/${game?.id ?? ''}`, 'Replay')}
          {tab('shots', `#/shots/${game?.id ?? ''}`, 'Shots')}
          {tab('stats', `#/stats/${game?.id ?? ''}`, 'Stats')}
          {tab('review', `#/review/${game?.id ?? ''}`, game?.to_check ? `Review ${game.to_check}` : 'Review')}
        </nav>
        {game && page !== 'games' && <span className="game">{gameName(game)}</span>}
      </header>
      <main>
        {page === 'games' ? (
          <Games games={games.data} error={games.error} uploads={uploads} onAdded={games.reload} />
        ) : !game ? (
          <p className="soft">
            {games.error ?? (games.data ? 'There are no games yet. ' : 'Loading')}
            {games.data && <a className="link" href="#/games">Add a game</a>}
          </p>
        ) : page === 'replay' ? (
          <Replay key={game.id} game={game} wanted={possessionId || null} />
        ) : page === 'shots' ? (
          <Shots key={game.id} game={game} />
        ) : page === 'stats' ? (
          <Stats key={game.id} game={game} chosen={possessionId || null} />
        ) : (
          <Review key={game.id} game={game} onSaved={games.reload} />
        )}
      </main>
    </>
  )
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
