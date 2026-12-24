// Opens the built app in headless Chrome on a made-up game and checks that it works, above all that
// the drawing and the picture show the same moment. Run: npm run check
// Adapted from mockups/render.mjs. node check/run.mjs [folder for screenshots] [video of the traced play]
import { spawn } from 'node:child_process'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const [shots, video] = process.argv.slice(2)
const web = join(import.meta.dirname, '..')
const [port, debug] = [8765, 9377]
const wait = (ms) => new Promise((done) => setTimeout(done, ms))
const work = mkdtempSync(join(tmpdir(), 'film-check-'))
const data = join(work, 'data')
mkdirSync(data)
const chromePath = process.env.CHROME ?? {
  darwin: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  win32: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
}[process.platform] ?? 'google-chrome'
const python = join(web, '..', '.venv', ...(process.platform === 'win32' ? ['Scripts', 'python.exe'] : ['bin', 'python']))
const log = []
const server = spawn(python, [join(web, 'check', 'server.py'), data, String(port), ...(video ? [video] : [])])
for (const out of [server.stdout, server.stderr]) out.on('data', (text) => log.push(String(text)))
const chrome = spawn(chromePath, ['--headless=new', '--hide-scrollbars', `--remote-debugging-port=${debug}`,
  `--user-data-dir=${join(work, 'chrome')}`, '--window-size=1440,900', '--force-device-scale-factor=1.5', 'about:blank'], { stdio: 'ignore' })
const stopped = [server, chrome].map((p) => new Promise((done) => p.on('exit', done)))

const results = []
const ok = (name, passed, detail = '') => {
  results.push(passed)
  console.log(`${passed ? 'PASS' : 'FAIL'} ${name}${detail === '' ? '' : `: ${detail}`}`)
}
try {
  let page
  for (let i = 0; i < 160 && !page; i++) {
    await wait(250)
    try {
      await fetch(`http://127.0.0.1:${port}/api/games`)
      page = (await (await fetch(`http://127.0.0.1:${debug}/json`)).json()).find((x) => x.type === 'page')
    } catch {}
  }
  if (!page) throw Error('The app or Chrome did not start\n' + log.join(''))
  const socket = new WebSocket(page.webSocketDebuggerUrl)
  await new Promise((done) => (socket.onopen = done))
  let n = 0
  const waiting = new Map()
  const errors = []
  socket.onmessage = (m) => {
    const d = JSON.parse(m.data)
    waiting.get(d.id)?.(d)
    if (d.method === 'Runtime.exceptionThrown') errors.push(d.params.exceptionDetails.exception?.description)
    if (d.method === 'Log.entryAdded' && d.params.entry.level === 'error') errors.push(d.params.entry.text)
    if (d.method === 'Runtime.consoleAPICalled' && d.params.type === 'error') errors.push(d.params.args.map((a) => a.value).join(' '))
  }
  const send = (method, params = {}) => new Promise((done) => {
    waiting.set(++n, done)
    socket.send(JSON.stringify({ id: n, method, params }))
  })
  const run = async (code) => {
    const { result } = await send('Runtime.evaluate', { expression: `(async()=>{${code}})()`, awaitPromise: true, returnByValue: true, userGesture: true })
    if (result.exceptionDetails) throw Error(result.exceptionDetails.exception.description)
    return result.result.value
  }
  const key = async (name, code, text) => {
    await send('Input.dispatchKeyEvent', { type: 'keyDown', key: name, code: name === ' ' ? 'Space' : name, windowsVirtualKeyCode: code, text })
    await send('Input.dispatchKeyEvent', { type: 'keyUp', key: name, code: name === ' ' ? 'Space' : name, windowsVirtualKeyCode: code })
    await wait(250)
  }
  const mouse = (type, x, y) => send('Input.dispatchMouseEvent', { type, x, y, button: 'left', buttons: type === 'mouseReleased' ? 0 : 1, clickCount: 1 })
  const picture = async () => Buffer.from((await send('Page.captureScreenshot', { format: 'png' })).result.data, 'base64')
  const save = async (name) => {
    if (!shots) return
    mkdirSync(shots, { recursive: true })
    writeFileSync(join(shots, `${name}.png`), await picture())
  }
  for (const domain of ['Page', 'Runtime', 'Log', 'DOM']) await send(`${domain}.enable`)
  const open = async (hash) => {
    await send('Page.navigate', { url: 'about:blank' })
    await send('Page.navigate', { url: `http://127.0.0.1:${port}/${hash}` })
    await wait(1200)
  }
  // Helpers inside the page. shown() is the frame number in the picture and the time the page drew.
  const times = JSON.parse(readFileSync(join(data, 'times.json')))
  const helpers = () => run(`
    window.T=${JSON.stringify(times)};
    window.$=(q)=>document.querySelector(q);window.$$=(q)=>[...document.querySelectorAll(q)];
    window.w=(ms)=>new Promise(r=>setTimeout(r,ms));
    window.button=(text)=>$$('button').find(b=>b.textContent.trim().startsWith(text));
    window.press=async(text)=>{const b=button(text);if(!b)throw Error('No button '+text);b.click();await w(350)};
    const c=new OffscreenCanvas(120,68),x=c.getContext('2d',{willReadFrequently:true});
    window.frameNo=()=>{x.drawImage($('.pane canvas'),0,0,120,68);const d=x.getImageData(0,4,120,1).data;let k=0;for(let b=0;b<12;b++)if(d[(b*10+5)*4]>126)k|=1<<b;return k};
    window.P=await (await fetch('/api/possessions/1/replay')).json();
    window.where=(track,t)=>{const p=P.players.find(p=>p.track===track).path;let i=p.findIndex(r=>r[0]>t);if(i<1)return null;const a=p[i-1],b=p[i],u=(t-a[0])/(b[0]-a[0]);return[a[5]+(b[5]-a[5])*u,a[6]+(b[6]-a[6])*u]};
    window.drawn=(track)=>{const g=$('[data-tag="'+track+'"]');return g&&/translate\\(([^ ]+) ([^)]+)\\)/.exec(g.getAttribute('transform')).slice(1).map(Number)};
    window.off=()=>{const i=frameNo(),a=where(1,T[i]),b=drawn(1);return a&&b?Math.hypot(a[0]-b[0],a[1]-b[1]):null};
  `)

  if (video) {
    await open('')
    await helpers()
    await run(`await press('1.8 s')`)
    await save('1-replay-same-as-video')
    await run(`$('[data-track="3"]').dispatchEvent(new MouseEvent('click',{bubbles:true}));await press('Sideline');$('.trans input').focus()`)
    await run(`button('Play').click();await w(2300);button('Pause').click();await w(300)`)
    await save('2-replay-sideline-following-14')
  } else {
    await open('')
    ok('Replay opens first', await run(`return document.querySelector('nav [aria-current=page]')?.textContent==='Replay'`))
    await helpers()
    ok('the first frame of the possession is on the screen', await run(`return frameNo()===0`))
    ok('ten players on the court', await run(`return $$('#court [data-track]').length===10`))

    for (const rate of ['Full', '½', '¼ speed']) {
      const got = await run(`await press('0.0 s');await press('${rate}');$('.trans .btn').click();
        let worst=0,n=0;const seen=new Set,t0=performance.now();
        while(performance.now()-t0<2200){await new Promise(r=>requestAnimationFrame(r));const o=off();if(o!==null){worst=Math.max(worst,o);n++;seen.add(frameNo())}}
        $('.trans .btn').click();await w(200);return{worst,n,frames:seen.size}`)
      ok(`in time while playing, ${rate}`, got.worst < 0.2 && got.frames > 8, `${got.frames} different frames, furthest off ${got.worst.toFixed(2)} px (one frame late would be about 5)`)
    }
    // What is really painted: find the green dot of the picture inside the yellow ring of the drawing.
    await run(`await press('0.0 s');await press('Full');$('[data-track="1"]').dispatchEvent(new MouseEvent('click',{bubbles:true}));$('.trans .btn').click()`)
    const painted = []
    for (let i = 0; i < 6; i++) {
      const png = (await picture()).toString('base64')
      painted.push(png)
      await wait(150)
    }
    await run(`$('.trans .btn').click()`)
    const gaps = []
    for (const png of painted) {
      gaps.push(await run(`const i=await createImageBitmap(new Blob([Uint8Array.from(atob('${png}'),c=>c.charCodeAt(0))]));
        const c=new OffscreenCanvas(i.width,i.height),x=c.getContext('2d');x.drawImage(i,0,0);const r=$('.pane').getBoundingClientRect(),s=1.5;
        const d=x.getImageData(r.x*s,r.y*s,r.width*s,r.height*s),box=()=>({a:1e9,b:-1,c:1e9,d:-1}),dot=box(),ring=box();
        const add=(o,x,y)=>{o.a=Math.min(o.a,x);o.b=Math.max(o.b,x);o.c=Math.min(o.c,y);o.d=Math.max(o.d,y)};
        for(let y=0;y<d.height;y++)for(let x=0;x<d.width;x++){const k=(y*d.width+x)*4,[R,G,B]=[d.data[k],d.data[k+1],d.data[k+2]];if(G>180&&R<110&&B<110)add(dot,x,y);if(R>240&&G>195&&G<225&&B<90)add(ring,x,y)}
        if(dot.b<0||ring.b<0)return null;return Math.abs((dot.a+dot.b)/2-(ring.a+ring.b)/2)*854/d.width`))
    }
    const real = gaps.filter((g) => g !== null)
    ok('screenshots taken while playing show the ring on the player', real.length >= 4 && Math.max(...real) < 2, real.map((g) => g.toFixed(1) + ' px').join(', '))

    ok('clicking a step moves the video and the drawing', await run(`await press('1.8 s');const i=frameNo();return T[i]<=2.251&&T[i+1]>2.25&&off()<.2&&$('[aria-current=step]').textContent.includes('makes a 2-pointer')`))
    ok('dragging the bar moves both, and ends where it was let go', await run(`const r=$('.trans input'),set=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;
      for(let v=10;v<=30;v++){set.call(r,v/10);r.dispatchEvent(new Event('input',{bubbles:true}));await w(8)}await w(500);const i=frameNo();return Math.abs(T[i]-.5-3)<.06&&off()<.2`))
    await run(`$('.trans input').focus()`)
    const before = await run(`return frameNo()`)
    await key('ArrowRight', 39)
    await key('ArrowRight', 39)
    const after = await run(`return frameNo()`)
    await key('ArrowLeft', 37)
    const back = await run(`return frameNo()`)
    ok('arrow keys move exactly one frame', after === before + 2 && back === after - 1, `${before}, ${after}, ${back}`)

    for (const view of ['Above', 'Behind the basket', 'Sideline', 'Same as video'])
      ok(`view: ${view}`, await run(`const a=$('#court path').getAttribute('d');await press('${view}');return $('#court path').getAttribute('d')!==a&&button('${view}').getAttribute('aria-pressed')==='true'`))
    const box = await run(`const r=$('#court').getBoundingClientRect();return[r.x+30,r.y+30]`)
    const outline = () => run(`return $('#court path').getAttribute('d')`)
    const flat = await outline()
    await mouse('mousePressed', ...box)
    await mouse('mouseMoved', box[0] + 90, box[1] + 40)
    await mouse('mouseReleased', box[0] + 90, box[1] + 40)
    await wait(100)
    const dragged = await outline()
    await run(`$('#court').focus()`)
    await key('ArrowLeft', 37)
    ok('the court turns by dragging and by arrow keys', dragged !== flat && (await outline()) !== dragged)

    await run(`await press('0.0 s');$('[data-track="3"]').focus()`)
    await key('Enter', 13, '\r')
    ok('follow a player from the keyboard', await run(`return /Light shirts, #14: moved about \\d+ feet/.test($('.info').textContent)&&$('[data-track="3"]').getAttribute('aria-pressed')==='true'`))
    ok('the focused player keeps focus while playing', await run(`$('.trans .btn').click();$('[data-track="3"]').focus();await w(1500);$('.trans .btn').click();return document.activeElement.dataset.track==='3'`))
    ok('numbers on the video can be turned off', await run(`const c=$('.head input');c.click();await w(50);const none=!$('[data-tag]');c.click();await w(50);return none&&!!$('[data-tag]')`))
    ok('guesses are faded and named, and not on the video', await run(`await press('0.0 s');await press('Full');$('.trans .btn').click();await w(4600);$('.trans .btn').click();await w(200);
      return $$('#court [data-track][opacity="0.35"]').length===2&&!$('[data-tag="4"]')&&$('.info').textContent.includes('Not sure right now: where 2 players without a number are')`))
    ok('playing stops at the end', await run(`await press('0.0 s');$('.trans .btn').click();await w(5900);return $('video').paused&&$('.trans .btn').textContent==='Play'&&$('.trans .num').textContent==='5.0 s'`))
    ok('keep playing runs on, still in time', await run(`$$('.head input')[1].click();const r=$('.trans input');await press('0.0 s');$('.trans .btn').click();await w(6300);
      const on=!$('video').paused,second=location.hash.endsWith('/2');$('.trans .btn').click();$$('.head input')[1].click();await w(300);return on&&second&&T[frameNo()]>5.5`))
    ok('dark shirts on offense are the circles', await run(`return $('[data-track="6"]').getAttribute('aria-label').includes('offense')`))
    ok('unknown ball height: on the floor, hollow, and said', await run(`await press('1.8 s');const r=$('.trans input'),set=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;set.call(r,2);r.dispatchEvent(new Event('input',{bubbles:true}));await w(400);return !!$('[data-ball=floor]')&&$('.info').textContent.includes('how high the ball is')&&button('1.8 s').textContent.includes('not sure')`))
    await save('check-unknown-height')
    ok('filter dims the other end', await run(`await press('Light shirts on offense');return $$('.strip .dim').length===2`))
    ok('no court found: video only, and said', await run(`$$('.strip button')[2].click();await w(700);return $('.board .none').textContent.includes("couldn't find the court")&&!$('#court')&&T[frameNo()]>=10.49&&T[frameNo()]<10.56`))
    ok('unknown offense looks unknown', await run(`$$('.strip button')[3].click();await w(700);const m=$$('#court [data-track]');
      return m.length===10&&m.every(g=>g.getAttribute('aria-label').includes('not sure if on offense'))&&$$('#court [data-role=unknown]').length===10&&$('.key').textContent.startsWith("Not sure who's on offense")`))
    await save('check-unknown-offense')
    ok('the strip of possessions is left alone while playing', await run(`const props=()=>{const b=$('.strip button');return b[Object.keys(b).find(k=>k.startsWith('__reactProps'))]};
      await press('0.0 s');$('.trans .btn').click();await w(300);const a=props();await w(600);const same=a===props();$('.trans .btn').click();return same`))
    ok('the last frame can be reached although Chrome thinks the file ends 0.5 s sooner', await open('#/replay/1/4').then(helpers).then(() =>
      run(`const r=$('.trans input'),set=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;set.call(r,5);r.dispatchEvent(new Event('input',{bubbles:true}));await w(1200);return frameNo()===T.length-1`)))

    await open('#/review/1')
    await helpers()
    ok('Review asks a question about the right moment', await run(`return $('h1').textContent==='Who took this shot?'&&$('main .soft').textContent==='1 of 2 plays to check in this game'&&Math.abs(T[frameNo()]-7.25)<.06`))
    ok('players without a number get the same letter on the video and the button', await run(`return !!button('Player A')&&$('[data-tag="4"]').textContent==='A'`))
    await save('check-review')
    ok('both teams can be chosen, the guessed one first', await run(`const b=$$('.choices')[0].textContent;return b.indexOf('Light shirts')>=0&&b.indexOf('Light shirts')<b.indexOf('Dark shirts')&&!!button('#24')`))
    ok('one click and save goes to the next play', await run(`await press('#23');await press('Make');await press('Save and go');await w(500);return $('h1').textContent==='What happened here?'&&$('nav [aria-current]').textContent==='Review 1'`))
    ok('keyboard focus goes to the new question', await run(`return document.activeElement===$('h1')`))
    ok('the answer shows in the replay', await run(`const r=await (await fetch('/api/possessions/2/replay')).json();return r.events[0].track===1&&r.events[0].result==='make'&&r.events[0].status==='fixed'`))
    ok('a play that was replaced meanwhile is looked up again', await run(`const real=window.fetch;let asked=0;
      window.fetch=(u,o)=>o?.method==='PUT'?Promise.resolve(new Response('{"detail":"Not found."}',{status:404})):(/games\\/1$/.test(u)&&asked++,real(u,o));
      await press('Save');await w(400);window.fetch=real;return asked>0&&$('main').textContent.includes('worked out again')&&!button('Save').disabled`))
    ok('the last answer empties the list', await run(`await press('None of these');await press('Save');await w(500);return $('h1').textContent==='Nothing to check'&&document.activeElement===$('h1')`))
    ok('a video dropped on any page is added', await run(`const d=new DataTransfer;d.items.add(new File([await (await fetch('/api/games/1/video')).blob()],'dropped.mp4',{lastModified:1}));
      const e=new DragEvent('drop',{bubbles:true,cancelable:true,dataTransfer:d});$('main').dispatchEvent(e);await w(2500);return e.defaultPrevented&&location.hash==='#/games'&&$('.list').textContent.includes('dropped')`))

    await open('#/games')
    await helpers()
    const { result } = await send('DOM.getDocument')
    const input = await send('DOM.querySelector', { nodeId: result.root.nodeId, selector: 'input[type=file]' })
    await send('DOM.setFileInputFiles', { nodeId: input.result.nodeId, files: [join(data, 'source.mp4')] })
    await wait(2500)
    ok('adding a file is all it takes', await run(`return $$('.list h2').map(h=>h.textContent).join()==='source,dropped,Hazen and Lamoille'&&$('.list').textContent.includes('Work on it starts by itself')`))
    await save('check-games')
    const cross = await run(`const f=document.createElement('iframe');return fetch('http://localhost:${port}/api/games').then(()=>'read',()=>'refused')`)
    ok('another address cannot read the games', cross === 'refused')
    const own = errors.filter((e) => !/localhost|Content Security Policy|Refused to connect/.test(e ?? ''))
    ok('no errors in the browser', own.length === 0, own.join(' | '))
  }
} finally {
  server.kill()
  chrome.kill()
  await Promise.all(stopped)
  rmSync(work, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
}
const failed = results.filter((r) => !r).length
console.log(`${results.length - failed} of ${results.length} passed`)
process.exit(failed ? 1 : 0)
