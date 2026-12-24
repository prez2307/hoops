// Renders every screen and checks the replay stays in time with the video. Run: node render.mjs
import {spawn} from 'node:child_process';import {writeFileSync,mkdtempSync} from 'node:fs';import {tmpdir} from 'node:os';import {dirname} from 'node:path';import {fileURLToPath} from 'node:url';
const dir=dirname(fileURLToPath(import.meta.url)),port=9377,wait=ms=>new Promise(r=>setTimeout(r,ms));
const ch=spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',['--headless=new','--hide-scrollbars','--remote-debugging-port='+port,'--user-data-dir='+mkdtempSync(tmpdir()+'/r-'),'--window-size=1440,860','--force-device-scale-factor=1.5','about:blank'],{stdio:'ignore'});
try{
 let t;for(let i=0;i<40&&!t;i++){await wait(250);try{t=(await(await fetch(`http://127.0.0.1:${port}/json`)).json()).find(x=>x.type=='page')}catch{}}
 const ws=new WebSocket(t.webSocketDebuggerUrl);await new Promise(r=>ws.onopen=r);let n=0;const w=new Map;ws.onmessage=m=>{const d=JSON.parse(m.data);w.get(d.id)?.(d)};
 const send=(method,params={})=>new Promise(r=>{w.set(++n,r);ws.send(JSON.stringify({id:n,method,params}))});
 const ev=async e=>{const r=(await send('Runtime.evaluate',{expression:e,awaitPromise:true,returnByValue:true})).result;if(r.exceptionDetails)throw Error(r.exceptionDetails.exception.description);return r.result.value};
 await send('Page.enable');
 const shot=async(name,hash)=>{await send('Page.navigate',{url:'about:blank'});await send('Page.navigate',{url:`file://${dir}/index.html#${hash}`});await wait(900);writeFileSync(`${dir}/${name}.png`,Buffer.from((await send('Page.captureScreenshot',{format:'png'})).result.data,'base64'))};
 await shot('1-replay-with-video','v=replay&n=11&t=1.75');
 console.log(await ev(`(async()=>{const o=[],ok=(n,c)=>o.push((c?'PASS ':'FAIL ')+n),k=q=>document.querySelector(q).dispatchEvent(new MouseEvent('click',{bubbles:true})),w=ms=>new Promise(r=>setTimeout(r,ms));
 ok('video loaded',V.readyState>=2&&V.videoWidth==854);
 for(const rate of [1,.25]){k('[data-r="'+rate+'"]');seek(0);await w(300);go(true);let m=0,t0=performance.now();while(performance.now()-t0<1500){await new Promise(r=>requestAnimationFrame(r));m=Math.max(m,Math.abs(G.t-V.currentTime))}ok('in time at '+rate+'x: worst gap '+(m*1000).toFixed(0)+' ms, reached '+V.currentTime.toFixed(2)+' s',m<.07&&V.currentTime>.2);go(false)}
 k('[data-t="4.2"]');await w(300);ok('clicking a step moves the video',Math.abs(V.currentTime-4.2)<.05);
 const R=$('#seek');R.value=2;R.oninput({target:R});await w(300);ok('dragging the bar moves the video',Math.abs(V.currentTime-2)<.05);
 ok('ten players on the court',document.querySelectorAll('#arena [data-w]').length==10);ok('both team colours',$('#arena').innerHTML.includes(HOME)&&$('#arena').innerHTML.includes(AWAY));
 for(const c of ['top','hoop','side','video']){k('[data-c="'+c+'"]');ok('view '+c,G.cam==c)}
 k('#arena [data-w="o14"]');ok('follow one player',/Hazen #14: moved \\d+ feet/.test($('#info').textContent));k('#arena [data-w="o14"]');
 $('#labels').click();ok('numbers off',!$('#onvid').innerHTML);$('#labels').click();
 k('[data-n="6"]');ok('made-up play says no video',!$('#novid').hidden);k('[data-n="11"]');ok('real play shows video',$('#novid').hidden);
 let bad=0;for(const p of PLAYS)for(let t=0;t<=len(p);t+=.05)if([...ballAt(p,t).slice(0,3),...cast(p).flatMap(c=>pos(p,c,t))].some(v=>!isFinite(v)))bad++;ok('no bad positions',!bad);
 $('#keep').click();k('[data-r="1"]');seek(4.7);await w(200);go(true);await w(900);ok('keep playing moves on',G.n==12);go(false);
 for(const v of ['film','player','season','review','replay']){k('nav [data-v="'+v+'"]');ok('page '+v,!document.getElementById(v).hidden)}
 k('nav [data-v="film"]');k('#play');ok('Watch the play opens the replay',!document.getElementById('replay').hidden&&G.n==11);return o.join('\\n')})()`));
 for(const a of [['2-replay-above','v=replay&n=9&t=9.3&cam=top'],['3-replay-defense','v=replay&n=6&t=9.6&cam=side'],['4-shots','v=film'],['5-player','v=player'],['6-insights','v=season'],['7-review','v=review']])await shot(...a);
}finally{ch.kill()}
process.exit(0)
