#!/usr/bin/env python3
"""
Orbit Wars — Live Dashboard
Run:  python visualizer.py
Open: http://localhost:7777
"""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import logging
logging.disable(logging.CRITICAL)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Shared game state ────────────────────────────────────────────────────────
_lock = threading.Lock()
_state = {
    'planets': [], 'fleets': [], 'comets': [], 'comet_ids': [],
    'angular_velocity': 0.0,
    'turn': 0, 'max_turns': 200,
    'player_ships': [0, 0, 0, 0],
    'winner': None, 'running': False,
    'game_num': 0,
    'stats': {'games': 0, 'wins': 0, 'losses': 0},
    'opponent': 'random',
}
_speed_delay = [0.06]   # seconds per frame (mutable via slider)
_pause       = [False]

# ── Game runner thread ───────────────────────────────────────────────────────

def run_games():
    from kaggle_environments import make
    from main import Coordinator, GameState

    game_num = 0
    while True:
        if _pause[0]:
            time.sleep(0.1)
            continue

        game_num += 1
        with _lock:
            opp = _state['opponent']

        env = make('orbit_wars', configuration={'episodeSteps': 200}, debug=False)

        coord = Coordinator()
        def fresh_agent(obs, config=None):
            gs = GameState(obs)
            return coord.decide(gs)

        env.run([fresh_agent, opp])

        final = env.steps[-1]
        won = final[0].reward > 0

        with _lock:
            _state['stats']['games'] += 1
            if won:
                _state['stats']['wins'] += 1
            else:
                _state['stats']['losses'] += 1
            _state['game_num'] = game_num

        # Replay recorded steps
        for step_idx, step_data in enumerate(env.steps):
            if _pause[0]:
                while _pause[0]:
                    time.sleep(0.05)

            obs = step_data[0].observation
            if obs is None:
                continue

            planets  = list(obs.planets)
            fleets   = list(obs.fleets)
            comets   = list(getattr(obs, 'comets', []))
            cids     = list(getattr(obs, 'comet_planet_ids', []))
            av       = float(obs.angular_velocity)

            ship_counts = [0.0, 0.0, 0.0, 0.0]
            for p in planets:
                p = list(p)
                if 0 <= p[1] < 4:
                    ship_counts[p[1]] += p[5]
            for f in fleets:
                f = list(f)
                if 0 <= f[1] < 4:
                    ship_counts[f[1]] += f[6]

            with _lock:
                _state['planets']           = [list(p) for p in planets]
                _state['fleets']            = [list(f) for f in fleets]
                _state['comets']            = [list(c) for c in comets]
                _state['comet_ids']         = list(cids)
                _state['angular_velocity']  = av
                _state['turn']              = step_idx
                _state['max_turns']         = 200
                _state['player_ships']      = ship_counts
                _state['running']           = True
                _state['winner']            = None

            time.sleep(max(0.01, _speed_delay[0]))

        with _lock:
            _state['running'] = False
            _state['winner']  = 0 if won else 1

        time.sleep(1.5)


# ── HTML / JS dashboard ──────────────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Orbit Wars — Live Dashboard</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#03030d;color:#c0cce0;font-family:'Courier New',monospace;
     display:flex;height:100vh;overflow:hidden;user-select:none}
#left{flex:0 0 auto;display:flex;flex-direction:column;align-items:center;
      justify-content:center;padding:12px;gap:8px}
canvas{display:block;background:#02020a;border:1px solid #111830;border-radius:4px}
#turn-bar{width:100%;height:3px;background:#111830;border-radius:2px;overflow:hidden}
#turn-fill{height:100%;background:#4488ff55;transition:width 0.1s}
#turn-label{font-size:10px;color:#445577;letter-spacing:2px;text-align:center}
#right{flex:1;display:flex;flex-direction:column;padding:12px;gap:10px;
       overflow-y:auto;border-left:1px solid #111830;min-width:260px;max-width:300px}
.panel{background:#060615;border:1px solid #111830;border-radius:6px;padding:10px}
.panel h3{color:#5566aa;font-size:10px;letter-spacing:2px;text-transform:uppercase;
           margin-bottom:8px;border-bottom:1px solid #111830;padding-bottom:5px}
.row{display:flex;justify-content:space-between;align-items:center;
     padding:3px 0;font-size:12px}
.val{color:#fff;font-weight:bold}
.win-val{color:#44ff88;font-weight:bold}
.loss-val{color:#ff4455;font-weight:bold}
#banner{text-align:center;font-size:18px;font-weight:bold;padding:8px 12px;
         border-radius:5px;display:none;letter-spacing:2px;margin-bottom:6px}
.b-win{color:#44ff88;border:1px solid #44ff88;background:#0a200f;display:block}
.b-loss{color:#ff4455;border:1px solid #ff4455;background:#1a060a;display:block}
.pbar-wrap{margin:4px 0}
.plabel{font-size:10px;margin-bottom:2px}
.pbar-bg{background:#0a0a1a;border-radius:2px;height:14px;position:relative;overflow:hidden}
.pbar{height:100%;border-radius:2px;transition:width 0.15s}
.pbar-txt{position:absolute;right:4px;top:0;line-height:14px;font-size:10px;color:#fff}
label{font-size:10px;color:#5566aa;letter-spacing:1px;margin-bottom:2px;display:block}
input[type=range]{width:100%;accent-color:#4488ff;cursor:pointer}
.btn{background:#080818;color:#7788aa;border:1px solid #1a2244;border-radius:4px;
     padding:6px 10px;cursor:pointer;font-family:monospace;font-size:11px;
     letter-spacing:1px;transition:all .15s;width:100%;margin-bottom:4px}
.btn:hover{background:#111830;color:#fff;border-color:#4488ff}
.btn.active{background:#112233;color:#4488ff;border-color:#4488ff}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;
     flex-shrink:0}
.game-num{font-size:10px;color:#334466;text-align:right;margin-top:4px}
select{background:#080818;color:#c0cce0;border:1px solid #1a2244;border-radius:4px;
       padding:5px;font-family:monospace;font-size:11px;width:100%;cursor:pointer}
</style>
</head>
<body>
<div id="left">
  <canvas id="c" width="672" height="672"></canvas>
  <div style="width:672px">
    <div id="turn-bar"><div id="turn-fill" style="width:0%"></div></div>
    <div id="turn-label">TURN 0 / 200</div>
  </div>
</div>
<div id="right">
  <!-- STATUS -->
  <div class="panel">
    <h3>Status</h3>
    <div id="banner"></div>
    <div class="row"><span>Game #</span><span class="val" id="s-game">0</span></div>
    <div class="row"><span>Wins</span><span class="win-val" id="s-wins">0</span></div>
    <div class="row"><span>Losses</span><span class="loss-val" id="s-losses">0</span></div>
    <div class="row"><span>Win Rate</span><span class="val" id="s-rate">—</span></div>
  </div>
  <!-- FLEET STRENGTH -->
  <div class="panel">
    <h3>Fleet Strength</h3>
    <div id="bars"></div>
  </div>
  <!-- LEGEND -->
  <div class="panel">
    <h3>Legend</h3>
    <div class="row"><span><span class="dot" style="background:#4488ff"></span>Our Agent (P0)</span></div>
    <div class="row"><span><span class="dot" style="background:#ff4455"></span>Enemy (P1)</span></div>
    <div class="row"><span><span class="dot" style="background:#44dd88"></span>P2</span></div>
    <div class="row"><span><span class="dot" style="background:#ff88ff"></span>P3</span></div>
    <div class="row"><span><span class="dot" style="background:#445566"></span>Neutral / Comet</span></div>
    <div class="row"><span><span class="dot" style="background:#ffcc44"></span>Sun</span></div>
  </div>
  <!-- CONTROLS -->
  <div class="panel">
    <h3>Controls</h3>
    <button class="btn" id="btn-pause">⏸  Pause</button>
    <label>REPLAY SPEED</label>
    <input type="range" id="spd" min="1" max="30" value="12">
    <div style="font-size:10px;text-align:right;color:#5566aa;margin-bottom:8px"
         id="spd-lbl">12× speed</div>
    <label>OPPONENT</label>
    <select id="opp-sel">
      <option value="random">Random agent</option>
      <option value="random">Random agent (same)</option>
    </select>
  </div>
</div>

<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
const W = c.width, H = c.height, S = W / 100;
const PC = ['#4488ff','#ff4455','#44dd88','#ff88ff'];
const NC = '#3a5060';

// Static star field
const STARS = Array.from({length:180},()=>({
  x:Math.random()*W, y:Math.random()*H,
  r:Math.random()*1.1+0.2, a:Math.random()*0.6+0.15
}));

function drawBg(){
  ctx.fillStyle='#02020a'; ctx.fillRect(0,0,W,H);
  for(const s of STARS){
    ctx.fillStyle=`rgba(190,205,255,${s.a})`;
    ctx.beginPath(); ctx.arc(s.x,s.y,s.r,0,Math.PI*2); ctx.fill();
  }
}

function drawSun(){
  const cx=50*S,cy=50*S;
  const outer=ctx.createRadialGradient(cx,cy,0,cx,cy,11*S);
  outer.addColorStop(0,'rgba(255,220,80,.5)');
  outer.addColorStop(.4,'rgba(255,130,20,.12)');
  outer.addColorStop(1,'transparent');
  ctx.fillStyle=outer; ctx.beginPath(); ctx.arc(cx,cy,11*S,0,Math.PI*2); ctx.fill();
  const core=ctx.createRadialGradient(cx-S,cy-S,0,cx,cy,5.5*S);
  core.addColorStop(0,'#ffffc0'); core.addColorStop(.5,'#ffcc44'); core.addColorStop(1,'#ff6600');
  ctx.fillStyle=core; ctx.beginPath(); ctx.arc(cx,cy,5.5*S,0,Math.PI*2); ctx.fill();
}

function drawPlanet(p, isComet){
  const [id,owner,x,y,radius,ships,prod]=p;
  const cx=x*S, cy=y*S;
  const r=Math.max(8, radius*S*2.0);
  const col = owner>=0 ? PC[owner%PC.length] : NC;

  // glow
  const g=ctx.createRadialGradient(cx,cy,r*.1,cx,cy,r*1.8);
  g.addColorStop(0,col+'44'); g.addColorStop(1,'transparent');
  ctx.fillStyle=g; ctx.beginPath(); ctx.arc(cx,cy,r*1.8,0,Math.PI*2); ctx.fill();

  // body
  const b=ctx.createRadialGradient(cx-r*.3,cy-r*.3,r*.05,cx,cy,r);
  b.addColorStop(0,col+'ff'); b.addColorStop(.6,col+'cc'); b.addColorStop(1,col+'55');
  ctx.fillStyle=b; ctx.beginPath(); ctx.arc(cx,cy,r,0,Math.PI*2); ctx.fill();
  ctx.strokeStyle=col+'99'; ctx.lineWidth=1.2; ctx.stroke();

  // comet sparkle ring
  if(isComet){
    ctx.strokeStyle='#ffffaa55'; ctx.lineWidth=1.5;
    ctx.beginPath(); ctx.arc(cx,cy,r*1.35,0,Math.PI*2); ctx.stroke();
  }

  // ship count
  const fs=Math.max(9,Math.min(13,r*.72));
  ctx.fillStyle='#ffffffcc'; ctx.font=`bold ${fs}px monospace`;
  ctx.textAlign='center'; ctx.textBaseline='middle';
  ctx.fillText(Math.round(ships),cx,cy);
}

function drawFleet(f){
  const [id,owner,x,y,angle,from_id,ships]=f;
  const cx=x*S, cy=y*S;
  const col=owner>=0?PC[owner%PC.length]:NC;
  const sz=Math.max(3,Math.min(6,ships*.04+3));

  // trail
  ctx.strokeStyle=col+'33'; ctx.lineWidth=1;
  ctx.beginPath(); ctx.moveTo(cx,cy);
  ctx.lineTo(cx-Math.cos(angle)*11,cy-Math.sin(angle)*11); ctx.stroke();

  // triangle
  ctx.save(); ctx.translate(cx,cy); ctx.rotate(angle+Math.PI/2);
  ctx.fillStyle=col+'ee';
  ctx.beginPath(); ctx.moveTo(0,-sz); ctx.lineTo(sz*.7,sz*.7); ctx.lineTo(-sz*.7,sz*.7);
  ctx.closePath(); ctx.fill(); ctx.restore();
}

function render(st){
  drawBg(); drawSun();
  const cids=new Set(st.comet_ids||[]);
  for(const p of (st.planets||[])) drawPlanet(p, cids.has(p[0]));
  for(const f of (st.fleets||[]))  drawFleet(f);
}

function updateUI(st){
  const stats=st.stats||{};
  document.getElementById('s-game').textContent=st.game_num||0;
  document.getElementById('s-wins').textContent=stats.wins||0;
  document.getElementById('s-losses').textContent=stats.losses||0;
  const g=stats.games||0;
  document.getElementById('s-rate').textContent=g>0?Math.round(100*stats.wins/g)+'%':'—';

  const t=st.turn||0, mt=st.max_turns||200;
  document.getElementById('turn-fill').style.width=Math.round(100*t/mt)+'%';
  document.getElementById('turn-label').textContent=`TURN ${t} / ${mt}`;

  // Banner
  const ban=document.getElementById('banner');
  if(!st.running && st.winner!==null){
    ban.textContent=st.winner===0?'✦ VICTORY ✦':'✕ DEFEAT ✕';
    ban.className=st.winner===0?'b-win':'b-loss';
  } else {ban.className=''; ban.textContent='';}

  // Bars
  const ships=st.player_ships||[0,0,0,0];
  const total=ships.reduce((a,b)=>a+b,0)||1;
  const names=['Our Agent','Enemy (P1)','P2','P3'];
  document.getElementById('bars').innerHTML=ships.map((s,i)=>{
    if(s===0&&i>1)return'';
    const pct=Math.round(100*s/total);
    return`<div class="pbar-wrap">
      <div class="plabel" style="color:${PC[i]}">${names[i]}</div>
      <div class="pbar-bg">
        <div class="pbar" style="width:${pct}%;background:${PC[i]}33;border:1px solid ${PC[i]}99"></div>
        <span class="pbar-txt">${Math.round(s)}</span>
      </div></div>`;
  }).join('');
}

// Speed slider
const spdEl=document.getElementById('spd');
spdEl.addEventListener('input',async()=>{
  const v=+spdEl.value;
  document.getElementById('spd-lbl').textContent=v+'× speed';
  await fetch('/speed?v='+v);
});

// Pause button
let paused=false;
document.getElementById('btn-pause').addEventListener('click',async()=>{
  paused=!paused;
  await fetch('/pause?v='+(paused?1:0));
  document.getElementById('btn-pause').textContent=paused?'▶  Resume':'⏸  Pause';
  document.getElementById('btn-pause').className='btn'+(paused?' active':'');
});

// Poll loop
async function poll(){
  try{
    const r=await fetch('/state');
    const st=await r.json();
    render(st); updateUI(st);
  }catch(e){}
  setTimeout(poll,80);
}
poll();
</script>
</body>
</html>
"""


# ── HTTP server ──────────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', len(body))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        qs     = parse_qs(parsed.query)
        path   = parsed.path

        if path == '/':
            body = HTML.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', len(body))
            self.end_headers()
            self.wfile.write(body)

        elif path == '/state':
            with _lock:
                self._json(dict(_state))

        elif path == '/speed':
            v = float(qs.get('v', ['12'])[0])
            _speed_delay[0] = max(0.008, 1.0 / v)
            self._json({'ok': True})

        elif path == '/pause':
            v = qs.get('v', ['0'])[0]
            _pause[0] = (v == '1')
            self._json({'ok': True})

        else:
            self.send_response(404)
            self.end_headers()


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    t = threading.Thread(target=run_games, daemon=True)
    t.start()

    port = 7777
    srv  = HTTPServer(('0.0.0.0', port), Handler)
    print(f'\n  Orbit Wars Dashboard → http://localhost:{port}\n')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.')
