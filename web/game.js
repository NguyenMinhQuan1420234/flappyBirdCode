// Browser port of flappy_bird_tutorials.py. NEAT settings mirror config-feedforward.txt.
const POP = 50, MAX_GEN = 50, GOAL = 100, W = 550, H = 800, FLOOR = 730, GAP = 200, VEL = 5;
const INPUTS = [-1, -2, -3];
const rnd = Math.random;
const pick = a => a[Math.floor(rnd() * a.length)];
const clamp = v => Math.max(-30, Math.min(30, v));
const gauss = s => s * Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;

// --- NEAT ---
// Genome: nodes = Map(id -> bias), conns = Map("in,out" -> {i, o, w, on}). Node 0 is the output.
let nextGenome, nextNode, nextSpecies, species, population, generation;

function mutateWeight(v) {
  const r = rnd();
  return r < 0.8 ? clamp(v + gauss(0.5)) : r < 0.9 ? clamp(gauss(1)) : v;
}
function mutateBias(v) {
  const r = rnd();
  return r < 0.7 ? clamp(v + gauss(0.5)) : r < 0.8 ? clamp(gauss(1)) : v;
}
function connect(g, i, o, w) { g.conns.set(i + ',' + o, { i, o, w, on: true }); }
function newGenome() {
  const g = { id: nextGenome++, nodes: new Map([[0, clamp(gauss(1))]]), conns: new Map(), fitness: 0 };
  for (const i of INPUTS) connect(g, i, 0, clamp(gauss(1)));
  return g;
}
function createsCycle(g, i, o) {
  if (i === o) return true;
  const seen = new Set([o]);
  for (const n of seen) for (const c of g.conns.values()) if (c.i === n) seen.add(c.o);
  return seen.has(i);
}
function mutate(g) {
  if (rnd() < 0.2 && g.conns.size) {
    const c = pick([...g.conns.values()]), n = nextNode++;
    g.nodes.set(n, clamp(gauss(1)));
    c.on = false;
    connect(g, c.i, n, 1);
    connect(g, n, c.o, c.w);
  }
  if (rnd() < 0.2 && g.nodes.size > 1) {
    const n = pick([...g.nodes.keys()].filter(k => k));
    g.nodes.delete(n);
    for (const [k, c] of g.conns) if (c.i === n || c.o === n) g.conns.delete(k);
  }
  if (rnd() < 0.5) {
    const outs = [...g.nodes.keys()], o = pick(outs), i = pick([...outs, ...INPUTS]);
    if (!g.conns.has(i + ',' + o) && !createsCycle(g, i, o)) connect(g, i, o, clamp(gauss(1)));
  }
  if (rnd() < 0.5 && g.conns.size) g.conns.delete(pick([...g.conns.keys()]));
  for (const c of g.conns.values()) {
    c.w = mutateWeight(c.w);
    if (rnd() < 0.01) c.on = rnd() < 0.5;
  }
  for (const [k, b] of g.nodes) g.nodes.set(k, mutateBias(b));
}
function crossover(a, b) {
  if (a.fitness <= b.fitness) [a, b] = [b, a];
  const g = { id: nextGenome++, nodes: new Map(), conns: new Map(), fitness: 0 };
  for (const [k, c] of a.conns) {
    const d = b.conns.get(k) || c;
    g.conns.set(k, { i: c.i, o: c.o, w: pick([c, d]).w, on: pick([c, d]).on });
  }
  for (const [k, v] of a.nodes) g.nodes.set(k, b.nodes.has(k) ? pick([v, b.nodes.get(k)]) : v);
  return g;
}
function geneDistance(a, b, diff) {
  let d = 0;
  for (const k of b.keys()) if (!a.has(k)) d++;
  for (const [k, v] of a) d += b.has(k) ? diff(v, b.get(k)) * 0.5 : 1;
  return d / Math.max(a.size, b.size, 1);
}
const distance = (a, b) =>
  geneDistance(a.nodes, b.nodes, (x, y) => Math.abs(x - y)) +
  geneDistance(a.conns, b.conns, (x, y) => Math.abs(x.w - y.w) + (x.on !== y.on));
function speciate() {
  const left = new Set(population);
  for (const s of species) {
    let best, bd = Infinity;
    for (const g of left) { const d = distance(s.rep, g); if (d < bd) { bd = d; best = g; } }
    s.rep = best;
    s.members = [best];
    left.delete(best);
  }
  for (const g of left) {
    let best, bd = 3;
    for (const s of species) { const d = distance(s.rep, g); if (d < bd) { bd = d; best = s; } }
    if (best) best.members.push(g);
    else species.push({ id: nextSpecies++, rep: g, members: [g], best: -Infinity, improved: generation });
  }
}
function reproduce() {
  for (const s of species) {
    s.fit = Math.max(...s.members.map(g => g.fitness));
    if (s.fit > s.best) { s.best = s.fit; s.improved = generation; }
  }
  // Drop species stagnant for 20 generations, always sparing the best two.
  species.sort((a, b) => a.fit - b.fit);
  species = species.filter((s, i) => species.length - i <= 2 || generation - s.improved < 20);
  const all = species.flatMap(s => s.members.map(g => g.fitness));
  const lo = Math.min(...all), range = Math.max(1, Math.max(...all) - lo);
  const adj = species.map(s => (mean(s.members.map(g => g.fitness)) - lo) / range);
  const sum = adj.reduce((x, y) => x + y, 0);
  let spawn = species.map((s, i) => {
    const size = s.members.length, d = ((sum > 0 ? Math.max(2, adj[i] / sum * POP) : 2) - size) / 2;
    return size + (Math.round(d) || Math.sign(d));
  });
  const norm = POP / spawn.reduce((x, y) => x + y, 0);
  spawn = spawn.map(n => Math.max(2, Math.round(n * norm)));
  population = [];
  species.forEach((s, i) => {
    const old = s.members.sort((a, b) => b.fitness - a.fitness), elite = old.slice(0, 2);
    population.push(...elite);
    const parents = old.slice(0, Math.max(2, Math.ceil(0.2 * old.length)));
    for (let n = spawn[i] - elite.length; n > 0; n--) {
      const g = crossover(pick(parents), pick(parents));
      mutate(g);
      population.push(g);
    }
  });
}
function activate(g, inputs) {
  const memo = new Map(INPUTS.map((k, i) => [k, inputs[i]]));
  const value = n => {
    if (!memo.has(n)) {
      let z = g.nodes.get(n);
      for (const c of g.conns.values()) if (c.on && c.o === n) z += c.w * value(c.i);
      memo.set(n, Math.tanh(Math.max(-60, Math.min(60, 2.5 * z))));
    }
    return memo.get(n);
  };
  return value(0);
}

// --- Game ---
const ctx = document.getElementById('c').getContext('2d');
const status = document.getElementById('s');
let img, masks, birds, pipes, base, score, done;
// Play mode: state is 'ready', 'flying' or 'over'; training holds the paused AI round.
let play = false, state, flap, overAt, training;

function newPipe() {
  const h = 50 + Math.floor(rnd() * 400);
  return { x: 700, h, top: h - img.pipe.height, bottom: h + GAP, passed: false };
}
function startRound(genomes = population) {
  birds = genomes.map(g => {
    g.fitness = 0;
    return { g, x: 230, y: 350, tilt: 0, t: 0, vel: 0, start: 350, n: 0, f: 0 };
  });
  pipes = [newPipe()];
  base = [0, img.base.width];
  score = 0;
}
function restart() {
  nextGenome = nextNode = nextSpecies = 1;
  generation = 0;
  species = [];
  done = false;
  population = Array.from({ length: POP }, newGenome);
  speciate();
  startRound();
}
function newGame() {
  state = 'ready';
  startRound([{ fitness: 0 }]);
}
function setPlay(on) {
  if (on) training = { birds, pipes, base, score };
  play = on;
  if (on) newGame();
  else ({ birds, pipes, base, score } = training);
  document.getElementById('r').hidden = on;
  document.getElementById('m').textContent = on ? 'Watch the AI' : 'Play yourself';
}
function press() {
  if (!play) return;
  if (state === 'over') {
    // Ignore taps right after a crash so a late flap does not skip the score.
    if (performance.now() - overAt > 500) newGame();
    return;
  }
  state = 'flying';
  flap = true;
}
function playStep() {
  if (state !== 'flying') return;
  const player = birds[0];
  step();
  if (!birds.length) {
    birds = [player];
    state = 'over';
    overAt = performance.now();
  }
}
function wantsFlap(b, next) {
  if (!play) return activate(b.g, [b.y, Math.abs(b.y - next.h), Math.abs(b.y - next.bottom)]) > 0.5;
  const f = flap;
  flap = false;
  return f;
}
function moveBird(b) {
  b.t++;
  let d = Math.min(16, b.vel * b.t + 1.5 * b.t ** 2);
  if (d < 0) d -= 2;
  b.y += d;
  if (d < 0 || b.y < b.start + 50) b.tilt = Math.max(b.tilt, 25);
  else if (b.tilt > -90) b.tilt -= 20;
}
function overlaps(a, b, dx, dy) {
  for (let y = Math.max(0, dy); y < Math.min(a.h, b.h + dy); y++)
    for (let x = Math.max(0, dx); x < Math.min(a.w, b.w + dx); x++)
      if (a.on[y * a.w + x] && b.on[(y - dy) * b.w + x - dx]) return true;
  return false;
}
function hits(p, b) {
  const m = masks.birds[b.f], dx = p.x - b.x, y = Math.round(b.y);
  return overlaps(m, masks.bottom, dx, p.bottom - y) || overlaps(m, masks.top, dx, p.top - y);
}
function step() {
  if (!birds.length) {
    const solved = population.some(g => g.fitness >= GOAL);
    if (solved || generation + 1 >= MAX_GEN) { done = solved ? 'Solved!' : 'Training over'; return; }
    reproduce();
    speciate();
    generation++;
    startRound();
  }
  const next = pipes[pipes.length > 1 && birds[0].x > pipes[0].x + img.pipe.width ? 1 : 0];
  for (const b of birds) {
    moveBird(b);
    b.g.fitness += 0.1;
    if (wantsFlap(b, next)) {
      b.vel = -10.5;
      b.t = 0;
      b.start = b.y;
    }
  }
  let passed = false;
  for (const p of pipes) {
    birds = birds.filter(b => {
      const hit = hits(p, b);
      if (hit) b.g.fitness--;
      return !hit;
    });
    if (!p.passed && birds.length && p.x < birds[0].x) p.passed = passed = true;
  }
  pipes = pipes.filter(p => p.x + img.pipe.width >= 0);
  for (const p of pipes) p.x -= VEL;
  if (passed) {
    score++;
    for (const b of birds) b.g.fitness += 5;
    pipes.push(newPipe());
  }
  birds = birds.filter(b => b.y + img.birds[b.f].height < FLOOR && b.y >= 0);
  base = base.map(x => x - VEL);
  if (base[0] + img.base.width < 0) base[0] = base[1] + img.base.width;
  if (base[1] + img.base.width < 0) base[1] = base[0] + img.base.width;
  for (const b of birds) {
    b.n = (b.n + 1) % 20;
    b.f = [0, 1, 2, 1][Math.floor(b.n / 5)];
    if (b.tilt <= -80) { b.f = 1; b.n = 10; }
  }
}
function draw() {
  ctx.drawImage(img.bg, 0, 0);
  for (const p of pipes) {
    ctx.drawImage(img.pipeTop, p.x, p.top);
    ctx.drawImage(img.pipe, p.x, p.bottom);
  }
  ctx.fillStyle = '#fff';
  ctx.font = '40px "Comic Sans MS", "Comic Sans", cursive';
  ctx.textAlign = 'right';
  ctx.fillText('Score: ' + score, W - 10, 50);
  for (const x of base) ctx.drawImage(img.base, x, FLOOR);
  for (const b of birds) {
    const i = img.birds[b.f];
    ctx.save();
    ctx.translate(b.x + i.width / 2, b.y + i.height / 2);
    ctx.rotate(-b.tilt * Math.PI / 180);
    ctx.drawImage(i, -i.width / 2, -i.height / 2);
    ctx.restore();
  }
  if (play && state !== 'flying') {
    ctx.textAlign = 'center';
    if (state === 'over') ctx.fillText('Game over', W / 2, 250);
    ctx.fillText('Tap or press space', W / 2, 300);
  }
  status.textContent = play ? 'Your game' : (done ? done + ' ' : '') + 'Generation ' + (generation + 1) + ' · ' + birds.length + ' of ' + population.length + ' birds alive';
}

// --- Loading and main loop ---
async function load(name, flip) {
  const i = new Image();
  i.src = 'imgs/' + name + '.webp';
  await i.decode();
  const c = document.createElement('canvas'), x = c.getContext('2d');
  c.width = i.width * 2;
  c.height = i.height * 2;
  x.imageSmoothingEnabled = false;
  if (flip) { x.translate(0, c.height); x.scale(1, -1); }
  x.drawImage(i, 0, 0, c.width, c.height);
  return c;
}
function mask(c) {
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
  return { w: c.width, h: c.height, on: Uint8Array.from({ length: d.length / 4 }, (_, i) => d[i * 4 + 3] > 127) };
}
(async () => {
  const [bg, base, pipe, pipeTop, ...birds] = await Promise.all([
    load('bg'), load('base'), load('pipe'), load('pipe', true), load('bird1'), load('bird2'), load('bird3')]);
  img = { bg, base, pipe, pipeTop, birds };
  masks = { top: mask(pipeTop), bottom: mask(pipe), birds: birds.map(mask) };
  restart();
  document.getElementById('r').onclick = restart;
  document.getElementById('m').onclick = e => { setPlay(!play); e.currentTarget.blur(); };
  ctx.canvas.onpointerdown = press;
  document.onkeydown = e => {
    if (!play || e.code !== 'Space' || e.target.tagName === 'BUTTON') return;
    e.preventDefault();
    if (!e.repeat) press();
  };
  let last = performance.now(), owed = 0;
  requestAnimationFrame(function frame(now) {
    owed = Math.min(owed + now - last, 100);
    last = now;
    for (; owed >= 1000 / 30; owed -= 1000 / 30) {
      if (play) playStep();
      else if (!done) step();
    }
    draw();
    requestAnimationFrame(frame);
  });
})().catch(e => { status.textContent = 'Could not load the game: ' + e.message; });
