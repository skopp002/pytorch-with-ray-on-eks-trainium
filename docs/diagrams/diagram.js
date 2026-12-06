// Shared three.js engine for the diagrams in this folder (solution-usage.html, solution-architecture.html).
// A page declares its components (N), zones (Z) and connections (E) and calls draw(). The engine lays out the
// glass platforms, cards and curved connections, places every connection label where it covers nothing, and
// logs "LABEL-CHECK overlaps=<n>", which render_diagrams.sh turns into a failed render when n > 0.
import * as THREE from 'three';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/CSS2DRenderer.js';
import { RoundedBoxGeometry } from 'three/addons/RoundedBoxGeometry.js';

export const STILL = new URLSearchParams(location.search).has('still');   // deterministic frame for the PNG

// ---------- icons: loaded up front and inlined as data URLs, so the screenshot never waits on the network ----------
let DATA = {};
export async function loadIcons(files) {
  DATA = Object.fromEntries(await Promise.all(files.map(async f => {
    const blob = await (await fetch('icons/' + f)).blob();
    return [f, await new Promise(ok => { const r = new FileReader(); r.onload = () => ok(r.result); r.readAsDataURL(blob); })];
  })));
  // The Claude mark is a one-colour SVG: inline it with Claude's colour (a CSS mask doesn't render headless).
  const claude = files.includes('claude.svg')
    ? (await (await fetch('icons/claude.svg')).text()).replace('<svg ', '<svg fill="#e08a6b" ') : '';
  return { CLAUDE_SVG: claude };
}
const inline = (html) => html.replace(/src="icons\/([^"]+)"/g, (m, f) => `src="${DATA[f] || 'icons/' + f}"`);

// ---------- simple line glyphs (not brand marks) ----------
const S = (stroke, body) => `<svg viewBox="0 0 24 24" fill="none" stroke="${stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${body}</svg>`;
export const G = {
  board: S('#cbd5e1', '<rect x="3" y="4" width="5" height="15" rx="1.5"/><rect x="10" y="4" width="5" height="10" rx="1.5"/><rect x="17" y="4" width="4" height="7" rx="1.5"/>'),
  merge: S('#cbd5e1', '<circle cx="6" cy="5" r="2.2"/><circle cx="6" cy="19" r="2.2"/><circle cx="18" cy="12" r="2.2"/><path d="M6 7.2v9.6M6 9c0 3 3 3 9.8 3"/>'),
  person: S('#fecdd3', '<circle cx="9" cy="8" r="3.2"/><path d="M3.5 19c.8-3.3 3-5 5.5-5s4.7 1.7 5.5 5"/><circle cx="17" cy="9" r="2.4"/><path d="M15.8 14.2c2.3.2 3.9 1.8 4.7 4.8"/>'),
  pbadge: '<svg viewBox="0 0 24 24" fill="#060a12"><circle cx="12" cy="8" r="4"/><path d="M4 21c1-4.5 4.2-7 8-7s7 2.5 8 7z"/></svg>',
  trophy: S('#facc15', '<path d="M8 4h8v5a4 4 0 0 1-8 0V4zM8 6H5a3 3 0 0 0 3 4M16 6h3a3 3 0 0 1-3 4M12 13v4M8.5 20h7M10 17h4"/>'),
  term: S('#e9d5ff', '<rect x="3" y="4" width="18" height="16" rx="3"/><path d="M7 10l3 2.5L7 15M12 15h5"/>'),
  proxy: S('#bfdbfe', '<path d="M4 8h13l-3-3M20 16H7l3 3"/>'),
  clock: S('#fdba74', '<circle cx="12" cy="12" r="8.5"/><path d="M12 7v5l3.5 2"/>'),
  key: S('#fdba74', '<circle cx="8" cy="15" r="4"/><path d="M11 12l8-8M16 7l2.5 2.5M14 9l2 2"/>'),
  laptop: S('#fde68a', '<rect x="4" y="5" width="16" height="10.5" rx="1.5"/><path d="M2.5 19h19"/>'),
  vend: S('#e9d5ff', '<path d="M12 3l7.5 3v5.5c0 4.6-3.2 8-7.5 9.5-4.3-1.5-7.5-4.9-7.5-9.5V6z"/><path d="M8.8 12l2.2 2.2 4.4-4.4"/>'),
};
export const img = (src, cls = '') => ({ html: `<img src="${src}" alt="">`, cls });
export const glyph = (k) => ({ html: G[k], cls: '' });

// ---------- draw ----------
// N: { key: { x, z, t, s, ico, a, hx?, hz?, html?, cls?, logo? } }   x right, z toward the viewer
// Z: [ [members], label html, colour, [pad x, pad z], level, extra class? ]
// E: [ order, from, to, label, colour, bend, { dash? } ]   order: a number, a letter, or 'H' (a person acting)
export function draw({ N, Z, E, HW = 20.4, CX = -3.2, lookZ = 1.3, human = '#fb7185' }) {
  const W = innerWidth, H = innerHeight;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(W, H);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  document.body.appendChild(renderer.domElement);
  const labels = new CSS2DRenderer({ element: document.getElementById('labels') });
  labels.setSize(W, H);

  const scene = new THREE.Scene();
  // Orthographic, isometric-style: depth and lighting without perspective stretching the front row.
  const camera = new THREE.OrthographicCamera(-HW, HW, HW * H / W, -HW * H / W, 0.1, 200);
  camera.position.set(CX, 30, 24);
  camera.lookAt(CX, 0, lookZ);

  scene.add(new THREE.HemisphereLight(0xbcd2ff, 0x0b1020, 1.1));
  const key = new THREE.DirectionalLight(0xffffff, 1.4); key.position.set(-6, 14, 10); scene.add(key);
  const grid = new THREE.GridHelper(70, 70, 0x1e293b, 0x111a2c);
  grid.material.transparent = true; grid.material.opacity = 0.55; grid.position.y = -0.02; scene.add(grid);

  const label = (html, cls, pos, styleVars = {}) => {
    const el = document.createElement('div'); el.className = cls; el.innerHTML = inline(html);
    Object.entries(styleVars).forEach(([k, v]) => el.style.setProperty(k, v));
    const o = new CSS2DObject(el); o.position.copy(pos); scene.add(o); el._obj = o; return el;
  };

  // zones: translucent glass platform + glowing rounded outline + pill label at the back-left corner
  function roundedRect(w, d, r) {
    const s = new THREE.Shape(), x = -w / 2, y = -d / 2;
    s.moveTo(x + r, y); s.lineTo(x + w - r, y); s.quadraticCurveTo(x + w, y, x + w, y + r);
    s.lineTo(x + w, y + d - r); s.quadraticCurveTo(x + w, y + d, x + w - r, y + d);
    s.lineTo(x + r, y + d); s.quadraticCurveTo(x, y + d, x, y + d - r);
    s.lineTo(x, y + r); s.quadraticCurveTo(x, y, x + r, y); return s;
  }
  for (const [members, html, colour, [px, pz], level, extra = ''] of Z) {
    const xs = members.map(m => N[m].x), zs = members.map(m => N[m].z);
    const x0 = Math.min(...xs) - px, x1 = Math.max(...xs) + px, z0 = Math.min(...zs) - pz, z1 = Math.max(...zs) + pz;
    const w = x1 - x0, d = z1 - z0, cx = (x0 + x1) / 2, cz = (z0 + z1) / 2, y = 0.03 + level * 0.06;
    const shape = roundedRect(w, d, 0.55);
    const fill = new THREE.Mesh(new THREE.ShapeGeometry(shape, 24),
      new THREE.MeshBasicMaterial({ color: colour, transparent: true, opacity: level ? 0.07 : 0.05, depthWrite: false }));
    fill.rotation.x = -Math.PI / 2; fill.position.set(cx, y, cz); scene.add(fill);
    const pts = shape.getPoints(24).map(p => new THREE.Vector3(p.x, 0, -p.y));
    const line = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: colour, transparent: true, opacity: 0.85 }));
    line.position.set(cx, y + 0.01, cz); scene.add(line);
    label(html, `zone ${extra}`, new THREE.Vector3(x0 + 0.25, y, z0 + 0.12), { '--zc': colour });
  }

  // components: a glowing pedestal under an HTML card
  for (const n of Object.values(N)) {
    const pw = (n.hx || 1.45) * 2, pd = (n.hz || 0.65) * 2;
    const ped = new THREE.Mesh(new RoundedBoxGeometry(pw, 0.28, pd, 4, 0.13),
      new THREE.MeshStandardMaterial({ color: 0x0b1222, roughness: 0.4, metalness: 0.6,
        emissive: new THREE.Color(n.a), emissiveIntensity: 0.05 }));
    const rimLine = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(
        roundedRect(pw + 0.1, pd + 0.1, 0.18).getPoints(10).map(p => new THREE.Vector3(p.x, 0, -p.y))),
      new THREE.LineBasicMaterial({ color: n.a, transparent: true, opacity: 0.7 }));
    rimLine.position.set(n.x, 0.03, n.z); scene.add(rimLine);
    ped.position.set(n.x, 0.16, n.z); scene.add(ped);
    if (n.html) label(n.html, n.cls || 'sb', new THREE.Vector3(n.x, 0.35, n.z));
    else if (n.logo) label(`<div class="ico logo ${n.ico.cls}">${n.ico.html}</div><p>${n.s}</p>`,
               'card logo', new THREE.Vector3(n.x, 0.35, n.z), { '--accent': n.a });
    else label(`<div class="ico ${n.ico.cls}">${n.ico.html}</div><div><h3>${n.t}</h3><p>${n.s}</p></div>`,
               'card', new THREE.Vector3(n.x, 0.35, n.z), { '--accent': n.a });
  }

  // connections: curved glowing tubes (dashed for test-only paths) with an arrowhead and travelling packets
  const glowTex = (() => {
    const c = document.createElement('canvas'); c.width = c.height = 64; const g = c.getContext('2d');
    const r = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    r.addColorStop(0, 'rgba(255,255,255,1)'); r.addColorStop(0.35, 'rgba(255,255,255,.55)'); r.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = r; g.fillRect(0, 0, 64, 64); return new THREE.CanvasTexture(c);
  })();
  function rim(from, to) {   // stop each line at the card's edge, not its centre
    const d = new THREE.Vector3(to.x - from.x, 0, to.z - from.z).normalize();
    const hx = (from.hx || 1.45) + 0.2, hz = (from.hz || 0.65) + 0.2;
    const k = 1 / Math.max(Math.abs(d.x) / hx, Math.abs(d.z) / hz);
    return new THREE.Vector3(from.x + d.x * k, 0.42, from.z + d.z * k);
  }
  const packets = [], edgeLabels = [], curves = [];
  for (const [order, a, b, text, colour, bend, opt = {}] of E) {
    const A = rim(N[a], N[b]), B = rim(N[b], N[a]);
    const mid = A.clone().add(B).multiplyScalar(0.5);
    const side = new THREE.Vector3(-(B.z - A.z), 0, B.x - A.x).normalize();
    const ctrl = mid.clone().add(side.multiplyScalar(bend * 2.2)); ctrl.y = 1.0;
    const curve = new THREE.QuadraticBezierCurve3(A, ctrl, B);
    const mat = new THREE.MeshBasicMaterial({ color: colour, transparent: true, opacity: 0.95 });
    const halo = new THREE.MeshBasicMaterial({ color: colour, transparent: true, opacity: 0.16, depthWrite: false,
      blending: THREE.AdditiveBlending });
    const pieces = opt.dash ? 22 : 1;
    for (let i = 0; i < pieces; i++) {
      if (opt.dash && i % 2) continue;
      const seg = pieces === 1 ? curve : new THREE.CatmullRomCurve3(
        [0, 0.25, 0.5, 0.75, 1].map(u => curve.getPoint((i + u) / pieces)));
      scene.add(new THREE.Mesh(new THREE.TubeGeometry(seg, pieces === 1 ? 64 : 6, 0.035, 8, false), mat));
      scene.add(new THREE.Mesh(new THREE.TubeGeometry(seg, pieces === 1 ? 64 : 6, 0.11, 8, false), halo));
    }
    const tip = curve.getPoint(1), tan = curve.getTangent(1);
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.13, 0.36, 18), mat);
    cone.position.copy(tip).addScaledVector(tan, -0.18);
    cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tan); scene.add(cone);
    const cls = `edge ${colour === human ? 'human' : ''} ${opt.dash ? 'dash' : ''}`;
    const el = label(`<span class="n">${order === 'H' ? G.pbadge : order}</span>${text}`,
          cls, curve.getPoint(0.5).add(new THREE.Vector3(0, 0.25, 0)), { '--ec': colour });
    edgeLabels.push({ el, curve, i: curves.length }); curves.push(curve);
    if (!opt.dash) for (let i = 0; i < 2; i++) {
      const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, color: colour, transparent: true,
        depthWrite: false, blending: THREE.AdditiveBlending }));
      s.scale.setScalar(0.55); scene.add(s); packets.push({ s, curve, off: i / 2 + Math.random() * 0.1 });
    }
  }
  for (const el of document.querySelectorAll('.zone')) el.style.marginLeft = '0';

  // ---------- label placement: candidates slide along the label's own arc and step off it to either side; the
  // one covering the least (cards, zone badges, other labels, other connections) wins. Leftovers are counted.
  const toScreen = (v) => { const p = v.clone().project(camera);
    return { x: (p.x + 1) / 2 * innerWidth, y: (1 - p.y) / 2 * innerHeight }; };
  const area = (a, b) => { const w = Math.min(a.r, b.r) - Math.max(a.l, b.l), h = Math.min(a.b, b.b) - Math.max(a.t, b.t);
    return w > 0 && h > 0 ? w * h : 0; };
  const box = (el, pad = 0) => { const r = el.getBoundingClientRect();
    return { l: r.left - pad, r: r.right + pad, t: r.top - pad, b: r.bottom + pad, el }; };
  const CARDS = '.card, .sb, .kb, .vars';
  function placeLabels() {
    const PAD = 5;
    const solid = [...document.querySelectorAll(`${CARDS}, .zone, #title, #legend`)].map(e => box(e, 2));
    const lines = curves.map(c => c.getSpacedPoints(90).map(toScreen));
    const placed = [];
    const T = [0.5, 0.42, 0.58, 0.34, 0.66, 0.27, 0.73, 0.2, 0.8], OFF = [0, 0.4, -0.4, 0.8, -0.8];
    for (const L of edgeLabels) {
      const w = L.el.offsetWidth, h = L.el.offsetHeight;
      let best = null;
      for (const t of T) for (const off of OFF) {
        const tan = L.curve.getTangent(t), n = new THREE.Vector3(-tan.z, 0, tan.x).normalize();
        const at = L.curve.getPoint(t).addScaledVector(n, off); at.y += 0.25;
        const c = toScreen(at), r = { l: c.x - w / 2 - PAD, r: c.x + w / 2 + PAD, t: c.y - h / 2 - PAD, b: c.y + h / 2 + PAD };
        let hits = 0;
        lines.forEach((pts, i) => { if (i !== L.i) hits += pts.filter(p => p.x > r.l && p.x < r.r && p.y > r.t && p.y < r.b).length; });
        const onSolid = solid.reduce((a, s) => a + area(r, s), 0), onLabels = placed.reduce((a, s) => a + area(r, s), 0);
        const offScreen = (r.l < 0 || r.r > innerWidth || r.t < 0 || r.b > innerHeight) ? 1e6 : 0;
        const score = onSolid * 3 + onLabels * 4 + hits * 900 + offScreen + Math.abs(t - 0.5) * 300 + Math.abs(off) * 450;
        if (!best || score < best.score) best = { score, at, r, onSolid, onLabels, hits };
      }
      L.el._obj.position.copy(best.at); placed.push(best.r);
      L.problem = best.onSolid > 0 || best.onLabels > 0 || best.hits > 0;
    }
    const bad = edgeLabels.filter(L => L.problem).map(L => L.el.textContent.trim());
    const cards = [...document.querySelectorAll(CARDS)].map(e => box(e));
    for (const z of document.querySelectorAll('.zone'))
      if (cards.some(c => area(box(z), c) > 0)) bad.push('zone badge: ' + z.textContent.trim());
    for (let i = 0; i < cards.length; i++) for (let j = i + 1; j < cards.length; j++)
      if (area(cards[i], cards[j]) > 0) bad.push('cards: ' + cards[i].el.textContent.trim().slice(0, 30) + ' / ' + cards[j].el.textContent.trim().slice(0, 30));
    const legend = document.getElementById('legend');
    if (legend) for (const c of cards) if (area(c, box(legend)) > 0) bad.push('legend covers: ' + c.el.textContent.trim().slice(0, 30));
    document.body.dataset.overlaps = bad.length;
    console.log(`LABEL-CHECK overlaps=${bad.length} ${bad.join(' | ')}`);   // read by render_diagrams.sh
  }

  let frames = 0;
  function frame(t) {
    frames++;
    for (const p of packets) p.s.position.copy(p.curve.getPoint(((STILL ? 0.33 : t / 3200) + p.off) % 1));
    renderer.render(scene, camera); labels.render(scene, camera);
    for (const el of document.querySelectorAll('.zone')) el.style.translate = `${el.offsetWidth / 2}px 0`;
    if (frames === 3) { placeLabels(); labels.render(scene, camera); }
    if (!STILL || frames < 90) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  addEventListener('resize', () => {
    camera.top = HW * innerHeight / innerWidth; camera.bottom = -camera.top; camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight); labels.setSize(innerWidth, innerHeight);
  });
}
