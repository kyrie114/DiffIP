/* =========================================================
   DEEPJUDGE 3D scroll narrative — three.js r128 + GSAP
   ========================================================= */
(function () {
  gsap.registerPlugin(ScrollTrigger);

  /* ---------- Renderer / Scene / Camera ---------- */
  const canvas = document.getElementById('scene');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x060913, 0.028);

  const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 120);
  camera.position.set(0, 1.2, 16);

  /* ---------- Glow sprite texture ---------- */
  function makeGlowTexture() {
    const c = document.createElement('canvas');
    c.width = c.height = 64;
    const ctx = c.getContext('2d');
    const g = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
    g.addColorStop(0, 'rgba(255,255,255,1)');
    g.addColorStop(0.25, 'rgba(255,255,255,0.55)');
    g.addColorStop(0.6, 'rgba(255,255,255,0.12)');
    g.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 64, 64);
    return new THREE.CanvasTexture(c);
  }
  const glowTex = makeGlowTexture();

  /* ---------- Neural network builder ---------- */
  function buildNetwork(opts) {
    const {
      color = 0xffb454,
      scale = 1,
      layers = [9, 15, 20, 15, 9],
      spacingX = 1.5,
      radius = 2.2,
      pointSize = 0.32,
      lineOpacity = 0.14,
      jitter = 0,
      dropRatio = 0,
    } = opts;

    const group = new THREE.Group();
    const positions = [];
    const layerPts = [];

    layers.forEach((n, li) => {
      const pts = [];
      for (let i = 0; i < n; i++) {
        const angle = (i / n) * Math.PI * 2 + li * 0.35;
        const r = radius * (0.55 + 0.45 * Math.sin((i / n) * Math.PI));
        let x = (li - (layers.length - 1) / 2) * spacingX;
        let y = Math.cos(angle) * r * 0.72 + (Math.random() - 0.5) * jitter;
        let z = Math.sin(angle) * r + (Math.random() - 0.5) * jitter;
        if (dropRatio > 0 && Math.random() < dropRatio) continue;
        pts.push(new THREE.Vector3(x, y, z));
        positions.push(x, y, z);
      }
      layerPts.push(pts);
    });

    // points
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    const pMat = new THREE.PointsMaterial({
      color, size: pointSize, map: glowTex,
      transparent: true, opacity: 0.95,
      blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true,
    });
    group.add(new THREE.Points(pGeo, pMat));

    // connections
    const linePos = [];
    for (let li = 0; li < layerPts.length - 1; li++) {
      const a = layerPts[li], b = layerPts[li + 1];
      a.forEach((pa) => {
        // connect to 2 nearest in next layer
        const sorted = b.map(pb => ({ pb, d: pa.distanceTo(pb) })).sort((p, q) => p.d - q.d).slice(0, 2);
        sorted.forEach(s => linePos.push(pa.x, pa.y, pa.z, s.pb.x, s.pb.y, s.pb.z));
      });
    }
    const lGeo = new THREE.BufferGeometry();
    lGeo.setAttribute('position', new THREE.Float32BufferAttribute(linePos, 3));
    const lMat = new THREE.LineBasicMaterial({
      color, transparent: true, opacity: lineOpacity,
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    group.add(new THREE.LineSegments(lGeo, lMat));

    group.userData.mats = [pMat, lMat];
    return group;
  }

  /* ---------- Two confronting models ---------- */
  const victim = buildNetwork({ color: 0xffb454, layers: [10, 16, 22, 16, 10], spacingX: 1.15, radius: 1.9, pointSize: 0.34 });
  victim.position.set(-3.9, 0, 0);
  scene.add(victim);

  const suspect = buildNetwork({ color: 0x4de1e8, layers: [10, 16, 22, 16, 10], spacingX: 1.15, radius: 1.9, pointSize: 0.34, jitter: 0.12 });
  suspect.position.set(3.9, 0, 0);
  scene.add(suspect);

  /* ---------- Ghost copies (threats) ---------- */
  const ghosts = [];
  const ghostDefs = [
    { color: 0xffb454, jitter: 0.35, dropRatio: 0, pos: [7.5, 2.6, -3] },   // finetune: shifted
    { color: 0xffb454, jitter: 0.1, dropRatio: 0.38, pos: [9.2, 0.2, -4.5] }, // prune: holes
    { color: 0x4de1e8, jitter: 0.8, dropRatio: 0, pos: [7.8, -2.4, -3.5] },  // extract: rough rebuild
  ];
  ghostDefs.forEach((d) => {
    const g = buildNetwork({
      color: d.color, layers: [8, 12, 16, 12, 8],
      spacingX: 1.1, radius: 1.7, pointSize: 0.22,
      lineOpacity: 0.08, jitter: d.jitter, dropRatio: d.dropRatio,
    });
    g.position.set(...d.pos);
    g.scale.setScalar(0.85);
    g.traverse(o => { if (o.material) { o.material = o.material.clone(); o.material.opacity = 0; } });
    scene.add(g);
    ghosts.push(g);
  });

  /* ---------- Dust particles ---------- */
  const dustCount = 420;
  const dustPos = new Float32Array(dustCount * 3);
  for (let i = 0; i < dustCount; i++) {
    dustPos[i * 3] = (Math.random() - 0.5) * 36;
    dustPos[i * 3 + 1] = (Math.random() - 0.5) * 18;
    dustPos[i * 3 + 2] = (Math.random() - 0.5) * 26 - 2;
  }
  const dustGeo = new THREE.BufferGeometry();
  dustGeo.setAttribute('position', new THREE.BufferAttribute(dustPos, 3));
  const dust = new THREE.Points(dustGeo, new THREE.PointsMaterial({
    color: 0x6f7fae, size: 0.06, map: glowTex, transparent: true, opacity: 0.5,
    blending: THREE.AdditiveBlending, depthWrite: false,
  }));
  scene.add(dust);

  /* ---------- Probe stream (test cases) ---------- */
  const PROBE_N = 160;
  const probePos = new Float32Array(PROBE_N * 3);
  const probeState = [];
  function resetProbe(i, immediate) {
    const targetLeft = Math.random() > 0.5;
    probeState[i] = {
      t: immediate ? Math.random() : 0,
      speed: 0.25 + Math.random() * 0.5,
      from: new THREE.Vector3(-1.5 + (Math.random() - 0.5) * 3.5, (Math.random() - 0.5) * 2.2, (Math.random() - 0.5) * 6 + 2),
      to: targetLeft
        ? new THREE.Vector3(-4.2 + (Math.random() - 0.5) * 1.6, (Math.random() - 0.5) * 2.4, (Math.random() - 0.5) * 1.6)
        : new THREE.Vector3(4.2 + (Math.random() - 0.5) * 1.6, (Math.random() - 0.5) * 2.4, (Math.random() - 0.5) * 1.6),
      curve: (Math.random() - 0.5) * 1.6,
    };
  }
  for (let i = 0; i < PROBE_N; i++) resetProbe(i, true);
  const probeGeo = new THREE.BufferGeometry();
  probeGeo.setAttribute('position', new THREE.BufferAttribute(probePos, 3));
  const probes = new THREE.Points(probeGeo, new THREE.PointsMaterial({
    color: 0xa78bfa, size: 0.16, map: glowTex, transparent: true, opacity: 0.85,
    blending: THREE.AdditiveBlending, depthWrite: false,
  }));
  scene.add(probes);

  /* ---------- Decision-boundary glow band (soft-edged) ---------- */
  const bandTex = (function () {
    const c = document.createElement('canvas');
    c.width = 128; c.height = 128;
    const ctx = c.getContext('2d');
    const g = ctx.createLinearGradient(0, 0, 128, 0);
    g.addColorStop(0, 'rgba(109,124,255,0)');
    g.addColorStop(0.5, 'rgba(109,124,255,1)');
    g.addColorStop(1, 'rgba(109,124,255,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 128, 128);
    // vertical fade too
    const gv = ctx.createLinearGradient(0, 0, 0, 128);
    gv.addColorStop(0, 'rgba(6,9,19,1)');
    gv.addColorStop(0.5, 'rgba(6,9,19,0)');
    gv.addColorStop(1, 'rgba(6,9,19,1)');
    ctx.globalCompositeOperation = 'destination-out';
    ctx.fillStyle = gv;
    ctx.fillRect(0, 0, 128, 128);
    return new THREE.CanvasTexture(c);
  })();
  const bandGeo = new THREE.PlaneGeometry(6.5, 11, 1, 1);
  const bandMat = new THREE.MeshBasicMaterial({
    color: 0x8b9cff, map: bandTex, transparent: true, opacity: 0.16,
    blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
  });
  const band = new THREE.Mesh(bandGeo, bandMat);
  band.position.set(0, 0, -0.5);
  band.rotation.y = Math.PI / 2.25;
  scene.add(band);

  /* ---------- Camera keyframes ---------- */
  const camKeys = [
    { at: 0.00, pos: [0, 1.0, 13.5], tgt: [0, 0, 0], fov: 50 },
    { at: 0.16, pos: [3.0, 3.2, 16.5], tgt: [2.2, 0.4, -1], fov: 52 },
    { at: 0.34, pos: [-1, 0.5, 12], tgt: [0, 0, 0], fov: 48 },
    { at: 0.52, pos: [4.2, 2.0, 10.5], tgt: [0, 0.5, 0], fov: 46 },
    { at: 0.70, pos: [-3.2, 1.0, 9.5], tgt: [-2.0, 0, 0], fov: 44 },
    { at: 0.86, pos: [0, 2.4, 14], tgt: [0, 0, 0], fov: 50 },
    { at: 1.00, pos: [0, 4.8, 18], tgt: [0, 1, 0], fov: 54 },
  ];
  const camPos = new THREE.Vector3().fromArray(camKeys[0].pos);
  const camTgt = new THREE.Vector3().fromArray(camKeys[0].tgt);
  const tmpA = new THREE.Vector3(), tmpB = new THREE.Vector3();

  function sampleCamera(p) {
    let k0 = camKeys[0], k1 = camKeys[camKeys.length - 1];
    for (let i = 0; i < camKeys.length - 1; i++) {
      if (p >= camKeys[i].at && p <= camKeys[i + 1].at) { k0 = camKeys[i]; k1 = camKeys[i + 1]; break; }
    }
    const span = k1.at - k0.at || 1;
    let t = (p - k0.at) / span;
    t = t * t * (3 - 2 * t); // smoothstep
    tmpA.fromArray(k0.pos).lerp(tmpB.fromArray(k1.pos), t);
    camPos.copy(tmpA);
    tmpA.fromArray(k0.tgt).lerp(tmpB.fromArray(k1.tgt), t);
    camTgt.copy(tmpA);
    camera.fov = k0.fov + (k1.fov - k0.fov) * t;
    camera.updateProjectionMatrix();
  }

  /* ---------- Scroll progress ---------- */
  let scrollP = 0;
  // ?p=0..1 — pin camera progress for headless QA (no scrolling needed)
  const PIN_P = /[?&]p=/.test(location.search) ? parseFloat(new URLSearchParams(location.search).get('p')) : null;
  ScrollTrigger.create({
    trigger: document.body, start: 'top top', end: 'bottom bottom', scrub: true,
    onUpdate: (self) => {
      scrollP = self.progress;
      document.getElementById('progress-fill').style.width = (self.progress * 100).toFixed(2) + '%';
    },
  });
  if (PIN_P !== null && !isNaN(PIN_P)) scrollP = Math.max(0, Math.min(1, PIN_P));

  /* ---------- Ghost reveal on threats ---------- */
  ghosts.forEach((g, i) => {
    const card = document.querySelector(`.threat-card[data-ghost="${i}"]`);
    ScrollTrigger.create({
      trigger: '#threats', start: 'top 75%', once: true,
      onEnter: () => {
        g.children.forEach((c, ci) => {
          gsap.to(c.material, { opacity: ci === 0 ? 0.85 : 0.1, duration: 1.4, ease: 'power2.out', delay: 0.15 * i });
        });
      },
    });
    if (card) {
      card.addEventListener('mouseenter', () => gsap.to(g.scale, { x: 1.06, y: 1.06, z: 1.06, duration: 0.5, ease: 'power2.out' }));
      card.addEventListener('mouseleave', () => gsap.to(g.scale, { x: 0.85, y: 0.85, z: 0.85, duration: 0.5, ease: 'power2.out' }));
    }
  });

  /* ---------- Metric card hover → model pulse ---------- */
  document.querySelectorAll('.metric-card').forEach((card, idx) => {
    card.addEventListener('mouseenter', () => {
      const mat = (idx % 2 === 0 ? victim : suspect).userData.mats[0];
      gsap.fromTo(mat, { opacity: 0.95 }, { opacity: 1, duration: 0.18, yoyo: true, repeat: 3, ease: 'sine.inOut' });
    });
  });

  /* ---------- DOM entrances (from + immediateRender:false keeps text visible
     until the trigger actually fires — no permanent black panels on jump) ---------- */
  const NOANIM = /[?&]noanim/.test(location.search);
  if (!NOANIM) {
    gsap.utils.toArray('.panel-inner > *').forEach((el) => {
      gsap.from(el, {
        y: 36, opacity: 0, duration: 0.9, ease: 'power3.out', immediateRender: false,
        scrollTrigger: { trigger: el, start: 'top 92%', once: true },
      });
    });
  }

  /* ---------- Radar chart ---------- */
  function buildRadar() {
    const svg = document.getElementById('radar');
    const cx = 160, cy = 160, R = 110;
    const axes = ['RobD', 'JSD', 'NOD', 'NAD', 'LOD', 'LAD'];
    const posVals = [0.92, 0.95, 0.90, 0.93, 0.88, 0.91];  // copy (similarity)
    const negVals = [0.22, 0.18, 0.25, 0.20, 0.16, 0.23];  // independent
    const NS = 'http://www.w3.org/2000/svg';

    function pt(i, v) {
      const a = -Math.PI / 2 + (i / axes.length) * Math.PI * 2;
      return [cx + Math.cos(a) * R * v, cy + Math.sin(a) * R * v];
    }
    // rings
    [0.25, 0.5, 0.75, 1].forEach(r => {
      const poly = document.createElementNS(NS, 'polygon');
      poly.setAttribute('points', axes.map((_, i) => pt(i, r).join(',')).join(' '));
      poly.setAttribute('fill', 'none');
      poly.setAttribute('stroke', 'rgba(140,160,210,0.16)');
      svg.appendChild(poly);
    });
    // spokes + labels
    axes.forEach((name, i) => {
      const [x, y] = pt(i, 1);
      const line = document.createElementNS(NS, 'line');
      line.setAttribute('x1', cx); line.setAttribute('y1', cy);
      line.setAttribute('x2', x); line.setAttribute('y2', y);
      line.setAttribute('stroke', 'rgba(140,160,210,0.22)');
      svg.appendChild(line);
      const [lx, ly] = pt(i, 1.18);
      const t = document.createElementNS(NS, 'text');
      t.setAttribute('x', lx); t.setAttribute('y', ly);
      t.setAttribute('fill', '#8B95A8');
      t.setAttribute('font-size', '11');
      t.setAttribute('font-family', 'JetBrains Mono, monospace');
      t.setAttribute('text-anchor', 'middle');
      t.setAttribute('dominant-baseline', 'middle');
      t.textContent = name;
      svg.appendChild(t);
    });
    function makePoly(vals, stroke, fill) {
      const p = document.createElementNS(NS, 'polygon');
      p.setAttribute('points', vals.map((v, i) => pt(i, v).join(',')).join(' '));
      p.setAttribute('fill', fill); p.setAttribute('stroke', stroke);
      p.setAttribute('stroke-width', '2');
      p.style.transformOrigin = '160px 160px';
      svg.appendChild(p);
      return p;
    }
    const negPoly = makePoly(negVals, '#A78BFA', 'rgba(167,139,250,0.18)');
    const posPoly = makePoly(posVals, '#FFB454', 'rgba(255,180,84,0.26)');

  const radarAnim = { trigger: '#verdict', start: 'top 70%', once: true };
  // animate growth on enter
  if (!NOANIM) {
    gsap.from([negPoly, posPoly], {
      scale: 0.1, opacity: 0, transformOrigin: '160px 160px', immediateRender: false,
      duration: 1.3, ease: 'power3.out', stagger: 0.25,
      scrollTrigger: radarAnim,
    });
  }
  }
  buildRadar();

  /* ---------- Stamp ---------- */
  if (!NOANIM) {
    gsap.from('.stamp', {
      scale: 1.8, opacity: 0, rotate: -18, filter: 'blur(8px)', immediateRender: false,
      duration: 0.85, ease: 'back.out(1.6)',
      scrollTrigger: { trigger: '.stamp-wrap', start: 'top 92%', once: true },
    });
  }

  /* ---------- Mouse parallax ---------- */
  const mouse = { x: 0, y: 0, tx: 0, ty: 0 };
  window.addEventListener('mousemove', (e) => {
    mouse.tx = (e.clientX / window.innerWidth - 0.5) * 2;
    mouse.ty = (e.clientY / window.innerHeight - 0.5) * 2;
  });

  /* ---------- Render loop ---------- */
  const clock = new THREE.Clock();
  function tick() {
    const dt = Math.min(clock.getDelta(), 0.05);
    const t = clock.elapsedTime;

    // model idle motion (3/4 facing view, slight sway)
    victim.rotation.y = 0.5 + Math.sin(t * 0.18) * 0.16;
    suspect.rotation.y = -0.5 - Math.sin(t * 0.16) * 0.16;
    victim.position.y = Math.sin(t * 0.5) * 0.12;
    suspect.position.y = Math.cos(t * 0.45) * 0.12;
    ghosts.forEach((g, i) => {
      g.rotation.y = t * (0.12 + i * 0.05) * (i % 2 ? -1 : 1);
      g.position.y = ghostDefs[i].pos[1] + Math.sin(t * 0.6 + i) * 0.18;
    });

    // probes
    const arr = probeGeo.attributes.position.array;
    for (let i = 0; i < PROBE_N; i++) {
      const s = probeState[i];
      s.t += dt * s.speed * (0.35 + 0.65 * Math.sin(scrollP * Math.PI)); // stronger in mid sections
      if (s.t >= 1) resetProbe(i, false);
      const p = probeState[i];
      const k = p.t;
      const x = p.from.x + (p.to.x - p.from.x) * k;
      const y = p.from.y + (p.to.y - p.from.y) * k + Math.sin(k * Math.PI) * p.curve;
      const z = p.from.z + (p.to.z - p.from.z) * k;
      arr[i * 3] = x; arr[i * 3 + 1] = y; arr[i * 3 + 2] = z;
    }
    probeGeo.attributes.position.needsUpdate = true;
    probes.material.opacity = 0.35 + 0.5 * Math.sin(scrollP * Math.PI);

    // dust drift
    dust.rotation.y = t * 0.012;
    band.material.opacity = 0.12 + 0.08 * Math.sin(t * 0.8);

    // camera
    sampleCamera(PIN_P !== null && !isNaN(PIN_P) ? PIN_P : scrollP);
    mouse.x += (mouse.tx - mouse.x) * 0.05;
    mouse.y += (mouse.ty - mouse.y) * 0.05;
    camera.position.copy(camPos);
    camera.position.x += mouse.x * 0.55;
    camera.position.y += -mouse.y * 0.35;
    camera.lookAt(camTgt);

    if (!window.__renderPause) {
      renderer.render(scene, camera);
    }
    if (window.__freezeMode) {
      window.__freezeFrames = (window.__freezeFrames || 0) + 1;
      if (window.__freezeFrames > 40) return; // stop rAF entirely for stable capture
    }
    requestAnimationFrame(tick);
  }
  if (/[?&]freeze/.test(location.search)) window.__freezeMode = true;

  // ?sec=<id> — jump to a section on load (used for headless screenshot QA)
  (function () {
    const params = new URLSearchParams(location.search);
    const sec = params.get('sec');
    if (sec) {
      const jump = () => {
        const el = document.getElementById(sec);
        if (!el) return;
        // Shift content up via transform on #page instead of native scroll: keeps
        // scrollY=0 so the fixed WebGL canvas composites reliably in headless capture.
        const page = document.getElementById('page');
        if (page) page.style.transform = 'translateY(' + (-el.offsetTop) + 'px)';
        if (window.ScrollTrigger) ScrollTrigger.refresh();
      };
      jump();
      window.addEventListener('load', () => { jump(); setTimeout(jump, 120); });
      setTimeout(jump, 60);
    }
  })();
  tick();

  /* ---------- Resize ---------- */
  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    ScrollTrigger.refresh();
  });
})();
