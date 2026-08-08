/* Musica — pantalla inicial
   Partículas en suspensión, ondas al tacto y carga de módulos. */

(() => {
  'use strict';

  const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ── Partículas en suspensión ─────────────────────────── */

  const canvas = document.getElementById('motes');

  if (canvas && !calm) {
    const ctx = canvas.getContext('2d', { alpha: true });
    let motes = [];
    let w = 0, h = 0, raf = 0, last = 0;

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = canvas.clientWidth;
      h = canvas.clientHeight;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const count = Math.round(Math.min(150, (w * h) / 13000));
      motes = Array.from({ length: count }, () => spawn(Math.random() * h));
    };

    const spawn = (y) => ({
      x: Math.random() * w,
      y,
      r: 0.5 + Math.random() * 1.9,
      // las partículas suben despacio, como en agua en calma
      vy: 3 + Math.random() * 11,
      drift: 0.25 + Math.random() * 0.7,
      phase: Math.random() * Math.PI * 2,
      alpha: 0.12 + Math.random() * 0.45
    });

    const frame = (now) => {
      const dt = Math.min((now - last) / 1000, 0.05);
      last = now;

      ctx.clearRect(0, 0, w, h);

      for (const m of motes) {
        m.y -= m.vy * dt;
        m.phase += dt * m.drift;
        const x = m.x + Math.sin(m.phase) * 14;

        if (m.y < -6) Object.assign(m, spawn(h + 6));

        // se apagan al acercarse al fondo oscuro
        const depth = 0.35 + 0.65 * (1 - m.y / h);
        ctx.beginPath();
        ctx.arc(x, m.y, m.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(224, 250, 255, ${m.alpha * depth})`;
        ctx.fill();
      }

      raf = requestAnimationFrame(frame);
    };

    const start = () => { if (!raf) { last = performance.now(); raf = requestAnimationFrame(frame); } };
    const stop  = () => { cancelAnimationFrame(raf); raf = 0; };

    resize();
    start();

    let resizeTimer;
    window.addEventListener('resize', () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(resize, 180);
    });

    document.addEventListener('visibilitychange', () => document.hidden ? stop() : start());
  }

  /* ── Onda al pulsar un módulo ─────────────────────────── */

  const deck = document.getElementById('deck');

  deck?.addEventListener('pointerdown', (e) => {
    if (calm) return;
    const card = e.target.closest('.module');
    if (!card) return;

    const box = card.getBoundingClientRect();
    const size = Math.hypot(box.width, box.height) * 2;
    const ring = document.createElement('span');
    ring.className = 'ripple';
    ring.style.width = ring.style.height = `${size}px`;
    ring.style.left = `${e.clientX - box.left}px`;
    ring.style.top = `${e.clientY - box.top}px`;
    ring.addEventListener('animationend', () => ring.remove());
    card.appendChild(ring);
  });

  /* ── Módulos servidos por el backend ──────────────────── */

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]
  ));

  const card = (m, i) => {
    const vacant = !m.href;
    const tag = vacant ? 'button' : 'a';
    const attrs = vacant
      ? 'type="button" aria-disabled="true"'
      : `href="${esc(m.href)}"`;

    return `
    <${tag} class="module${vacant ? ' module--vacant' : ''}" ${attrs}
            data-tipos="${esc((m.tipos || []).join(','))}">
      <span class="module__glass"></span>
      <span class="module__sheen"></span>
      <span class="module__body">
        <span class="module__index">${String(m.index ?? i + 1).padStart(2, '0')}</span>
        <span class="module__pulso" aria-hidden="true"></span>
        ${vacant ? `<span class="module__slot" aria-hidden="true">
          <svg viewBox="0 0 48 48"><path d="M24 9v30M9 24h30"/></svg>
        </span>` : ''}
        <span class="module__name">${esc(m.name)}</span>
        <span class="module__desc">${esc(m.description || '')}</span>
        <span class="module__foot">
          <span class="module__state">${esc(m.state || (vacant ? 'Sin asignar' : 'Disponible'))}</span>
          <span class="module__arrow" aria-hidden="true">→</span>
        </span>
      </span>
    </${tag}>`;
  };

  // Si el backend está sirviendo la página, la rejilla se construye desde él.
  // Sin backend (file://) se conserva el módulo escrito en el HTML.
  if (deck) {
    fetch('/api/modules', { headers: { Accept: 'application/json' } })
      .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
      .then((data) => {
        const mods = Array.isArray(data?.modules) ? data.modules : [];
        if (!mods.length) return;
        deck.innerHTML = mods.map(card).join('');
        // reparte la emersión de las tarjetas
        deck.querySelectorAll('.module').forEach((el, i) => {
          el.style.animationDelay = `${0.34 + i * 0.11}s`;
        });
        vigilarTrabajos();
      })
      .catch(() => { /* sin backend: se queda el HTML estático */ });
  }

  /* ── Latido de los módulos que están trabajando ───────── */

  function vigilarTrabajos() {
    if (!('EventSource' in window)) return;

    const activos = new Map();  // id del trabajo -> tipo

    const repintar = () => {
      const tipos = new Set(activos.values());
      deck.querySelectorAll('.module').forEach((tarjeta) => {
        const suyos = (tarjeta.dataset.tipos || '').split(',').filter(Boolean);
        tarjeta.classList.toggle('module--activo', suyos.some((t) => tipos.has(t)));
      });
    };

    const fuente = new EventSource('/api/jobs/stream');
    fuente.addEventListener('message', (e) => {
      const d = JSON.parse(e.data);
      if (d.evento === 'trabajo') {
        if (d.estado === 'en_curso') activos.set(d.id, d.tipo);
        else activos.delete(d.id);
      } else if (d.evento === 'borrado') {
        activos.delete(d.id);
      }
      repintar();
    });
  }
})();
