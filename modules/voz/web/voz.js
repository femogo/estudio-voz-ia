/* Módulo de voz — perfiles, lectura y biblioteca. */

(() => {
  'use strict';

  const $ = (sel) => document.querySelector(sel);
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));

  const api = async (url, opciones = {}) => {
    const r = await fetch(url, opciones);
    let cuerpo = null;
    try { cuerpo = await r.json(); } catch { /* sin cuerpo */ }
    if (!r.ok) {
      const d = cuerpo?.detail;
      // Cuando el servidor rechaza ficheros, el motivo concreto de cada uno
      // vale mucho más que el «no se ha podido» genérico.
      if (d?.rechazados?.length) {
        throw new Error(d.rechazados.map((x) => `${x.fichero}: ${x.motivo}`).join(' · '));
      }
      throw new Error(typeof d === 'string' ? d : d?.mensaje || `Error ${r.status}`);
    }
    return cuerpo;
  };

  const aviso = (el, texto, clase = '') => {
    el.textContent = texto;
    el.className = `aviso ${clase}`;
  };

  const reloj = (s) => {
    if (!isFinite(s)) return '--:--';
    const m = Math.floor(s / 60);
    return `${m}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
  };

  const fecha = (iso) => {
    if (!iso) return '';
    const d = new Date(iso);
    return d.toLocaleString('es-ES', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' });
  };

  /* ── Estado de la GPU y de la cola ───────────────────── */

  async function refrescarEstado() {
    try {
      const s = await api('/api/health');
      const partes = [];
      if (s.vram) partes.push(`${s.vram.libre_mb} MB libres`);
      partes.push(s.modelo?.cargado ? 'modelo en VRAM' : 'modelo descargado');
      if (s.cola?.longitud) partes.push(`cola: ${s.cola.longitud}`);
      $('#estado-texto').textContent = partes.join(' · ');
      $('#estado-gpu').classList.toggle('trabajando', Boolean(s.cola?.en_curso));
    } catch {
      $('#estado-texto').textContent = 'servidor no disponible';
    }
  }

  /* ── Reproductor mínimo ──────────────────────────────── */

  function reproductor(url) {
    const caja = document.createElement('div');
    caja.className = 'reproductor';
    caja.innerHTML = `
      <button class="reproductor__boton" type="button" aria-label="Reproducir">▶</button>
      <div class="reproductor__linea"><div class="reproductor__avance"></div></div>
      <span class="reproductor__tiempo">--:--</span>`;

    const audio = new Audio(url);
    const boton = caja.querySelector('.reproductor__boton');
    const linea = caja.querySelector('.reproductor__linea');
    const avance = caja.querySelector('.reproductor__avance');
    const tiempo = caja.querySelector('.reproductor__tiempo');

    boton.addEventListener('click', () => {
      if (audio.paused) {
        document.querySelectorAll('audio').forEach((a) => a !== audio && a.pause());
        audio.play().catch(() => aviso($('#aviso-lectura'), 'El navegador ha bloqueado la reproducción.', 'error'));
      } else {
        audio.pause();
      }
    });
    audio.addEventListener('play', () => { boton.textContent = '❚❚'; boton.classList.add('sonando'); });
    audio.addEventListener('pause', () => { boton.textContent = '▶'; boton.classList.remove('sonando'); });
    audio.addEventListener('ended', () => { avance.style.width = '0'; });
    audio.addEventListener('loadedmetadata', () => { tiempo.textContent = reloj(audio.duration); });
    audio.addEventListener('timeupdate', () => {
      avance.style.width = `${(audio.currentTime / audio.duration) * 100 || 0}%`;
      tiempo.textContent = reloj(audio.duration - audio.currentTime);
    });
    linea.addEventListener('click', (e) => {
      const caja2 = linea.getBoundingClientRect();
      if (audio.duration) audio.currentTime = ((e.clientX - caja2.left) / caja2.width) * audio.duration;
    });

    return caja;
  }

  function pintarReproductores(raiz) {
    raiz.querySelectorAll('[data-audio]').forEach((hueco) => {
      hueco.replaceWith(reproductor(hueco.dataset.audio));
    });
  }

  /* ── Perfiles ────────────────────────────────────────── */

  let perfiles = [];

  const MEDIDAS = [
    ['duracion_s', 'Duración', (v) => `${v.toFixed(1)} s`],
    ['sample_rate', 'Muestreo', (v) => `${(v / 1000).toFixed(1)} kHz`],
    ['snr_db', 'Voz/ruido', (v) => `${v.toFixed(0)} dB`],
    ['ruido_db', 'Ruido', (v) => `${v.toFixed(0)} dBFS`],
    ['saturacion_pct', 'Saturación', (v) => `${v.toFixed(2)} %`],
    ['reverberacion', 'Sala', (v) => v],
    ['silencio_pct', 'Silencio', (v) => `${v.toFixed(0)} %`],
    ['pico', 'Pico', (v) => v.toFixed(2)],
  ];

  const muestraHTML = (perfil, m) => {
    const a = m.analisis || {};
    const medidas = MEDIDAS
      .filter(([clave]) => a[clave] !== undefined && a[clave] !== null)
      .map(([clave, etiqueta, formato]) =>
        `<div class="medida"><dt>${etiqueta}</dt><dd>${esc(formato(a[clave]))}</dd></div>`)
      .join('');

    const consejos = (a.consejos || []).length
      ? `<ul class="motivos motivos--consejo">${a.consejos.map((c) => `<li>${esc(c)}</li>`).join('')}</ul>`
      : '';

    return `
      <div class="muestra">
        <div class="muestra__alto">
          <span class="muestra__nombre" title="${esc(m.original)}">${esc(m.original)}</span>
          <span class="sello sello--${esc(m.veredicto)}">${esc(m.veredicto)}</span>
          <button class="boton boton--mini boton--peligro" data-borrar-muestra="${esc(m.id)}"
                  data-perfil="${esc(perfil.id)}">Borrar</button>
        </div>
        <ul class="motivos">${(a.motivos || []).map((x) => `<li>${esc(x)}</li>`).join('')}</ul>
        ${consejos}
        <dl class="medidas">${medidas}</dl>
        <div data-audio="/api/voz/perfiles/${esc(perfil.id)}/muestras/${esc(m.id)}/audio"></div>
      </div>`;
  };

  function pintarPerfiles() {
    const caja = $('#perfiles');
    if (!perfiles.length) {
      caja.innerHTML = '<p class="vacio">Ningún perfil todavía.</p>';
    } else {
      caja.innerHTML = perfiles.map((p) => `
        <article class="perfil" data-perfil="${esc(p.id)}">
          <div class="perfil__cabeza" role="button" tabindex="0">
            <span class="perfil__flecha" aria-hidden="true">›</span>
            <span class="perfil__nombre">${esc(p.nombre)}</span>
            <span class="perfil__cuenta">${p.muestras.length} audio${p.muestras.length === 1 ? '' : 's'}</span>
          </div>
          <div class="perfil__detalle">
            ${p.notas ? `<p class="panel__nota">${esc(p.notas)}</p>` : ''}
            ${p.muestras.map((m) => muestraHTML(p, m)).join('')}
            <div class="perfil__pie">
              <button class="boton boton--mini boton--peligro" data-borrar-perfil="${esc(p.id)}">
                Borrar el perfil entero
              </button>
            </div>
          </div>
        </article>`).join('');
      pintarReproductores(caja);
    }

    const select = $('#perfil');
    const previo = select.value;
    const usables = perfiles.filter((p) => p.usable);
    select.innerHTML = usables.length
      ? usables.map((p) => `<option value="${esc(p.id)}">${esc(p.nombre)}</option>`).join('')
      : '<option value="">— sube antes un perfil —</option>';
    if (usables.some((p) => p.id === previo)) select.value = previo;
    $('#leer').disabled = !usables.length;
  }

  async function cargarPerfiles() {
    try {
      perfiles = (await api('/api/voz/perfiles')).perfiles;
      pintarPerfiles();
    } catch (e) {
      aviso($('#aviso-perfil'), e.message, 'error');
    }
  }

  /* ── Subida ──────────────────────────────────────────── */

  const entrada = $('#perfil-ficheros');
  const soltar = $('#soltar');
  const ENTIDAD = 'voz.muestra';

  // Se rellena desde /api/limites; hasta entonces, nada de números inventados.
  let limite = null;

  const pesos = (n) => {
    const unidades = ['B', 'KB', 'MB', 'GB'];
    let i = 0;
    while (n >= 1024 && i < unidades.length - 1) { n /= 1024; i += 1; }
    return `${i < 2 ? Math.round(n) : n.toFixed(1).replace('.', ',')} ${unidades[i]}`;
  };

  async function cargarLimites() {
    try {
      const datos = await api('/api/limites');
      limite = datos.entidades?.[ENTIDAD] || null;
      if (!limite) return;
      $('#soltar-ayuda').textContent =
        `${limite.formatos.join(' · ')} — hasta ${pesos(limite.max_fichero)} por fichero, `
        + `${limite.max_ficheros} ficheros por envío`;
    } catch { /* la validación del servidor sigue estando */ }
  }

  const listarElegidos = () => {
    const ficheros = [...entrada.files];
    $('#soltar-lista').innerHTML = ficheros
      .map((f) => {
        const pasado = limite && f.size > limite.max_fichero;
        return `<span class="${pasado ? 'pasado' : ''}">${esc(f.name)} · ${pesos(f.size)}`
          + `${pasado ? ` — supera ${pesos(limite.max_fichero)}` : ''}</span>`;
      })
      .join('<br>');
  };

  entrada.addEventListener('change', listarElegidos);

  /* ── Subida con progreso ─────────────────────────────── */

  const subida = $('#subida');
  const subidaAvance = $('#subida-avance');
  const subidaTexto = $('#subida-texto');

  function mostrarSubida(porcentaje, texto, indeterminado = false) {
    subida.hidden = false;
    subida.classList.toggle('subida--esperando', indeterminado);
    subidaAvance.style.width = indeterminado ? '100%' : `${porcentaje}%`;
    subidaTexto.textContent = texto;
  }

  /** fetch() no informa del progreso de subida; XHR sí. */
  function subir(url, datos, alAvanzar) {
    return new Promise((resolve, reject) => {
      const peticion = new XMLHttpRequest();
      peticion.open('POST', url);
      peticion.responseType = 'json';

      peticion.upload.addEventListener('progress', (e) => {
        if (e.lengthComputable) alAvanzar(e.loaded, e.total);
      });
      peticion.upload.addEventListener('load', () => alAvanzar(-1, -1));

      peticion.addEventListener('load', () => {
        const cuerpo = peticion.response;
        if (peticion.status >= 200 && peticion.status < 300) return resolve(cuerpo);
        const d = cuerpo?.detail;
        if (d?.rechazados?.length) {
          return reject(new Error(d.rechazados.map((x) => `${x.fichero}: ${x.motivo}`).join(' · ')));
        }
        reject(new Error(typeof d === 'string' ? d : d?.mensaje || `Error ${peticion.status}`));
      });
      peticion.addEventListener('error', () =>
        reject(new Error('Se ha cortado la conexión durante la subida.')));
      peticion.addEventListener('abort', () => reject(new Error('Subida cancelada.')));

      peticion.send(datos);
    });
  }

  ['dragenter', 'dragover'].forEach((ev) => soltar.addEventListener(ev, (e) => {
    e.preventDefault();
    soltar.classList.add('encima');
  }));
  ['dragleave', 'drop'].forEach((ev) => soltar.addEventListener(ev, (e) => {
    e.preventDefault();
    soltar.classList.remove('encima');
  }));
  soltar.addEventListener('drop', (e) => {
    if (e.dataTransfer?.files?.length) {
      entrada.files = e.dataTransfer.files;
      listarElegidos();
    }
  });

  $('#alta-perfil').addEventListener('submit', async (e) => {
    e.preventDefault();
    const boton = $('#crear-perfil');
    const nombre = $('#perfil-nombre').value.trim();
    const ficheros = [...entrada.files];

    if (!nombre) return aviso($('#aviso-perfil'), 'Ponle un nombre al perfil.', 'error');
    if (!ficheros.length) return aviso($('#aviso-perfil'), 'Elige al menos un audio.', 'error');

    // Comprobación en el cliente: no tiene sentido empujar 800 MB por la red
    // para que el servidor los rechace al llegar.
    if (limite) {
      if (ficheros.length > limite.max_ficheros) {
        return aviso($('#aviso-perfil'),
          `Has elegido ${ficheros.length} ficheros y el máximo por envío es `
          + `${limite.max_ficheros}.`, 'error');
      }
      const grandes = ficheros.filter((f) => f.size > limite.max_fichero);
      if (grandes.length) {
        return aviso($('#aviso-perfil'),
          grandes.map((f) => `«${f.name}» ocupa ${pesos(f.size)} y el máximo por fichero `
            + `es ${pesos(limite.max_fichero)}.`).join(' '), 'error');
      }
    }

    const datos = new FormData();
    datos.append('nombre', nombre);
    ficheros.forEach((f) => datos.append('ficheros', f));
    const total = ficheros.reduce((suma, f) => suma + f.size, 0);

    boton.disabled = true;
    aviso($('#aviso-perfil'), '');
    mostrarSubida(0, `Subiendo 0 % de ${pesos(total)}`);

    try {
      const r = await subir('/api/voz/perfiles', datos, (subidos) => {
        if (subidos < 0) {
          // Ya está todo arriba; ahora manda ffmpeg, y puede tardar.
          mostrarSubida(100, 'Subido. Analizando el audio…', true);
        } else {
          mostrarSubida(
            Math.round((subidos / total) * 100),
            `Subiendo ${Math.round((subidos / total) * 100)} % de ${pesos(total)}`,
          );
        }
      });

      subida.hidden = true;
      const rechazados = r.rechazados || [];
      aviso(
        $('#aviso-perfil'),
        rechazados.length
          ? `Perfil creado. Descartados: ${rechazados.map((x) => `${x.fichero} (${x.motivo})`).join('; ')}`
          : 'Perfil creado.',
        rechazados.length ? '' : 'bien',
      );
      $('#alta-perfil').reset();
      listarElegidos();
      await cargarPerfiles();
      document.querySelector(`.perfil[data-perfil="${r.perfil.id}"]`)?.classList.add('abierto');
    } catch (err) {
      subida.hidden = true;
      aviso($('#aviso-perfil'), err.message, 'error');
    } finally {
      boton.disabled = false;
    }
  });

  /* ── Interacciones sobre los perfiles ────────────────── */

  $('#perfiles').addEventListener('click', async (e) => {
    const borrarPerfil = e.target.closest('[data-borrar-perfil]');
    if (borrarPerfil) {
      e.stopPropagation();
      const id = borrarPerfil.dataset.borrarPerfil;
      const p = perfiles.find((x) => x.id === id);
      if (!confirm(`¿Borrar el perfil «${p?.nombre}» y sus audios?`)) return;
      await api(`/api/voz/perfiles/${id}`, { method: 'DELETE' }).catch(() => {});
      return cargarPerfiles();
    }

    const borrarMuestra = e.target.closest('[data-borrar-muestra]');
    if (borrarMuestra) {
      const { borrarMuestra: mid, perfil } = borrarMuestra.dataset;
      await api(`/api/voz/perfiles/${perfil}/muestras/${mid}`, { method: 'DELETE' }).catch(() => {});
      return cargarPerfiles();
    }

    const cabeza = e.target.closest('.perfil__cabeza');
    if (cabeza) cabeza.parentElement.classList.toggle('abierto');
  });

  $('#perfiles').addEventListener('keydown', (e) => {
    if ((e.key === 'Enter' || e.key === ' ') && e.target.classList.contains('perfil__cabeza')) {
      e.preventDefault();
      e.target.parentElement.classList.toggle('abierto');
    }
  });

  /* ── Lectura ─────────────────────────────────────────── */

  const texto = $('#texto');

  // Espejo aproximado del troceado del servidor, sólo para orientar.
  const contarFragmentos = (t) => {
    const limpio = t.trim();
    if (!limpio) return 0;
    let n = 0;
    for (const parrafo of limpio.split(/\n\s*\n+/)) {
      for (const frase of parrafo.match(/[^.!?…\n]+[.!?…]*/g) || []) {
        if (frase.trim()) n += Math.max(1, Math.ceil(frase.trim().length / 280));
      }
    }
    return n;
  };

  const actualizarContador = () => {
    $('#contador').textContent = texto.value.length;
    $('#fragmentos').textContent = contarFragmentos(texto.value);
  };
  texto.addEventListener('input', actualizarContador);

  $('#velocidad').addEventListener('input', (e) => {
    $('#velocidad-valor').textContent = `${Number(e.target.value).toFixed(2)}×`;
  });
  $('#expresividad').addEventListener('input', (e) => {
    $('#expresividad-valor').textContent = Number(e.target.value).toFixed(2);
  });
  $('#dado').addEventListener('click', () => {
    $('#semilla').value = Math.floor(Math.random() * 2147483647);
  });

  $('#form-lectura').addEventListener('submit', async (e) => {
    e.preventDefault();
    const boton = $('#leer');
    const semilla = $('#semilla').value;

    if (!texto.value.trim()) return aviso($('#aviso-lectura'), 'Escribe algo que leer.', 'error');
    if (!$('#perfil').value) return aviso($('#aviso-lectura'), 'Hace falta un perfil de voz.', 'error');

    boton.disabled = true;
    aviso($('#aviso-lectura'), 'Encolando…');
    try {
      await api('/api/voz/sintesis', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          texto: texto.value,
          perfil: $('#perfil').value,
          velocidad: Number($('#velocidad').value),
          semilla: semilla === '' ? null : Number(semilla),
          expresividad: Number($('#expresividad').value),
        }),
      });
      aviso($('#aviso-lectura'), 'En la cola. El progreso aparece en la biblioteca.', 'bien');
    } catch (err) {
      aviso($('#aviso-lectura'), err.message, 'error');
    } finally {
      boton.disabled = false;
    }
  });

  /* ── Biblioteca ──────────────────────────────────────── */

  const trabajos = new Map();

  const trabajoHTML = (t) => {
    const e = t.entrada || {};
    const terminado = t.estado === 'terminado';
    return `
      <article class="trabajo trabajo--${esc(t.estado)}" data-trabajo="${esc(t.id)}">
        <div class="trabajo__alto">
          <span class="trabajo__voz">${esc(e.perfil_nombre || 'voz')}</span>
          <span class="sello sello--${terminado ? 'utilizable' : t.estado === 'fallido' ? 'inservible' : 'mejorable'}">
            ${esc(t.estado.replace('_', ' '))}
          </span>
          <span class="trabajo__fecha">${esc(fecha(t.creado))}</span>
        </div>
        <p class="trabajo__texto" title="Pulsa para ver entero">${esc(e.texto || '')}</p>
        ${terminado ? '' : `<div class="barra"><div class="barra__avance" style="width:${t.progreso}%"></div></div>`}
        <div class="trabajo__pie">
          <span class="trabajo__mensaje">${esc(t.mensaje || '')}</span>
          ${terminado ? `<a class="boton boton--mini" href="/api/jobs/${esc(t.id)}/resultado?descargar=true" download>Descargar</a>` : ''}
          <button class="boton boton--mini boton--peligro" data-borrar-trabajo="${esc(t.id)}"
                  ${t.estado === 'en_curso' ? 'disabled' : ''}>Borrar</button>
        </div>
        ${terminado ? `<div data-audio="/api/jobs/${esc(t.id)}/resultado"></div>` : ''}
      </article>`;
  };

  function pintarTrabajos() {
    const caja = $('#trabajos');
    const lista = [...trabajos.values()]
      .filter((t) => t.tipo.startsWith('voz.'))
      .sort((a, b) => (a.creado < b.creado ? 1 : -1));

    if (!lista.length) {
      caja.innerHTML = '<p class="vacio">Todavía no has generado nada.</p>';
      return;
    }
    caja.innerHTML = lista.map(trabajoHTML).join('');
    pintarReproductores(caja);
  }

  $('#trabajos').addEventListener('click', async (e) => {
    const borrar = e.target.closest('[data-borrar-trabajo]');
    if (borrar) {
      const id = borrar.dataset.borrarTrabajo;
      try {
        await api(`/api/jobs/${id}`, { method: 'DELETE' });
        trabajos.delete(id);
        pintarTrabajos();
      } catch (err) {
        aviso($('#aviso-lectura'), err.message, 'error');
      }
      return;
    }
    const parrafo = e.target.closest('.trabajo__texto');
    if (parrafo) parrafo.classList.toggle('entero');
  });

  /* ── Progreso en directo ─────────────────────────────── */

  function escuchar() {
    const fuente = new EventSource('/api/jobs/stream');

    fuente.addEventListener('message', (e) => {
      const dato = JSON.parse(e.data);
      if (dato.evento === 'borrado') {
        trabajos.delete(dato.id);
      } else if (dato.evento === 'trabajo') {
        trabajos.set(dato.id, dato);
      }
      pintarTrabajos();
      refrescarEstado();
    });

    fuente.addEventListener('error', () => {
      // EventSource reintenta solo; si el servidor cayó, se notará en el estado.
      refrescarEstado();
    });
  }

  /* ── Arranque ────────────────────────────────────────── */

  (async () => {
    actualizarContador();
    await cargarLimites();
    await cargarPerfiles();
    try {
      const r = await api('/api/jobs?limite=100');
      r.trabajos.forEach((t) => trabajos.set(t.id, t));
      pintarTrabajos();
    } catch { /* la lista se llenará por SSE */ }
    escuchar();
    refrescarEstado();
    setInterval(refrescarEstado, 6000);
  })();
})();
