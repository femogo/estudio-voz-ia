/* Musica — módulo de canto
   Voces entrenadas, conversión de canciones y de voces secas. */

(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]
  ));

  const estado = {
    opciones: null,
    limites: null,
    perfiles: [],
    voces: [],
    trabajos: new Map(),
    modo: 'cancion',
    fichero: null
  };

  /* ── Utilidades ───────────────────────────────────────── */

  const tamano = (n) => {
    const u = ['B', 'KB', 'MB', 'GB'];
    let i = 0;
    while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return `${i < 2 ? Math.round(n) : n.toFixed(1).replace('.', ',')} ${u[i]}`;
  };

  const reloj = (s) => {
    if (!Number.isFinite(s) || s < 0) return '';
    const m = Math.floor(s / 60);
    if (m >= 60) return `${Math.floor(m / 60)} h ${m % 60} min`;
    if (m >= 1) return `${m} min`;
    return `${Math.round(s)} s`;
  };

  const aviso = (el, texto, clase = '') => {
    el.textContent = texto || '';
    el.className = `aviso${clase ? ' ' + clase : ''}`;
  };

  async function pedir(url, opciones = {}) {
    const r = await fetch(url, opciones);
    let cuerpo = null;
    try { cuerpo = await r.json(); } catch { /* sin cuerpo */ }
    if (!r.ok) {
      const d = cuerpo?.detail;
      throw new Error(
        (typeof d === 'string' ? d : d?.mensaje) || `Error ${r.status}`
      );
    }
    return cuerpo;
  }

  /* ── Arranque ─────────────────────────────────────────── */

  async function arrancar() {
    try {
      const [opciones, limites] = await Promise.all([
        pedir('/api/canto/opciones'),
        pedir('/api/limites')
      ]);
      estado.opciones = opciones;
      estado.limites = limites;
      $('legal').textContent = opciones.aviso;
      pintarParametros();
      if (!opciones.disponible) {
        aviso($('aviso-convertir'),
          'El servicio de conversión de voz no está instalado.', 'error');
      }
    } catch (e) {
      aviso($('aviso-convertir'), e.message, 'error');
    }

    await Promise.all([cargarPerfiles(), cargarVoces()]);
    conectarEventos();
    vigilarTrabajos();
    salud();
    setInterval(salud, 15000);
  }

  /* ── Parámetros y sus explicaciones ───────────────────── */

  function pintarParametros() {
    const o = estado.opciones;
    if (!o) return;

    const sel = $('algoritmo');
    sel.innerHTML = o.algoritmos.map((a) =>
      `<option value="${esc(a.id)}"${a.recomendado ? ' selected' : ''}>${esc(a.id)}${a.recomendado ? ' — recomendado' : ''}</option>`
    ).join('');
    const explicarAlgoritmo = () => {
      const a = o.algoritmos.find((x) => x.id === sel.value);
      $('pista-algoritmo').textContent = a ? a.explicacion : '';
    };
    sel.addEventListener('change', explicarAlgoritmo);
    explicarAlgoritmo();

    for (const [clave, campo] of Object.entries(o.parametros)) {
      const pista = $(`pista-${clave}`);
      if (pista) pista.textContent = campo.explicacion;
      const control = $(clave);
      if (control && campo.por_defecto !== undefined) control.value = campo.por_defecto;
    }

    enlazarDeslizador('transposicion', (v) => {
      const n = Number(v);
      if (n === 0) return 'sin cambio';
      const oct = n % 12 === 0 ? ` (${Math.abs(n) / 12} octava${Math.abs(n) === 12 ? '' : 's'})` : '';
      return `${n > 0 ? '+' : ''}${n} semitono${Math.abs(n) === 1 ? '' : 's'}${oct}`;
    });
    enlazarDeslizador('fuerza', (v) => Number(v).toFixed(2));
    enlazarDeslizador('proteccion', (v) => Number(v).toFixed(2));
    enlazarDeslizador('balance', (v) => {
      const n = Number(v);
      if (Math.abs(n - 0.5) < 0.001) return 'al 50 %';
      return n > 0.5 ? `voz +${Math.round((n - 0.5) * 24)} dB` : `instrumental +${Math.round((0.5 - n) * 24)} dB`;
    });
    enlazarDeslizador('epocas', (v) => v);
    enlazarDeslizador('guardar-cada', (v) => v, 'guardar-valor');
  }

  function enlazarDeslizador(id, formato, salidaId) {
    const control = $(id);
    const salida = $(salidaId || `${id}-valor`);
    if (!control || !salida) return;
    const pintar = () => { salida.textContent = formato(control.value); };
    control.addEventListener('input', pintar);
    pintar();
  }

  /* ── Perfiles ─────────────────────────────────────────── */

  async function cargarPerfiles() {
    try {
      const d = await pedir('/api/canto/perfiles');
      estado.perfiles = d.perfiles || [];
    } catch { estado.perfiles = []; }

    const sel = $('perfil');
    if (!estado.perfiles.length) {
      sel.innerHTML = '<option value="">No hay perfiles</option>';
      $('perfil-pista').textContent =
        'Crea un perfil en el módulo de clonación de voz y vuelve aquí.';
      $('entrenar').disabled = true;
      return;
    }

    sel.innerHTML = estado.perfiles.map((p) =>
      `<option value="${esc(p.id)}"${p.entrenable ? '' : ' disabled'}>${esc(p.nombre)}${p.entrenable ? ` — ${p.minutos} min` : ' — sin material'}</option>`
    ).join('');
    const primero = estado.perfiles.find((p) => p.entrenable);
    if (primero) sel.value = primero.id;
    describirPerfil();
  }

  function perfilActual() {
    return estado.perfiles.find((p) => p.id === $('perfil').value);
  }

  function describirPerfil() {
    const p = perfilActual();
    const caja = $('tesitura');
    if (!p) { caja.hidden = true; return; }

    if (!p.entrenable) {
      $('perfil-pista').textContent =
        'Este perfil no conserva el audio original de sus muestras. Vuelve a subir la ' +
        'grabación desde el módulo de voz para poder entrenar con ella.';
      $('entrenar').disabled = true;
      caja.hidden = true;
      return;
    }

    $('perfil-pista').textContent =
      `${p.minutos} min de material en ${p.con_material} grabación(es).`;
    $('entrenar').disabled = false;
    if (!$('voz-nombre').value) $('voz-nombre').value = p.nombre;

    caja.hidden = false;
    pintarTesitura(p.tono);
  }

  function pintarTesitura(t) {
    const sello = $('tesitura-sello');
    const medidas = $('tesitura-medidas');
    const nota = $('tesitura-aviso');

    if (!t || !t.veredicto) {
      sello.className = 'sello';
      sello.textContent = 'tesitura sin medir';
      medidas.innerHTML = '';
      aviso(nota, '');
      return;
    }

    sello.className = `sello sello--${esc(t.veredicto)}`;
    sello.textContent = t.veredicto === 'canta' ? 'contiene canto'
      : t.veredicto === 'habla' ? 'sólo voz hablada' : 'no medible';

    medidas.innerHTML = [
      ['rango', `${t.rango_st} st`],
      ['tesitura', `${t.grave_nota}–${t.agudo_nota}`],
      ['sostenido', `${t.sostenido_pct} %`],
      ['analizado', reloj(t.analizado_s)]
    ].map(([k, v]) =>
      `<div class="medida"><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`
    ).join('');

    if (t.veredicto === 'canta') {
      aviso(nota, (t.motivos || [])[0] || '', 'bien');
    } else {
      aviso(nota,
        'Este material es de voz hablada. Se puede entrenar igual, pero en las ' +
        'notas agudas el resultado será pobre.');
    }
  }

  async function medirTesitura() {
    const p = perfilActual();
    if (!p) return;
    const boton = $('medir');
    boton.disabled = true;
    boton.textContent = 'Midiendo…';
    try {
      const d = await pedir(`/api/canto/perfiles/${p.id}/tesitura`, { method: 'POST' });
      p.tono = d.tono;
      pintarTesitura(d.tono);
    } catch (e) {
      aviso($('tesitura-aviso'), e.message, 'error');
    } finally {
      boton.disabled = false;
      boton.textContent = 'Medir tesitura';
    }
  }

  /* ── Voces entrenadas ─────────────────────────────────── */

  async function cargarVoces() {
    try {
      const d = await pedir('/api/canto/voces');
      estado.voces = d.voces || [];
    } catch { estado.voces = []; }
    pintarVoces();

    const sel = $('voz');
    const listas = estado.voces.filter((v) => v.lista);
    const anterior = sel.value;
    sel.innerHTML = listas.length
      ? listas.map((v) => `<option value="${esc(v.id)}">${esc(v.nombre)}</option>`).join('')
      : '<option value="">Todavía no hay ninguna voz entrenada</option>';
    if (anterior && listas.some((v) => v.id === anterior)) sel.value = anterior;
    $('convertir').disabled = !listas.length;
  }

  function pintarVoces() {
    const caja = $('voces');
    if (!estado.voces.length) {
      caja.innerHTML = '<p class="vacio">Todavía no has entrenado ninguna voz.</p>';
      return;
    }
    caja.innerHTML = estado.voces.map((v) => {
      const t = v.tono || {};
      const datos = [
        `${v.minutos} min`,
        `${v.epocas} épocas`,
        t.grave_nota ? `${t.grave_nota}–${t.agudo_nota}` : null,
        t.veredicto === 'habla' ? 'sin canto' : null
      ].filter(Boolean);
      return `
      <div class="voz voz--${esc(v.estado)}">
        <div class="voz__cuerpo">
          <span class="voz__nombre">${esc(v.nombre)}</span>
          <p class="voz__datos">${datos.map((d) => `<span>${esc(d)}</span>`).join('')}</p>
        </div>
        <button type="button" class="boton boton--mini boton--peligro"
                data-borrar-voz="${esc(v.id)}">Borrar</button>
      </div>`;
    }).join('');
  }

  /* ── Entrenamiento ────────────────────────────────────── */

  async function lanzarEntrenamiento(e) {
    e.preventDefault();
    const p = perfilActual();
    if (!p) return;

    const boton = $('entrenar');
    boton.disabled = true;
    aviso($('aviso-entrenar'), 'Encolando…');
    try {
      await pedir('/api/canto/entrenamientos', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          perfil: p.id,
          nombre: $('voz-nombre').value.trim(),
          epocas: Number($('epocas').value),
          guardar_cada: Number($('guardar-cada').value),
          separar_musica: $('separar-musica').checked,
          limpiar: $('limpiar').checked
        })
      });
      aviso($('aviso-entrenar'), 'Entrenamiento encolado.', 'bien');
      await cargarVoces();
    } catch (err) {
      aviso($('aviso-entrenar'), err.message, 'error');
    } finally {
      boton.disabled = false;
    }
  }

  /* ── Elección de fichero ──────────────────────────────── */

  function limite() {
    return estado.limites?.entidades?.[estado.opciones?.entidad || 'cancion.pista'];
  }

  function elegirFichero(fichero) {
    estado.fichero = fichero || null;
    const lista = $('soltar-lista');
    if (!fichero) { lista.innerHTML = ''; return; }

    const lim = limite();
    const pasado = lim && fichero.size > lim.max_fichero;
    lista.innerHTML =
      `<span class="${pasado ? 'pasado' : ''}">${esc(fichero.name)} · ${tamano(fichero.size)}` +
      `${pasado ? ` — supera el máximo de ${tamano(lim.max_fichero)}` : ''}</span>`;
    aviso($('aviso-convertir'),
      pasado ? 'Ese fichero no se enviará: pasa del máximo por fichero.' : '',
      pasado ? 'error' : '');
  }

  /* ── Conversión ───────────────────────────────────────── */

  function cambiarModo(modo) {
    estado.modo = modo;
    const esCancion = modo === 'cancion';
    $('tab-cancion').classList.toggle('pestana--activa', esCancion);
    $('tab-voz').classList.toggle('pestana--activa', !esCancion);
    $('tab-cancion').setAttribute('aria-selected', String(esCancion));
    $('tab-voz').setAttribute('aria-selected', String(!esCancion));
    $('campo-balance').hidden = !esCancion;
    $('convertir').textContent = esCancion ? 'Convertir la canción' : 'Convertir la voz';
    $('soltar-texto').textContent = esCancion
      ? 'Arrastra una canción aquí o pulsa para elegir'
      : 'Arrastra una grabación de voz aquí o pulsa para elegir';
  }

  function lanzarConversion(e) {
    e.preventDefault();
    if (!estado.fichero) {
      aviso($('aviso-convertir'), 'Elige primero un audio.', 'error');
      return;
    }
    const lim = limite();
    if (lim && estado.fichero.size > lim.max_fichero) {
      aviso($('aviso-convertir'),
        `«${estado.fichero.name}» ocupa ${tamano(estado.fichero.size)} y el máximo por ` +
        `fichero es ${tamano(lim.max_fichero)}.`, 'error');
      return;
    }

    const datos = new FormData();
    datos.append('voz', $('voz').value);
    datos.append('fichero', estado.fichero);
    datos.append('transposicion', $('transposicion').value);
    datos.append('algoritmo', $('algoritmo').value);
    datos.append('fuerza', $('fuerza').value);
    datos.append('proteccion', $('proteccion').value);
    if (estado.modo === 'cancion') datos.append('balance', $('balance').value);

    const destino = estado.modo === 'cancion'
      ? '/api/canto/canciones' : '/api/canto/voces-secas';

    // XMLHttpRequest y no fetch: hace falta el progreso real de la subida,
    // que con canciones de cientos de MB es lo único que se ve un buen rato.
    const xhr = new XMLHttpRequest();
    const caja = $('subida');
    const barra = $('subida-avance');
    const texto = $('subida-texto');

    caja.hidden = false;
    caja.classList.remove('subida--esperando');
    $('convertir').disabled = true;
    aviso($('aviso-convertir'), '');

    xhr.upload.addEventListener('progress', (ev) => {
      if (!ev.lengthComputable) return;
      const pct = Math.round(ev.loaded / ev.total * 100);
      barra.style.width = `${pct}%`;
      texto.textContent = `subiendo · ${pct} % de ${tamano(ev.total)}`;
    });

    xhr.upload.addEventListener('load', () => {
      caja.classList.add('subida--esperando');
      barra.style.width = '100%';
      texto.textContent = 'el servidor está recibiendo el audio…';
    });

    xhr.addEventListener('load', () => {
      caja.hidden = true;
      caja.classList.remove('subida--esperando');
      barra.style.width = '0%';
      $('convertir').disabled = false;
      let cuerpo = null;
      try { cuerpo = JSON.parse(xhr.responseText); } catch { /* sin cuerpo */ }
      if (xhr.status >= 200 && xhr.status < 300) {
        aviso($('aviso-convertir'), 'Encolado.', 'bien');
        elegirFichero(null);
        $('pista').value = '';
      } else {
        const d = cuerpo?.detail;
        aviso($('aviso-convertir'),
          (typeof d === 'string' ? d : d?.mensaje) || `Error ${xhr.status}`, 'error');
      }
    });

    xhr.addEventListener('error', () => {
      caja.hidden = true;
      $('convertir').disabled = false;
      aviso($('aviso-convertir'), 'No se ha podido enviar el audio.', 'error');
    });

    xhr.open('POST', destino);
    xhr.send(datos);
  }

  /* ── Trabajos ─────────────────────────────────────────── */

  const MIOS = new Set(['canto.cancion', 'canto.voz', 'canto.entrenamiento']);

  const NOMBRES = {
    'canto.cancion': 'Canción',
    'canto.voz': 'Voz seca',
    'canto.entrenamiento': 'Entrenamiento'
  };

  function vigilarTrabajos() {
    pedir('/api/jobs?limite=60')
      .then((d) => {
        for (const t of (d.trabajos || []).filter((x) => MIOS.has(x.tipo))) {
          estado.trabajos.set(t.id, t);
        }
        pintarTrabajos();
      })
      .catch(() => {});

    if (!('EventSource' in window)) return;
    const fuente = new EventSource('/api/jobs/stream');
    fuente.addEventListener('message', (ev) => {
      const d = JSON.parse(ev.data);
      if (d.evento === 'borrado') { estado.trabajos.delete(d.id); pintarTrabajos(); return; }
      if (d.evento !== 'trabajo' || !MIOS.has(d.tipo)) return;

      const antes = estado.trabajos.get(d.id);
      estado.trabajos.set(d.id, d);
      pintarTrabajos();

      // Al acabar un entrenamiento la lista de voces cambia.
      if (d.tipo === 'canto.entrenamiento' && antes?.estado !== d.estado &&
          ['terminado', 'fallido', 'cancelado'].includes(d.estado)) {
        cargarVoces();
        cargarPerfiles();
      }
      if (d.estado === 'terminado' && d.tipo !== 'canto.entrenamiento') {
        cargarPiezas(d.id);
      }
    });
  }

  const piezas = new Map();

  async function cargarPiezas(id) {
    try {
      const d = await pedir(`/api/jobs/${id}/ficheros`);
      piezas.set(id, d.ficheros || []);
      pintarTrabajos();
    } catch { /* se queda sin la lista */ }
  }

  function pintarTrabajos() {
    const caja = $('trabajos');
    const lista = [...estado.trabajos.values()]
      .sort((a, b) => (b.creado || '').localeCompare(a.creado || ''));

    if (!lista.length) {
      caja.innerHTML = '<p class="vacio">Todavía no has convertido nada.</p>';
      return;
    }

    caja.innerHTML = lista.map((t) => {
      const activo = t.estado === 'en_curso' || t.estado === 'pendiente';
      const nombre = t.entrada?.nombre || t.entrada?.voz_nombre || NOMBRES[t.tipo];
      const det = t.detalle || {};

      let epocas = '';
      if (t.tipo === 'canto.entrenamiento' && det.epoca) {
        const resto = det.restante_s ? ` · quedan ~${reloj(det.restante_s)}` : '';
        epocas = `<p class="epocas">época ${det.epoca} de ${det.epocas}${resto}</p>`;
      }

      const archivos = (piezas.get(t.id) || []);
      const enlaces = t.estado === 'terminado' && archivos.length
        ? `<div class="piezas">${archivos.map((f) =>
            `<a class="pieza${f.principal ? ' pieza--principal' : ''}"
                href="/api/jobs/${esc(t.id)}/ficheros/${encodeURIComponent(f.nombre)}"
                target="_blank" rel="noopener">${esc(f.nombre.replace(/\.wav$/, ''))}</a>`
          ).join('')}</div>`
        : '';

      return `
      <article class="trabajo trabajo--${esc(t.estado)}">
        <div class="trabajo__alto">
          <span class="trabajo__voz">${esc(NOMBRES[t.tipo])} · ${esc(nombre)}</span>
          <span class="trabajo__fecha">${esc((t.creado || '').replace('T', ' ').slice(0, 16))}</span>
        </div>
        ${activo ? `<div class="barra"><div class="barra__avance" style="width:${t.progreso}%"></div></div>` : ''}
        ${epocas}
        <div class="trabajo__pie">
          <span class="trabajo__mensaje">${esc(t.mensaje || '')}</span>
          ${activo
            ? `<button type="button" class="boton boton--mini" data-cancelar="${esc(t.id)}">Cancelar</button>`
            : `<button type="button" class="boton boton--mini boton--peligro" data-borrar="${esc(t.id)}">Borrar</button>`}
        </div>
        ${enlaces}
      </article>`;
    }).join('');

    // Los terminados que aún no tienen su lista de ficheros la piden.
    for (const t of lista) {
      if (t.estado === 'terminado' && t.tipo !== 'canto.entrenamiento' && !piezas.has(t.id)) {
        piezas.set(t.id, []);
        cargarPiezas(t.id);
      }
    }
  }

  /* ── Estado de la GPU ─────────────────────────────────── */

  async function salud() {
    try {
      const d = await pedir('/api/health');
      const v = d.vram;
      const cargado = d.modelo?.cargado;
      $('estado-texto').textContent = v
        ? `${cargado ? cargado + ' · ' : ''}${v.usada_mb} / ${v.total_mb} MB`
        : 'sin GPU';
      $('estado-gpu').classList.toggle('trabajando', Boolean(d.cola?.en_curso));
    } catch {
      $('estado-texto').textContent = 'sin conexión';
    }
  }

  /* ── Eventos ──────────────────────────────────────────── */

  function conectarEventos() {
    $('perfil').addEventListener('change', describirPerfil);
    $('medir').addEventListener('click', medirTesitura);
    $('form-entrenar').addEventListener('submit', lanzarEntrenamiento);
    $('form-convertir').addEventListener('submit', lanzarConversion);
    $('tab-cancion').addEventListener('click', () => cambiarModo('cancion'));
    $('tab-voz').addEventListener('click', () => cambiarModo('voz'));

    $('pista').addEventListener('change', (e) => elegirFichero(e.target.files[0]));

    const zona = $('soltar');
    ['dragenter', 'dragover'].forEach((n) => zona.addEventListener(n, (e) => {
      e.preventDefault(); zona.classList.add('encima');
    }));
    ['dragleave', 'drop'].forEach((n) => zona.addEventListener(n, (e) => {
      e.preventDefault(); zona.classList.remove('encima');
    }));
    zona.addEventListener('drop', (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) { $('pista').files = e.dataTransfer.files; elegirFichero(f); }
    });

    document.addEventListener('click', async (e) => {
      const cancelar = e.target.closest('[data-cancelar]');
      if (cancelar) {
        cancelar.disabled = true;
        try { await pedir(`/api/jobs/${cancelar.dataset.cancelar}/cancelar`, { method: 'POST' }); }
        catch (err) { aviso($('aviso-convertir'), err.message, 'error'); cancelar.disabled = false; }
        return;
      }

      const borrar = e.target.closest('[data-borrar]');
      if (borrar) {
        try {
          await pedir(`/api/jobs/${borrar.dataset.borrar}`, { method: 'DELETE' });
          estado.trabajos.delete(borrar.dataset.borrar);
          pintarTrabajos();
        } catch (err) { aviso($('aviso-convertir'), err.message, 'error'); }
        return;
      }

      const voz = e.target.closest('[data-borrar-voz]');
      if (voz) {
        try {
          await pedir(`/api/canto/voces/${voz.dataset.borrarVoz}`, { method: 'DELETE' });
          await cargarVoces();
        } catch (err) { aviso($('aviso-entrenar'), err.message, 'error'); }
      }
    });
  }

  arrancar();
})();
