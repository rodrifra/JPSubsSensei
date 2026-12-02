/* ============================================================
   CARÁTULA — busca un fichero de imagen en la carpeta de la película
   ============================================================ */
function buscarPoster(files) {
  const exts = /\.(jpe?g|png|webp|gif)$/i;
  const candidatos = files.filter(f => exts.test(f.name));
  if (!candidatos.length) return null;
  const preferido = candidatos.find(f => /poster|cover|folder/i.test(f.name));
  return preferido || candidatos[0];
}

function obtenerPosterUrl(info) {
  if (info.posterUrl !== undefined) return info.posterUrl;
  const poster = buscarPoster(info.files);
  info.posterUrl = poster ? URL.createObjectURL(poster) : null;
  return info.posterUrl;
}

/* ============================================================
   SIDEBAR — colapsar / pin (sin persistencia entre sesiones)
   ============================================================ */
let SIDEBAR_COLLAPSED = false;
let SIDEBAR_PINNED = true;

function toggleSidebarCollapse() {
  SIDEBAR_COLLAPSED = !SIDEBAR_COLLAPSED;
  aplicarEstadoSidebar();
}

function toggleSidebarPin() {
  SIDEBAR_PINNED = !SIDEBAR_PINNED;
  aplicarEstadoSidebar();
}

function aplicarEstadoSidebar() {
  const sb = document.getElementById('sidebar');
  const pinBtn = document.getElementById('pinBtn');
  const collapseBtn = document.getElementById('collapseBtn');
  sb.classList.toggle('collapsed', SIDEBAR_COLLAPSED);
  sb.classList.toggle('unpinned', !SIDEBAR_PINNED);
  sb.classList.remove('hover-peek');
  pinBtn.classList.toggle('active', SIDEBAR_PINNED);
  collapseBtn.textContent = SIDEBAR_COLLAPSED ? '»' : '«';
  collapseBtn.title = SIDEBAR_COLLAPSED ? 'Expandir panel' : 'Colapsar panel';
}

function iniciarHoverPeekSidebar() {
  const sb = document.getElementById('sidebar');
  const zona = document.getElementById('sidebarHoverZone');
  zona.addEventListener('mouseenter', () => {
    if (SIDEBAR_COLLAPSED && !SIDEBAR_PINNED) sb.classList.add('hover-peek');
  });
  sb.addEventListener('mouseleave', () => {
    if (SIDEBAR_COLLAPSED && !SIDEBAR_PINNED) sb.classList.remove('hover-peek');
  });
}

async function pickFolder() {
  // Intentamos primero el input con webkitdirectory (compatible con todos
  // los navegadores, incluido Firefox). Es más fiable que depender de
  // showDirectoryPicker, que solo existe en Chromium.
  const input = document.createElement('input');
  input.type = 'file';
  input.webkitdirectory = true;
  input.multiple = true;

  input.onchange = async (e) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;
    await procesarSeleccion(files);
  };
  input.click();
}

/**
 * Agrupa los ficheros seleccionados por su carpeta contenedora inmediata,
 * usando webkitRelativePath (p.ej. "Estudio/Peli1/gramatica_x_A1.txt").
 * Si la selección es la carpeta de una sola película (ficheros a un nivel
 * de la raíz elegida), da un único grupo, igual que antes. Si es la
 * carpeta raíz de un estudio con subcarpetas, da un grupo por subcarpeta.
 */
function agruparPorCarpeta(files) {
  const grupos = {};
  for (const f of files) {
    const rel = f.webkitRelativePath || f.name;
    const partes = rel.split('/');
    const esCarpetaPlana = partes.length <= 2; // raiz/fichero
    const clave = esCarpetaPlana ? partes[0] : partes.slice(0, -1).join('/');
    const nombreCarpeta = esCarpetaPlana ? partes[0] : partes[partes.length - 2];
    if (!grupos[clave]) grupos[clave] = { nombreCarpeta, files: [] };
    grupos[clave].files.push(f);
  }
  return grupos;
}

async function procesarSeleccion(files) {
  const grupos = agruparPorCarpeta(files);

  // Solo se consideran grupos que realmente tengan ficheros de estudio válidos.
  const validos = {};
  for (const [clave, info] of Object.entries(grupos)) {
    if (Object.keys(detectarNiveles(info.files)).length) validos[clave] = info;
  }

  const claves = Object.keys(validos);
  if (!claves.length) {
    toast('No se encontraron ficheros de estudio válidos en esta carpeta.');
    return;
  }

  if (claves.length === 1) {
    // Carpeta de una sola película: comportamiento de siempre, sin sidebar.
    PELICULAS = {};
    PELICULA_ACTIVA = null;
    document.getElementById('sidebar').style.display = 'none';
    await cargarArchivos(validos[claves[0]].files);
    return;
  }

  // Carpeta de estudio con varias películas: se muestra la sidebar.
  PELICULAS = validos;
  PELICULA_ACTIVA = null;
  document.getElementById('sidebar').style.display = 'flex';
  renderSidebar();

  await seleccionarPelicula(claves.sort()[0]);
}

function renderSidebar() {
  const cont = document.getElementById('movieList');
  const claves = Object.keys(PELICULAS).sort();

  cont.innerHTML = claves.map(clave => {
    const info = PELICULAS[clave];
    const nombreMostrado = info.tituloMostrado || limpiarNombreCarpeta(info.nombreCarpeta);
    const posterUrl = obtenerPosterUrl(info);
    return `<button class="sidebar-item ${clave === PELICULA_ACTIVA ? 'active' : ''}"
      onclick="seleccionarPelicula('${clave.replace(/'/g, "\\'")}')" title="${escapeHtml(nombreMostrado)}">
      ${posterUrl ? `<img class="sidebar-poster" src="${posterUrl}" alt="">` : ''}
      <span class="sidebar-item-title">${escapeHtml(nombreMostrado)}</span>
    </button>`;
  }).join('');

  // Título/año real desde el README, en segundo plano (no bloquea la lista).
  claves.forEach(resolverTituloPelicula);
}

async function resolverTituloPelicula(clave) {
  const info = PELICULAS[clave];
  if (!info || info.tituloMostrado) return;
  const readme = info.files.find(f => /^readme_/i.test(f.name));
  if (!readme) return;
  try {
    const texto = await readme.text();
    const datos = extraerTituloAnio(texto);
    if (datos) {
      info.tituloMostrado = `${datos.titulo} (${datos.anio})`;
      renderSidebar();
      actualizarEtiquetaPelicula(clave);
    }
  } catch (e) {
    console.warn(`No se pudo leer README de '${clave}':`, e);
  }
}

async function seleccionarPelicula(clave) {
  const info = PELICULAS[clave];
  if (!info) return;
  PELICULA_ACTIVA = clave;
  renderSidebar();
  await cargarArchivos(info.files);
  actualizarEtiquetaPelicula(clave);
}

function actualizarEtiquetaPelicula(clave) {
  if (clave !== PELICULA_ACTIVA) return;
  const info = PELICULAS[clave];
  if (!info) return;
  const nombre = info.tituloMostrado || limpiarNombreCarpeta(info.nombreCarpeta);
  document.getElementById('movieLabel').innerHTML = `<strong>${escapeHtml(nombre)}</strong>`;
}

async function cargarArchivos(files) {
  const niveles = detectarNiveles(files);
  const nivelesKeys = Object.keys(niveles);

  if (!nivelesKeys.length) {
    toast('No se encontraron ficheros de estudio válidos en esta carpeta.');
    return;
  }

  MOVIE_FILES = niveles;
  MOVIE_NAME = niveles[nivelesKeys[0]].nombre;

  // Poblar selector de nivel
  const sel = document.getElementById('levelSelect');
  sel.innerHTML = '';
  nivelesKeys.sort().forEach(niv => {
    const opt = document.createElement('option');
    opt.value = niv;
    opt.textContent = niv.replace(/_/g, '.');
    sel.appendChild(opt);
  });
  sel.style.display = nivelesKeys.length > 1 ? 'inline-block' : 'none';

  document.getElementById('movieLabel').innerHTML =
    `<strong>${MOVIE_NAME}</strong>`;

  await cargarNivel(nivelesKeys.sort()[0]);

  document.getElementById('emptyState').style.display = 'none';
  document.getElementById('content').style.display = 'block';
  document.getElementById('tabs').style.display = 'flex';
}

async function onLevelChange() {
  const sel = document.getElementById('levelSelect');
  await cargarNivel(sel.value);
}

async function cargarNivel(nivel) {
  CURRENT_LEVEL = nivel;
  const info = MOVIE_FILES[nivel];

  const [gramTxt, vocabTxt] = await Promise.all([
    info.gramatica.text(),
    info.vocabulario.text(),
  ]);

  GRAMATICA = parseGramatica(gramTxt);
  VOCABULARIO = parseVocabulario(vocabTxt);

  // Categorías de gramática, si existe el fichero generado por generar_quiz.py
  let categoriasPorId = {};
  if (info.categorias) {
    try {
      const catTxt = await info.categorias.text();
      const catArr = JSON.parse(catTxt);
      categoriasPorId = Object.fromEntries(catArr.map(c => [c.id, c.categoria]));
    } catch (e) {
      console.warn('No se pudo parsear categorias_*.json:', e);
    }
  }
  GRAMATICA.forEach(g => { g.categoria = categoriasPorId[g.id] || null; });
  GRAM_FILTRO_CAT = null;
  VOCAB_FILTRO_NIVEL = null;
  renderFiltrosCategoria();

  if (info.readme) {
    const readmeTxt = await info.readme.text();
    README_HTML = parseReadmeMarkdown(readmeTxt);
  } else {
    README_HTML = '<p style="color:var(--text-muted)">No se encontró fichero README para este nivel.</p>';
  }

  // Quiz pregenerado, si existe
  QUIZ_DATA = null;
  if (info.quiz) {
    try {
      const quizTxt = await info.quiz.text();
      QUIZ_DATA = JSON.parse(quizTxt);
    } catch (e) {
      console.warn('No se pudo parsear el quiz pregenerado:', e);
    }
  }

  document.getElementById('readmeContent').innerHTML = README_HTML;
  renderGramatica();
  renderVocabulario();

  toast(`Nivel ${nivel.replace(/_/g, '.')} cargado: ${GRAMATICA.length} patrones, ${VOCABULARIO.length} palabras`);
}

/* ============================================================
   TABS
   ============================================================ */
function switchTab(tab) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === `panel-${tab}`));
}

/* ============================================================
   FILTROS DE CATEGORÍA — gramática
   ============================================================ */
let GRAM_FILTRO_CAT = null;
let VOCAB_FILTRO_NIVEL = null;

function renderFiltrosCategoria() {
  const cont = document.getElementById('catFilters');
  const hayCategorias = GRAMATICA.some(g => g.categoria);

  if (!hayCategorias) {
    cont.innerHTML = `<span class="filter-btn" style="cursor:help;"
      title="Genera categorias_&lt;nombre&gt;_&lt;nivel&gt;.json con generar_quiz.py para activar filtros por categoría">
      Sin categorías disponibles
    </span>`;
    return;
  }

  const presentes = CATEGORIA_ORDEN.filter(cat => GRAMATICA.some(g => g.categoria === cat));

  cont.innerHTML = [
    `<button class="cat-filter-btn ${GRAM_FILTRO_CAT === null ? 'active' : ''}" onclick="setFiltroCategoria(null)">Todos</button>`,
    ...presentes.map(cat => `
      <button class="cat-filter-btn ${GRAM_FILTRO_CAT === cat ? 'active' : ''} cat-${cat}"
        onclick="setFiltroCategoria('${cat}')">${escapeHtml(CATEGORIA_LABELS[cat])}</button>
    `),
  ].join('');
}

function setFiltroCategoria(cat) {
  GRAM_FILTRO_CAT = cat;
  renderFiltrosCategoria();
  renderGramatica();
}

/* ============================================================
   RENDER — GRAMÁTICA
   ============================================================ */
function renderGramatica() {
  const grid = document.getElementById('gramGrid');
  const query = (document.getElementById('gramSearch').value || '').toLowerCase().trim();

  const filtradas = GRAMATICA.filter(g => {
    if (!query) return true;
    if (g.patron.toLowerCase().includes(query)) return true;
    return g.bloques.some(b =>
      b.explicacion.toLowerCase().includes(query) ||
      b.ejemplos.some(e =>
        e.frase_jp.toLowerCase().includes(query) ||
        e.traduccion.toLowerCase().includes(query)
      )
    );
  });

  const conCategoria = filtradas.filter(g => !GRAM_FILTRO_CAT || g.categoria === GRAM_FILTRO_CAT);

  document.getElementById('gramCounter').textContent = `${conCategoria.length} patrones`;

  if (!conCategoria.length) {
    grid.innerHTML = `<div class="empty-list">No hay resultados para "${escapeHtml(query)}"</div>`;
    return;
  }

  grid.innerHTML = conCategoria.map(g => {
    const cat = g.categoria || null;
    const catClass = cat ? `cat-${cat}` : 'cat-sin-datos';
    const catLabel = cat ? CATEGORIA_LABELS[cat] || cat : null;
    return `
    <div class="card ${catClass}">
      <div class="card-head">
        <span class="card-num">${g.id}</span>
        <span class="card-pattern">${escapeHtml(g.patron)}</span>
        ${catLabel
          ? `<span class="cat-badge">${escapeHtml(catLabel)}</span>`
          : `<span class="cat-badge cat-badge-empty" title="Genera categorias_*.json con generar_quiz.py para clasificar este patrón">sin categoría</span>`}
      </div>
      <div class="card-body">
        ${g.bloques.map((b, bi) => {
          const eid = `${g.id}-b${bi}`;
          const visibles = b.ejemplos.slice(0, 1);
          const ocultos = b.ejemplos.slice(1);
          return `
          ${b.explicacion ? `<div class="explanation">${escapeHtml(b.explicacion)}</div>` : ''}
          <div class="examples-label">Ejemplos de la película</div>
          ${visibles.map(e => `
            <div class="example">
              <span class="example-jp">「${escapeHtml(e.frase_jp)}」</span>
              ${e.traduccion ? `<span class="example-es">${escapeHtml(e.traduccion)}</span>` : ''}
              ${e.refs.map(r => `
                <div class="example-meta">
                  <button class="timestamp-btn" onclick="copyTimestamp('${r.ts}', this)" title="Copiar timestamp">${r.ts}</button>
                  <span class="block-ref">bloque ${r.bloque}</span>
                </div>
              `).join('')}
            </div>
          `).join('')}
          ${ocultos.length ? `
            <div class="examples-extra" id="extra-${eid}" style="display:none">
              <div class="divider"></div>
              ${ocultos.map((e, i) => `
                <div class="example">
                  <span class="example-jp">「${escapeHtml(e.frase_jp)}」</span>
                  ${e.traduccion ? `<span class="example-es">${escapeHtml(e.traduccion)}</span>` : ''}
                  ${e.refs.map(r => `
                    <div class="example-meta">
                      <button class="timestamp-btn" onclick="copyTimestamp('${r.ts}', this)" title="Copiar timestamp">${r.ts}</button>
                      <span class="block-ref">bloque ${r.bloque}</span>
                    </div>
                  `).join('')}
                </div>
                ${i < ocultos.length - 1 ? '<div class="divider"></div>' : ''}
              `).join('')}
            </div>
            <button class="ver-mas-btn" id="btn-${eid}" onclick="toggleEjemplos('${eid}')">Ver ${ocultos.length} más</button>
          ` : ''}
        `;}).join('<div class="bloque-divider"></div>')}
      </div>
    </div>
  `;
  }).join('');
}

function toggleEjemplos(eid) {
  const extra = document.getElementById(`extra-${eid}`);
  const btn = document.getElementById(`btn-${eid}`);
  const oculto = extra.style.display === 'none';
  extra.style.display = oculto ? 'block' : 'none';
  const n = extra.querySelectorAll('.example').length;
  btn.textContent = oculto ? 'Ver menos' : `Ver ${n} más`;
}

function copyTimestamp(ts, btn) {
  navigator.clipboard.writeText(ts).then(() => {
    const orig = btn.textContent;
    btn.textContent = '✓ copiado';
    btn.classList.add('ts-copied');
    setTimeout(() => { btn.textContent = orig; btn.classList.remove('ts-copied'); }, 1500);
  });
}

/* ============================================================
   FILTROS DE NIVEL — vocabulario
   ============================================================ */
const NIVEL_ORDEN = ['A1', 'A2.1', 'A2.2', 'A2B1', 'B1.1', 'B1.2', 'B1B2', 'B2'];

function renderFiltrosNivel() {
  const cont = document.getElementById('nivelFilters');
  if (!cont) return;

  // Normalizar niveles presentes (A2_1 → A2.1, etc.)
  const nivelesPresentes = [...new Set(
    VOCABULARIO
      .map(v => v.nivel ? v.nivel.replace(/_/g, '.') : null)
      .filter(Boolean)
  )].sort((a, b) => {
    const ia = NIVEL_ORDEN.indexOf(a);
    const ib = NIVEL_ORDEN.indexOf(b);
    return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
  });

  if (!nivelesPresentes.length) {
    cont.innerHTML = '';
    return;
  }

  cont.innerHTML = [
    `<button class="filter-btn ${VOCAB_FILTRO_NIVEL === null ? 'active' : ''}" onclick="setFiltroNivel(null)">Todos</button>`,
    ...nivelesPresentes.map(niv => `
      <button class="filter-btn ${VOCAB_FILTRO_NIVEL === niv ? 'active' : ''}"
        onclick="setFiltroNivel('${niv}')">${escapeHtml(niv)}</button>
    `),
  ].join('');
}

function setFiltroNivel(niv) {
  VOCAB_FILTRO_NIVEL = niv;
  renderFiltrosNivel();
  renderVocabulario();
}

/* ============================================================
   RENDER — VOCABULARIO
   ============================================================ */
function renderVocabulario() {
  const grid = document.getElementById('vocabGrid');
  const query = (document.getElementById('vocabSearch').value || '').toLowerCase().trim();

  // Renderizar botones de nivel (se recalculan al primer render y cuando cambia el banco)
  renderFiltrosNivel();

  const filtradas = VOCABULARIO.filter(v => {
    // Filtro de nivel: normalizar guion bajo → punto para comparar
    if (VOCAB_FILTRO_NIVEL !== null) {
      const nivNorm = v.nivel ? v.nivel.replace(/_/g, '.') : null;
      if (nivNorm !== VOCAB_FILTRO_NIVEL) return false;
    }
    if (!query) return true;
    return v.palabra_jp.toLowerCase().includes(query) ||
           v.lectura.toLowerCase().includes(query) ||
           v.traduccion.toLowerCase().includes(query);
  });

  document.getElementById('vocabCounter').textContent = `${filtradas.length} palabras`;

  if (!filtradas.length) {
    grid.innerHTML = `<div class="empty-list">No hay resultados${query ? ` para "${escapeHtml(query)}"` : ''}</div>`;
    return;
  }

  grid.innerHTML = filtradas.map((v, vi) => {
    const nivelTag = v.nivel
      ? `<span class="nivel-badge">${escapeHtml(v.nivel.replace(/_/g, '.'))}</span>`
      : '';

    // Acumular variantes en orden hasta llegar a 2 timestamps visibles
    // (la variante que hace superar el límite se muestra completa igualmente).
    let acumulado = 0;
    const visibles = [];
    const ocultos = [];
    for (const va of v.variantes) {
      if (acumulado < 2) { visibles.push(va); acumulado += va.refs.length; }
      else ocultos.push(va);
    }

    const pintaVariante = (va) => `
      <div class="vocab-variant example">
        ${v.variantes.length > 1 ? `<span class="vocab-variant-name">${escapeHtml(va.nombre)}</span>` : ''}
        ${va.nota ? `<div class="vocab-note">${escapeHtml(va.nota)}</div>` : ''}
        ${va.refs.length ? `<div class="vocab-refs">${va.refs.map(r => `
          <div class="example-meta">
            <button class="timestamp-btn" onclick="copyTimestamp('${r.ts}', this)" title="Copiar timestamp">${r.ts}</button>
            <span class="block-ref">bloque ${r.bloque}</span>
          </div>
        `).join('')}</div>` : ''}
      </div>`;

    const eid = `vocab-${vi}`;

    return `
    <div class="card vocab-card">
      <div class="card-head">
        <span class="vocab-word">${escapeHtml(v.palabra_jp)}</span>
        ${v.lectura && v.lectura !== v.palabra_jp ? `<span class="vocab-reading">【${escapeHtml(v.lectura)}】</span>` : ''}
        ${nivelTag}
      </div>
      <div class="card-body">
        <div class="vocab-trans">${escapeHtml(v.traduccion)}</div>
        ${visibles.map(pintaVariante).join('')}
        ${ocultos.length ? `
          <div id="extra-${eid}" style="display:none">${ocultos.map(pintaVariante).join('')}</div>
          <button class="ver-mas-btn" id="btn-${eid}" onclick="toggleEjemplos('${eid}')">Ver ${ocultos.length} más</button>
        ` : ''}
      </div>
    </div>
  `;
  }).join('');
}

function escapeHtml(s) {
  if (s == null) return '';
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

iniciarHoverPeekSidebar();
