/* ============================================================
   PARSERS — convierten el texto plano de cada fichero en datos
   ============================================================ */

/**
 * Parsea el fichero de gramática.
 * Formato esperado:
 *   [G-01] patrón
 *     → Explicación: texto
 *     → Ejemplo: 「frase jp」(traducción es) - bloque N [hh:mm:ss]
 * Devuelve lista de { id, patron, ejemplos: [{explicacion, frase_jp, traduccion, bloque, ts}] }
 */
function parseGramatica(texto) {
  const entradas = [];
  let actual = null;

  const lineas = texto.split(/\r?\n/);
  for (const lineaRaw of lineas) {
    const linea = lineaRaw.trimEnd();

    const mHead = linea.match(/^\[G-(\d+)\]\s+(.+)$/);
    if (mHead) {
      if (actual && actual.bloques.some(b => b.ejemplos.length)) entradas.push(actual);
      actual = { id: `G-${mHead[1].padStart(2, '0')}`, patron: mHead[2].trim(), bloques: [] };
      continue;
    }
    if (!actual) continue;

    const trimmed = linea.trim();
    if (trimmed.startsWith('→ Explicación:')) {
      const texto_exp = trimmed.slice('→ Explicación:'.length).trim();
      actual.bloques.push({ explicacion: texto_exp, ejemplos: [] });
      continue;
    }
    if (trimmed.startsWith('→ Ejemplo:')) {
      const contenido = trimmed.slice('→ Ejemplo:'.length).trim();
      const mJp = contenido.match(/「([^」]+)」/);
      const mEs = contenido.match(/」\s*\(([^)]+)\)/);
      const refs = [];
      const reRef = /(\d+)\s*\[(\d{1,2}:\d{2}:\d{2})\]/g;
      let mRef;
      while ((mRef = reRef.exec(contenido)) !== null) {
        refs.push({ bloque: mRef[1], ts: mRef[2] });
      }
      if (mJp) {
        // Si no hay bloque aún, crear uno sin explicación
        if (!actual.bloques.length) actual.bloques.push({ explicacion: "", ejemplos: [] });
        actual.bloques.at(-1).ejemplos.push({
          frase_jp: mJp[1].trim(),
          traduccion: mEs ? mEs[1].trim() : "",
          refs: refs,
        });
      }
    }
  }
  if (actual && actual.bloques.some(b => b.ejemplos.length)) entradas.push(actual);
  return entradas;
}

/**
 * Parsea el fichero de vocabulario.
 * Formato esperado:
 *   漢字【lectura】- "traducción"
 *     → Nota: texto
 *     → bloque N [hh:mm:ss] ... (puede haber varias líneas de referencia)
 * Devuelve lista de { palabra_jp, lectura, traduccion, nota, refs: [texto] }
 */
function parseVocabulario(texto) {
  const entradas = [];
  let actual = null;

  const lineas = texto.split(/\r?\n/);
  for (const lineaRaw of lineas) {
    const linea = lineaRaw.trimEnd();
    if (!linea.trim()) continue;

    const mHead = linea.match(/^([^→\s][^\-\[]*?)(?:【([^】]*)】)?\s*-\s*"(.+?)"(?:\|([A-Za-z0-9._]+))?$/);
    if (mHead) {
      if (actual && vocabValido(actual)) entradas.push(actual);
      const palabra = mHead[1].trim();
      actual = {
        palabra_jp: palabra,
        lectura: mHead[2] ? mHead[2].trim() : palabra,
        traduccion: mHead[3].trim(),
        nivel: mHead[4] ? mHead[4].trim() : null,
        variantes: [],
      };
      continue;
    }
    if (!actual) continue;

    const trimmed = linea.trim();

    // Línea que no es cabecera-con-traducción ni continuación (→): probablemente
    // una cabecera sin traducción (el LLM debería evitarlas, pero por si acaso)
    // -- cierra la entrada actual para que sus "→" no se cuelguen de la anterior.
    if (!trimmed.startsWith('→')) {
      if (vocabValido(actual)) entradas.push(actual);
      actual = null;
      continue;
    }

    // Formato antiguo: → Nota: suelta -> variante implícita = la propia palabra
    if (trimmed.startsWith('→ Nota:')) {
      let v = actual.variantes.find(x => x.nombre === actual.palabra_jp);
      if (!v) { v = { nombre: actual.palabra_jp, nota: "", refs: [] }; actual.variantes.push(v); }
      if (!v.nota) v.nota = trimmed.slice('→ Nota:'.length).trim();
      continue;
    }

    // Formato nuevo: → variante: bloque N [ts], bloque M [ts] (nota opcional)
    // También cubre el formato antiguo sin variante: → bloque N [ts]
    if (trimmed.startsWith('→')) {
      const contenido = trimmed.slice(1).trim();
      const mVar = contenido.match(/^([^:]+):\s*(.*)$/);
      const nombreVar = mVar ? mVar[1].trim() : actual.palabra_jp;
      const resto = mVar ? mVar[2] : contenido;

      let v = actual.variantes.find(x => x.nombre === nombreVar);
      if (!v) { v = { nombre: nombreVar, nota: "", refs: [] }; actual.variantes.push(v); }

      const reRef = /(\d+)\s*\[(\d{1,2}:\d{2}:\d{2})\]/g;
      let mRef;
      while ((mRef = reRef.exec(resto)) !== null) {
        v.refs.push({ bloque: mRef[1], ts: mRef[2] });
      }
      const mNota = resto.match(/\(([^)]+)\)\s*$/);
      if (mNota && !v.nota) v.nota = mNota[1].split(';')[0].trim();
    }
  }
  if (actual && vocabValido(actual)) entradas.push(actual);
  return entradas;
}

function vocabValido(e) {
  const trad = e.traduccion.trim().toLowerCase();
  if (e.palabra_jp.length === 1 && !e.variantes.some(v => v.nota)) return false;
  if (['ah', 'oh', 'eh', 'hm', 'hmm', 'mm'].includes(trad)) return false;
  return true;
}

/**
 * Convierte el markdown sencillo del README en HTML básico.
 * Cubre: ###/##/# encabezados, **bold**, *italic*, listas con *, líneas ---
 */
function parseReadmeMarkdown(texto) {
  const lineas = texto.split(/\r?\n/);
  let html = "";
  let enLista = false;

  const inline = (s) => s
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/(?<!\*)\*([^*]+?)\*(?!\*)/g, '<em>$1</em>')
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\$\\rightarrow\$/g, '→')
    .replace(/\$([^$]+)\$/g, '$1');

  for (const linea of lineas) {
    const t = linea.trim();
    if (!t) {
      if (enLista) { html += '</ul>'; enLista = false; }
      continue;
    }
    if (t === '***' || t === '---') {
      if (enLista) { html += '</ul>'; enLista = false; }
      html += '<hr>';
      continue;
    }
    let m;
    if ((m = t.match(/^#{1,3}\s+(.+)$/))) {
      if (enLista) { html += '</ul>'; enLista = false; }
      const nivel = t.match(/^#+/)[0].length;
      const tag = nivel === 1 ? 'h1' : 'h2';
      html += `<${tag}>${inline(m[1])}</${tag}>`;
      continue;
    }
    if ((m = t.match(/^\*\s+(.+)$/))) {
      if (!enLista) { html += '<ul>'; enLista = true; }
      html += `<li>${inline(m[1])}</li>`;
      continue;
    }
    if (enLista) { html += '</ul>'; enLista = false; }
    html += `<p>${inline(t)}</p>`;
  }
  if (enLista) html += '</ul>';
  return html;
}

/**
 * Busca en el README la convención de primera línea `# Título (Año)`.
 * Devuelve { titulo, anio } o null si el README no sigue esa convención
 * (p.ej. README antiguos generados antes de adoptarla).
 */
function extraerTituloAnio(readmeTexto) {
  const primeraLineaNoVacia = readmeTexto.split(/\r?\n/).find(l => l.trim());
  if (!primeraLineaNoVacia) return null;
  const m = primeraLineaNoVacia.trim().match(/^#\s+(.+?)\s*\((\d{4})\)\s*$/);
  if (!m) return null;
  return { titulo: m[1].trim(), anio: m[2] };
}

/**
 * Fallback cuando el README no tiene aún la línea de título/año: limpia un
 * nombre de carpeta típico de release (puntos/guiones bajos, resolución,
 * fuente, códec, audio, grupo de release entre corchetes) para que se vea
 * razonable en la lista de películas.
 */
function limpiarNombreCarpeta(nombre) {
  let s = nombre;

  // Conservar el año si aparece, para añadirlo al final tras la limpieza.
  const mAnio = s.match(/(?:^|[.\s_-])(19\d{2}|20\d{2})(?:[.\s_-]|$)/);
  const anio = mAnio ? mAnio[1] : null;

  // Grupo de release entre corchetes: [YTS.MX], [rartv], etc.
  s = s.replace(/\[[^\]]*\]/g, ' ');

  // Etiquetas técnicas comunes de releases.
  const tags = /\b(2160p|1080p|720p|480p|WEBRip|WEB-?DL|BluRay|BRRip|HDRip|DVDRip|HDTV|x264|x265|H\.?264|H\.?265|HEVC|AAC(?:\d(?:\.\d)?)?|AC3|DTS(?:-HD)?|TrueHD|MP3|10bit|REMUX|YIFY|YTS(?:\.MX)?)\b/gi;
  s = s.replace(tags, ' ');

  if (anio) s = s.replace(anio, ' ');

  s = s.replace(/[._]+/g, ' ').replace(/-+/g, ' ');
  s = s.replace(/\s{2,}/g, ' ').trim();

  return anio ? `${s} (${anio})` : s;
}

/**
 * Detecta los niveles disponibles a partir de la lista de ficheros de una carpeta.
 * Espera nombres tipo: gramatica_<nombre>_<nivel>.txt
 * Devuelve { nivel: { nombre, gramatica, vocabulario, readme, quiz } }
 */
function detectarNiveles(fileList) {
  const niveles = {};
  // El nivel sigue el vocabulario Marugoto/JLPT: A1, A2.1, A2.2, A2B1, B1.1, B1.2...
  // Se acepta tanto notación con punto (A2.2) como con guion bajo (A2_2), que es
  // como a veces llega en nombres de fichero por evitar el punto.
  const re = /^(gramatica|vocabulario|readme|quiz|categorias)_(.+)_(A1|A2[._]1|A2[._]2|A2B1|B1[._]1|B1[._]2|B1B2|B2)\.(txt|json)$/;
  for (const file of fileList) {
    const m = file.name.match(re);
    if (!m) continue;
    const [, tipo, nombre, nivel] = m;
    if (!niveles[nivel]) niveles[nivel] = { nombre };
    niveles[nivel][tipo] = file;
  }
  // Solo niveles con al menos gramática y vocabulario
  const validos = {};
  for (const [niv, info] of Object.entries(niveles)) {
    if (info.gramatica && info.vocabulario) validos[niv] = info;
  }
  return validos;
}

/* ============================================================
   CATEGORÍAS DE GRAMÁTICA — deben coincidir con CATEGORIAS_GRAMATICA
   en generar_quiz.py
   ============================================================ */
const CATEGORIA_LABELS = {
  verbal:        'Verbal',
  condicional:   'Condicional',
  adjetival:     'Adjetival',
  nominal:       'Nominal',
  pasiva:        'Pasiva',
  potencial:     'Potencial',
  cambio_estado: 'Cambio de estado',
  modal:         'Modal',
  particula:     'Partícula',
  otros:         'Otros',
};
const CATEGORIA_ORDEN = Object.keys(CATEGORIA_LABELS);
