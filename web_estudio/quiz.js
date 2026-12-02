/* ============================================================
   QUIZ — lógica de generación de preguntas y UI modal
   ============================================================ */

const OLLAMA_URL = 'http://localhost:11434/api/generate';
const OLLAMA_TAGS_URL = 'http://localhost:11434/api/tags';
const MODEL_FAST = 'gemma4:26b';

let QUIZ_STATE = null;

// Devuelve la nota de vocabulario solo si viene de la variante que coincide
// literalmente con la cabecera (evita notas de otras formas conjugadas,
// p.ej. "私たち" no debe aportar su nota "(plural)" a "私").
function notaCabecera(v) {
  if (!v || !Array.isArray(v.variantes)) return '';
  const exacta = v.variantes.find(x => x.nombre === v.palabra_jp);
  return (exacta && exacta.nota) || '';
}

/* ───────── Detección de Ollama ───────── */
async function ollamaDisponible() {
  try {
    const resp = await fetch(OLLAMA_TAGS_URL, { method: 'GET', signal: AbortSignal.timeout(2500) });
    return resp.ok;
  } catch (e) {
    return false;
  }
}

async function llamarOllama(prompt, temperature = 0.9) {
  const resp = await fetch(OLLAMA_URL, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: MODEL_FAST,
      prompt,
      stream: false,
      think: false,
      keep_alive: 0,
      options: { temperature },
    }),
  });
  if (!resp.ok) throw new Error(`Ollama respondio ${resp.status}`);
  const data = await resp.json();
  return (data.response || '').trim();
}

function extraerListaJSON(resp, clave) {
  let limpio = resp.replace(/```(?:json)?/g, '').trim();
  const m = limpio.match(/\{[\s\S]*\}/);
  if (!m) return [];
  try {
    const datos = JSON.parse(m[0]);
    const lista = datos[clave];
    if (!Array.isArray(lista)) return [];
    return lista.map(x => String(x).trim()).filter(Boolean);
  } catch (e) {
    return [];
  }
}

function extraerObjetosJSON(resp, clave) {
  let limpio = resp.replace(/```(?:json)?/g, '').trim();
  const m = limpio.match(/\{[\s\S]*\}/);
  if (!m) return [];
  try {
    const datos = JSON.parse(m[0]);
    const lista = datos[clave];
    if (!Array.isArray(lista)) return [];
    return lista.filter(x => x && x.palabra_jp && x.lectura && x.traduccion);
  } catch (e) {
    return [];
  }
}

/* ───────── Prompts de generación dinámica ───────── */
const PROMPT_GRAM = (ej, n) => `Eres un profesor de japonés. Genera distractores para un quiz de gramática.

Se muestra una frase en japonés y su traducción correcta al español de España. Genera exactamente ${n} traducciones INCORRECTAS pero plausibles.

Los distractores deben:
- Estar en español de España (vosotros, léxico peninsular)
- Cambiar el matiz gramatical del patrón "${ej.patron}", no solo el vocabulario
- Algunos distractores pueden usar una gramática parecida pero distinta (p.ej. confundir condicional con causal, o pasiva con potencial)
- Tener longitud y registro similares a la traducción correcta
- No ser absurdos ni obviamente descartables

Frase japonesa: ${ej.frase_jp}
Traducción CORRECTA: ${ej.traduccion}
Patrón gramatical: ${ej.patron}

Responde SOLO con JSON, sin texto adicional ni backticks:
{"distractores": ["...", "...", ...]}  (exactamente ${n} elementos)`;

// Modo vocab 1 y sin-kanji: kanji/hiragana → elegir hiragana+traducción
const PROMPT_VOCAB_TRAD = (v, n) => `Eres un profesor de japonés. Genera distractores para un quiz de vocabulario.

Genera exactamente ${n} traducciones INCORRECTAS pero plausibles para esta palabra japonesa, en español de España.

Los distractores deben ser del mismo campo semántico o registro, pero no sinónimos de la traducción correcta. No deben ser absurdos.

Palabra: ${v.palabra_jp} (${v.lectura})
Traducción CORRECTA: ${v.traduccion}
${notaCabecera(v) ? 'Contexto: ' + notaCabecera(v) : ''}

Responde SOLO con JSON, sin texto adicional ni backticks:
{"distractores": ["...", "...", ...]}  (exactamente ${n} elementos)`;

// Modos vocab 2 y 3: hiragana o traducción → elegir la palabra japonesa correcta
const PROMPT_VOCAB_PALABRA = (v, n) => `Eres un profesor de japonés. Genera distractores para un quiz de vocabulario japonés.

Genera exactamente ${n} palabras japonesas INCORRECTAS pero plausiblemente confundibles con la palabra dada.

Los distractores deben confundir al estudiante por:
- Kanjis visualmente similares (mismos radicales o trazos parecidos)
- Lecturas similares en hiragana (fonéticamente parecidas)
- Mismo campo semántico (palabras relacionadas pero distintas)

Todos los distractores deben ser palabras japonesas reales y existentes.

Palabra japonesa: ${v.palabra_jp} (${v.lectura}) — "${v.traduccion}"
${notaCabecera(v) ? 'Contexto: ' + notaCabecera(v) : ''}

Responde SOLO con JSON, sin texto adicional ni backticks:
{"distractores": [{"palabra_jp": "...", "lectura": "...", "traduccion": "..."}, ...]}  (exactamente ${n} elementos)`;

/* ───────── Modos de quiz de vocabulario ───────── */
// modo1: tiene_kanji → pregunta kanji, opciones hiragana+traduccion
// modo2: tiene_kanji → pregunta hiragana, opciones kanji+traduccion
// modo3: tiene_kanji → pregunta traduccion, opciones kanji+hiragana
// modo4: siempre    → pregunta hiragana, opciones traduccion (para sin kanji tb)
const VOCAB_MODOS = [
  { id: 'modo1', label: 'Kanji → Hiragana + Traducción',   soloKanji: true  },
  { id: 'modo2', label: 'Hiragana → Kanji + Traducción',   soloKanji: true  },
  { id: 'modo3', label: 'Traducción → Kanji + Hiragana',   soloKanji: true  },
  { id: 'modo4', label: 'Hiragana → Traducción',           soloKanji: false },
  { id: 'mixto', label: 'Mixto (todos los modos)',         soloKanji: false },
];

/* ───────── Compatibilidad JSON viejo/nuevo + modos viables ───────── */

// JSON nuevo: distractores_traduccion / distractores_palabra
// JSON viejo: distractores (campo plano, solo traducciones)
function getDistractoresTrad(item) {
  if (Array.isArray(item.distractores_traduccion)) return item.distractores_traduccion;
  if (Array.isArray(item.distractores)) return item.distractores;
  return [];
}

function normalizarPalabra(s) {
  return (s || '').replace(/\s+/g, '');
}

function getDistractoresPalabra(item) {
   const lista = Array.isArray(item.distractores_palabra) ? item.distractores_palabra : [];
   const kanjiCorrecto   = normalizarPalabra(item.palabra_jp);
   const lecturaCorrecta = normalizarPalabra(item.lectura);
   return lista.filter(d => {
     const dKanji   = normalizarPalabra(d.palabra_jp);
     const dLectura = normalizarPalabra(d.lectura);
     const dTieneKanjiPropio = dKanji && dKanji !== dLectura;
     if (!dTieneKanjiPropio) {
       // Distractor sin kanji propio: es la misma palabra si coincide la lectura
       return dLectura !== lecturaCorrecta;
     }
     // Distractor con kanji propio: solo es duplicado si coincide kanji Y lectura
     return dKanji !== kanjiCorrecto || dLectura !== lecturaCorrecta;
   });
}

// Modos viables para una entrada según los distractores disponibles en el JSON
function modosViablesParaEntrada(entrada) {
  if (!QUIZ_DATA || !Array.isArray(QUIZ_DATA.vocabulario)) return [];
  const item = QUIZ_DATA.vocabulario.find(q => q.palabra_jp === entrada.palabra_jp);
  if (!item) return [];
  const tieneKanji = entrada.palabra_jp !== entrada.lectura;
  const hayTrad    = getDistractoresTrad(item).length >= 3;
  const hayPalabra = getDistractoresPalabra(item).length >= 3;
  const modos = [];
  if (tieneKanji && hayPalabra) modos.push('modo1');  // necesita distractores_palabra (lectura+trad)
  if (tieneKanji && hayPalabra) modos.push('modo2');
  if (tieneKanji && hayPalabra) modos.push('modo3');
  if (hayTrad)                  modos.push('modo4');  // solo necesita distractores_traduccion
  return modos;
}

// Filtra el banco para que solo entren entradas viables para el modo elegido
// (solo aplica en origen=fichero; en dinámico el LLM genera los distractores)
function filtrarBancoPorModo(banco, modo, origen) {
  if (origen === 'dinamico') return banco;
  return banco.filter(entrada => {
    const viables = modosViablesParaEntrada(entrada);
    if (modo === 'mixto') return viables.length > 0;
    return viables.includes(modo);
  });
}

/* ───────── Construcción del banco de preguntas ───────── */

function flattenGramatica() {
  const flat = [];
  for (const g of GRAMATICA) {
    if (GRAM_FILTRO_CAT !== null && g.categoria !== GRAM_FILTRO_CAT) continue;
    for (const bloque of g.bloques) {
      for (const e of bloque.ejemplos) {
        if (e.frase_jp && e.traduccion) {
          flat.push({ id: g.id, patron: g.patron, frase_jp: e.frase_jp, traduccion: e.traduccion });
        }
      }
    }
  }
  return flat;
}

function flattenVocabulario() {
  return VOCABULARIO.filter(v => {
    if (!v.palabra_jp || !v.traduccion) return false;
    if (VOCAB_FILTRO_NIVEL !== null) {
      const nivNorm = v.nivel ? v.nivel.replace(/_/g, '.') : null;
      if (nivNorm !== VOCAB_FILTRO_NIVEL) return false;
    }
    return true;
  });
}

/* ───────── Apertura del quiz ───────── */

async function openQuiz(tipo) {
  const mount = document.getElementById('quizMount');

  const hayOllama = await ollamaDisponible();
  const hayJSON = QUIZ_DATA && Array.isArray(QUIZ_DATA[tipo]) && QUIZ_DATA[tipo].length > 0;

  if (!hayOllama && !hayJSON) {
    mount.innerHTML = quizOverlayAviso();
    return;
  }

  const banco = tipo === 'gramatica' ? flattenGramatica() : flattenVocabulario();
  if (!banco.length) {
    toast('No hay suficientes entradas para generar un quiz.');
    return;
  }

  QUIZ_STATE = {
    tipo,
    origen: hayOllama ? 'dinamico' : 'fichero',
    modoVocab: 'mixto',
    preguntas: [],
    idx: 0,
    score: 0,
    total: Math.min(10, banco.length),
    banco,
  };

  mount.innerHTML = quizOverlayConfig();
}

function cerrarQuiz() {
  document.getElementById('quizMount').innerHTML = '';
  QUIZ_STATE = null;
}

function setModoVocab(modo) {
  QUIZ_STATE.modoVocab = modo;
  document.querySelectorAll('.quiz-modo-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.modo === modo);
  });
}

/* ───────── Pantalla de aviso (sin Ollama ni fichero) ───────── */
function quizOverlayAviso() {
  return `
  <div class="quiz-overlay" onclick="if(event.target===this) cerrarQuiz()">
    <div class="quiz-box">
      <div class="quiz-header">
        <span class="hanko">先</span>
        <span class="quiz-title">Quiz no disponible</span>
        <button class="quiz-close" onclick="cerrarQuiz()">✕</button>
      </div>
      <div class="quiz-body">
        <p style="font-size:0.88rem; color:var(--text-secondary); line-height:1.6; margin-bottom:1rem;">
          No se detecta un modelo local (Ollama en <code>localhost:11434</code>) y esta carpeta no tiene
          un fichero <code>quiz_*.json</code> pregenerado.
        </p>
        <p style="font-size:0.88rem; color:var(--text-secondary); line-height:1.6;">
          Para estudiar con quiz, arranca Ollama o genera el fichero ejecutando:
        </p>
        <div class="explanation" style="font-family:var(--font-mono); margin-top:0.7rem;">
          python3 generar_quiz.py &lt;carpeta&gt; --nivel ${CURRENT_LEVEL || '&lt;nivel&gt;'}
        </div>
      </div>
    </div>
  </div>`;
}

/* ───────── Pantalla de configuración ───────── */
function quizOverlayConfig() {
  const badge = QUIZ_STATE.origen === 'dinamico'
    ? `<span class="quiz-status-badge ok">Modelo local detectado — preguntas generadas en el momento</span>`
    : `<span class="quiz-status-badge warn">Sin modelo local — usando preguntas pregeneradas</span>`;

  const esVocab = QUIZ_STATE.tipo === 'vocabulario';

  const max = QUIZ_STATE.banco.length;

  let modoSelector = '';
  if (esVocab) {
    modoSelector = `
    <div class="quiz-config" style="margin-top:0.8rem;">
      <label style="margin-bottom:0.4rem; display:block;">Modo de pregunta</label>
      <div class="quiz-modos">
        ${VOCAB_MODOS.map(m => `
          <button class="quiz-modo-btn${m.id === 'mixto' ? ' active' : ''}" data-modo="${m.id}"
            onclick="setModoVocab('${m.id}')">${m.label}</button>
        `).join('')}
      </div>
    </div>`;
  }

  return `
  <div class="quiz-overlay" onclick="if(event.target===this) cerrarQuiz()">
    <div class="quiz-box">
      <div class="quiz-header">
        <span class="hanko">先</span>
        <span class="quiz-title">Quiz de ${esVocab ? 'vocabulario' : 'gramática'}</span>
        <button class="quiz-close" onclick="cerrarQuiz()">✕</button>
      </div>
      <div class="quiz-body">
        ${badge}
        <div class="quiz-config">
          <label>
            Número de preguntas (máx. ${max})
            <input type="number" id="quizNPreguntas" min="1" max="${max}" value="${Math.min(10, max)}">
          </label>
        </div>
        ${modoSelector}
        <button class="btn btn-primary" style="width:100%; padding:0.7rem; margin-top:1rem;" onclick="iniciarQuiz()">Empezar</button>
      </div>
    </div>
  </div>`;
}

/* ───────── Inicio del quiz ───────── */
async function iniciarQuiz() {
  const modo = QUIZ_STATE.modoVocab || 'mixto';
  const bancoFiltrado = QUIZ_STATE.tipo === 'vocabulario'
    ? filtrarBancoPorModo(QUIZ_STATE.banco, modo, QUIZ_STATE.origen)
    : QUIZ_STATE.banco;

  if (!bancoFiltrado.length) {
    toast('No hay entradas con distractores suficientes para este modo.');
    return;
  }

  const n = Math.max(1, Math.min(
    parseInt(document.getElementById('quizNPreguntas').value, 10) || 10,
    bancoFiltrado.length
  ));
  QUIZ_STATE.total = n;

  const elegidas = shuffle([...bancoFiltrado]).slice(0, n);
  QUIZ_STATE.entradas = elegidas;
  QUIZ_STATE.idx = 0;
  QUIZ_STATE.score = 0;

  await mostrarPreguntaActual();
}

function shuffle(arr) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

/* ───────── Determinar modo efectivo para una entrada ───────── */
function resolverModoVocab(entrada) {
  const tieneKanji = entrada.palabra_jp !== entrada.lectura;
  const modo = QUIZ_STATE.modoVocab;

  if (modo === 'mixto') {
    // En fichero: solo modos con distractores disponibles para esta entrada
    // En dinámico: todos los modos compatibles con kanji/no-kanji
    let disponibles;
    if (QUIZ_STATE.origen === 'fichero') {
      disponibles = modosViablesParaEntrada(entrada);
    } else {
      disponibles = tieneKanji ? ['modo1', 'modo2', 'modo3', 'modo4'] : ['modo4'];
    }
    if (!disponibles.length) disponibles = ['modo4']; // fallback de seguridad
    return disponibles[Math.floor(Math.random() * disponibles.length)];
  }
  // Si el modo elegido requiere kanji pero la entrada no lo tiene, caer a modo4
  const def = VOCAB_MODOS.find(m => m.id === modo);
  if (def && def.soloKanji && !tieneKanji) return 'modo4';
  return modo;
}

/* ───────── Render + carga de cada pregunta ───────── */
async function mostrarPreguntaActual() {
  const mount = document.getElementById('quizMount');
  mount.innerHTML = quizOverlayLoading();

  const entrada = QUIZ_STATE.entradas[QUIZ_STATE.idx];

  if (QUIZ_STATE.tipo === 'gramatica') {
    await mostrarPreguntaGramatica(entrada);
  } else {
    await mostrarPreguntaVocabulario(entrada);
  }
}

/* ───────── Pregunta de gramática (sin cambios de lógica) ───────── */
async function mostrarPreguntaGramatica(entrada) {
  let opciones, correcta, contextoExtra;

  if (QUIZ_STATE.origen === 'dinamico') {
    try {
      correcta = entrada.traduccion;
      const prompt = PROMPT_GRAM(entrada, 3);
      const resp = await llamarOllama(prompt, 0.9);
      let distractores = extraerListaJSON(resp, 'distractores');
      if (distractores.length < 3) {
        const resp2 = await llamarOllama(prompt, 0.95);
        distractores = extraerListaJSON(resp2, 'distractores');
      }
      if (distractores.length < 3) throw new Error('Distractores insuficientes');
      opciones = shuffle([correcta, ...distractores.slice(0, 3)]);
      contextoExtra = entrada.patron || '';
    } catch (e) {
      console.warn('Fallo dinamico, intentando fichero:', e);
      const fallback = buscarGramaticaEnFichero(entrada);
      if (!fallback) { mostrarErrorPregunta('No se pudo generar esta pregunta.'); return; }
      ({ correcta, opciones, contextoExtra } = fallback);
    }
  } else {
    const fallback = buscarGramaticaEnFichero(entrada);
    if (!fallback) {
      console.warn('[quiz] Omitiendo gramática sin distractores suficientes:', entrada.frase_jp);
      await siguientePregunta();
      return;
    }
    ({ correcta, opciones, contextoExtra } = fallback);
  }

  renderPregunta({
    preguntaTexto: entrada.frase_jp,
    preguntaLabel: 'Frase',
    opciones,
    correcta,
    contexto: (entrada.id ? entrada.id + ' · ' : '') + contextoExtra,
    renderOpcion: op => escapeHtml(op),
    esCorrecta: (op, c) => op === c,
  });
}

function buscarGramaticaEnFichero(entrada) {
  if (!QUIZ_DATA || !Array.isArray(QUIZ_DATA.gramatica)) return null;
  const item = QUIZ_DATA.gramatica.find(q => q.frase_jp === entrada.frase_jp);
  if (!item || !item.distractores || !item.distractores.length) return null;
  const distractores = shuffle([...item.distractores]).slice(0, 3);
  return {
    correcta: item.traduccion_correcta,
    opciones: shuffle([item.traduccion_correcta, ...distractores]),
    contextoExtra: item.patron || '',
  };
}

/* ───────── Pregunta de vocabulario ───────── */
async function mostrarPreguntaVocabulario(entrada) {
  const modo = resolverModoVocab(entrada);
  QUIZ_STATE.modoActual = modo;

  let opcionesObj, correctaObj, preguntaTexto, contextoExtra;

  if (QUIZ_STATE.origen === 'dinamico') {
    try {
      ({ opcionesObj, correctaObj, preguntaTexto } = await generarPreguntaVocabDinamica(entrada, modo));
      contextoExtra = notaCabecera(entrada);
    } catch (e) {
      console.warn('Fallo dinamico vocab, intentando fichero:', e);
      const fallback = buscarVocabEnFichero(entrada, modo);
      if (!fallback) { mostrarErrorPregunta('No se pudo generar esta pregunta.'); return; }
      ({ opcionesObj, correctaObj, preguntaTexto, contextoExtra } = fallback);
    }
  } else {
    const fallback = buscarVocabEnFichero(entrada, modo);
    if (!fallback) {
      console.warn('[quiz] Omitiendo vocabulario sin distractores suficientes:', entrada.palabra_jp, `(modo ${modo})`);
      await siguientePregunta();
      return;
    }
    ({ opcionesObj, correctaObj, preguntaTexto, contextoExtra } = fallback);
  }

  const modoLabel = VOCAB_MODOS.find(m => m.id === modo)?.label || modo;

  renderPregunta({
    preguntaTexto,
    preguntaLabel: modoLabel,
    opciones: opcionesObj,
    correcta: correctaObj,
    contexto: contextoExtra,
    renderOpcion: op => {
      if (typeof op === 'string') return escapeHtml(op);
      const m = QUIZ_STATE.modoActual;
      if (m === 'modo1') {
        // hiragana — traduccion
        return `<span class="opt-hira">${escapeHtml(op.lectura)}</span><span class="opt-sep"> — </span><span class="opt-trad">${escapeHtml(op.traduccion)}</span>`;
      }
      if (m === 'modo2') {
        // kanji — traduccion (sin hiragana)
        const kanji = op.palabra_jp && op.palabra_jp !== op.lectura ? op.palabra_jp : op.lectura;
        return `<span class="opt-kanji">${escapeHtml(kanji)}</span><span class="opt-sep"> — </span><span class="opt-trad">${escapeHtml(op.traduccion)}</span>`;
      }
      if (m === 'modo3') {
        // kanji hiragana (sin traduccion)
        if (op.palabra_jp && op.palabra_jp !== op.lectura)
          return `<span class="opt-kanji">${escapeHtml(op.palabra_jp)}</span> <span class="opt-hira">${escapeHtml(op.lectura)}</span>`;
        return `<span class="opt-hira">${escapeHtml(op.lectura)}</span>`;
      }
      // modo4: string, ya manejado arriba
      return escapeHtml(op.traduccion || op.lectura || '');
    },
    esCorrecta: (op, c) => {
      if (typeof op === 'string') return op === c;
      return op.palabra_jp === c.palabra_jp && op.lectura === c.lectura;
    },
  });
}

async function generarPreguntaVocabDinamica(entrada, modo) {
  // Modos que necesitan distractores de traduccion: modo1, modo4
  // Modos que necesitan distractores de palabra: modo2, modo3
  const necesitaTrad   = modo === 'modo1' || modo === 'modo4';
  const necesitaPalabra = modo === 'modo2' || modo === 'modo3';

  let distractoresTrad = [], distractoresPalabra = [];

  if (necesitaTrad) {
    const resp = await llamarOllama(PROMPT_VOCAB_TRAD(entrada, 3), 0.9);
    distractoresTrad = extraerListaJSON(resp, 'distractores');
    if (distractoresTrad.length < 3) {
      const resp2 = await llamarOllama(PROMPT_VOCAB_TRAD(entrada, 3), 0.95);
      distractoresTrad = extraerListaJSON(resp2, 'distractores');
    }
    if (distractoresTrad.length < 3) throw new Error('Distractores insuficientes');
  }

  if (necesitaPalabra) {
    const resp = await llamarOllama(PROMPT_VOCAB_PALABRA(entrada, 3), 0.9);
    distractoresPalabra = extraerObjetosJSON(resp, 'distractores');
    if (distractoresPalabra.length < 3) {
      const resp2 = await llamarOllama(PROMPT_VOCAB_PALABRA(entrada, 3), 0.95);
      distractoresPalabra = extraerObjetosJSON(resp2, 'distractores');
    }
    if (distractoresPalabra.length < 3) throw new Error('Distractores insuficientes');
  }

  return construirOpcionesVocab(entrada, modo, distractoresTrad, distractoresPalabra);
}

function buscarVocabEnFichero(entrada, modo) {
  if (!QUIZ_DATA || !Array.isArray(QUIZ_DATA.vocabulario)) return null;
  const item = QUIZ_DATA.vocabulario.find(q => q.palabra_jp === entrada.palabra_jp);
  if (!item) return null;

  const necesitaTrad    = modo === 'modo4';
  const necesitaPalabra = modo === 'modo1' || modo === 'modo2' || modo === 'modo3';

  const distractoresTrad    = necesitaTrad    ? shuffle([...getDistractoresTrad(item)]).slice(0, 3)    : [];
  const distractoresPalabra = necesitaPalabra ? shuffle([...getDistractoresPalabra(item)]).slice(0, 3) : [];

  if (necesitaTrad    && distractoresTrad.length    < 3) return null;
  if (necesitaPalabra && distractoresPalabra.length < 3) return null;

  const { opcionesObj, correctaObj, preguntaTexto } = construirOpcionesVocab(
    { palabra_jp: item.palabra_jp, lectura: item.lectura, traduccion: item.traduccion_correcta, nota: item.nota },
    modo, distractoresTrad, distractoresPalabra
  );
  return { opcionesObj, correctaObj, preguntaTexto, contextoExtra: item.nota || '' };
}

function construirOpcionesVocab(entrada, modo, distractoresTrad, distractoresPalabra) {
  const { palabra_jp, lectura, traduccion } = entrada;
  const correctaObj = { palabra_jp, lectura, traduccion };
  let preguntaTexto, opcionesObj;

  if (modo === 'modo1') {
    // Pregunta: kanji — Opciones: hiragana + traduccion
    // Cada opción incorrecta usa la lectura Y traducción de distractores_palabra
    preguntaTexto = palabra_jp;
    opcionesObj = shuffle([
      { lectura, traduccion },
      ...distractoresPalabra.slice(0, 3).map(d => ({
        lectura: d.lectura,
        traduccion: d.traduccion,
      })),
    ]);
    return { preguntaTexto, opcionesObj, correctaObj: { lectura, traduccion } };
  }

  if (modo === 'modo2') {
    // Pregunta: hiragana — Opciones: kanji + traduccion (sin hiragana)
    preguntaTexto = lectura;
    opcionesObj = shuffle([
      { palabra_jp, lectura, traduccion },
      ...distractoresPalabra.slice(0, 3).map(d => ({
        palabra_jp: d.palabra_jp,
        lectura: d.lectura,
        traduccion: d.traduccion,
      })),
    ]);
    return { preguntaTexto, opcionesObj, correctaObj };
  }

  if (modo === 'modo3') {
    // Pregunta: traduccion — Opciones: kanji + hiragana
    preguntaTexto = traduccion;
    opcionesObj = shuffle([
      { palabra_jp, lectura, traduccion },
      ...distractoresPalabra.slice(0, 3),
    ]);
    return { preguntaTexto, opcionesObj, correctaObj };
  }

  // modo4: Pregunta: hiragana — Opciones: traduccion (string)
  preguntaTexto = lectura;
  opcionesObj = shuffle([traduccion, ...distractoresTrad.slice(0, 3)]);
  return { preguntaTexto, opcionesObj, correctaObj: traduccion };
}

function buscarEnFicheroQuiz(entrada, tipo) {
  // Mantenida por compatibilidad — redirige a las funciones especificas
  if (tipo === 'gramatica') return buscarGramaticaEnFichero(entrada);
  return null;
}

function quizOverlayLoading() {
  return `
  <div class="quiz-overlay">
    <div class="quiz-box">
      <div class="quiz-loading">
        <div class="spinner"></div>
        Generando pregunta...
      </div>
    </div>
  </div>`;
}

function mostrarErrorPregunta(msg) {
  const mount = document.getElementById('quizMount');
  mount.innerHTML = `
  <div class="quiz-overlay" onclick="if(event.target===this) cerrarQuiz()">
    <div class="quiz-box">
      <div class="quiz-header">
        <span class="hanko">先</span>
        <span class="quiz-title">Aviso</span>
        <button class="quiz-close" onclick="cerrarQuiz()">✕</button>
      </div>
      <div class="quiz-body">
        <p style="font-size:0.88rem; color:var(--text-secondary);">${escapeHtml(msg)}</p>
        <button class="btn" style="margin-top:1rem;" onclick="siguientePregunta()">Saltar a la siguiente</button>
      </div>
    </div>
  </div>`;
}

/* ───────── Render genérico de pregunta ───────── */
function renderPregunta({ preguntaTexto, preguntaLabel, opciones, correcta, contexto, renderOpcion, esCorrecta }) {
  const mount = document.getElementById('quizMount');
  const esVocab = QUIZ_STATE.tipo === 'vocabulario';

  // Guardamos estado para usarlo en responder()
  QUIZ_STATE.renderState = { opciones, correcta, esCorrecta };

  mount.innerHTML = `
  <div class="quiz-overlay" onclick="if(event.target===this) cerrarQuiz()">
    <div class="quiz-box">
      <div class="quiz-header">
        <span class="hanko">先</span>
        <span class="quiz-title">Quiz de ${esVocab ? 'vocabulario' : 'gramática'}</span>
        <span class="quiz-progress">${QUIZ_STATE.idx + 1} / ${QUIZ_STATE.entradas.length}</span>
        <button class="quiz-close" onclick="cerrarQuiz()">✕</button>
      </div>
      <div class="quiz-body">
        ${contexto ? `<div class="quiz-source">${escapeHtml(contexto)}</div>` : ''}
        ${preguntaLabel ? `<div class="quiz-modo-label">${escapeHtml(preguntaLabel)}</div>` : ''}
        <div class="quiz-prompt-jp">${escapeHtml(preguntaTexto)}</div>
        <div class="quiz-options" id="quizOptions">
          ${opciones.map((op, i) => `
            <button class="quiz-option" data-idx="${i}" onclick="responder(this)">
              ${renderOpcion(op)}
            </button>
          `).join('')}
        </div>
        <div class="quiz-explain" id="quizExplain"></div>
      </div>
      <div class="quiz-footer">
        <span class="quiz-score">Puntuación: <strong>${QUIZ_STATE.score}</strong> / ${QUIZ_STATE.total}</span>
        <button class="btn btn-primary" id="quizNextBtn" style="display:none;" onclick="siguientePregunta()">
          ${QUIZ_STATE.idx + 1 < QUIZ_STATE.entradas.length ? 'Siguiente →' : 'Ver resultado'}
        </button>
      </div>
    </div>
  </div>`;
}

function responder(btn) {
  const { opciones, correcta, esCorrecta } = QUIZ_STATE.renderState;
  const idx = parseInt(btn.dataset.idx, 10);
  const opElegida = opciones[idx];
  const acierto = esCorrecta(opElegida, correcta);

  const botonesDOM = document.querySelectorAll('#quizOptions .quiz-option');
  botonesDOM.forEach((b, i) => {
    b.disabled = true;
    if (esCorrecta(opciones[i], correcta)) b.classList.add('correct');
  });
  if (!acierto) btn.classList.add('wrong');

  if (acierto) QUIZ_STATE.score++;

  document.getElementById('quizNextBtn').style.display = 'inline-block';
  document.querySelector('.quiz-score').innerHTML =
    `Puntuación: <strong>${QUIZ_STATE.score}</strong> / ${QUIZ_STATE.total}`;
}

async function siguientePregunta() {
  QUIZ_STATE.idx++;
  if (QUIZ_STATE.idx >= QUIZ_STATE.entradas.length) {
    mostrarResultadoFinal();
    return;
  }
  await mostrarPreguntaActual();
}

function mostrarResultadoFinal() {
  const mount = document.getElementById('quizMount');
  const pct = Math.round((QUIZ_STATE.score / QUIZ_STATE.entradas.length) * 100);
  mount.innerHTML = `
  <div class="quiz-overlay" onclick="if(event.target===this) cerrarQuiz()">
    <div class="quiz-box">
      <div class="quiz-header">
        <span class="hanko">先</span>
        <span class="quiz-title">Resultado</span>
        <button class="quiz-close" onclick="cerrarQuiz()">✕</button>
      </div>
      <div class="quiz-result">
        <div class="big">${QUIZ_STATE.score} / ${QUIZ_STATE.entradas.length}</div>
        <p style="color:var(--text-secondary); font-size:0.9rem;">${pct}% de aciertos</p>
      </div>
      <div class="quiz-footer" style="justify-content:center;">
        <button class="btn btn-primary" onclick="openQuiz('${QUIZ_STATE.tipo}')">Repetir quiz</button>
        <button class="btn" onclick="cerrarQuiz()">Cerrar</button>
      </div>
    </div>
  </div>`;
}
