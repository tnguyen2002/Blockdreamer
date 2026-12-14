// The textcraft web demo: a 3D view of a build that goes up block by block, a gallery of the model's builds,
// and (when TEXTCRAFT_API is set on the page) a prompt box that asks the model for a new one.
/* global fetch, requestAnimationFrame */
global.THREE = require('three')
const THREE = global.THREE
const { OrbitControls } = require('three/examples/jsm/controls/OrbitControls.js')
const { Viewer, WorldView } = require('prismarine-viewer/viewer')
const { Vec3 } = require('vec3')

const VERSION = '1.20.1'
const World = require('prismarine-world')(VERSION)
const Chunk = require('prismarine-chunk')(VERSION)
const Block = require('prismarine-block')(VERSION)
const mcData = require('minecraft-data')(VERSION)
const stateId = require('../../render/viewer/states.js').makeStateId(mcData, Block)

const GROUND_Y = 64 // world y of the build's y = 0 layer
const MARGIN = 4 // grass around the footprint
const PLAINS = mcData.biomesByName.plains.id
const GRASS = stateId('grass_block[snowy=false]')
const DIRT = stateId('dirt')

const $ = id => document.getElementById(id)

// an empty chunk, plains everywhere (biome 0 would tint the grass brown)
function newChunk () {
  const chunk = new Chunk()
  for (let y = chunk.minY; y < chunk.minY + chunk.worldHeight; y += 4) {
    for (let x = 0; x < 16; x += 4) for (let z = 0; z < 16; z += 4) chunk.setBiome(new Vec3(x, y, z), PLAINS)
  }
  return chunk
}

// ---- the scene ---------------------------------------------------------------------------------------------

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true }) // the page's dark background shows through
renderer.setClearColor(0x000000, 0)
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
renderer.setSize(window.innerWidth, window.innerHeight)
document.body.prepend(renderer.domElement)

const viewer = new Viewer(renderer)
viewer.setVersion(VERSION)
viewer.scene.background = null
viewer.camera.far = 2000
viewer.camera.updateProjectionMatrix()

const controls = new OrbitControls(viewer.camera, renderer.domElement)
controls.enableDamping = true
controls.autoRotate = true
controls.autoRotateSpeed = 0.5
controls.maxPolarAngle = Math.PI * 0.49 // never below the ground
let idleTimer = null
controls.addEventListener('start', () => { controls.autoRotate = false; clearTimeout(idleTimer) })
controls.addEventListener('end', () => { idleTimer = setTimeout(() => { controls.autoRotate = true }, 8000) })

window.addEventListener('resize', () => {
  renderer.setSize(window.innerWidth, window.innerHeight)
  viewer.camera.aspect = window.innerWidth / window.innerHeight
  viewer.camera.updateProjectionMatrix()
})


// ---- the hologram look -------------------------------------------------------------------------------------
// While a build goes up it is drawn as the mod draws it in game: see-through, with faint outlines, inside a
// thin box. Once it is complete it fades to solid. The build starts at GROUND_Y, a section boundary, so every
// section mesh at or above it holds build blocks only and the grass below keeps the normal look.

const HOLO_OPACITY = 0.55
const EDGE_OPACITY = 0.22
const holo = { on: false, fade: 1 } // fade: 1 is the full hologram look, 0 solid
const holoMat = new THREE.MeshLambertMaterial({
  vertexColors: true, transparent: true, opacity: HOLO_OPACITY, depthWrite: false, alphaTest: 0.1
})
const edgeMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: EDGE_OPACITY, depthWrite: false })
const edges = new Map() // section key -> { mesh, lines }
const boxMat = new THREE.LineBasicMaterial({ color: 0x9fe6ff, transparent: true, opacity: 0.7 })
const box = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1)), boxMat)
box.visible = false
viewer.scene.add(box)

/** Give the build's section meshes the hologram or the solid look, as `holo` says. Runs every frame. */
function dressSections () {
  const solid = viewer.world.material
  holoMat.map = solid.map
  const live = holo.on || holo.fade > 0
  holoMat.opacity = HOLO_OPACITY + (1 - HOLO_OPACITY) * (1 - holo.fade)
  edgeMat.opacity = EDGE_OPACITY * holo.fade
  boxMat.opacity = 0.7 * holo.fade
  box.visible = live && box.userData.set === true
  for (const [key, mesh] of Object.entries(viewer.world.sectionMeshs)) {
    if (+key.split(',')[1] < GROUND_Y) continue
    const e = edges.get(key)
    if (e && e.mesh !== mesh) { e.lines.geometry.dispose(); edges.delete(key) } // the section was meshed again
    if (live) {
      mesh.material = holoMat
      if (!edges.has(key)) {
        const lines = new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry, 1), edgeMat)
        mesh.add(lines)
        edges.set(key, { mesh, lines })
      }
    } else {
      mesh.material = solid
      if (edges.has(key)) { const { lines } = edges.get(key); mesh.remove(lines); lines.geometry.dispose(); edges.delete(key) }
    }
  }
  for (const [key, e] of edges) if (!viewer.world.sectionMeshs[key]) { e.lines.geometry.dispose(); edges.delete(key) }
}

/** The thin box around the build (build coordinates, inclusive). */
function holoBox (min, max) {
  const size = [0, 1, 2].map(k => max[k] - min[k] + 1)
  box.scale.set(size[0], size[1], size[2])
  box.position.set(min[0] - stage.cx + size[0] / 2, GROUND_Y + min[1] + size[1] / 2, min[2] - stage.cz + size[2] / 2)
  box.userData.set = true
}

function holoStart () {
  holo.on = true
  holo.fade = 1
  box.userData.set = false
}

/** Fade from the hologram to the solid build over `ms`. */
function holoEnd (token, ms = 700) {
  holo.on = false
  const t0 = performance.now()
  const step = now => {
    if (token !== showing) return
    holo.fade = Math.max(0, 1 - (now - t0) / ms)
    if (holo.fade > 0) requestAnimationFrame(step)
  }
  requestAnimationFrame(step)
}

;(function frame () {
  requestAnimationFrame(frame)
  controls.update()
  viewer.update()
  dressSections()
  renderer.render(viewer.scene, viewer.camera)
})()

// ---- showing a build ---------------------------------------------------------------------------------------

let showing = 0 // bumped by each gallery pick and live build: an older one stops touching the scene
let stage = null // { cx, cz, ground } of the build on show

/** Clear the world and lay grass under the given footprint (build coordinates), then frame the camera on it. */
async function setStage (min, max) {
  const cx = Math.floor((min[0] + max[0]) / 2)
  const cz = Math.floor((min[2] + max[2]) / 2)
  viewer.setVersion(VERSION) // clears the world; the workers need the version again after a reset
  box.userData.set = false
  const world = new World(newChunk)
  for (let x = min[0] - MARGIN; x <= max[0] + MARGIN; x++) {
    for (let z = min[2] - MARGIN; z <= max[2] + MARGIN; z++) {
      await world.setBlockStateId(new Vec3(x - cx, GROUND_Y - 2, z - cz), DIRT)
      await world.setBlockStateId(new Vec3(x - cx, GROUND_Y - 1, z - cz), GRASS)
    }
  }
  const reach = Math.max(max[0] - min[0], max[2] - min[2]) / 2 + MARGIN
  const center = new Vec3(0, GROUND_Y, 0)
  const view = new WorldView(world, Math.ceil(reach / 16) + 1, center)
  viewer.listen(view)
  await view.init(center)
  stage = { cx, cz }
  frame(min, max)
}

/** Aim the camera at a box of the build (build coordinates), from above one corner. */
function frame (min, max) {
  const reach = Math.max(max[0] - min[0], max[2] - min[2]) / 2 + MARGIN
  const height = max[1] - min[1] + 1
  const d = Math.max(reach * 2, height) * 1.25 + 12
  const x = (min[0] + max[0]) / 2 - stage.cx
  const z = (min[2] + max[2]) / 2 - stage.cz
  controls.target.set(x, GROUND_Y + min[1] + height * 0.3, z)
  viewer.camera.position.set(x + d * 0.62, GROUND_Y + d * 0.5, z + d * 0.62)
}

/** Place blocks ([x, y, z, stateId] in build coordinates) a few each frame, lowest first, over about `seconds`. */
function placeOver (blocks, seconds, token) {
  const order = blocks.slice().sort((a, b) => a[1] - b[1])
  return new Promise(resolve => {
    let i = 0
    let last = performance.now()
    const perMs = order.length / (seconds * 1000)
    const step = now => {
      if (token !== showing) return resolve(false)
      const n = Math.max(1, Math.round((now - last) * perMs))
      last = now
      for (const end = Math.min(order.length, i + n); i < end; i++) {
        const [x, y, z, id] = order[i]
        viewer.setBlockStateId(new Vec3(x - stage.cx, GROUND_Y + y, z - stage.cz), id)
      }
      if (i < order.length) requestAnimationFrame(step)
      else resolve(true)
    }
    requestAnimationFrame(step)
  })
}

/** A build file ({palette, blocks: [[x, y, z, i]]}) as [x, y, z, stateId], with its bounds. */
function resolve (build) {
  const ids = build.palette.map(b => stateId(b))
  const air = new Set(['air', 'cave_air', 'void_air'].map(n => mcData.blocksByName[n].defaultState))
  const blocks = []
  const min = [Infinity, Infinity, Infinity]
  const max = [-Infinity, -Infinity, -Infinity]
  for (const [x, y, z, i] of build.blocks) {
    const id = ids[i]
    if (id == null || air.has(id)) continue
    blocks.push([x, y, z, id])
    const p = [x, y, z]
    for (let k = 0; k < 3; k++) { min[k] = Math.min(min[k], p[k]); max[k] = Math.max(max[k], p[k]) }
  }
  return { blocks, min, max }
}

function caption (prompt, meta) {
  $('prompt').textContent = prompt
  $('meta').textContent = meta || ''
}

async function show (build, meta, token) {
  const { blocks, min, max } = resolve(build)
  if (!blocks.length) return
  await setStage(min, max)
  if (token !== showing) return
  caption(build.prompt, meta)
  holoStart()
  holoBox(min, max)
  const seconds = Math.min(7, Math.max(2.5, blocks.length / 2500))
  if (await placeOver(blocks, seconds, token)) setTimeout(() => holoEnd(token), 400) // the last sections mesh first
}

// ---- the gallery -------------------------------------------------------------------------------------------

let gallery = []

// ?slideshow: the page plays the gallery on its own, one build after another, with no prompt box
const SLIDESHOW = /[?&]slideshow\b/.test(location.search)
const HOLD_MS = 7000 // how long a finished build stays on show before the next one
let advance = null

async function pick (entry) {
  if (liveAbort) liveAbort.abort()
  clearTimeout(advance)
  const token = ++showing // a newer pick or live build takes over the scene
  for (const b of $('gallery').children) b.classList.toggle('on', b.dataset.id === entry.id)
  for (const b of $('mine').children) b.classList.remove('on')
  if (!SLIDESHOW) history.replaceState(null, '', `#${entry.id}`)
  $('status').textContent = 'Loading a build the model wrote…'
  const build = await fetch(`builds/${entry.id}.json`).then(r => r.json())
  if (token !== showing) return
  $('status').textContent = ''
  await show(build, `${entry.blocks.toLocaleString()} blocks · ${entry.size.join(' × ')}`, token)
  if (SLIDESHOW && token === showing) {
    const next = gallery[(gallery.indexOf(entry) + 1) % gallery.length]
    advance = setTimeout(() => { if (token === showing) pick(next) }, HOLD_MS)
  }
}

async function loadGallery () {
  gallery = await fetch('gallery.json').then(r => r.json())
  for (const entry of gallery) {
    const b = document.createElement('button')
    b.dataset.id = entry.id
    b.title = entry.prompt
    const img = document.createElement('img')
    img.src = `thumbs/${entry.id}.jpg`
    img.alt = entry.prompt
    img.loading = 'lazy'
    b.append(img)
    b.addEventListener('click', () => pick(entry))
    $('gallery').append(b)
  }
  const wanted = gallery.find(g => `#${g.id}` === location.hash)
  pick(wanted || (SLIDESHOW ? gallery[0] : gallery[Math.floor(Math.random() * Math.min(6, gallery.length))]))
}

// ---- your builds -------------------------------------------------------------------------------------------
// A visitor's finished live builds are kept in their own browser (IndexedDB: a build can be megabytes), newest
// first, the last MINE_MAX of them, each with a snapshot for its thumbnail. Nothing is sent anywhere.

const MINE_MAX = 12
const idb = () => new Promise((resolve, reject) => {
  const req = indexedDB.open('textcraft', 1)
  req.onupgradeneeded = () => req.result.createObjectStore('builds', { keyPath: 'id' })
  req.onsuccess = () => resolve(req.result)
  req.onerror = () => reject(req.error)
})
const tx = async (mode, fn) => {
  const db = await idb()
  return new Promise((resolve, reject) => {
    const t = db.transaction('builds', mode)
    const out = fn(t.objectStore('builds'))
    t.oncomplete = () => resolve(out && out.result)
    t.onerror = () => reject(t.error)
  })
}

/** A square snapshot of the scene as it is now, for a thumbnail. */
function snapshot () {
  renderer.render(viewer.scene, viewer.camera)
  const src = renderer.domElement
  const side = Math.min(src.width, src.height) * 0.8
  const c = document.createElement('canvas')
  c.width = c.height = 104
  const g = c.getContext('2d')
  g.fillStyle = '#15191c'
  g.fillRect(0, 0, 104, 104)
  g.drawImage(src, (src.width - side) / 2, (src.height - side) / 2, side, side, 0, 0, 104, 104)
  return c.toDataURL('image/jpeg', 0.85)
}

/** Save a finished live build to Your builds. */
async function keep (prompt, made, info) {
  if (!made.size || !window.indexedDB) return
  const palette = []
  const index = new Map()
  const blocks = []
  for (const [key, block] of made) {
    if (!index.has(block)) { index.set(block, palette.length); palette.push(block) }
    const [x, y, z] = key.split(',').map(Number)
    blocks.push([x, y, z, index.get(block)])
  }
  const entry = { id: `mine-${Date.now()}`, at: Date.now(), prompt, palette, blocks, thumb: snapshot(),
    count: (info && info.blocks) || blocks.length }
  try {
    await tx('readwrite', store => store.put(entry))
    const all = await tx('readonly', store => store.getAll())
    const old = all.sort((a, b) => b.at - a.at).slice(MINE_MAX)
    if (old.length) await tx('readwrite', store => { for (const o of old) store.delete(o.id) })
    await loadMine(entry.id)
  } catch (e) { /* private browsing or full storage: the build simply is not kept */ }
}

/** Fill the Your builds strip, newest first; `on` marks the one on show. */
async function loadMine (on) {
  let all = []
  try { if (window.indexedDB) all = await tx('readonly', store => store.getAll()) } catch (e) {}
  all.sort((a, b) => b.at - a.at)
  $('mine').replaceChildren(...all.map(e => {
    const b = document.createElement('button')
    b.dataset.id = e.id
    b.title = e.prompt
    b.classList.toggle('on', e.id === on)
    const img = document.createElement('img')
    img.src = e.thumb
    img.alt = e.prompt
    b.append(img)
    b.addEventListener('click', () => replay(e))
    return b
  }))
  $('mine-empty').style.display = all.length ? 'none' : ''
}

/** Show one of Your builds again. */
async function replay (e) {
  if (liveAbort) liveAbort.abort()
  clearTimeout(advance)
  const token = ++showing
  for (const b of document.querySelectorAll('.strip button')) b.classList.toggle('on', b.dataset.id === e.id)
  history.replaceState(null, '', location.pathname)
  $('status').textContent = ''
  await show({ prompt: e.prompt, palette: e.palette, blocks: e.blocks }, `${e.count.toLocaleString()} blocks · your build`, token)
}

// ---- live prompts ------------------------------------------------------------------------------------------

const API = window.TEXTCRAFT_API || ''

$('ask').addEventListener('submit', e => {
  e.preventDefault()
  const prompt = $('text').value.trim()
  if (!prompt) return
  if (!API) {
    $('status').textContent = 'Live building opens soon. Meanwhile, spin through the builds below: every one was written by the model.'
    return
  }
  live(prompt)
})

let liveAbort = null

/** Ask the model for a build and show it as it is written (the build server's /build/stream events). */
async function live (prompt) {
  if (liveAbort) liveAbort.abort()
  const abort = liveAbort = new AbortController()
  const token = ++showing
  for (const b of document.querySelectorAll('.strip button')) b.classList.remove('on')
  history.replaceState(null, '', location.pathname)
  $('go').disabled = true
  caption(prompt, 'Written live by the model')
  const say = t => { if (token === showing) $('status').textContent = t }
  say('Sending your prompt…')
  const t0 = performance.now()
  // nothing back yet: the GPU is starting from cold (the reply only comes once it is up)
  const waking = setTimeout(() => say('Waking the model up: after a quiet spell the first build takes about a minute…'), 6000)
  let res
  try {
    res = await fetch(`${API}/build`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt }), signal: abort.signal
    })
  } catch (e) {
    clearTimeout(waking)
    if (!abort.signal.aborted) say('Could not reach the model. Try again in a moment.')
    $('go').disabled = false
    return
  }
  clearTimeout(waking)
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    say(body.error || `The model is unavailable right now (${res.status}).`)
    $('go').disabled = false
    quota()
    return
  }
  const queue = [] // blocks sent but not placed yet, lowest first
  const lo = [Infinity, Infinity, Infinity]
  const hi = [-Infinity, -Infinity, -Infinity]
  let placed = 0
  let started = false
  let pumping = false
  const pump = () => { // place queued blocks, catching up within about a second
    if (token !== showing || !queue.length) { pumping = false; return }
    const n = Math.max(40, Math.ceil(queue.length / 60))
    for (const [x, y, z, id] of queue.splice(0, n)) {
      viewer.setBlockStateId(new Vec3(x - stage.cx, GROUND_Y + y, z - stage.cz), id)
      placed++
    }
    requestAnimationFrame(pump)
  }
  const made = new Map() // "x,y,z" -> block, the build as written so far (saved to Your builds when it is done)
  const apply = ev => {
    for (const [x, y, z] of ev.remove || []) {
      viewer.setBlockStateId(new Vec3(x - stage.cx, GROUND_Y + y, z - stage.cz), 0)
      made.delete(`${x},${y},${z}`)
    }
    for (const [x, y, z, block] of ev.set || []) {
      const id = stateId(block)
      if (id == null) continue
      made.set(`${x},${y},${z}`, block)
      queue.push([x, y, z, id])
      const p = [x, y, z]
      for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]) }
    }
    if (lo[0] <= hi[0]) holoBox(lo, hi)
    queue.sort((a, b) => a[1] - b[1])
    if (!pumping && queue.length) { pumping = true; requestAnimationFrame(pump) }
  }
  let warming = null
  const reader = res.body.getReader()
  const text = new TextDecoder()
  let buf = ''
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buf += text.decode(value, { stream: true })
      let nl
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl).trim()
        buf = buf.slice(nl + 1)
        if (!line || token !== showing) continue
        const ev = JSON.parse(line)
        if (ev.type === 'start') {
          const g = (ev.grid || 128) - 1
          await setStage([0, 0, 0], [g, 40, g])
          holoStart()
          say('The model is writing its build…')
          warming = setTimeout(() => { // no blocks yet: the GPU is starting
            if (!started) say('Waking the model up: after a quiet spell the first build takes about a minute…')
          }, 8000)
        } else if (ev.type === 'blocks') {
          started = true
          apply(ev)
          say(`Writing… ${(placed + queue.length).toLocaleString()} blocks so far`)
        } else if (ev.type === 'final') {
          apply(ev)
          const secs = Math.round((performance.now() - t0) / 1000)
          if (ev.ok) {
            if (lo[0] <= hi[0]) frame(lo, hi) // the plot is 128 wide: look at what was built
            const settle = () => { // solid once every queued block is in
              if (token !== showing) return
              if (queue.length) return requestAnimationFrame(settle)
              setTimeout(() => holoEnd(token), 400)
              setTimeout(() => { if (token === showing) keep(prompt, made, ev.info) }, 1500) // once it is solid
            }
            settle()
            const n = ev.info && ev.info.blocks
            say(`Done: ${n ? n.toLocaleString() + ' blocks' : 'built'} in ${secs} s. Drag to look around.`)
          } else {
            say("The model's program didn't run this time. Try again or rephrase.")
          }
        }
      }
    }
  } catch (e) {
    if (!abort.signal.aborted) say('The connection dropped. Try again.')
  } finally {
    clearTimeout(warming)
    $('go').disabled = false
    quota()
  }
}

/** "4 of 6 live builds left this hour", from the API's count for this visitor. */
async function quota () {
  if (!API || SLIDESHOW) return
  try {
    const s = await fetch(`${API}/status`).then(r => r.json())
    $('quota').textContent = !s.live
      ? "Live building is resting for today. The gallery's builds are all here."
      : `${s.left_hour} of ${s.per_hour} live builds left this hour`
  } catch (e) {
    $('quota').textContent = ''
  }
}

loadGallery()
if (!SLIDESHOW) loadMine()
if (API && !SLIDESHOW) {
  // start the GPU while the visitor looks around, so their first build skips the cold start
  fetch(`${API}/warm`, { method: 'POST' }).catch(() => {})
  quota()
}
