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
const SKY = '#9fc9ea'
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

const renderer = new THREE.WebGLRenderer({ antialias: true })
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
renderer.setSize(window.innerWidth, window.innerHeight)
document.body.prepend(renderer.domElement)

const viewer = new Viewer(renderer)
viewer.setVersion(VERSION)
viewer.scene.background = new THREE.Color(SKY)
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

;(function frame () {
  requestAnimationFrame(frame)
  controls.update()
  viewer.update()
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
  const seconds = Math.min(7, Math.max(2.5, blocks.length / 2500))
  await placeOver(blocks, seconds, token)
}

// ---- the gallery -------------------------------------------------------------------------------------------

let gallery = []

async function pick (entry) {
  if (liveAbort) liveAbort.abort()
  const token = ++showing // a newer pick or live build takes over the scene
  for (const b of $('gallery').children) b.classList.toggle('on', b.dataset.id === entry.id)
  history.replaceState(null, '', `#${entry.id}`)
  $('status').textContent = 'Loading a build the model wrote…'
  const build = await fetch(`builds/${entry.id}.json`).then(r => r.json())
  if (token !== showing) return
  $('status').textContent = ''
  await show(build, `${entry.blocks.toLocaleString()} blocks · ${entry.size.join(' × ')}`, token)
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
  pick(wanted || gallery[Math.floor(Math.random() * Math.min(6, gallery.length))])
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
  for (const b of $('gallery').children) b.classList.remove('on')
  history.replaceState(null, '', location.pathname)
  $('go').disabled = true
  caption(prompt, 'Written live by the model')
  const say = t => { if (token === showing) $('status').textContent = t }
  say('Sending your prompt…')
  const t0 = performance.now()
  let res
  try {
    res = await fetch(`${API}/build`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt }), signal: abort.signal
    })
  } catch (e) {
    if (!abort.signal.aborted) say('Could not reach the model. Try again in a moment.')
    $('go').disabled = false
    return
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    say(body.error || `The model is unavailable right now (${res.status}).`)
    $('go').disabled = false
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
  const apply = ev => {
    for (const [x, y, z] of ev.remove || []) viewer.setBlockStateId(new Vec3(x - stage.cx, GROUND_Y + y, z - stage.cz), 0)
    for (const [x, y, z, block] of ev.set || []) {
      const id = stateId(block)
      if (id == null) continue
      queue.push([x, y, z, id])
      const p = [x, y, z]
      for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]) }
    }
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
  }
}

loadGallery()
