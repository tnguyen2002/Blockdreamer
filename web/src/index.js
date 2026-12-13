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

let showing = 0 // the latest show() call; an older one stops placing blocks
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
  const height = max[1] - min[1] + 1
  const d = Math.max(reach * 2, height) * 1.25 + 12
  controls.target.set(0, GROUND_Y + height * 0.3, 0)
  viewer.camera.position.set(d * 0.62, GROUND_Y + d * 0.5, d * 0.62)
  stage = { cx, cz }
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

async function show (build, meta) {
  const token = ++showing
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
  for (const b of $('gallery').children) b.classList.toggle('on', b.dataset.id === entry.id)
  history.replaceState(null, '', `#${entry.id}`)
  $('status').textContent = 'Loading a build the model wrote…'
  const build = await fetch(`builds/${entry.id}.json`).then(r => r.json())
  $('status').textContent = ''
  await show(build, `${entry.blocks.toLocaleString()} blocks · ${entry.size.join(' × ')}`)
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

async function live (prompt) {
  $('status').textContent = 'Live building is not wired up yet.'
}

loadGallery()
