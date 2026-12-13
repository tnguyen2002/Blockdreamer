// Copy what the viewer loads at run time into dist/: the 1.20.1 texture atlas, the block models (with the
// renderer's stand-ins for chests, beds, signs and the like) and the gallery builds listed in public/gallery.json.
const fs = require('fs')
const path = require('path')
const { addStandIns } = require('../render/viewer/standins.js')

const VERSION = '1.20.1'
const DIST = path.join(__dirname, 'dist')
const PV = path.dirname(require.resolve('prismarine-viewer/package.json'))
fs.mkdirSync(path.join(DIST, 'textures'), { recursive: true })
fs.mkdirSync(path.join(DIST, 'blocksStates'), { recursive: true })
fs.mkdirSync(path.join(DIST, 'builds'), { recursive: true })
fs.copyFileSync(path.join(PV, 'public/textures', `${VERSION}.png`), path.join(DIST, 'textures', `${VERSION}.png`))
const states = addStandIns(JSON.parse(fs.readFileSync(path.join(PV, 'public/blocksStates', `${VERSION}.json`))))
fs.writeFileSync(path.join(DIST, 'blocksStates', `${VERSION}.json`), JSON.stringify(states))

const gallery = JSON.parse(fs.readFileSync(path.join(__dirname, 'public/gallery.json')))
for (const g of gallery) {
  fs.copyFileSync(path.join(__dirname, 'public/builds', `${g.id}.json`), path.join(DIST, 'builds', `${g.id}.json`))
  const thumb = path.join(__dirname, 'public/thumbs', `${g.id}.jpg`)
  if (fs.existsSync(thumb)) {
    fs.mkdirSync(path.join(DIST, 'thumbs'), { recursive: true })
    fs.copyFileSync(thumb, path.join(DIST, 'thumbs', `${g.id}.jpg`))
  }
}
fs.copyFileSync(path.join(__dirname, 'public/gallery.json'), path.join(DIST, 'gallery.json'))
for (const f of ['index.html', 'config.js']) fs.copyFileSync(path.join(__dirname, 'public', f), path.join(DIST, f))
console.log(`assets for ${gallery.length} builds -> ${DIST}`)
