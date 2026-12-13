// Two bundles, as in prismarine-viewer's own build: the page (src/index.js) and the meshing worker, built from
// the patched viewer/lib/worker.js (the prebuilt public/worker.js lacks the patches).
const webpack = require('webpack')
const path = require('path')

const fallback = {
  zlib: require.resolve('browserify-zlib'),
  stream: require.resolve('stream-browserify'),
  buffer: require.resolve('buffer/'),
  events: require.resolve('events/'),
  assert: require.resolve('assert/'),
  fs: false,
  canvas: false, // entities.js reaches for node-canvas, which the page never uses
  path: false
}
const provide = [
  new webpack.ProvidePlugin({ process: 'process/browser' }),
  new webpack.ProvidePlugin({ Buffer: ['buffer', 'Buffer'] })
]
// minecraft-data holds every game version's data: bundle only the files 1.20.1 points to (dataPaths.json), less
// four large ones the viewer never reads. The common version lists of both editions are indexed at load
// (the mesher also reads 1.16.2's tint tables).
const dataPaths = require('minecraft-data/minecraft-data/data/dataPaths.json').pc
const folders = new Set([...Object.values(dataPaths['1.20.1']), ...Object.values(dataPaths['1.16.2']), 'pc/common',
  'bedrock/common'])
const skip = new Set(['recipes', 'protocol', 'language', 'loginPacket'])
const trim = ({ context, request }, cb) => {
  if (context.includes('minecraft-data') && request.endsWith('.json') && !request.endsWith('dataPaths.json')) {
    const m = request.match(/data\/((?:pc|bedrock)\/[^/]+)\/([^/]+)\.json$/)
    if (m && (!folders.has(m[1]) || skip.has(m[2]))) return cb(null, 'var {}') // other files (schemas) stay
  }
  cb()
}
const common = {
  mode: 'production',
  resolve: { fallback },
  externals: [trim],
  performance: { hints: false }
}

module.exports = [
  {
    ...common,
    entry: path.resolve(__dirname, 'src/index.js'),
    output: { path: path.resolve(__dirname, 'dist'), filename: 'index.js' },
    plugins: [...provide, new webpack.NormalModuleReplacementPlugin(/viewer[/\\]lib[/\\]utils/, './utils.web.js')]
  },
  {
    ...common,
    entry: require.resolve('prismarine-viewer/viewer/lib/worker.js'),
    output: { path: path.resolve(__dirname, 'dist'), filename: 'worker.js' },
    plugins: provide
  }
]
