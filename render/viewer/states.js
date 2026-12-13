// Block strings to prismarine state ids, shared by the headless renderer (render.js) and the web demo.
// "oak_stairs[facing=east]" -> stateId. Unspecified properties take the block's vanilla default
// (prismarine-block alone would pick the first listed value: waterlogged=true, open=true, ...).
// A block name that does not exist gives null (the block is left out); a property or value the block does not
// have is ignored (prismarine-block would turn a bad value into the state of some other block). Both are reported
// through `warn`, once per block string.
function makeStateId (mcData, Block) {
  const stateCache = new Map()
  return function stateId (blockString, warn = () => {}) {
    if (stateCache.has(blockString)) return stateCache.get(blockString)
    const m = typeof blockString === 'string' && blockString.replace(/^minecraft:/, '').match(/^([a-z0-9_]+)(?:\[(.*)\])?$/)
    const info = m && mcData.blocksByName[m[1]]
    let id = null
    if (!info) {
      warn(`unknown block ${JSON.stringify(blockString)}, left out`)
    } else {
      const props = Block.fromStateId(info.defaultState, 0).getProperties()
      const allowed = {}
      for (const st of info.states || []) allowed[st.name] = st.type === 'bool' ? ['true', 'false'] : st.values.map(String)
      for (const kv of (m[2] || '').split(',').filter(Boolean)) {
        const [k, val] = kv.split('=').map(t => t.trim())
        if (!(k in allowed) || !allowed[k].includes(val)) {
          warn(`${m[1]} has no ${k}=${val}, ignored`)
          continue
        }
        props[k] = val
      }
      const propStr = Object.entries(props).map(([k, val]) => `${k}=${val}`).join(',')
      id = Block.fromString(`minecraft:${m[1]}${propStr ? `[${propStr}]` : ''}`, 0).stateId
    }
    stateCache.set(blockString, id)
    return id
  }
}

module.exports = { makeStateId }
