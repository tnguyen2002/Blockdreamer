// Stand-in models for the blocks prismarine-viewer cannot draw, shared by the headless renderer (render.js) and
// the web demo (web/prepare-assets.js).
// prismarine-viewer has no model for the blocks the game draws as block entities (beds, chests, signs, banners,
// heads, shulker boxes, ...), so they would be invisible. Give each a plain box in a matching texture.
const HEADS = { skeleton: 'bone_block', wither_skeleton: 'coal_block', zombie: 'green_terracotta', player: 'brown_terracotta', creeper: 'lime_concrete', dragon: 'black_concrete', piglin: 'pink_terracotta' }
function addStandIns (states) {
  const model = (donor, boxes) => {
    const v = Object.values(states[donor].variants)[0]
    const d = (Array.isArray(v) ? v[0] : v).model
    const faces = Object.fromEntries(Object.entries(d.elements[0].faces).map(([f, face]) => [f, { texture: face.texture }]))
    return { textures: d.textures, ao: true, elements: boxes.map(([from, to]) => ({ from, to, faces })) }
  }
  // free-standing: one model; on a wall: the model sits against the block's south side for facing=north
  const stand = (donor, boxes) => ({ '': { model: model(donor, boxes) } })
  const wall = (donor, boxes) => Object.fromEntries([['north', 0], ['east', 90], ['south', 180], ['west', 270]]
    .map(([f, y]) => [`facing=${f}`, { model: model(donor, boxes), y }]))
  const rules = [
    [/^(.+)_bed$/, m => stand(`${m[1]}_wool`, [[[0, 0, 0], [16, 9, 16]]])],
    [/^(trapped_)?chest$/, () => stand('oak_planks', [[[1, 0, 1], [15, 14, 15]]])],
    [/^ender_chest$/, () => stand('obsidian', [[[1, 0, 1], [15, 14, 15]]])],
    [/^(?:(.+)_)?shulker_box$/, m => stand(m[1] ? `${m[1]}_concrete` : 'purpur_block', [[[0, 0, 0], [16, 16, 16]]])],
    [/^(.+)_wall_(?:skull|head)$/, m => wall(HEADS[m[1]], [[[4, 4, 8], [12, 12, 16]]])],
    [/^(.+)_(?:skull|head)$/, m => stand(HEADS[m[1]], [[[4, 0, 4], [12, 8, 12]]])],
    [/^(.+)_wall_banner$/, m => wall(`${m[1]}_wool`, [[[2, -14, 15], [14, 14, 16]]])],
    [/^(.+)_banner$/, m => stand(`${m[1]}_wool`, [[[2, 0, 7.5], [14, 30, 8.5]]])],
    [/^(.+)_wall_hanging_sign$/, m => stand(`${m[1]}_planks`, [[[1, 0, 7.5], [15, 10, 8.5]]])],
    [/^(.+)_hanging_sign$/, m => stand(`${m[1]}_planks`, [[[1, 0, 7.5], [15, 10, 8.5]]])],
    [/^(.+)_wall_sign$/, m => wall(`${m[1]}_planks`, [[[0, 4.5, 15], [16, 12.5, 16]]])],
    [/^(.+)_sign$/, m => stand(`${m[1]}_planks`, [[[0, 8, 7.5], [16, 16, 8.5]], [[7, 0, 7.5], [9, 8, 8.5]]])],
    [/^conduit$/, () => stand('dark_prismarine', [[[5, 5, 5], [11, 11, 11]]])],
    [/^decorated_pot$/, () => stand('terracotta', [[[1, 0, 1], [15, 16, 15]]])]
  ]
  for (const [name, state] of Object.entries(states)) {
    const only = state.variants && Object.keys(state.variants).length === 1 && state.variants['']
    if (!only || !only.model || only.model.elements.length) continue // it has a real model
    for (const [re, make] of rules) {
      const m = name.match(re)
      if (!m) continue
      try { state.variants = make(m) } catch (e) { /* no such donor texture: leave it invisible */ }
      break
    }
  }
  return states
}

module.exports = { addStandIns }
