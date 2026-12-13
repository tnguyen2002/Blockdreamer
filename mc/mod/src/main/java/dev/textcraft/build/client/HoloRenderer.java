package dev.textcraft.build.client;

import com.mojang.blaze3d.systems.RenderSystem;
import dev.textcraft.build.HoloNet;
import net.fabricmc.fabric.api.client.rendering.v1.WorldRenderContext;
import net.minecraft.block.BlockRenderType;
import net.minecraft.block.BlockState;
import net.minecraft.block.Blocks;
import net.minecraft.block.entity.BlockEntity;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gl.VertexBuffer;
import net.minecraft.client.render.BufferBuilder;
import net.minecraft.client.render.GameRenderer;
import net.minecraft.client.render.RenderLayer;
import net.minecraft.client.render.VertexConsumerProvider;
import net.minecraft.client.render.WorldRenderer;
import net.minecraft.client.render.VertexFormat;
import net.minecraft.client.render.VertexFormats;
import net.minecraft.client.render.block.BlockRenderManager;
import net.minecraft.client.util.math.MatrixStack;
import net.minecraft.client.world.ClientWorld;
import net.minecraft.fluid.FluidState;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.Direction;
import net.minecraft.util.math.Vec3d;
import net.minecraft.util.math.random.Random;
import net.minecraft.world.BlockRenderView;
import net.minecraft.world.biome.ColorResolver;
import net.minecraft.world.chunk.light.LightingProvider;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * Draws a /build batch candidate where the build would be placed, with its blocks' own models, textures and
 * lighting, inside a thin outline of its bounding box. While the model is still writing it, and while it rises
 * into place when brought on show, it is a hologram: see-through, with faint outlines on its blocks. Once done it
 * is drawn solid, so it looks exactly as it will when placed. Blocks join it a few at a time, lowest first, so it
 * is seen going up as the model writes it. Each layer of blocks has its own vertex buffer, with faces between two
 * of its own blocks left out, so even large builds draw cheaply and only changed layers are rebuilt.
 */
final class HoloRenderer {
    /** How see-through a candidate is while it is still being written or rising into place. */
    private static final float HOLO_ALPHA = 0.8f;
    private static final BufferBuilder BUILDER = new BufferBuilder(1 << 21);
    private static final BufferBuilder EDGE_BUILDER = new BufferBuilder(1 << 18);
    /** The schematic overlay: each visible block's edges in Litematica's light blue, just outside its faces. */
    private static final int EDGE_R = 200, EDGE_G = 235, EDGE_B = 255, EDGE_A = 55; // faint, so they shape the blocks without a grid
    private static final float EDGE_OUT = 0.002f, EDGE_WIDTH = 0.6f; // thinner than a pixel-wide line: a hairline
    /** The four corners of each face of a unit cube (0 is just outside 0, 1 just outside 1), in drawing order. */
    private static final float[][][] FACES = faces();
    /** How long a finished candidate takes to rise into place, whatever its height. */
    private static final long REVEAL_MS = 1500;
    /** Blocks a hologram puts on show per tick at the least, and how many ticks it takes to catch up at most. */
    private static final int MIN_PER_TICK = 24, CATCH_UP_TICKS = 20;

    static final class Candidate {
        /** Every block the server has sent so far: what the build will be. */
        final Map<BlockPos, BlockState> blocks = new HashMap<>();
        /** The blocks on show, by layer (height relative to the anchor): they join a few at a time, bottom first. */
        final Map<Integer, Map<BlockPos, BlockState>> shown = new HashMap<>();
        /** Blocks sent but not on show yet, by absolute height, each layer in the order they came. */
        private final TreeMap<Integer, ArrayDeque<BlockPos>> queued = new TreeMap<>();
        private int queuedCount;
        /** Layers whose buffers are out of date. */
        final Set<Integer> dirty = new HashSet<>();
        byte status = HoloNet.WRITING;
        String note = "";
        long lastBuild;
        /** The mesh, one buffer per layer of blocks, keyed by the layer's height relative to the anchor. */
        final TreeMap<Integer, VertexBuffer> layers = new TreeMap<>();
        /** The overlay's lines, one buffer per layer like the mesh. */
        final TreeMap<Integer, VertexBuffer> edges = new TreeMap<>();
        BlockPos anchor; // the first block sent; vertices are relative to it, for float precision
        int[] box; // the build's bounding box relative to the anchor: minX, minY, minZ, maxX, maxY, maxZ
        long revealStart; // when it last began to rise into place

        int queued() {
            return queuedCount;
        }

        void put(BlockPos p, BlockState s) {
            if (anchor == null) anchor = p.toImmutable();
            blocks.put(p, s);
            int x = p.getX() - anchor.getX(), y = p.getY() - anchor.getY(), z = p.getZ() - anchor.getZ();
            if (box == null) box = new int[]{x, y, z, x, y, z};
            box[0] = Math.min(box[0], x); box[1] = Math.min(box[1], y); box[2] = Math.min(box[2], z);
            box[3] = Math.max(box[3], x); box[4] = Math.max(box[4], y); box[5] = Math.max(box[5], z);
            Map<BlockPos, BlockState> layer = shown.get(y);
            if (layer != null && layer.containsKey(p)) { // already on show: change it in place
                layer.put(p, s);
                touch(y);
            } else {
                queued.computeIfAbsent(p.getY(), k -> new ArrayDeque<>()).add(p);
                queuedCount++;
            }
        }

        void remove(BlockPos p) {
            blocks.remove(p);
            if (anchor == null) return;
            int y = p.getY() - anchor.getY();
            Map<BlockPos, BlockState> layer = shown.get(y);
            if (layer != null && layer.remove(p) != null) touch(y);
        }

        /** Once a tick: put more queued blocks on show, lowest first, fast enough to catch up in about a second. */
        void tick() {
            int n = Math.max(MIN_PER_TICK, (queuedCount + CATCH_UP_TICKS - 1) / CATCH_UP_TICKS);
            while (n > 0 && !queued.isEmpty()) {
                Map.Entry<Integer, ArrayDeque<BlockPos>> lowest = queued.firstEntry();
                BlockPos p = lowest.getValue().poll();
                if (lowest.getValue().isEmpty()) queued.pollFirstEntry();
                queuedCount--;
                BlockState s = blocks.get(p);
                if (s == null) continue; // removed again before it was shown
                int y = p.getY() - anchor.getY();
                if (shown.computeIfAbsent(y, k -> new HashMap<>()).put(p, s) == null) n--;
                touch(y);
            }
        }

        /** A layer changed; its neighbours too, as their faces against it may now show or hide. */
        private void touch(int y) {
            dirty.add(y - 1);
            dirty.add(y);
            dirty.add(y + 1);
        }

        BlockState shownAt(BlockPos p) {
            Map<BlockPos, BlockState> layer = shown.get(p.getY() - anchor.getY());
            return layer == null ? null : layer.get(p);
        }

        /** Rise into place again from the bottom layer. */
        void reveal() {
            revealStart = System.currentTimeMillis();
        }

        void close() {
            layers.values().forEach(VertexBuffer::close);
            layers.clear();
            edges.values().forEach(VertexBuffer::close);
            edges.clear();
        }
    }

    static final class Batch {
        final String prompt;
        final Candidate[] candidates;
        int shown;

        Batch(int count, String prompt) {
            this.prompt = prompt;
            candidates = new Candidate[count];
            for (int i = 0; i < count; i++) candidates[i] = new Candidate();
        }

        void close() {
            for (Candidate c : candidates) c.close();
        }
    }

    static void render(WorldRenderContext ctx, Batch batch) {
        Candidate c = batch.candidates[batch.shown];
        long now = System.currentTimeMillis();
        if (!c.dirty.isEmpty() && now - c.lastBuild >= 50) rebuild(c, now); // the changed layers, up to 20 times a second
        if (c.layers.isEmpty() || c.box == null) return;
        // brought on show, it rises in from the bottom; otherwise every block on show is drawn
        double t = (now - c.revealStart) / (double) REVEAL_MS;
        int top = t >= 1 ? c.box[4] : c.box[1] + (int) ((c.box[4] - c.box[1] + 1) * Math.max(0, t));
        List<VertexBuffer> shown = new ArrayList<>(c.layers.headMap(top, true).values());
        if (shown.isEmpty()) return;

        // a hologram while it is being written and while it rises in; once done, solid and lit like the real thing
        boolean holo = c.status != HoloNet.DONE || c.queued() > 0 || t < 1;

        Vec3d cam = ctx.camera().getPos();
        MatrixStack m = ctx.matrixStack();
        m.push();
        m.translate(c.anchor.getX() - cam.x, c.anchor.getY() - cam.y, c.anchor.getZ() - cam.z);
        RenderLayer layer = RenderLayer.getTranslucent();
        layer.startDrawing();
        // as a hologram: see-through, with no depth writes, so its far side and inside walls show through
        RenderSystem.depthMask(!holo);
        if (holo) RenderSystem.setShaderColor(1f, 1f, 1f, HOLO_ALPHA);
        for (VertexBuffer b : shown) {
            b.bind();
            b.draw(m.peek().getPositionMatrix(), ctx.projectionMatrix(), GameRenderer.getRenderTypeTranslucentProgram());
        }
        VertexBuffer.unbind();
        RenderSystem.setShaderColor(1f, 1f, 1f, 1f);
        layer.endDrawing(); // restores the depth mask
        if (holo) { // the schematic overlay: block outlines, the far-side ones faintly through the hologram
            RenderLayer lineLayer = RenderLayer.getLines();
            lineLayer.startDrawing();
            RenderSystem.depthMask(false);
            RenderSystem.lineWidth(EDGE_WIDTH);
            for (VertexBuffer b : c.edges.headMap(top, true).values()) {
                b.bind();
                b.draw(m.peek().getPositionMatrix(), ctx.projectionMatrix(), GameRenderer.getRenderTypeLinesProgram());
            }
            VertexBuffer.unbind();
            RenderSystem.lineWidth(1f);
            lineLayer.endDrawing();
        }
        if (c.box != null) { // the outline of the space the build will take
            VertexConsumerProvider.Immediate lines = MinecraftClient.getInstance().getBufferBuilders().getEntityVertexConsumers();
            WorldRenderer.drawBox(m, lines.getBuffer(RenderLayer.getLines()), c.box[0], c.box[1], c.box[2],
                    c.box[3] + 1, c.box[4] + 1, c.box[5] + 1, 0.55f, 0.8f, 1f, 0.9f);
            lines.draw(RenderLayer.getLines());
        }
        m.pop();
    }

    /** Rebuild the buffers of the candidate's changed layers. */
    private static void rebuild(Candidate c, long now) {
        c.lastBuild = now;
        MinecraftClient mc = MinecraftClient.getInstance();
        if (mc.world == null || c.anchor == null) return;
        View view = new View(c, mc.world);
        BlockRenderManager blocks = mc.getBlockRenderManager();
        MatrixStack ms = new MatrixStack();
        Random random = Random.create();
        for (int y : c.dirty) {
            Map<BlockPos, BlockState> layer = c.shown.getOrDefault(y, Map.of());
            VertexBuffer mesh = c.layers.remove(y), lines = c.edges.remove(y);
            // only blocks drawn from a model: water, chests, signs and the like are drawn other ways and are left out
            BUILDER.begin(VertexFormat.DrawMode.QUADS, VertexFormats.POSITION_COLOR_TEXTURE_LIGHT_NORMAL);
            EDGE_BUILDER.begin(VertexFormat.DrawMode.LINES, VertexFormats.LINES);
            for (Map.Entry<BlockPos, BlockState> e : layer.entrySet()) {
                if (e.getValue().getRenderType() != BlockRenderType.MODEL) continue;
                BlockPos p = e.getKey();
                float x = p.getX() - c.anchor.getX(), z = p.getZ() - c.anchor.getZ();
                ms.push();
                ms.translate(x, y, z);
                try {
                    blocks.renderBlock(e.getValue(), p, view, ms, BUILDER, true, random);
                } catch (RuntimeException ignored) { // one odd block must not lose the whole hologram
                }
                ms.pop();
                // the overlay: the edges of every face open to the air, the same faces the mesh draws
                for (Direction d : Direction.values()) {
                    BlockState next = c.shownAt(p.offset(d));
                    if (next != null && next.getRenderType() == BlockRenderType.MODEL && next.isOpaque()) continue;
                    float[][] q = FACES[d.ordinal()];
                    for (int i = 0; i < 4; i++) edge(EDGE_BUILDER, x, y, z, q[i], q[(i + 1) % 4]);
                }
            }
            mesh = upload(BUILDER.endNullable(), mesh);
            lines = upload(EDGE_BUILDER.endNullable(), lines);
            if (mesh != null) c.layers.put(y, mesh);
            if (lines != null) c.edges.put(y, lines);
        }
        c.dirty.clear();
        VertexBuffer.unbind();
    }

    /** Upload into the layer's old buffer (or a new one); null, with the old one closed, when there is nothing to draw. */
    private static VertexBuffer upload(BufferBuilder.BuiltBuffer built, VertexBuffer buf) {
        if (built == null) {
            if (buf != null) buf.close();
            return null;
        }
        if (buf == null) buf = new VertexBuffer(VertexBuffer.Usage.STATIC);
        buf.bind();
        buf.upload(built);
        return buf;
    }

    /** One overlay line; the lines shader wants the line's direction as its normal. */
    private static void edge(BufferBuilder out, float x, float y, float z, float[] a, float[] b) {
        float nx = b[0] - a[0], ny = b[1] - a[1], nz = b[2] - a[2];
        float len = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
        nx /= len; ny /= len; nz /= len;
        out.vertex(x + a[0], y + a[1], z + a[2]).color(EDGE_R, EDGE_G, EDGE_B, EDGE_A).normal(nx, ny, nz).next();
        out.vertex(x + b[0], y + b[1], z + b[2]).color(EDGE_R, EDGE_G, EDGE_B, EDGE_A).normal(nx, ny, nz).next();
    }

    /** Corners of each face in Direction order (down, up, north, south, west, east), going round the face. */
    private static float[][][] faces() {
        float a = -EDGE_OUT, b = 1 + EDGE_OUT;
        return new float[][][]{
                {{a, a, a}, {b, a, a}, {b, a, b}, {a, a, b}},
                {{a, b, a}, {b, b, a}, {b, b, b}, {a, b, b}},
                {{a, a, a}, {b, a, a}, {b, b, a}, {a, b, a}},
                {{a, a, b}, {b, a, b}, {b, b, b}, {a, b, b}},
                {{a, a, a}, {a, a, b}, {a, b, b}, {a, b, a}},
                {{b, a, a}, {b, a, b}, {b, b, b}, {b, b, a}},
        };
    }

    /** The candidate as a world for the block renderer: its own blocks for face culling, the real world for light and tint. */
    private record View(Candidate c, ClientWorld world) implements BlockRenderView {
        @Override public float getBrightness(Direction direction, boolean shaded) { return world.getBrightness(direction, shaded); }
        @Override public LightingProvider getLightingProvider() { return world.getLightingProvider(); }
        @Override public int getColor(BlockPos pos, ColorResolver resolver) { return world.getColor(pos, resolver); }
        @Override public BlockEntity getBlockEntity(BlockPos pos) { return null; }
        @Override public BlockState getBlockState(BlockPos pos) {
            BlockState s = c.shownAt(pos);
            return s == null ? Blocks.AIR.getDefaultState() : s;
        }
        @Override public FluidState getFluidState(BlockPos pos) { return getBlockState(pos).getFluidState(); }
        @Override public int getHeight() { return world.getHeight(); }
        @Override public int getBottomY() { return world.getBottomY(); }
    }
}
