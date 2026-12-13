package dev.textcraft.build.client;

import dev.textcraft.build.HoloNet;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keybinding.v1.KeyBindingHelper;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayConnectionEvents;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayNetworking;
import net.fabricmc.fabric.api.client.rendering.v1.HudRenderCallback;
import net.fabricmc.fabric.api.client.rendering.v1.WorldRenderEvents;
import net.fabricmc.fabric.api.networking.v1.PacketByteBufs;
import net.minecraft.block.Block;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.font.TextRenderer;
import net.minecraft.client.gui.DrawContext;
import net.minecraft.client.option.KeyBinding;
import net.minecraft.client.util.InputUtil;
import net.minecraft.network.PacketByteBuf;
import net.minecraft.text.Text;
import net.minecraft.util.Formatting;
import net.minecraft.util.math.BlockPos;
import org.lwjgl.glfw.GLFW;


/**
 * The client side of /build batch holograms: keeps the candidates the server sends, draws the one being looked at
 * (see {@link HoloRenderer}), shows which it is at the top of the screen, and turns the keys into picks.
 * Keys (rebindable under Controls → Textcraft): ← / → switch candidate, Enter places it, Backspace discards all.
 */
public class TextcraftClient implements ClientModInitializer {
    private static KeyBinding next, previous, place, discard;
    /** The candidates on show, or null. Only touched on the client (render) thread. */
    static HoloRenderer.Batch batch;

    @Override
    public void onInitializeClient() {
        next = key("next", GLFW.GLFW_KEY_RIGHT);
        previous = key("previous", GLFW.GLFW_KEY_LEFT);
        place = key("place", GLFW.GLFW_KEY_ENTER);
        discard = key("discard", GLFW.GLFW_KEY_BACKSPACE);

        ClientPlayNetworking.registerGlobalReceiver(HoloNet.HOLO, (client, handler, buf, sender) -> {
            Runnable apply = read(buf); // read now: the buffer is released when this returns
            client.execute(apply);
        });
        ClientTickEvents.END_CLIENT_TICK.register(TextcraftClient::keys);
        WorldRenderEvents.AFTER_TRANSLUCENT.register(ctx -> { if (batch != null) HoloRenderer.render(ctx, batch); });
        HudRenderCallback.EVENT.register(TextcraftClient::hud);
        ClientPlayConnectionEvents.DISCONNECT.register((handler, client) -> client.execute(TextcraftClient::clear));
        Demo.register(); // only with TEXTCRAFT_DEMO set: a hands-free run for recording a video
    }

    /** The batch on show, or null. */
    static HoloRenderer.Batch batch() {
        return batch;
    }

    private static KeyBinding key(String name, int code) {
        return KeyBindingHelper.registerKeyBinding(new KeyBinding("key.textcraft-build." + name, InputUtil.Type.KEYSYM,
                code, "category.textcraft-build"));
    }

    private static void clear() {
        if (batch != null) batch.close();
        batch = null;
    }

    private static Runnable read(PacketByteBuf buf) {
        byte op = buf.readByte();
        switch (op) {
            case HoloNet.BEGIN -> {
                int count = buf.readVarInt();
                String prompt = buf.readString();
                return () -> {
                    clear();
                    batch = new HoloRenderer.Batch(count, prompt);
                };
            }
            case HoloNet.DIFF -> {
                int slot = buf.readVarInt();
                long[] removed = new long[buf.readVarInt()];
                for (int i = 0; i < removed.length; i++) removed[i] = buf.readLong();
                int n = buf.readVarInt();
                long[] set = new long[n];
                int[] ids = new int[n];
                for (int i = 0; i < n; i++) {
                    set[i] = buf.readLong();
                    ids[i] = buf.readVarInt();
                }
                return () -> {
                    HoloRenderer.Candidate c = candidate(slot);
                    if (c == null) return;
                    for (long p : removed) c.remove(BlockPos.fromLong(p));
                    for (int i = 0; i < n; i++) c.put(BlockPos.fromLong(set[i]), Block.getStateFromRawId(ids[i]));
                };
            }
            case HoloNet.STATUS -> {
                int slot = buf.readVarInt();
                byte status = buf.readByte();
                String note = buf.readString();
                return () -> {
                    HoloRenderer.Candidate c = candidate(slot);
                    if (c == null) return;
                    c.status = status;
                    c.note = note;
                };
            }
            default -> {
                return TextcraftClient::clear; // END
            }
        }
    }

    private static HoloRenderer.Candidate candidate(int slot) {
        return batch == null || slot < 0 || slot >= batch.candidates.length ? null : batch.candidates[slot];
    }

    private static void keys(MinecraftClient client) {
        // drain the presses even with nothing on show, so an old press doesn't act on the next batch
        int step = 0;
        while (next.wasPressed()) step++;
        while (previous.wasPressed()) step--;
        boolean doPlace = false, doDiscard = false;
        while (place.wasPressed()) doPlace = true;
        while (discard.wasPressed()) doDiscard = true;
        if (batch == null || client.player == null) return;
        for (HoloRenderer.Candidate c : batch.candidates) c.tick(); // blocks join the holograms, lowest first
        int n = batch.candidates.length;
        if (step != 0) {
            batch.shown = Math.floorMod(batch.shown + step, n);
            batch.candidates[batch.shown].reveal(); // each candidate rises into place as it comes on show
        }
        if (doDiscard) {
            PacketByteBuf buf = PacketByteBufs.create();
            buf.writeByte(HoloNet.DISCARD);
            ClientPlayNetworking.send(HoloNet.ACTION, buf);
        } else if (doPlace) {
            PacketByteBuf buf = PacketByteBufs.create();
            buf.writeByte(HoloNet.PLACE);
            buf.writeVarInt(batch.shown);
            ClientPlayNetworking.send(HoloNet.ACTION, buf);
        }
    }

    private static final int PANEL = 0xA0000000;
    private static final int READY = 0xFF7FD48A, WRITING = 0xFFE8C45A, FAILED = 0xFFE07070, SHOWN = 0xFFFFFFFF;
    private static final int TILE_W = 14, TILE_H = 9, TILE_GAP = 2;
    /** The panel's size on screen, and how high its bottom edge sits: on the top of the hotbar (22 high). */
    private static final float PANEL_SCALE = 0.7f;
    /** The hotbar's width: the panel is never wider than the bar it sits on. */
    private static final int HOTBAR_W = 182;
    private static final int PANEL_LIFT = 22;
    private static final float PROMPT_SCALE = 0.7f;

    /** The prompt in quotes, cut short with an ellipsis so the panel stays within the hotbar's width. */
    private static String fit(TextRenderer tr, String prompt) {
        int max = Math.round((HOTBAR_W / PANEL_SCALE - 10) / PROMPT_SCALE);
        String q = "\"" + prompt + "\"";
        if (tr.getWidth(q) <= max) return q;
        String cut = prompt;
        while (!cut.isEmpty() && tr.getWidth("\"" + cut + "…\"") > max) cut = cut.substring(0, cut.length() - 1);
        return "\"" + cut.stripTrailing() + "…\"";
    }


    /**
     * The batch panel sitting on the hotbar: the prompt, and under it one tile per candidate (green tick ready,
     * yellow dots still being written, red cross failed; the one on show outlined in white).
     */
    private static void hud(DrawContext ctx, float tickDelta) {
        HoloRenderer.Batch b = batch;
        MinecraftClient mc = MinecraftClient.getInstance();
        if (b == null || mc.options.hudHidden) return;
        TextRenderer tr = mc.textRenderer;
        int n = b.candidates.length;
        // drawn round (0, 0) and then scaled and moved into place, bottom edge just above the hotbar
        int cx = 0, top = 0;

        String prompt = fit(tr, b.prompt);
        float promptScale = PROMPT_SCALE;
        int tilesW = n * TILE_W + (n - 1) * TILE_GAP;
        int width = Math.min(Math.round(HOTBAR_W / PANEL_SCALE),
                Math.max(tilesW, Math.round(tr.getWidth(prompt) * PROMPT_SCALE)) + 10);
        int promptY = top + 4, tilesY = promptY + 9, bottom = tilesY + TILE_H + 3;
        ctx.getMatrices().push();
        ctx.getMatrices().translate(ctx.getScaledWindowWidth() / 2f, ctx.getScaledWindowHeight() - PANEL_LIFT - bottom * PANEL_SCALE, 0);
        ctx.getMatrices().scale(PANEL_SCALE, PANEL_SCALE, 1f);
        ctx.fill(cx - width / 2, top, cx + width / 2, bottom, PANEL);

        scaledCentered(ctx, tr, Text.literal(prompt).formatted(Formatting.ITALIC), cx, promptY, promptScale, 0xFFD8D8D8);

        long tick = System.currentTimeMillis() / 400;
        int x = cx - tilesW / 2;
        for (int i = 0; i < n; i++, x += TILE_W + TILE_GAP) {
            HoloRenderer.Candidate c = b.candidates[i];
            int colour = c.status == HoloNet.DONE ? READY : c.status == HoloNet.FAILED ? FAILED : WRITING;
            String mark = c.status == HoloNet.DONE ? "✔" : c.status == HoloNet.FAILED ? "✘" : ".".repeat((int) (tick % 3) + 1);
            boolean shown = i == b.shown;
            if (shown) ctx.fill(x, tilesY, x + TILE_W, tilesY + TILE_H, 0x40FFFFFF);
            ctx.drawBorder(x, tilesY, TILE_W, TILE_H, shown ? SHOWN : colour);
            if (shown) ctx.drawBorder(x - 1, tilesY - 1, TILE_W + 2, TILE_H + 2, SHOWN);
            String label = (i + 1) + " " + mark;
            ctx.getMatrices().push();
            ctx.getMatrices().translate(x + TILE_W / 2f, tilesY + 2.2f, 0);
            ctx.getMatrices().scale(0.6f, 0.6f, 1f);
            ctx.drawCenteredTextWithShadow(tr, label, 0, 0, shown ? SHOWN : colour);
            ctx.getMatrices().pop();
        }

        ctx.getMatrices().pop();
    }

    private static void scaledCentered(DrawContext ctx, TextRenderer tr, Text text, int x, int y, float s, int colour) {
        ctx.getMatrices().push();
        ctx.getMatrices().translate(x, y, 0);
        ctx.getMatrices().scale(s, s, 1f);
        ctx.drawCenteredTextWithShadow(tr, text, 0, 0, colour);
        ctx.getMatrices().pop();
    }
}
