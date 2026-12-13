package dev.textcraft.build.client;

import dev.textcraft.build.HoloNet;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayConnectionEvents;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayNetworking;
import net.fabricmc.fabric.api.client.screen.v1.ScreenEvents;
import net.fabricmc.fabric.api.networking.v1.PacketByteBufs;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gui.screen.TitleScreen;
import net.minecraft.client.option.ChatVisibility;
import net.minecraft.client.texture.NativeImage;
import net.minecraft.client.tutorial.TutorialStep;
import net.minecraft.client.util.ScreenshotRecorder;
import net.minecraft.network.PacketByteBuf;
import org.lwjgl.glfw.GLFW;

import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;

/**
 * A hands-free demo for recording a video, off unless TEXTCRAFT_DEMO holds a prompt. It opens the world named by
 * TEXTCRAFT_DEMO_WORLD, asks for a batch of candidates, steps back so the build is in view, shows each candidate
 * in turn and places one, recording the game window to TEXTCRAFT_DEMO_OUT (an .mp4, through ffmpeg).
 */
final class Demo {
    private static final String PROMPT = System.getenv("TEXTCRAFT_DEMO");
    private static final String WORLD = System.getenv().getOrDefault("TEXTCRAFT_DEMO_WORLD", "demo");
    private static final String OUT = System.getenv().getOrDefault("TEXTCRAFT_DEMO_OUT", "demo.mp4");
    private static final int CANDIDATES = 4, FPS = 20, SHOW_TICKS = 80, TIMEOUT_TICKS = 20 * 360;

    private enum Phase { TITLE, SETTLE, ASK, WAIT, BROWSE, PLACE, DONE }

    private static Phase phase = Phase.TITLE;
    private static net.minecraft.client.gui.screen.Screen title;
    private static int ticks, browsed;
    private static Process ffmpeg;
    private static OutputStream video;
    private static int width, height, step;

    static void register() {
        if (PROMPT == null || PROMPT.isBlank()) return;
        ScreenEvents.AFTER_INIT.register((client, screen, w, h) -> {
            if (phase == Phase.TITLE && screen instanceof TitleScreen) title = screen;
        });
        ClientPlayConnectionEvents.JOIN.register((handler, sender, client) -> ticks = 0);
        ClientTickEvents.END_CLIENT_TICK.register(Demo::tick);
    }

    private static void tick(MinecraftClient mc) {
        // open the world from the title screen once the game has finished loading its resources
        if (phase == Phase.TITLE && title != null && mc.currentScreen == title && mc.getOverlay() == null) {
            phase = Phase.SETTLE;
            GLFW.glfwSetWindowSize(mc.getWindow().getHandle(), 1280, 720);
            mc.createIntegratedServerLoader().start(title, WORLD);
            return;
        }
        if (mc.player == null || phase == Phase.TITLE || phase == Phase.DONE) return;
        ticks++;
        if (video != null) frame(mc);
        switch (phase) {
            case SETTLE -> { // a clear noon sky, a clean screen, and open sky to build in
                if (ticks == 40) {
                    mc.gameRenderer.setRenderHand(false);
                    mc.options.tutorialStep = TutorialStep.NONE;
                    mc.getTutorialManager().setStep(TutorialStep.NONE);
                    mc.getToastManager().clear();
                    for (String c : List.of("gamerule sendCommandFeedback false", "time set 6000", "weather clear",
                            "gamerule doDaylightCycle false", "gamerule doWeatherCycle false", "gamemode creative",
                            "tp @s ~ ~50 ~")) mc.player.networkHandler.sendChatCommand(c);
                }
                if (ticks == 45) { // hover in open sky: the build stands on its own base, nothing in the way
                    mc.player.getAbilities().flying = true;
                    mc.player.sendAbilitiesUpdate();
                }
                if (ticks >= 120) {
                    start(mc);
                    log("asking for " + CANDIDATES + " candidates: " + PROMPT);
                    mc.player.networkHandler.sendChatCommand("build batch " + CANDIDATES + " " + PROMPT);
                    next(Phase.ASK);
                }
            }
            case ASK -> { // step back and up so the whole build is in view
                if (ticks == 10) mc.player.networkHandler.sendChatCommand("tp @s ^ ^20 ^-12 ~ 24");
                if (ticks == 15) {
                    mc.options.getChatVisibility().setValue(ChatVisibility.HIDDEN); // the last command is sent: hide chat
                    mc.player.getAbilities().flying = true;
                    mc.player.sendAbilitiesUpdate();
                    next(Phase.WAIT);
                }
            }
            case WAIT -> {
                HoloRenderer.Batch b = TextcraftClient.batch();
                if (b != null && settled(b)) {
                    if (ticks > 60) { log("all candidates written"); next(Phase.BROWSE); }
                } else if (ticks > TIMEOUT_TICKS) {
                    log("gave up waiting for the candidates");
                    finish();
                }
            }
            case BROWSE -> {
                HoloRenderer.Batch b = TextcraftClient.batch();
                if (b == null) { finish(); return; }
                if (ticks < SHOW_TICKS) return;
                if (browsed < b.candidates.length - 1) { // show the next one: it rises in, then turns solid
                    b.shown = (b.shown + 1) % b.candidates.length;
                    b.candidates[b.shown].reveal();
                    browsed++;
                    ticks = 0;
                    return;
                }
                int pick = b.shown;
                for (int i = 0; b.candidates[pick].status != HoloNet.DONE && i < b.candidates.length; i++)
                    pick = (pick + 1) % b.candidates.length;
                b.shown = pick;
                PacketByteBuf buf = PacketByteBufs.create();
                buf.writeByte(HoloNet.PLACE);
                buf.writeVarInt(pick);
                ClientPlayNetworking.send(HoloNet.ACTION, buf);
                log("placing candidate " + (pick + 1));
                next(Phase.PLACE);
            }
            case PLACE -> { if (ticks > 20 * 7) finish(); } // the build goes up in about 3 s; hold on it after
            default -> { }
        }
    }

    private static boolean settled(HoloRenderer.Batch b) {
        for (HoloRenderer.Candidate c : b.candidates) if (c.status == HoloNet.WRITING || c.queued() > 0) return false;
        return true;
    }

    private static void next(Phase p) {
        phase = p;
        ticks = 0;
    }

    /** Start ffmpeg reading raw frames of the game window, halved until no wider than 1600 pixels. */
    private static void start(MinecraftClient mc) {
        int fw = mc.getFramebuffer().textureWidth, fh = mc.getFramebuffer().textureHeight;
        step = 1;
        while (fw / step > 1600) step *= 2;
        width = fw / step / 2 * 2;
        height = fh / step / 2 * 2;
        try {
            ffmpeg = new ProcessBuilder("ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                    "-s", width + "x" + height, "-r", String.valueOf(FPS), "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast", OUT)
                    .redirectErrorStream(true).redirectOutput(ProcessBuilder.Redirect.INHERIT).start();
            video = ffmpeg.getOutputStream();
            log("recording " + width + "x" + height + " to " + OUT);
        } catch (IOException e) {
            log("could not start ffmpeg: " + e);
        }
    }

    /** One frame: the last rendered image of the window, HUD included. */
    private static void frame(MinecraftClient mc) {
        try (NativeImage img = ScreenshotRecorder.takeScreenshot(mc.getFramebuffer())) {
            if (img.getWidth() / step < width || img.getHeight() / step < height) return; // the window was resized
            ByteBuffer out = ByteBuffer.allocate(width * height * 4).order(ByteOrder.LITTLE_ENDIAN);
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++) out.putInt(img.getColor(x * step, y * step) | 0xFF000000); // ABGR: RGBA bytes
            video.write(out.array());
        } catch (IOException e) {
            log("recording stopped: " + e);
            video = null;
        }
    }

    private static void finish() {
        phase = Phase.DONE;
        MinecraftClient.getInstance().options.getChatVisibility().setValue(ChatVisibility.FULL);
        try {
            if (video != null) video.close();
            if (ffmpeg != null) ffmpeg.waitFor();
        } catch (IOException | InterruptedException ignored) {
        }
        log("done: " + OUT);
    }

    private static void log(String s) {
        System.out.println("[textcraft-demo] " + s);
    }
}
