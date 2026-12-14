package dev.textcraft.build;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import net.fabricmc.loader.api.FabricLoader;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/** config/imaginari.json (read from the old config/textcraft-build.json if only that exists), written with defaults on first start. */
public class BuildConfig {
    /** The build server: by default the public one behind the website (web/modal_api.py in the textcraft repo),
     *  which needs no keys; "http://127.0.0.1:8765" for your own (mc/server.py). */
    public String serverUrl = "https://accordance--textcraft-web-api.us-east.modal.run";
    /** Place blocks while the model is still writing the program (false: wait, then place the whole build,
     *  centred on its real footprint). */
    public boolean stream = true;
    /** Start the model's GPU when you join a world, so the first /build streams almost at once. Costs a cold
     *  start (~$0.10-0.20 on Modal) each time you join, plus idle GPU time until you build, so it is off by default. */
    public boolean prewarmOnJoin = false;
    /** Empty blocks between the player and the near side of the build. */
    public int gap = 3;
    /** Clear existing blocks (terrain, trees) inside the build's bounding box, so rooms are not full of dirt. */
    public boolean clearArea = true;
    /** After a build is placed, connect its redstone dust and power its circuits (false: leave redstone inert,
     *  exactly as placed). */
    public boolean redstoneUpdates = true;
    /** Block changes per server tick; lower it if big builds lag the server. */
    public int blocksPerTick = 4000;
    /** About how many seconds a build takes to go up block by block, bottom first, once its blocks are known
     *  (0: all at once). Small builds go up at no less than 24 blocks a tick. */
    public double buildSeconds = 3;
    /** Seconds to wait for the server in non-streaming mode. A cold start on Modal takes about 4 minutes. */
    public int timeoutSeconds = 420;
    /** How many builds per player /build undo can take back. */
    public int undoDepth = 5;

    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();

    public static BuildConfig load() {
        Path dir = FabricLoader.getInstance().getConfigDir();
        Path path = dir.resolve("imaginari.json");
        Path old = dir.resolve("textcraft-build.json");
        BuildConfig cfg = new BuildConfig();
        try {
            Path from = Files.exists(path) ? path : Files.exists(old) ? old : null;
            if (from != null) {
                BuildConfig read = GSON.fromJson(Files.readString(from), BuildConfig.class);
                if (read != null) cfg = read;
            }
            Files.writeString(path, GSON.toJson(cfg)); // add any new fields with their defaults
        } catch (IOException | RuntimeException e) {
            TextcraftBuild.LOG.warn("could not read/write {}: {}", path, e.toString());
        }
        return cfg;
    }
}
