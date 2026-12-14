![/build an erupting volcano](https://raw.githubusercontent.com/tnguyen2002/Imaginari/main/assets/imaginari-volcano.gif)

**Type what you want built. An AI model builds it in front of you, up to 128 blocks on every side.**

```
/build an erupting volcano with lava running down its sides
```

The build appears as a hologram while the model is still writing it. When the model finishes, the blocks go up from the bottom, along with any people and animals the build calls for.

Imaginari is an open model (Ministral 8B) that we trained to write Minecraft builds as small programs. The full writeup, the training data and the code are linked below. You can also [try it in your browser](https://imaginari.lovable.app) without installing anything.

## Commands

| Command | What it does |
|---|---|
| `/build <description>` | Builds it in front of you |
| `/build improve <description>` | The same, and also shows you the detailed request the model was given |
| `/build batch <2-8> <description>` | Several builds of the same request as holograms: flip through them with ← and →, press Enter to place one, Backspace to discard them all |
| `/refine <change>` | Changes your last build ("make the roof red", "add a second tower") |
| `/build undo` | Takes back your last build (up to 5) |

The commands need cheats turned on. In singleplayer, create the world with cheats on, or press Esc, choose Open to LAN, and set Allow Cheats to ON. On a server, you must be an operator.

## Install

1. Install [Fabric](https://fabricmc.net/use/installer/) for Minecraft **1.20.1**.
2. Put this mod and [Fabric API](https://modrinth.com/mod/fabric-api) in your `mods` folder.
3. Open a world with cheats on, face some open ground, and type `/build …`.

There are no keys or accounts to set up.

## Needs an internet connection

The model doesn't run on your computer. Each `/build` sends the text you typed to our build server, which runs the model on a GPU and sends the blocks back. Nothing else from your game is sent.

- A small language model (GLM 5.3 Flash, through OpenRouter) first rewrites your request into a detailed one.
- The server uses your IP address only to count builds for the rate limit.
- The server is shared with everyone using the mod and the website, so each player gets a limited number of builds an hour.
- If the GPU has been idle, the first build can take a few minutes while the server starts up. After that, builds start streaming within seconds.

**To use your own GPU instead,** with no shared limits, deploy the model to your own Modal account and set `serverUrl` in `config/imaginari.json`. The [install guide](https://github.com/tnguyen2002/Imaginari/blob/main/mc/INSTALL.md) has the steps.

## On a server

Install the mod on the server. Players don't need the mod to use `/build`, but players who have it also see the hologram previews and can use the batch picker.

## Links

- Website and writeup: https://imaginari.lovable.app
- Source code (MIT): https://github.com/tnguyen2002/Imaginari
- Model: https://huggingface.co/YashSax/imaginari-ministral-8b
- Training data: https://huggingface.co/datasets/tnguyen2002/Imaginari

Made for the WhiteCircle Halo competition. The model was trained with [Halo](https://github.com/whitecircle/halo).
