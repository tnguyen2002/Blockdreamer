# Putting Imaginari on Modrinth

Everything to paste or upload is in this folder. Steps in order:

1. Sign in at https://modrinth.com (GitHub login works), then click **+ → New project**.
   - Name: `Imaginari`
   - URL: `imaginari`
   - Visibility: Public
   - Summary: `Type /build and a description: an open AI model builds it in front of you, up to 128 blocks on every side.`
2. **Settings → General**
   - Icon: `icon.png`
   - Client side: **Optional**
   - Server side: **Required**

   (The mod runs where the world runs: in singleplayer that is your own game, and on multiplayer it is the server. Players don't need the mod to use `/build`, but with it they also see the holograms.)
3. **Settings → Tags**
   - Categories: Utility, Decoration (pick up to 3)
   - Additional: Game mechanics
4. **Settings → License:** MIT, which Modrinth links to the `LICENSE` file on GitHub.
5. **Settings → Links**
   - Issues: https://github.com/tnguyen2002/Imaginari/issues
   - Source: https://github.com/tnguyen2002/Imaginari
   - Wiki: https://imaginari.lovable.app/docs
6. **Description:** paste all of `description.md`.
7. **Gallery:** upload the five images in `gallery/`. Mark `1-volcano.jpg` as featured. Suggested titles:
   - 1: "An erupting volcano"
   - 2: "A build going up, with the hologram around it"
   - 3: "`/build batch`: the candidates as holograms"
   - 4: "A snowy mountain"
   - 5: "A mountain island"
8. **Versions → Create a version**
   - File: `mc/mod/build/libs/imaginari-0.1.0.jar` (also at https://imaginari.lovable.app/downloads/imaginari-0.1.0.jar)
   - Version number: `0.1.0`
   - Name: `Imaginari 0.1.0`
   - Channel: Release
   - Loaders: Fabric
   - Game versions: 1.20.1
   - Dependencies: Fabric API, **required**
   - Changelog: `First release.`
9. **Submit for review.** A Modrinth moderator checks the project by hand before it goes public, which usually takes a few days. The "Needs an internet connection" section is there for that review: Modrinth's rules require a mod that contacts an outside server to say so on its page.

## After approval

Link the Modrinth page from the website's install page, from the README, and in the X thread.
