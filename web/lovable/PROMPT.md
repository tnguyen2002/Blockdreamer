Build a one-page landing site for "textcraft": a small open 8B model (fine-tuned from Ministral 8B with the Halo training framework) that turns a sentence into a Minecraft build, written as code and placed block by block.

Layout, top to bottom:
1. A slim top bar: "textcraft" wordmark on the left; links on the right: "GitHub" (https://github.com/tnguyen2002/textcraft), "Dataset" (https://huggingface.co/datasets/tnguyen2002/textcraft), "Halo" (https://github.com/whitecircle/halo).
2. Hero: headline "Type a build. Watch it appear." and one line under it: "An 8B open model that writes Minecraft builds as code, block by block. Try it below, no install needed."
3. The live demo, the centerpiece: a full-width iframe, about 78vh tall (min 520px), rounded corners, subtle border and shadow, with src="/demo/index.html?embed" and allow="fullscreen". Title it "textcraft live demo". Do not build the demo yourself; the files in public/demo/ are added separately. Under it a small muted caption: "Pick a build from the gallery or type your own. Live builds run on a GPU that sleeps when idle; the first one can take about a minute."
4. "How it works", three short cards: "Describe it" (you write one sentence), "The model writes code" (a small DSL of shapes, walls, roofs and figures, planned before it is written), "Blocks go up" (the code runs and places every block, streamed as the model writes).
5. "How it was trained", a short paragraph: distilled from a large teacher model into an 8B student with supervised fine-tuning, then improved with rounds of reinforcement learning (GRPO), rewarded by a vision model that scores each build from rendered views, all with Halo.
6. "Play it in Minecraft": one line saying there is a Fabric 1.20.1 mod with a /build command, linking to the GitHub repo.
7. Footer: "Not an official Minecraft product. Not approved by or associated with Mojang or Microsoft."

Style: dark, clean and modern (near-black background, off-white text, one soft green accent #7fd48a), generous spacing, Inter or system font, responsive on phones (iframe stays full width). No stock images, no fake testimonials, no sign-up forms.
