# Web demo

A page where anyone can try the model without installing the mod: a 3D view (prismarine-viewer, the renderer
behind our training pictures) of a gallery of the student's builds, and a prompt box that builds live.

- `make_gallery.py` runs the final student's eval replies into builds (no GPU); `public/gallery.json` lists the ones
  on show, with thumbnails in `public/thumbs/`.
- `modal_api.py` is the live-build API on Modal: the build server's own streaming build, on the deployed student,
  capped per visitor (6 an hour) and per day (300). Its URL goes in `public/config.js`.
- `npm install && npm run build` writes the site to `dist/`, static files only.

```bash
uv run python -m web.make_gallery
uv run modal deploy web/modal_api.py
cd web && npm install && npm run build
```
