# Efficient Vidu S3 comparison gallery

[Live demo](https://aaaaxiaoxu.github.io/Efficient-Vidu-S3/) · [Page entry point](index.html)

Open `frontend/index.html` in a browser with H.264 and AAC support. No
package installation, model weights, inference server or build is required.
The interactive inference client in `src/interaction/` is a separate app.

## Media

Each scene in `comparison.js` has two 24 fps videos and their first-frame
posters in `media/`:

| Side | File stem | Output |
| --- | --- | --- |
| Left | `<id>-refiner` | Official Vidu S3 Refiner, 576 × 1024 |
| Right | `<id>-general` | General 4×, 1152 × 2048 |

Both sides must use the same source clip, frame count and audio. Each stem
needs an MP4 and a JPEG with the `.jpg` extension. Only the right video
plays audio. The red and green labels are generation benchmarks, not
the playback rate.

## Publishing

The source lives in `main:frontend/`. GitHub Pages currently serves the
root of the `gh-pages` branch. Updating `main` alone does not redeploy
the site. For a release, publish the contents of this folder at the
branch root, including `.nojekyll`, without adding a `frontend/` URL prefix.
