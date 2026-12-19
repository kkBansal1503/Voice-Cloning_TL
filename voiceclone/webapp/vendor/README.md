# Third-party files used by the web app

Copied from npm packages, so the app needs no build step and no CDN. The two Three.js build files are minified with esbuild 0.28.2 (`--minify --format=esm`), which removes comments and shortens names; the add-ons and fonts are unchanged.

| Files | Package | Licence |
| :--- | :--- | :--- |
| `three/three.module.js`, `three/three.core.js`, `three/addons/**` | `three` 0.187.0 | MIT (`three/LICENSE`) |
| `../fonts/geist-*.woff2` | `@fontsource-variable/geist` | SIL OFL 1.1 (`../fonts/LICENSE-geist.txt`) |
| `../fonts/instrument-serif-*.woff2` | `@fontsource/instrument-serif` | SIL OFL 1.1 (`../fonts/LICENSE-instrument-serif.txt`) |
| `../fonts/jetbrains-mono-*.woff2` | `@fontsource-variable/jetbrains-mono` | SIL OFL 1.1 (`../fonts/LICENSE-jetbrains-mono.txt`) |

The simplex-noise function inside `../js/scene.js` is by Ian McEwan and Stefan Gustavson (Ashima Arts), MIT licence.
