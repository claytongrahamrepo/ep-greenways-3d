# Greenway 3D

**Concept only. This is not a city proposal or an engineering design.** A 3D view of East Providence's planned neighborhood greenways, showing treatments in the style of Minneapolis, Montréal, Portland and Somerville, with rough costs.

**Open it here: https://claytongrahamrepo.github.io/ep-greenways-3d/** (works on computers and phones, no account needed)

To run your own copy, download this repository, run `python3 -m http.server -d site_pub` in its folder, and open http://localhost:8000. Every push to `main` updates the website (`.github/workflows/pages.yml`).

Sources: RIGIS aerial photos (spring 2026), USGS laser scan (2022), OpenStreetMap contributors, and the city's Bicycle and Pedestrian Plan and Safety Action Plan. The viewer uses three.js (MIT license).

## How it was built

`site_all/` is the citywide viewer. The page loads three.js from `site_all/lib` and the 3D tiles as you move.

Run in this order with `.venv/bin/python -W ignore`:

1. `pipe/routes.py`, `pipe/legs.py`: greenway streets, 61 stretches (`out/legs.geojson`), from the purple lines on the plan's network map plus: all of Grove Avenue to Broadway (the map stops at North Carpenter), Greenwood Avenue (in the project table, not on the map), a short piece of Newport Avenue, and an unnamed loop off Forbes Street (name is a best match). Boyd, Dartmouth and Turner avenues are purple on that map but are not in the project table.
2. `pipe/fetch.py img` and `pipe/fetch.py lidar` (can run together), then `pipe/index.py`: RIGIS spring 2026 3-inch aerials, state elevation (in feet), USGS 2022 laser scan.
3. `pipe/measure.py k n`: curb lines from the laser height step and the photo's color edge, junctions from OpenStreetMap. `pipe/qa.py` draws the curb lines on the photos.
4. `pipe/build.py k n [--force] [--nojpg]`: 160 m tiles with ground, houses, trees and photo. Roof shapes come from `pipe/roofs.py` (flat planes meeting at straight ridges, vertical walls at height steps). `--dump` saves the roofs so `pipe/roofcheck.py k n` can score them against the laser points. When running shards side by side, set `VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1`.
5. `pipe/plan.py [--wide]`: places each city's treatments. All the placement rules live here. `pipe/check.py` tests them. Also works out rough cost (unit prices `U`, from the Safety Action Plan toolkit), parking lost, longest gap between slowing features and 2021-2025 crashes for each street.
6. `pipe/cars.py k n`, `pipe/poles.py k n`: parked cars from the photos and utility poles from the scan. Needs the tiles from step 4 (house outlines).
7. `pipe/webp.py k n 70`: paints the detected cars out of the tile photos and re-encodes them as WebP at full resolution (the online page is capped at 256 MB per version).
8. `pipe/pack.py`: bundles everything into `site_pub/`, which is what goes online.

Limits: treatments are concepts placed by rule. Not checked: traffic counts, truck turning, drainage, hydrants, fire access. Street widths are measured automatically; curbs on 11 streets were set by hand (`FIX` in `pipe/plan.py`). House colors, siding, windows, doors, branches and wires are made up (`site_all/lib/scene.js`). Some parked cars and poles are missed. Costs are for ranking streets, not budgets: no design or contingency, traffic circles use the chicane price.
