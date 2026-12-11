"""Re-run of a former QGIS-plugin ANUGA case (Venice, San Marco storm surge) with anuga-prep.

The former case (ANUGA 1.x, Python 2) read a mesh exported by the QGIS plugin
(domain.tsh) and per-triangle elevation, friction and stage CSVs produced by
zonal statistics in R. Here the mesh is rebuilt from the same GIS layers and
the quantities are fitted from the source rasters, then the maximum depth is
compared with the former result.

Usage (paths are the user's own; no data ships with the package):
    python examples/venice_sanmarco.py <case_dir> <dtm.tif> <friction.tif> <out_dir>
        [--max-area 5] [--hours 3] [--ref-depth former_depth_max.tif]

<case_dir> holds regionBoundaries.shp (Type B, MaxTriArea) and boundaryTags.shp
(Type BT, field Tag = SanMarco | PuntaSalute), EPSG:3004.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

import anuga_prep as ap

p = argparse.ArgumentParser()
p.add_argument("case_dir")
p.add_argument("dtm")
p.add_argument("friction")
p.add_argument("out_dir")
p.add_argument("--max-area", type=float, default=None, help="override MaxTriArea (m2) of the layer")
p.add_argument("--hours", type=float, default=3.0)
p.add_argument("--ref-depth", default=None, help="former maximum-depth GeoTIFF (no CRS) to compare with")
a = p.parse_args()
case, out = Path(a.case_dir), Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()

# Reading... GIS layers -> mesh (tag field "Tag" in the former layers, auto-detected)
spec = ap.read_mesh_layers(str(case / "regionBoundaries.shp"), str(case / "boundaryTags.shp"),
                           verbose=True)
if a.max_area is not None:
    spec.maximum_triangle_area = a.max_area
print("boundary tags:", {k: len(v) for k, v in spec.boundary_tags.items()})
domain = ap.build_domain(spec, mesh_filename=str(out / "domain.tsh"), verbose=True)
print(f"{len(domain)} triangles, mesh in {time.time() - t0:.0f} s")

# Processing... quantities from rasters. Initial stage as in the former stage.csv: canals (every
# triangle below 0 m) at mean sea level 0 m, land dry.
ap.set_quantity_from_raster(domain, "elevation", a.dtm, verbose=True)
ap.set_quantity_from_raster(domain, "friction", a.friction, verbose=True)
ap.set_initial_stage(domain, 0.0)
domain.set_name("sanmarco")
domain.set_datadir(str(out))
domain.set_minimum_storable_height(0.01)
domain.set_flow_algorithm("DE1")
domain.set_quantities_to_be_stored({"elevation": 1, "stage": 2, "xmomentum": 2, "ymomentum": 2})

# Processing... boundaries as in the former script: 1.87 m half-sine surge over 3 h at
# Punta della Salute, neutral (transmissive stage, zero momentum) at San Marco.
import anuga
bnd = {"PuntaSalute": ap.surge_boundary(domain, peak=1.87, period=3 * 3600.0),
       "SanMarco": anuga.Transmissive_stage_zero_momentum_boundary(domain)}
for tag in spec.boundary_tags:
    bnd.setdefault(tag, anuga.Reflective_boundary(domain))
domain.set_boundary(bnd)

t1 = time.time()
for t in domain.evolve(yieldstep=600, finaltime=a.hours * 3600):
    print(f"t = {t / 3600:5.2f} h  volume {domain.get_water_volume():10.1f} m3  wall {time.time() - t1:6.0f} s",
          flush=True)
print(f"evolve: {time.time() - t1:.0f} s")

# Writing... maximum depth at 0.5 m with the CRS
tif = ap.sww_to_geotiff(str(out / "sanmarco.sww"), str(out / "depth_max.tif"), quantity="depth",
                        cellsize=0.5, crs="EPSG:3004", overwrite=True, verbose=True)

if a.ref_depth:
    # Reading... former result on its own grid (sww2dem output written without CRS)
    with rasterio.open(a.ref_depth) as r:
        ref = r.read(1, masked=True).filled(np.nan)
        rtr = r.transform
    new = np.full(ref.shape, np.nan, dtype="float32")
    with rasterio.open(tif) as s:
        reproject(s.read(1, masked=True).filled(np.nan), new, src_transform=s.transform, src_crs="EPSG:3004",
                  dst_transform=rtr, dst_crs="EPSG:3004", src_nodata=np.nan, dst_nodata=np.nan,
                  resampling=Resampling.nearest)
    both = np.isfinite(ref) | np.isfinite(new)
    r0, n0 = np.nan_to_num(ref)[both], np.nan_to_num(new)[both]
    for th in (0.1, 0.3):
        wr, wn = r0 >= th, n0 >= th
        csi = (wr & wn).sum() / max((wr | wn).sum(), 1)
        print(f"depth >= {th} m: former {wr.sum()} cells, new {wn.sum()}, CSI {csi:.3f}")
    deep = (r0 > 0.1) | (n0 > 0.1)
    print(f"max depth former {np.nanmax(ref):.3f} m, new {np.nanmax(new):.3f} m; "
          f"relative bias in cells > 0.1 m {(n0[deep] - r0[deep]).sum() / r0[deep].sum():+.3f}")
