# anuga-prep

Pre- and post-processing for ANUGA 4.x flood models from GIS files, replacing the QGIS2 "QGIS Anuga GUI" plugin workflow with plain Python.

| Step | Function |
|---|---|
| Polygons (`Type` B/I/H, `MaxTriArea`) and boundary-tag lines (`Tag` or `Name`) from GeoPackage or shapefile → mesh specification | `read_mesh_layers()` |
| Mesh specification → ANUGA domain (and optionally `domain.tsh`) | `build_domain()` |
| DEM or any continuous raster → elevation, stage (bilinear, NoData checked) | `set_quantity_from_raster()` |
| Land-cover raster plus a Manning lookup → friction | `set_friction_from_landcover()` |
| Sea level inside polygons → initial stage | `set_initial_stage()` |
| Half-sine storm surge boundary, rainfall in mm/h | `surge_boundary()`, `add_rainfall()` |
| sww → GeoTIFF with CRS (depth, speed, stage, max or a time index) | `sww_to_geotiff()` |
| Mesh with quantities → GeoPackage for inspection | `mesh_to_gpkg()` |

The layer convention is that of the QGIS plugin, so existing project layers are read unchanged. Bounding-polygon edges not covered by a tag line get `default_tag` (`exterior`). Hole edges get ANUGA's tag `interior`. Every tag listed by `domain.get_boundary_tags()` must be bound in `domain.set_boundary()`.

## Example

```python
import anuga
import anuga_prep as ap

spec = ap.read_mesh_layers("mesh.gpkg", "mesh.gpkg", polygons_layer="polygons", tags_layer="tags", verbose=True)
domain = ap.build_domain(spec, mesh_filename="domain.tsh", verbose=True)
ap.set_quantity_from_raster(domain, "elevation", "dem.tif")
ap.set_friction_from_landcover(domain, "landcover.tif", {111: 0.1, 211: 0.035, 523: 0.02}, default=0.05)
ap.set_initial_stage(domain, 0.0, polygons=[sea_polygon])
domain.set_name("run"); domain.set_flow_algorithm("DE1")
domain.set_boundary({"sea": ap.surge_boundary(domain, peak=1.8, period=3 * 3600),
                     "exterior": anuga.Reflective_boundary(domain),
                     "interior": anuga.Reflective_boundary(domain)})
for t in domain.evolve(yieldstep=300, finaltime=3 * 3600):
    domain.print_timestepping_statistics()
ap.sww_to_geotiff("run.sww", "run_depth_max.tif", quantity="depth", reduction=max, cellsize=2.0, crs=spec.crs)
```

For parallel runs, build the domain and set quantities on rank 0, then `domain = anuga.distribute(domain)`, set boundaries, evolve, `domain.sww_merge(delete_old=True)` and `anuga.finalize()`, launched with `mpiexec -np N python -u run.py`.

## Requirements and tests

Python ≥ 3.10, ANUGA ≥ 4.2, geopandas, shapely ≥ 2, rasterio. `pytest tests` runs an end-to-end synthetic coastal surge case (about 10 s). ANUGA's mesh generator wraps Shewchuk's Triangle, which its authors describe as free for non-commercial use only.

## Acknowledgements

The development of `anuga-prep` was assisted by Claude (Anthropic), see [`ACKNOWLEDGEMENTS.md`](ACKNOWLEDGEMENTS.md).

## Licence

Apache License 2.0 (see `LICENSE`), the same licence as ANUGA. Copyright 2026 Arthur Hrast Essenfelder.
