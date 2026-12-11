"""Set ANUGA quantities from rasters, replacing the X,Y,Z CSV export of the QGIS workflow."""

from __future__ import annotations

import numpy as np
import rasterio
from shapely import contains_xy
from shapely.geometry import Polygon


def raster_xyz(path: str,
               band: int = 1,
               fill: float | None = None) -> tuple:
    """Read a raster as ANUGA's ``raster=(x, y, Z)`` tuple.

    ``x`` and ``y`` are ascending cell-centre coordinates and ``Z`` keeps the
    north-up row order of the file (first row northernmost), because
    ``anuga.fit_interpolate.interpolate2d.interpolate_raster`` flips the rows
    itself (its docstring says the opposite; the code, ANUGA 3.x, does
    ``numpy.flipud``). NoData becomes NaN, or ``fill`` when given. Rotated
    rasters are refused.
    """
    # Reading...
    with rasterio.open(path) as src:
        t = src.transform
        if t.b != 0 or t.d != 0:
            raise ValueError("Rotated rasters are not supported.")
        z = src.read(band, masked=True).astype("float64").filled(np.nan)
    # Processing...
    x = t.c + t.a * (np.arange(z.shape[1]) + 0.5)
    y = t.f + t.e * (np.arange(z.shape[0]) + 0.5)
    if t.e > 0:
        z = z[::-1, :]
    else:
        y = y[::-1]
    if t.a < 0:
        x, z = x[::-1], z[:, ::-1]
    if fill is not None:
        z = np.where(np.isnan(z), fill, z)
    return x, y, z


def set_quantity_from_raster(domain,
                             name: str,
                             path: str,
                             band: int = 1,
                             fill: float | None = None,
                             location: str = "vertices",
                             verbose: bool = False) -> int:
    """Bilinear interpolation of a raster onto the mesh (``set_quantity(raster=...)``).

    Raises if any mesh point falls on NoData or outside the raster unless
    ``fill`` is given. Returns the number of filled values.
    """
    x, y, z = raster_xyz(path, band)
    domain.set_quantity(name, raster=(x, y, z), location=location)
    q = domain.quantities[name]
    vals = q.vertex_values if location == "vertices" else q.centroid_values
    bad = np.isnan(vals)
    nbad = int(bad.sum())
    if nbad:
        if fill is None:
            raise ValueError(f"{nbad} {location} values of '{name}' fall on NoData or outside {path}; "
                             "extend the raster or pass fill=.")
        vals = np.where(bad, fill, vals)
        domain.set_quantity(name, numeric=vals, location=location)
    if verbose:
        print(f"{name}: min {np.nanmin(vals):.3f}, max {np.nanmax(vals):.3f}, filled {nbad}")
    return nbad


def set_friction_from_landcover(domain,
                                path: str,
                                lookup: dict,
                                default: float | None = None,
                                band: int = 1,
                                verbose: bool = False) -> dict:
    """Manning's n per triangle from a categorical land-cover raster (nearest cell at the centroid).

    ``lookup`` maps class codes to Manning's n. Classes missing from it, NoData
    and points outside the raster take ``default``, or raise when it is None.
    Returns the count of triangles per class.
    """
    # Reading...
    pts = domain.get_centroid_coordinates(absolute=True)
    with rasterio.open(path) as src:
        nod = src.nodata
        cls = np.array([v[0] for v in src.sample(pts, indexes=band, masked=False)])
        rows, cols = rasterio.transform.rowcol(src.transform, pts[:, 0], pts[:, 1])
        inside = (np.asarray(rows) >= 0) & (np.asarray(rows) < src.height) & (np.asarray(cols) >= 0) & (np.asarray(cols) < src.width)
    # Processing...
    n = np.full(len(cls), np.nan)
    for code, val in lookup.items():
        n[(cls == code) & inside] = val
    missing = np.isnan(n)
    if missing.any():
        if default is None:
            codes = sorted(set(cls[missing & inside].tolist()) - ({nod} if nod is not None else set()))
            raise ValueError(f"{int(missing.sum())} triangles have no Manning value "
                             f"(classes not in lookup: {codes[:20]}, outside raster: {int((~inside).sum())}).")
        n[missing] = default
    domain.set_quantity("friction", numeric=n, location="centroids")
    counts = {int(c): int((cls == c).sum()) for c in np.unique(cls[inside])}
    if verbose:
        print(f"friction: {len(counts)} classes, {int(missing.sum())} triangles at default")
    return counts


def set_initial_stage(domain,
                      level: float,
                      polygons: list | None = None) -> None:
    """Initial water surface: ``max(elevation, level)`` inside ``polygons`` (e.g. the sea), dry elsewhere.

    Without ``polygons`` the level applies everywhere, which also fills inland
    depressions below it. Call after elevation is set.
    """
    elev = domain.quantities["elevation"].vertex_values
    stage = elev.copy()
    if polygons is None:
        wet = np.ones(len(elev), dtype=bool)
    else:
        c = domain.get_centroid_coordinates(absolute=True)
        wet = np.zeros(len(elev), dtype=bool)
        for p in polygons:
            wet |= contains_xy(Polygon(p), c[:, 0], c[:, 1])
    stage[wet] = np.maximum(elev[wet], level)
    domain.set_quantity("stage", numeric=stage, location="vertices")
