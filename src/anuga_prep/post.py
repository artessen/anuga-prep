"""Post-processing of ANUGA sww output to GeoTIFF."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import rasterio


def sww_to_geotiff(sww: str,
                   out_tif: str,
                   quantity: str = "depth",
                   reduction=max,
                   cellsize: float = 10.0,
                   crs=None,
                   nodata: float = -9999.0,
                   overwrite: bool = False,
                   verbose: bool = False) -> str:
    """Grid an sww quantity with ``anuga.sww2dem`` and write a compressed GeoTIFF with its CRS.

    ``reduction`` is ``max``, ``min``, ``mean`` or a time index, as in
    ``sww2dem``. ``quantity`` is any sww2dem quantity (``depth``, ``stage``,
    ``speed``, ``momentum``, ``elevation``, ...).
    """
    import anuga

    if os.path.exists(out_tif) and not overwrite:
        raise FileExistsError(f"{out_tif} exists; pass overwrite=True.")
    with tempfile.TemporaryDirectory() as tmp:
        asc = os.path.join(tmp, "grid.asc")
        # Processing...
        anuga.sww2dem(sww, asc, quantity=quantity, reduction=reduction, cellsize=cellsize,
                      NODATA_value=nodata, verbose=False)
        # Writing...
        with rasterio.open(asc) as src:
            data = src.read(1)
            prof = src.profile
        for k in ("blockxsize", "blockysize", "tiled"):
            prof.pop(k, None)
        prof.update(driver="GTiff", compress="deflate", predictor=3, tiled=True,
                    blockxsize=256, blockysize=256, dtype="float32", nodata=nodata, crs=crs)
        with rasterio.open(out_tif, "w", **prof) as dst:
            dst.write(data.astype("float32"), 1)
    if verbose:
        v = data[data != nodata]
        print(f"{out_tif}: {quantity} {getattr(reduction, '__name__', reduction)}, "
              f"{v.size} cells, max {v.max() if v.size else np.nan:.3f}")
    return out_tif
