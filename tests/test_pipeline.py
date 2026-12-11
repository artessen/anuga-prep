"""End-to-end check on a synthetic coast: GIS layers -> mesh -> quantities -> surge run -> GeoTIFF."""

import numpy as np
import geopandas as gpd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Polygon

import anuga_prep as ap

X0, Y0 = 300000.0, 4900000.0      # EPSG:32633
W, H = 1000.0, 600.0
CRS = "EPSG:32633"


@pytest.fixture
def case(tmp_path):
    # Polygons in the QGIS plugin convention: B bounding, I refinement region, H hole.
    box = Polygon([(X0, Y0), (X0 + W, Y0), (X0 + W, Y0 + H), (X0, Y0 + H)])
    town = Polygon([(X0 + 400, Y0 + 200), (X0 + 600, Y0 + 200), (X0 + 600, Y0 + 400), (X0 + 400, Y0 + 400)])
    hole = Polygon([(X0 + 800, Y0 + 50), (X0 + 850, Y0 + 50), (X0 + 850, Y0 + 100), (X0 + 800, Y0 + 100)])
    gpd.GeoDataFrame({"Type": ["B", "I", "H"], "MaxTriArea": [400.0, 50.0, None]},
                     geometry=[box, town, hole], crs=CRS).to_file(tmp_path / "mesh.gpkg", layer="polygons")
    # Sea tag on the western edge, only its southern 400 m (splits the edge).
    sea = LineString([(X0, Y0), (X0, Y0 + 400)])
    gpd.GeoDataFrame({"Type": ["BT"], "Name": ["sea"]}, geometry=[sea], crs=CRS).to_file(
        tmp_path / "mesh.gpkg", layer="tags")
    # DEM: -2 m at the western edge rising to +6 m in the east, 5 m cells with margin.
    res = 5.0
    nx, ny = int((W + 40) / res), int((H + 40) / res)
    tr = from_origin(X0 - 20, Y0 + H + 20, res, res)
    xc = X0 - 20 + res * (np.arange(nx) + 0.5)
    dem = np.tile(-2.0 + 8.0 * (xc - X0) / W, (ny, 1)).astype("float32")
    prof = dict(driver="GTiff", width=nx, height=ny, count=1, crs=CRS, transform=tr)
    with rasterio.open(tmp_path / "dem.tif", "w", dtype="float32", nodata=-9999, **prof) as d:
        d.write(dem, 1)
    lc = np.where(xc < X0 + 300, 1, 2)
    with rasterio.open(tmp_path / "lc.tif", "w", dtype="uint8", nodata=0, **prof) as d:
        d.write(np.tile(lc, (ny, 1)).astype("uint8"), 1)
    return tmp_path


def test_read_mesh_layers(case):
    spec = ap.read_mesh_layers(str(case / "mesh.gpkg"), str(case / "mesh.gpkg"),
                               polygons_layer="polygons", tags_layer="tags")
    assert len(spec.bounding_polygon) == 5            # the sea tag end point split the west edge
    assert set(spec.boundary_tags) == {"sea", "exterior"}
    assert len(spec.boundary_tags["sea"]) == 1
    assert len(spec.interior_regions) == 1 and len(spec.interior_holes) == 1


def test_pipeline(case):
    import anuga

    spec = ap.read_mesh_layers(str(case / "mesh.gpkg"), str(case / "mesh.gpkg"),
                               polygons_layer="polygons", tags_layer="tags")
    domain = ap.build_domain(spec, mesh_filename=str(case / "domain.tsh"))
    assert (case / "domain.tsh").exists()
    # Refinement region has smaller triangles than the rest.
    c = domain.get_centroid_coordinates(absolute=True)
    in_town = (c[:, 0] > X0 + 400) & (c[:, 0] < X0 + 600) & (c[:, 1] > Y0 + 200) & (c[:, 1] < Y0 + 400)
    assert domain.areas[in_town].max() <= 50.0 + 1e-6
    assert domain.areas[~in_town].mean() > domain.areas[in_town].mean()

    assert ap.set_quantity_from_raster(domain, "elevation", str(case / "dem.tif")) == 0
    e = domain.quantities["elevation"].centroid_values
    assert abs(e.min() + 2.0) < 0.2 and abs(e.max() - 6.0) < 0.2
    counts = ap.set_friction_from_landcover(domain, str(case / "lc.tif"), {1: 0.03, 2: 0.06})
    assert set(counts) == {1, 2}
    sea_poly = [[X0 - 1, Y0 - 1], [X0 + 250, Y0 - 1], [X0 + 250, Y0 + H + 1], [X0 - 1, Y0 + H + 1]]
    ap.set_initial_stage(domain, 0.0, polygons=[sea_poly])
    depth0 = domain.quantities["stage"].centroid_values - e
    assert depth0.max() > 1.5 and depth0[c[:, 0] > X0 + 300].max() == 0.0

    domain.set_name("synthetic")
    domain.set_datadir(str(case))
    domain.set_flow_algorithm("DE1")
    domain.set_boundary({"sea": ap.surge_boundary(domain, peak=3.0, period=1200.0),
                         "exterior": anuga.Reflective_boundary(domain),
                         "interior": anuga.Reflective_boundary(domain)})
    v0 = domain.get_water_volume()
    for _ in domain.evolve(yieldstep=300, finaltime=900):
        pass
    assert domain.get_water_volume() > v0                  # surge brought water in
    tif = ap.sww_to_geotiff(str(case / "synthetic.sww"), str(case / "depth_max.tif"),
                            quantity="depth", reduction=max, cellsize=10.0, crs=CRS)
    with rasterio.open(tif) as r:
        assert r.crs.to_string() == CRS
        d = r.read(1, masked=True)
        x_wet = r.transform.c + r.transform.a * (np.where((d > 0.05).any(axis=0))[0].max() + 0.5)
    assert x_wet > X0 + 300                                 # inundation reached beyond the initial shoreline
    ap.mesh_to_gpkg(domain, str(case / "mesh_out.gpkg"), crs=CRS)
    assert len(gpd.read_file(case / "mesh_out.gpkg")) == domain.number_of_elements


def test_half_sine():
    f = ap.half_sine(peak=2.0, period=100.0, base=0.5)
    assert f(0) == 0.5 and abs(f(50) - 2.5) < 1e-12 and f(150) == 0.5


def test_raster_xyz_orientation(tmp_path):
    # North-up raster whose values change with row and column: ANUGA must return the
    # value of the cell that contains each point (regression: rows were flipped twice).
    from anuga.fit_interpolate.interpolate2d import interpolate_raster
    z = np.arange(12, dtype="float32").reshape(3, 4)          # row 0 = north
    p = tmp_path / "grid.tif"
    with rasterio.open(p, "w", driver="GTiff", width=4, height=3, count=1, dtype="float32",
                       crs=CRS, transform=from_origin(X0, Y0 + 3.0, 1.0, 1.0)) as dst:
        dst.write(z, 1)
    x, y, zz = ap.quantities.raster_xyz(str(p))
    pts = np.array([[X0 + 0.5, Y0 + 2.5], [X0 + 3.5, Y0 + 0.5], [X0 + 1.5, Y0 + 1.5]])
    np.testing.assert_allclose(interpolate_raster(x, y, zz, pts), [0.0, 11.0, 5.0])
