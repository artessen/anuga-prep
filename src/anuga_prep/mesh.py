"""Mesh specification from GIS layers and ANUGA domain construction.

Replaces the mesh step of the QGIS2 "QGIS Anuga GUI" plugin (Lutra Consulting).
The default field names follow that plugin's layer convention, so existing
project layers can be read unchanged:

* polygon layer, field ``Type``: ``B`` bounding polygon (exactly one), ``I``
  interior region, ``H`` hole; field ``MaxTriArea``: maximum triangle area (m2)
  for ``B`` and ``I``.
* line layer, field ``Type`` = ``BT`` (optional filter) and the tag name in field ``Tag``
  (the former QGIS plugin layers) or ``Name``:
  boundary tag, drawn along (snapped to) the bounding polygon.

Bounding-polygon edges not covered by any tag line get ``default_tag``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, Point, Polygon


@dataclass
class MeshSpec:
    """Everything ANUGA needs to triangulate a domain, in absolute projected coordinates."""

    bounding_polygon: list           # [[x, y], ...], not closed
    boundary_tags: dict              # {tag: [edge indices]}
    maximum_triangle_area: float
    interior_regions: list = field(default_factory=list)   # [([[x, y], ...], max_area), ...]
    interior_holes: list = field(default_factory=list)     # [[[x, y], ...], ...]
    crs: object = None


def _ring(poly: Polygon) -> list:
    """Exterior ring as a list of [x, y], without the closing vertex."""
    xy = np.asarray(poly.exterior.coords)[:-1]
    return xy.tolist()


def _split_at_tag_ends(ring: list,
                       lines: list,
                       snap_tol: float) -> list:
    """Insert tag-line end points that fall inside a polygon edge as new vertices."""
    pts = [Point(p) for ln in lines for p in (ln.coords[0], ln.coords[-1])]
    out = []
    n = len(ring)
    for i in range(n):
        a, b = np.asarray(ring[i]), np.asarray(ring[(i + 1) % n])
        edge = LineString([a, b])
        out.append(ring[i])
        inner = []
        for p in pts:
            if edge.distance(p) <= snap_tol and p.distance(Point(a)) > snap_tol and p.distance(Point(b)) > snap_tol:
                inner.append((edge.project(p), list(edge.interpolate(edge.project(p)).coords[0])))
        for _, xy in sorted(inner):
            if not out or np.hypot(*(np.asarray(out[-1]) - xy)) > snap_tol:
                out.append(xy)
    return out


def read_mesh_layers(polygons: str,
                     tags: str | None = None,
                     polygons_layer: str | None = None,
                     tags_layer: str | None = None,
                     type_field: str = "Type",
                     area_field: str = "MaxTriArea",
                     name_field: str | None = None,
                     default_tag: str = "exterior",
                     snap_tol: float = 0.5,
                     verbose: bool = False) -> MeshSpec:
    """Read a mesh specification from a polygon layer and an optional boundary-tag line layer.

    ``polygons`` and ``tags`` are any vector files GeoPandas reads (GeoPackage,
    shapefile). Both must be in the same projected CRS (metres). A boundary
    edge takes the tag of the line within ``snap_tol`` of its midpoint; tag-line
    end points that fall inside an edge split it first.
    """
    # Reading...
    pg = gpd.read_file(polygons, layer=polygons_layer)
    if pg.crs is None or not pg.crs.is_projected:
        raise ValueError("The polygon layer must have a projected CRS in metres.")
    kind = pg[type_field].astype(str).str.upper()
    bnd = pg[kind == "B"]
    if len(bnd) != 1:
        raise ValueError(f"Expected exactly one bounding polygon ({type_field} = 'B'), found {len(bnd)}.")
    bpoly = bnd.geometry.iloc[0]
    if bpoly.geom_type == "MultiPolygon":
        if len(bpoly.geoms) != 1:
            raise ValueError("The bounding polygon must be a single part.")
        bpoly = bpoly.geoms[0]
    bpoly = bpoly.buffer(0) if not bpoly.is_valid else bpoly
    max_area = float(bnd[area_field].iloc[0])
    lines = []
    if tags is not None:
        tl = gpd.read_file(tags, layer=tags_layer)
        if tl.crs != pg.crs:
            raise ValueError(f"CRS mismatch: tags {tl.crs} vs polygons {pg.crs}.")
        if type_field in tl.columns:
            tl = tl[tl[type_field].astype(str).str.upper() == "BT"]
        tl = tl.explode(index_parts=False)
        nf = name_field or next((c for c in ("Tag", "Name") if c in tl.columns), None)
        if nf is None or nf not in tl.columns:
            raise ValueError(f"Tag-name field not found in {tags}: pass name_field (columns: {list(tl.columns)}).")
        lines = list(zip(tl[nf].astype(str), tl.geometry))

    # Processing... bounding polygon and tags
    ring = _split_at_tag_ends(_ring(bpoly), [g for _, g in lines], snap_tol)
    btags: dict = {}
    n = len(ring)
    for i in range(n):
        mid = Point((np.asarray(ring[i]) + np.asarray(ring[(i + 1) % n])) / 2)
        tag = default_tag
        best = snap_tol
        for name, g in lines:
            d = g.distance(mid)
            if d <= best:
                tag, best = name, d
        btags.setdefault(tag, []).append(i)

    # Processing... interior regions and holes
    regions = []
    for _, row in pg[kind == "I"].iterrows():
        geoms = getattr(row.geometry, "geoms", [row.geometry])
        for g in geoms:
            regions.append((_ring(g), float(row[area_field])))
    holes = []
    for g in pg[kind == "H"].geometry:
        for part in getattr(g, "geoms", [g]):
            holes.append(_ring(part))
    if verbose:
        print(f"Bounding polygon: {n} edges, tags {{{', '.join(f'{k}: {len(v)}' for k, v in btags.items())}}}, "
              f"{len(regions)} regions, {len(holes)} holes, max area {max_area} m2")
    return MeshSpec(ring, btags, max_area, regions, holes, pg.crs)


def build_domain(spec: MeshSpec,
                 mesh_filename: str | None = None,
                 minimum_triangle_angle: float = 28.0,
                 verbose: bool = False):
    """Triangulate with ``anuga.create_domain_from_regions`` and return the domain.

    With ``mesh_filename`` (``.tsh`` or ``.msh``) the mesh is also written to
    disk, so a later run can use ``anuga.create_domain_from_file``. Hole edges
    get ANUGA's tag ``interior``, which ``domain.set_boundary`` must bind (for
    buildings, ``anuga.Reflective_boundary``); ``domain.get_boundary_tags()``
    lists every tag to bind.
    """
    import anuga

    t0 = time.time()
    domain = anuga.create_domain_from_regions(
        spec.bounding_polygon,
        boundary_tags=spec.boundary_tags,
        maximum_triangle_area=spec.maximum_triangle_area,
        interior_regions=spec.interior_regions or None,
        interior_holes=spec.interior_holes or None,
        minimum_triangle_angle=minimum_triangle_angle,
        mesh_filename=mesh_filename,
        verbose=False,
    )
    if verbose:
        print(f"Mesh: {domain.number_of_elements} triangles in {time.time() - t0:.1f} s")
    return domain


def mesh_to_gpkg(domain,
                 path: str,
                 crs=None,
                 quantities: tuple = ("elevation", "friction", "stage"),
                 layer: str = "triangles") -> str:
    """Write the triangles, with centroid values of ``quantities``, to a GeoPackage for inspection."""
    # Processing...
    tri = domain.get_triangles()
    nodes = domain.get_nodes(absolute=True)
    geoms = [Polygon(nodes[t]) for t in tri]
    data = {"area": domain.areas}
    for q in quantities:
        if q in domain.quantities:
            data[q] = domain.quantities[q].centroid_values.copy()
    # Writing...
    gpd.GeoDataFrame(data, geometry=geoms, crs=crs).to_file(path, layer=layer, driver="GPKG")
    return path
