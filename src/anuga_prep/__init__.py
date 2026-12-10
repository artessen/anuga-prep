"""Pre- and post-processing for ANUGA 4.x flood models from GIS files."""

from .mesh import MeshSpec, read_mesh_layers, build_domain, mesh_to_gpkg
from .quantities import raster_xyz, set_quantity_from_raster, set_friction_from_landcover, set_initial_stage
from .forcing import half_sine, surge_boundary, add_rainfall
from .post import sww_to_geotiff

__version__ = "0.1.0"
__all__ = [
    "MeshSpec", "read_mesh_layers", "build_domain", "mesh_to_gpkg",
    "raster_xyz", "set_quantity_from_raster", "set_friction_from_landcover", "set_initial_stage",
    "half_sine", "surge_boundary", "add_rainfall",
    "sww_to_geotiff",
]
