"""HetMesh contracts, planning and execution interfaces."""

from importlib import import_module

from . import contract, runtime

__version__ = "0.1.0"
__all__ = ["contract", "planner", "runtime", "configure", "__version__"]


def __getattr__(name):
    if name == "planner":
        globals()[name] = import_module(".planner", __name__)
        return globals()[name]
    raise AttributeError(name)


_configuration = None


def configure(config=None, options=None, *, plugin_path="", control_host="", **settings):
    """Store process defaults without opening devices, listeners or staging pools."""
    global _configuration
    from . import _hetmesh_native as native

    config = native.EndpointConfig() if config is None else config
    options = native.RuntimeOptions() if options is None else options
    for key, value in settings.items():
        if hasattr(config, key):
            setattr(config, key, value)
        elif hasattr(options, key):
            setattr(options, key, value)
        else:
            raise ValueError(f"unknown endpoint setting {key}")
    native.configure_endpoint(options, config, plugin_path, control_host)
    _configuration = (options, config, plugin_path, control_host)
