"""Build the optional native extensions together against one shared runtime."""

import os
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildExtension(build_ext):
    def build_extensions(self):
        with TemporaryDirectory(prefix="hetmesh-build-") as build:
            subprocess.run([
                "cmake", "-S", str(Path(__file__).resolve().parent), "-B", build,
                "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
                "-DHETMESH_BUILD_RUNTIME=ON", "-DHETMESH_BUILD_NATIVE_EXTENSION=ON",
                f"-DHETMESH_BUILD_TORCH_EXTENSION={'ON' if with_torch else 'OFF'}",
                f"-DPython3_EXECUTABLE={sys.executable}",
            ], check=True)
            subprocess.run(["cmake", "--build", build], check=True)
            for ext in self.extensions:
                target = Path(self.get_ext_fullpath(ext.name))
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(Path(build) / (ext.name.split(".")[-1] + ".so"), target)
            shutil.copy2(Path(build) / "libhetmesh.so", target.parent)

    def copy_extensions_to_source(self):
        super().copy_extensions_to_source()
        shutil.copy2(Path(self.build_lib) / "hetmesh/libhetmesh.so",
                     Path(__file__).resolve().parent / "hetmesh")


enabled = os.environ.get("HETMESH_BUILD_EXT") == "1"
with_torch = enabled and find_spec("torch") is not None
modules = ["hetmesh._hetmesh_native"] if enabled else []
if with_torch:
    modules.append("hetmesh._hetmesh_torch")
setup(ext_modules=[Extension(name, sources=[]) for name in modules],
      cmdclass={"build_ext": BuildExtension} if enabled else {})
