"""Build the FPS kernel as an installed extension: cd segmentanytreev2/csrc && pip install . --no-build-isolation"""
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="satv2_fps_cuda",
    version="1.0.0",
    ext_modules=[CUDAExtension("satv2_fps_cuda", ["fps_kernel.cu"])],
    cmdclass={"build_ext": BuildExtension},
)
