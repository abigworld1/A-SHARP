from setuptools import Extension, setup

ext_modules = [
    Extension(
        "sharp_cpp_ext",
        sources=["sharp_cpp_ext.cpp"],
        language="c++",
        extra_compile_args=["-O3", "-std=c++17"],
    )
]

setup(
    name="sharp_cpp_ext",
    version="0.1.0",
    description="C++ accelerated components for SHARP",
    ext_modules=ext_modules,
)
