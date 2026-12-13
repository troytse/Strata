# cmake/strata_geometry.cmake - choose the model shape the kernels are compiled for
# (include/strata/core/geometry.hpp).
#
#   -DSTRATA_GEOMETRY=<name>        include/strata/core/geometries/<name>.hpp (default: flash_next)
#   -DSTRATA_GEOMETRY_FILE=<path>   a geometry header anywhere on disk (overrides the name)
#
# The shape is a KERNEL CONTRACT: the CUDA/HIP kernels fix most dimensions at compile time and `static_assert`
# them against `kCompiledGeometry`, so a build serves exactly one model shape.  With no flag this file adds
# nothing to the compile line and the default build is unchanged.
set(STRATA_GEOMETRY "" CACHE STRING
    "the model shape the kernels are compiled for: flash_next (default) or qwen4_35b")

if(STRATA_GEOMETRY)
  if(STRATA_GEOMETRY STREQUAL "flash_next")
    # the default: no macro, no include path change
  elseif(STRATA_GEOMETRY STREQUAL "qwen4_35b")
    add_compile_definitions(STRATA_GEOM_QWEN4_35B=1)
    # its Q4_K_M file stores some down_exps as Q4_K (type 12): the GPU expert kernel set needs it
    add_compile_definitions(STRATA_Q4K_DOWN=1)
    message(STATUS "strata: kernels compiled for qwen4_35b (Qwen4-35B-A3B: 40 layers, 2048 wide, 256 experts)")
  else()
    message(FATAL_ERROR "STRATA_GEOMETRY=${STRATA_GEOMETRY} is not a known shape (flash_next, qwen4_35b)")
  endif()
endif()

if(STRATA_GEOMETRY_FILE)
  add_compile_definitions(STRATA_GEOMETRY_FILE="${STRATA_GEOMETRY_FILE}")
  message(STATUS "strata: geometry header ${STRATA_GEOMETRY_FILE}")
endif()
