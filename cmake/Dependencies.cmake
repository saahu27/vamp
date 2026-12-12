find_package(Eigen3 REQUIRED NO_MODULE)

# Optional Python/nanobind are resolved by the root CMakeLists when
# VAMP_BUILD_PYTHON_BINDINGS is ON (kept there to avoid forcing Python on
# C++-only consumers).

CPMAddPackage("gh:kavrakilab/nigh#97130999440647c204e0265d05a997dbd8da4e70")
add_library(nigh INTERFACE)
target_include_directories(nigh INTERFACE
    $<BUILD_INTERFACE:${nigh_SOURCE_DIR}/src>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
set(NIGH_INCLUDE_DIRS ${nigh_SOURCE_DIR}/src)

CPMAddPackage("gh:orlp/pdqsort#b1ef26a55cdb60d236a5cb199c4234c704f46726")
add_library(pdqsort INTERFACE)
target_include_directories(pdqsort INTERFACE
    $<BUILD_INTERFACE:${pdqsort_SOURCE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
set(PDQSORT_INCLUDE_DIRS ${pdqsort_SOURCE_DIR})

# SIMDxorshift for x86_64 systems (includes macOS Intel and Linux x86_64)
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64" OR CMAKE_SYSTEM_PROCESSOR STREQUAL "AMD64")
  CPMAddPackage("gh:lemire/SIMDxorshift#857c1a01df53cf1ee1ae8db3238f0ef42ef8e490")

  if(SIMDxorshift_SOURCE_DIR)
    add_library(simdxorshift STATIC
      ${SIMDxorshift_SOURCE_DIR}/src/simdxorshift128plus.c
      ${SIMDxorshift_SOURCE_DIR}/src/xorshift128plus.c
    )

    target_include_directories(simdxorshift
      PRIVATE
        ${SIMDxorshift_SOURCE_DIR}/include
      INTERFACE
        $<BUILD_INTERFACE:${SIMDxorshift_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )

    set_target_properties(simdxorshift PROPERTIES
      POSITION_INDEPENDENT_CODE ON
    )

    # Keep legacy include/source lists for the Python extension build path.
    list(APPEND VAMP_EXT_SOURCES
      ${SIMDxorshift_SOURCE_DIR}/src/simdxorshift128plus.c
      ${SIMDxorshift_SOURCE_DIR}/src/xorshift128plus.c)
    list(APPEND VAMP_EXT_INCLUDES ${SIMDxorshift_SOURCE_DIR}/include)
  endif()
endif()
