cmake_minimum_required(VERSION 3.16...3.22)

option(VAMP_LTO "Use LTO." ON)
option(VAMP_FORCE_COLORED_OUTPUT "Always produce ANSI-colored output." ON)
option(VAMP_FORCE_CLANG "Force the use of Clang." OFF)

option(VAMP_BUILD_PYTHON_BINDINGS "Build VAMP Python bindings" ON)
option(VAMP_INSTALL_CPP_LIBRARY "Install VAMP C++ library (disable for Python wheel builds)" ON)
option(VAMP_BUILD_TESTS "Build VAMP C++ unit tests" ON)

option(VAMP_BUILD_CPP_DEMO "Build VAMP C++ Demo Scripts" OFF)
option(VAMP_BUILD_OMPL_DEMO "Build VAMP C++ OMPL Integration Demo Scripts" OFF)
option(VAMP_OMPL_PATH "Search Path for OMPL Installation - Only Needed for Demo Script" "")
option(VAMP_BUILD_SDF_POINTCLOUD "Build SDF to Point Cloud Converter" OFF)

if(VAMP_FORCE_CLANG)
  find_program(CLANG "clang")
  find_program(CLANGPP "clang++")

  set(CMAKE_C_COMPILER ${CLANG} CACHE STRING "C compiler" FORCE)
  set(CMAKE_CXX_COMPILER ${CLANGPP} CACHE STRING "C++ compiler" FORCE)
endif()

if(VAMP_FORCE_COLORED_OUTPUT)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    add_compile_options(-fdiagnostics-color=always)
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    add_compile_options(-fcolor-diagnostics)
  endif()
endif()

project(
    vamp
    VERSION 0.2
    LANGUAGES C CXX
)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CompilerSettings)
include(FetchInitCPM)
include(Dependencies)

# ---------------------------------------------------------------------------
# VAMP C++ header library
# ---------------------------------------------------------------------------
add_library(vamp_cpp INTERFACE)
target_compile_features(vamp_cpp INTERFACE cxx_std_17)

target_include_directories(vamp_cpp
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/impl>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(vamp_cpp
    INTERFACE
        Eigen3::Eigen
        nigh
        pdqsort
)

if(TARGET simdxorshift)
  target_link_libraries(vamp_cpp INTERFACE simdxorshift)
endif()

set_target_properties(vamp_cpp PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)

# Canonical in-tree alias. After install, vampConfig.cmake creates the same
# alias from the exported vamp::vamp_cpp target.
add_library(vamp::vamp ALIAS vamp_cpp)

if(VAMP_INSTALL_CPP_LIBRARY)
  set(VAMP_INSTALL_TARGETS vamp_cpp nigh pdqsort)
  if(TARGET simdxorshift)
    list(APPEND VAMP_INSTALL_TARGETS simdxorshift)
  endif()

  install(TARGETS ${VAMP_INSTALL_TARGETS}
      EXPORT vamp_cppTargets
      LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
      ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
      INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )

  install(DIRECTORY src/impl/vamp/
      DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/vamp
      FILES_MATCHING PATTERN "*.hh"
  )

  # Bundled third-party headers needed by installed consumers.
  if(DEFINED nigh_SOURCE_DIR)
    install(DIRECTORY ${nigh_SOURCE_DIR}/src/nigh
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h" PATTERN "*.hh"
    )
  endif()
  if(DEFINED pdqsort_SOURCE_DIR)
    install(FILES ${pdqsort_SOURCE_DIR}/pdqsort.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
  endif()

  configure_package_config_file(
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vampConfig.cmake.in"
      "${CMAKE_CURRENT_BINARY_DIR}/vampConfig.cmake"
      INSTALL_DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/cmake/vamp
  )

  write_basic_package_version_file(
      "${CMAKE_CURRENT_BINARY_DIR}/vampConfigVersion.cmake"
      VERSION ${PROJECT_VERSION}
      COMPATIBILITY SameMajorVersion
  )

  install(FILES
      "${CMAKE_CURRENT_BINARY_DIR}/vampConfig.cmake"
      "${CMAKE_CURRENT_BINARY_DIR}/vampConfigVersion.cmake"
      DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/cmake/vamp
  )

  install(EXPORT vamp_cppTargets
      FILE vamp_cppTargets.cmake
      NAMESPACE vamp::
      DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/cmake/vamp
  )
endif()

# ---------------------------------------------------------------------------
# Python bindings (optional)
# ---------------------------------------------------------------------------
if(VAMP_BUILD_PYTHON_BINDINGS)
  find_package(Python 3.8
    REQUIRED COMPONENTS Interpreter Development.Module
    OPTIONAL_COMPONENTS Development.SABIModule)

  CPMAddPackage("gh:wjakob/nanobind#358d452c314dbe8c07026d984ad8d5aa860f26fb")

  list(APPEND VAMP_EXT_SOURCES
    src/impl/vamp/bindings/python.cc
    src/impl/vamp/bindings/environment.cc
    src/impl/vamp/bindings/settings.cc
  )

  list(APPEND VAMP_ROBOT_MODULES
    sphere
    ur5
    panda
    fetch
    baxter
  )

  foreach(robot_name IN LISTS VAMP_ROBOT_MODULES)
    list(APPEND VAMP_EXT_SOURCES "src/impl/vamp/bindings/${robot_name}.cc")
  endforeach()

  list(APPEND VAMP_EXT_INCLUDES
    ${NIGH_INCLUDE_DIRS}
    ${PDQSORT_INCLUDE_DIRS}
    src/impl
  )

  nanobind_add_module(_core_ext
      NB_STATIC
      STABLE_ABI
      NOMINSIZE
      ${VAMP_EXT_SOURCES}
  )

  target_include_directories(_core_ext
      SYSTEM PRIVATE
      ${VAMP_EXT_INCLUDES}
  )

  target_link_libraries(_core_ext
      PRIVATE
      Eigen3::Eigen
  )

  if($ENV{GITHUB_ACTIONS})
    set(STUB_PREFIX "")
  else()
    set(STUB_PREFIX "${CMAKE_BINARY_DIR}/stubs/")
  endif()

  nanobind_add_stub(
    vamp_stub
    MODULE _core_ext
    OUTPUT "${STUB_PREFIX}__init__.pyi"
    PYTHON_PATH $<TARGET_FILE_DIR:_core_ext>
    DEPENDS _core_ext
    VERBOSE
  )

  foreach(robot_name IN LISTS VAMP_ROBOT_MODULES)
    nanobind_add_stub(
      "vamp_${robot_name}_stub"
      MODULE "_core_ext.${robot_name}"
      OUTPUT "${STUB_PREFIX}${robot_name}.pyi"
      PYTHON_PATH $<TARGET_FILE_DIR:_core_ext>
      DEPENDS _core_ext
      VERBOSE
    )
  endforeach()

  install(
    TARGETS _core_ext
    LIBRARY
    DESTINATION vamp/_core
  )

  install(
    FILES "${STUB_PREFIX}__init__.pyi"
    DESTINATION "${CMAKE_SOURCE_DIR}/src/vamp/_core"
  )

  foreach(robot_name IN LISTS VAMP_ROBOT_MODULES)
    install(
      FILES "${STUB_PREFIX}${robot_name}.pyi"
      DESTINATION "${CMAKE_SOURCE_DIR}/src/vamp/_core"
    )
  endforeach()
endif()

# ---------------------------------------------------------------------------
# C++ demos (optional)
# ---------------------------------------------------------------------------
if(VAMP_BUILD_CPP_DEMO)
  add_executable(vamp_rrtc_example scripts/cpp/rrtc_example.cc)
  target_link_libraries(vamp_rrtc_example PRIVATE vamp::vamp)
endif()

if(VAMP_BUILD_OMPL_DEMO)
  find_package(ompl QUIET PATHS ${VAMP_OMPL_PATH} /usr/local/share/ompl/cmake)
  find_package(PCL QUIET)
  find_package(sdformat13 QUIET)
  find_package(assimp QUIET)
  find_package(ignition-math6 QUIET)
  find_package(SQLite3 QUIET)
  find_package(VTK QUIET)

  if(ompl_FOUND)
    message(STATUS "OMPL found at ${OMPL_DIR}")
    include_directories(${OMPL_INCLUDE_DIRS})
    link_directories(${OMPL_LIBRARY_DIRS})

    add_executable(vamp_ompl_integration scripts/cpp/ompl_integration.cc)
    target_link_libraries(vamp_ompl_integration PRIVATE ${OMPL_LIBRARIES} vamp::vamp)
    target_include_directories(vamp_ompl_integration SYSTEM PRIVATE ${OMPL_INCLUDE_DIRS})

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/cpp/ompl_planners.cpp"
       AND PCL_FOUND AND sdformat13_FOUND AND assimp_FOUND AND ignition-math6_FOUND)
      if(VTK_FOUND)
        include(${VTK_USE_FILE})
      endif()

      add_executable(vamp_ompl_integration_planners scripts/cpp/ompl_planners.cpp)
      target_link_libraries(vamp_ompl_integration_planners PRIVATE
          ${OMPL_LIBRARIES}
          ${PCL_LIBRARIES}
          ${SDFormat_LIBRARIES}
          ${ASSIMP_LIBRARIES}
          Eigen3::Eigen
          ignition-math6::ignition-math6
          vamp::vamp)
      if(TARGET SQLite::SQLite3)
        target_link_libraries(vamp_ompl_integration_planners PRIVATE SQLite::SQLite3)
      endif()
      if(VTK_FOUND)
        target_link_libraries(vamp_ompl_integration_planners PRIVATE ${VTK_LIBRARIES})
      endif()
      target_include_directories(vamp_ompl_integration_planners SYSTEM PRIVATE
          ${OMPL_INCLUDE_DIRS} ${PCL_INCLUDE_DIRS} ${SDFormat_INCLUDE_DIRS})
    endif()
  else()
    message(WARNING "OMPL not found! Cannot build OMPL demo.")
  endif()
endif()

# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------
if(VAMP_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

message(STATUS "VAMP build configuration:")
message(STATUS "  - C++ library: ON")
message(STATUS "  - Install C++ library: ${VAMP_INSTALL_CPP_LIBRARY}")
message(STATUS "  - Python bindings: ${VAMP_BUILD_PYTHON_BINDINGS}")
message(STATUS "  - C++ tests: ${VAMP_BUILD_TESTS}")
message(STATUS "  - C++ demos: ${VAMP_BUILD_CPP_DEMO}")
message(STATUS "  - OMPL demos: ${VAMP_BUILD_OMPL_DEMO}")
