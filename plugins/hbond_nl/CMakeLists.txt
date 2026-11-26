# Neighbour-list CustomHbondForce kernel for OpenMM's CUDA platform.
#
#   cmake -S . -B build -DOPENMM_DIR=$CONDA_PREFIX
#   cmake --build build -j
#   cmake --install build        # copies libHbondNL.so into $OPENMM_DIR/lib/plugins (optional)
cmake_minimum_required(VERSION 3.17)
project(HbondNLPlugin LANGUAGES CXX)

set(OPENMM_DIR "$ENV{CONDA_PREFIX}" CACHE PATH "Where OpenMM is installed (the folder holding include/ and lib/)")
set(CUDA_INCLUDE_DIR "" CACHE PATH "Folder holding cuda.h (found automatically if empty)")
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT EXISTS "${OPENMM_DIR}/include/openmm/common/CommonCalcCustomHbondForceKernel.h")
    message(FATAL_ERROR "OpenMM headers not found under ${OPENMM_DIR}/include; set -DOPENMM_DIR=...")
endif()
if(NOT CUDA_INCLUDE_DIR)
    # crt/host_defines.h is listed too because some conda CUDA packages ship cuda.h without it.
    find_path(HBONDNL_CUDA_INCLUDE NAMES crt/host_defines.h
        HINTS "${OPENMM_DIR}/targets/x86_64-linux/include" "${OPENMM_DIR}/include"
              "$ENV{CUDA_HOME}/include" /usr/local/cuda/include /usr/local/cuda/targets/x86_64-linux/include)
    if(NOT HBONDNL_CUDA_INCLUDE)
        message(FATAL_ERROR "A complete set of CUDA headers (cuda.h and crt/host_defines.h) was not found; set -DCUDA_INCLUDE_DIR=...")
    endif()
    set(CUDA_INCLUDE_DIR "${HBONDNL_CUDA_INCLUDE}")
endif()
find_library(OPENMM_LIBRARY OpenMM HINTS "${OPENMM_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(OPENMM_CUDA_LIBRARY OpenMMCUDA HINTS "${OPENMM_DIR}/lib/plugins" "${OPENMM_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
message(STATUS "OpenMM:      ${OPENMM_LIBRARY}")
message(STATUS "OpenMM CUDA: ${OPENMM_CUDA_LIBRARY}")
message(STATUS "CUDA headers: ${CUDA_INCLUDE_DIR}")

add_library(HbondNL SHARED src/HbondNLKernel.cpp src/HbondNLKernelFactory.cpp)
target_include_directories(HbondNL PRIVATE src
    "${OPENMM_DIR}/include" "${OPENMM_DIR}/include/openmm/cuda" "${OPENMM_DIR}/include/openmm/common"
    "${CUDA_INCLUDE_DIR}")
target_link_libraries(HbondNL PRIVATE "${OPENMM_CUDA_LIBRARY}" "${OPENMM_LIBRARY}")
set_target_properties(HbondNL PROPERTIES
    BUILD_RPATH "${OPENMM_DIR}/lib;${OPENMM_DIR}/lib/plugins"
    INSTALL_RPATH "${OPENMM_DIR}/lib;${OPENMM_DIR}/lib/plugins")
install(TARGETS HbondNL LIBRARY DESTINATION "${OPENMM_DIR}/lib/plugins")
