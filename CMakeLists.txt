cmake_minimum_required(VERSION 3.16)
project(pmf_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

add_library(pmf STATIC src/rule.cpp src/geomodeler.cpp)
target_include_directories(pmf PUBLIC include)

add_executable(fit_cylinder apps/fit_cylinder.cpp)
target_link_libraries(fit_cylinder pmf)

add_executable(fit_building apps/fit_building.cpp)
target_link_libraries(fit_building pmf)

find_package(PNG REQUIRED)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(pmf PUBLIC OpenMP::OpenMP_CXX)
endif()

add_library(bpl STATIC src/bpl/core.cpp src/bpl/image.cpp src/bpl/motor.cpp src/bpl/skeleton.cpp
            src/bpl/bottomup.cpp src/bpl/search.cpp src/bpl/charmodeler.cpp)
target_link_libraries(bpl PUBLIC pmf PNG::PNG)

add_executable(fit_character apps/fit_character.cpp)
target_link_libraries(fit_character bpl)

add_executable(bpl_check apps/bpl_check.cpp)
target_link_libraries(bpl_check bpl)
