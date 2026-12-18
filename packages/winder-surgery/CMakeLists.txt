cmake_minimum_required(VERSION 3.18)
project(winder_surgery LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(CheckIncludeFileCXX)

find_package(CGAL REQUIRED)
find_package(TBB QUIET)

add_library(cgal_surgery SHARED cpp/cgal_surgery_lib.cpp)
target_link_libraries(cgal_surgery PRIVATE CGAL::CGAL)
target_compile_options(cgal_surgery PRIVATE -O3 -DNDEBUG)

if(TBB_FOUND)
    # CGAL 6.x autorefinement requires oneTBB (tbb/concurrent_map.h)
    set(CMAKE_REQUIRED_LIBRARIES TBB::tbb)
    check_include_file_cxx("tbb/concurrent_map.h" HAVE_ONETBB_CONCURRENT_MAP)
    unset(CMAKE_REQUIRED_LIBRARIES)
    if(HAVE_ONETBB_CONCURRENT_MAP)
        target_link_libraries(cgal_surgery PRIVATE TBB::tbb)
        target_compile_definitions(cgal_surgery PRIVATE CGAL_LINKED_WITH_TBB)
        message(STATUS "winder-surgery: oneTBB found — parallel CGAL enabled")
    else()
        message(STATUS "winder-surgery: legacy TBB lacks tbb/concurrent_map.h — building sequential CGAL")
    endif()
else()
    message(STATUS "winder-surgery: Intel TBB not found — building sequential CGAL")
endif()

# Install libcgal_surgery.so directly inside the installed `winder_surgery/` package directory
install(TARGETS cgal_surgery LIBRARY DESTINATION winder_surgery)
