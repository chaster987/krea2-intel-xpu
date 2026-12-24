cmake_minimum_required(VERSION 3.20)
project(krea2_intel_xpu_sycl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(KREA2_AOT_XE3 "Enable Ahead-of-Time SPIR-V compilation targeting Intel Xe2/Xe3 (Battlemage/Panther Lake)" OFF)
option(KREA2_USE_ONEDNN "Link against Intel oneDNN for XMX DPAS s8*s8->s32 fused post-ops" OFF)

add_executable(krea2_sycl_test w8a8_convrot_xpu.cpp)
target_compile_options(krea2_sycl_test PRIVATE -fsycl -O3)
target_link_options(krea2_sycl_test PRIVATE -fsycl)

if(KREA2_USE_ONEDNN)
    find_package(dnnl CONFIG REQUIRED)
    target_compile_definitions(krea2_sycl_test PRIVATE KREA2_USE_ONEDNN)
    target_link_libraries(krea2_sycl_test PRIVATE DNNL::dnnl)
endif()

if(KREA2_AOT_XE3)
    target_compile_options(krea2_sycl_test PRIVATE -fsycl-targets=spir64_gen)
    target_link_options(krea2_sycl_test PRIVATE -fsycl-targets=spir64_gen -Xs "-device ptl-h,bmg")
endif()
