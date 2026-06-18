cmake_minimum_required(VERSION 3.16)

project(VisionDisplayLib VERSION 0.9.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(QT_QML_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/qml)
enable_testing()

option(ENABLE_ASAN "Enable AddressSanitizer" OFF)

set(VISIONDISPLAY_VCPKG_TRIPLET "x64-windows" CACHE STRING "vcpkg triplet used by VisionDisplay dependencies")
set(_visiondisplay_vcpkg_prefix_candidates
    "${CMAKE_CURRENT_SOURCE_DIR}/vcpkg_installed/${VISIONDISPLAY_VCPKG_TRIPLET}"
    "${CMAKE_BINARY_DIR}/vcpkg_installed/${VISIONDISPLAY_VCPKG_TRIPLET}"
)
foreach(_visiondisplay_vcpkg_prefix IN LISTS _visiondisplay_vcpkg_prefix_candidates)
    if(EXISTS "${_visiondisplay_vcpkg_prefix}/share/opencv4/OpenCVConfig.cmake")
        list(PREPEND CMAKE_PREFIX_PATH "${_visiondisplay_vcpkg_prefix}")
        if(NOT OpenCV_DIR)
            set(OpenCV_DIR "${_visiondisplay_vcpkg_prefix}/share/opencv4" CACHE PATH "OpenCV package config directory")
        endif()
        break()
    endif()
endforeach()
unset(_visiondisplay_vcpkg_prefix)
unset(_visiondisplay_vcpkg_prefix_candidates)

function(enable_msvc_asan target_name)
    if(ENABLE_ASAN AND MSVC AND TARGET ${target_name})
        target_compile_options(${target_name} PRIVATE /fsanitize=address)
        target_link_options(${target_name} PRIVATE /fsanitize=address)
    endif()
endfunction()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

find_package(Qt6 REQUIRED COMPONENTS Core Quick Concurrent GuiPrivate ShaderTools)
find_package(OpenCV REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(ZLIB REQUIRED)

qt_standard_project_setup(REQUIRES 6.8)

set(VISIONTOOLS_BUILD_EXAMPLES OFF CACHE BOOL "Build VisionToolsLib examples" FORCE)
add_subdirectory(VisionToolsLib)
enable_msvc_asan(VisionTools)

qt_add_library(VisionDisplay SHARED)

qt_add_qml_module(VisionDisplay
    URI VisionDisplay
    VERSION 1.0
    SOURCES
        include/VisionDisplay/VisionDisplay_global.h
        include/VisionDisplay/CoordinateMapper.h
        include/VisionDisplay/FrameData.h
        include/VisionDisplay/GraphicObject.h
        include/VisionDisplay/GraphicManager.h
        include/VisionDisplay/OverlayData.h
        include/VisionDisplay/RoiObject.h
        include/VisionDisplay/RoiManager.h
        include/VisionDisplay/VisionDisplayTypes.h
        include/VisionDisplay/VisionDisplayItem.h
        src/CoordinateMapper.cpp
        src/GraphicObject.cpp
        src/GraphicManager.cpp
        src/OverlayData.cpp
        src/RoiObject.cpp
        src/RoiManager.cpp
        src/VisionDisplayItem.cpp
        src/Plugin.cpp
)

target_compile_definitions(VisionDisplay
    PRIVATE VISIONDISPLAY_LIBRARY
)

target_include_directories(VisionDisplay
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include/VisionDisplay
)

target_link_libraries(VisionDisplay
    PUBLIC Qt6::Quick
    PRIVATE Qt6::GuiPrivate
)

qt6_add_shaders(VisionDisplay "visiondisplay_shaders"
    GLSL "300 es,130"
    PREFIX
        "/VisionDisplay"
    FILES
        "shaders/gray8rhiimage.vert"
        "shaders/gray8rhiimage.frag"
)

enable_msvc_asan(VisionDisplay)
if(TARGET VisionDisplayplugin)
    enable_msvc_asan(VisionDisplayplugin)
endif()

set_target_properties(VisionDisplay PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    EXPORT_NAME VisionDisplay
)

qt_add_executable(appVisionDisplay
    main.cpp
    IntegratedDemoController.h
    IntegratedDemoController.cpp
    ToolResultDisplayAdapter.h
    ToolResultDisplayAdapter.cpp
)

qt_add_qml_module(appVisionDisplay
    URI VisionDisplayApp
    VERSION 1.0
    QML_FILES
        Main.qml
)

target_link_libraries(appVisionDisplay
    PRIVATE
        Qt6::Quick
        VisionDisplay
        VisionTools
        ${OpenCV_LIBS}
)

enable_msvc_asan(appVisionDisplay)

set_target_properties(appVisionDisplay PROPERTIES
    WIN32_EXECUTABLE TRUE
)

add_custom_command(TARGET appVisionDisplay POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:VisionTools>
        $<TARGET_FILE_DIR:appVisionDisplay>
)

install(TARGETS VisionDisplay
    EXPORT VisionDisplayTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TARGET VisionDisplayplugin)
    install(TARGETS VisionDisplayplugin
        RUNTIME DESTINATION ${CMAKE_INSTALL_LIBDIR}/qml/VisionDisplay
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/qml/VisionDisplay
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()

install(DIRECTORY include/VisionDisplay
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)


install(EXPORT VisionDisplayTargets
    NAMESPACE VisionDisplay::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/VisionDisplay
)

configure_package_config_file(
    cmake/VisionDisplayConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/VisionDisplayConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/VisionDisplay
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/VisionDisplayConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/VisionDisplayConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/VisionDisplayConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/VisionDisplay
)

install(DIRECTORY ${CMAKE_BINARY_DIR}/qml/VisionDisplay
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/qml
    OPTIONAL
)
