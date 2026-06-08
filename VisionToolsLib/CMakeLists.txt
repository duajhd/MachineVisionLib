cmake_minimum_required(VERSION 3.16)

project(VisionToolsLib VERSION 0.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC OFF)

option(VISIONTOOLS_BUILD_EXAMPLES "Build VisionToolsLib examples" ON)
option(VISIONTOOLS_BUILD_TESTS "Build VisionToolsLib tests" ON)

find_package(Qt6 REQUIRED COMPONENTS Core Gui)
find_package(OpenCV REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
set(GFLAGS_USE_TARGET_NAMESPACE FALSE CACHE BOOL "Use non-namespaced gflags CMake targets" FORCE)
find_package(gflags CONFIG REQUIRED)
if(NOT TARGET gflags::gflags)
    get_filename_component(_visiontools_gflags_prefix "${gflags_DIR}/../.." ABSOLUTE)
    add_library(gflags::gflags INTERFACE IMPORTED)
    set_target_properties(gflags::gflags PROPERTIES
        INTERFACE_LINK_LIBRARIES "$<$<CONFIG:Debug>:${_visiontools_gflags_prefix}/debug/lib/gflags_debug.lib>;$<$<NOT:$<CONFIG:Debug>>:${_visiontools_gflags_prefix}/lib/gflags.lib>;shlwapi.lib"
    )
    unset(_visiontools_gflags_prefix)
endif()
find_package(Ceres CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)

add_library(VisionTools SHARED
    include/VisionTools/VisionTools_global.h
    include/VisionTools/ToolTypes.h
    include/VisionTools/ImageView.h
    include/VisionTools/Backend/OpenCvBackend.h
    include/VisionTools/Backend/CeresBackend.h
    include/VisionTools/Backend/DependencySelfTest.h
    include/VisionTools/CaliperTypes.h
    include/VisionTools/CaliperTool.h
    include/VisionTools/EdgePoint.h
    include/VisionTools/LineTypes.h
    include/VisionTools/LineFitter.h
    include/VisionTools/FindLineTool.h
    include/VisionTools/CircleTypes.h
    include/VisionTools/CircleFitter.h
    include/VisionTools/FindCircleTool.h
    include/VisionTools/RectTypes.h
    include/VisionTools/FindRectTool.h
    include/VisionTools/EllipseTypes.h
    include/VisionTools/EllipseFitter.h
    include/VisionTools/FindEllipseTool.h
    include/VisionTools/Matching/MatchTypes.h
    include/VisionTools/Matching/CandidateFilter.h
    include/VisionTools/Matching/CandidateGenerationTypes.h
    include/VisionTools/Matching/ChamferLevel2Matcher.h
    include/VisionTools/Matching/ChamferSimd.h
    include/VisionTools/Matching/ContourCoarseMatcher.h
    include/VisionTools/Matching/ContourDescriptor.h
    include/VisionTools/Matching/EdgeIntersectionPoseEstimator.h
    include/VisionTools/Matching/FullResContourRTableVoter.h
    include/VisionTools/Matching/ImagePyramid.h
    include/VisionTools/Matching/ImagePreprocessor.h
    include/VisionTools/Matching/LayeredRTableVoteMatcher.h
    include/VisionTools/Matching/LineModLevel2Matcher.h
    include/VisionTools/Matching/MatchFinalizer.h
    include/VisionTools/Matching/NormalizedContourSequenceMatcher.h
    include/VisionTools/Matching/PoseRefiner.h
    include/VisionTools/Matching/PyramidShapeMatcher.h
    include/VisionTools/Matching/RTablePoseVoter.h
    include/VisionTools/Matching/ResponseMatcher.h
    include/VisionTools/Matching/GrayTemplate.h
    include/VisionTools/Matching/GrayMatcher.h
    include/VisionTools/Matching/ShapeMatchDebug.h
    include/VisionTools/Matching/ShapeMatchDebugUi.h
    include/VisionTools/Matching/ShapeMatchGeometry.h
    include/VisionTools/Matching/ShapeMatchPerformance.h
    include/VisionTools/Matching/ShapeMatchParams.h
    include/VisionTools/Matching/ShapeMatcher.h
    include/VisionTools/Matching/ShapeMatchImageUtils.h
    include/VisionTools/Matching/ShapeMatchV2.h
    include/VisionTools/Matching/ShapeMatchSelfTest.h
    include/VisionTools/Matching/ShapeMatchTypes.h
    include/VisionTools/Matching/SoftLineMod360Matcher.h
    include/VisionTools/Matching/RoiEdgeExtractor.h
    include/VisionTools/Matching/TemplateBuilder.h
    src/Backend/OpenCvBackend.cpp
    src/Backend/CeresBackend.cpp
    src/Backend/DependencySelfTest.cpp
    src/ImageView.cpp
    src/CaliperTool.cpp
    src/EdgePoint.cpp
    src/LineFitter.cpp
    src/FindLineTool.cpp
    src/CircleFitter.cpp
    src/FindCircleTool.cpp
    src/FindRectTool.cpp
    src/EllipseFitter.cpp
    src/FindEllipseTool.cpp
    src/Matching/CandidateFilter.cpp
    src/Matching/CandidateFilterSelfTest.cpp
    src/Matching/ChamferLevel2Matcher.cpp
    src/Matching/ChamferSimd.cpp
    src/Matching/ContourCoarseMatcher.cpp
    src/Matching/ContourDescriptor.cpp
    src/Matching/EdgeIntersectionPoseEstimator.cpp
    src/Matching/FullResContourRTableVoter.cpp
    src/Matching/ImagePyramid.cpp
    src/Matching/ImagePreprocessor.cpp
    src/Matching/ImagePreprocessorSelfTest.cpp
    src/Matching/LayeredRTableVoteMatcher.cpp
    src/Matching/LineModLevel2Matcher.cpp
    src/Matching/MatchFinalizer.cpp
    src/Matching/MatchFinalizerSelfTest.cpp
    src/Matching/NormalizedContourSequenceMatcher.cpp
    src/Matching/PoseRefiner.cpp
    src/Matching/PoseRefinerSelfTest.cpp
    src/Matching/PyramidShapeMatcher.cpp
    src/Matching/RTablePoseVoter.cpp
    src/Matching/ResponseMatcher.cpp
    src/Matching/ResponseMatcherSelfTest.cpp
    src/Matching/GrayMatcher.cpp
    src/Matching/ShapeMatchDebug.cpp
    src/Matching/ShapeMatchDebugUi.cpp
    src/Matching/ShapeMatchDebugUiSelfTest.cpp
    src/Matching/ShapeMatchGeometry.cpp
    src/Matching/ShapeMatchPerformance.cpp
    src/Matching/ShapeMatchPerformanceSelfTest.cpp
    src/Matching/ShapeMatchParams.cpp
    src/Matching/ShapeMatcher.cpp
    src/Matching/ShapeMatchImageUtils.cpp
    src/Matching/ShapeMatchV2.cpp
    src/Matching/ShapeMatchSelfTest.cpp
    src/Matching/ShapeMatchTypes.cpp
    src/Matching/SoftLineMod360Matcher.cpp
    src/Matching/RoiEdgeExtractor.cpp
    src/Matching/RoiEdgeExtractorSelfTest.cpp
    src/Matching/TemplateBuilder.cpp
    src/Matching/TemplateBuilderSelfTest.cpp
)

target_compile_definitions(VisionTools
    PRIVATE VISIONTOOLS_LIBRARY
    PRIVATE SHAPE_MATCH_ENABLE_SIMD
)

set_target_properties(VisionTools PROPERTIES
    AUTOMOC ON
)

target_include_directories(VisionTools
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
        ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(VisionTools
    PUBLIC
        Qt6::Core
        Qt6::Gui
        Eigen3::Eigen
    PRIVATE
        ${OpenCV_LIBS}
        Ceres::ceres
        nlohmann_json::nlohmann_json
        spdlog::spdlog
)

if(VISIONTOOLS_BUILD_EXAMPLES)
    add_subdirectory(examples/CaliperDemo)
    add_subdirectory(examples/FindLineDemo)
    add_subdirectory(examples/FindCircleDemo)
    add_subdirectory(examples/FindRectDemo)
    add_subdirectory(examples/FindEllipseDemo)
endif()

if(VISIONTOOLS_BUILD_TESTS)
    add_executable(CaliperExpectedSelectionTest
        tests/CaliperExpectedSelectionTest.cpp
    )
    target_link_libraries(CaliperExpectedSelectionTest
        PRIVATE VisionTools
    )

    add_executable(FindCircleStabilityTest
        tests/FindCircleStabilityTest.cpp
    )
    target_link_libraries(FindCircleStabilityTest
        PRIVATE VisionTools
    )

    add_executable(FindLineSyntheticSelfTest
        examples/FindLineDemo/main.cpp
    )
    target_link_libraries(FindLineSyntheticSelfTest
        PRIVATE VisionTools
    )

    add_executable(ShapeMatchPhase0SelfTest
        tests/ShapeMatchPhase0SelfTest.cpp
    )
    target_link_libraries(ShapeMatchPhase0SelfTest
        PRIVATE VisionTools
    )
    add_test(NAME ShapeMatchPhase0SelfTest COMMAND ShapeMatchPhase0SelfTest)

    add_executable(TemplateBuilderSelfTest
        tests/TemplateBuilderSelfTest.cpp
    )
    target_link_libraries(TemplateBuilderSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME TemplateBuilderSelfTest COMMAND TemplateBuilderSelfTest)

    add_executable(ImagePreprocessorSelfTest
        tests/ImagePreprocessorSelfTest.cpp
    )
    target_link_libraries(ImagePreprocessorSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME ImagePreprocessorSelfTest COMMAND ImagePreprocessorSelfTest)

    add_executable(CandidateFilterSelfTest
        tests/CandidateFilterSelfTest.cpp
    )
    target_link_libraries(CandidateFilterSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME CandidateFilterSelfTest COMMAND CandidateFilterSelfTest)

    add_executable(EdgeIntersectionPoseEstimatorSelfTest
        tests/EdgeIntersectionPoseEstimatorSelfTest.cpp
    )
    target_link_libraries(EdgeIntersectionPoseEstimatorSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME EdgeIntersectionPoseEstimatorSelfTest COMMAND EdgeIntersectionPoseEstimatorSelfTest)

    add_executable(ContourCoarseMatcherSelfTest
        tests/ContourCoarseMatcherSelfTest.cpp
    )
    target_link_libraries(ContourCoarseMatcherSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME ContourCoarseMatcherSelfTest COMMAND ContourCoarseMatcherSelfTest)

    add_executable(ChamferLevel2MatcherSelfTest
        tests/ChamferLevel2MatcherSelfTest.cpp
    )
    target_link_libraries(ChamferLevel2MatcherSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME ChamferLevel2MatcherSelfTest COMMAND ChamferLevel2MatcherSelfTest)

    add_executable(LineModLevel2MatcherSelfTest
        tests/LineModLevel2MatcherSelfTest.cpp
    )
    target_link_libraries(LineModLevel2MatcherSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME LineModLevel2MatcherSelfTest COMMAND LineModLevel2MatcherSelfTest)

    add_executable(SoftLineMod360MatcherSelfTest
        tests/SoftLineMod360MatcherSelfTest.cpp
    )
    target_link_libraries(SoftLineMod360MatcherSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME SoftLineMod360MatcherSelfTest COMMAND SoftLineMod360MatcherSelfTest)

    add_executable(FullResContourRTableVoterSelfTest
        tests/FullResContourRTableVoterSelfTest.cpp
    )
    target_link_libraries(FullResContourRTableVoterSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME FullResContourRTableVoterSelfTest COMMAND FullResContourRTableVoterSelfTest)

    add_executable(LayeredRTableVoteMatcherSelfTest
        tests/LayeredRTableVoteMatcherSelfTest.cpp
    )
    target_link_libraries(LayeredRTableVoteMatcherSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME LayeredRTableVoteMatcherSelfTest COMMAND LayeredRTableVoteMatcherSelfTest)

    add_executable(ShapeMatchV2SelfTest
        tests/ShapeMatchV2SelfTest.cpp
    )
    target_link_libraries(ShapeMatchV2SelfTest
        PRIVATE VisionTools
    )
    add_test(NAME ShapeMatchV2SelfTest COMMAND ShapeMatchV2SelfTest)

    add_executable(RTablePoseVoterSelfTest
        tests/RTablePoseVoterSelfTest.cpp
    )
    target_link_libraries(RTablePoseVoterSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME RTablePoseVoterSelfTest COMMAND RTablePoseVoterSelfTest)

    add_executable(NormalizedContourSequenceMatcherSelfTest
        tests/NormalizedContourSequenceMatcherSelfTest.cpp
    )
    target_link_libraries(NormalizedContourSequenceMatcherSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME NormalizedContourSequenceMatcherSelfTest COMMAND NormalizedContourSequenceMatcherSelfTest)

    add_executable(RoiEdgeExtractorSelfTest
        tests/RoiEdgeExtractorSelfTest.cpp
    )
    target_link_libraries(RoiEdgeExtractorSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME RoiEdgeExtractorSelfTest COMMAND RoiEdgeExtractorSelfTest)

    add_executable(ResponseMatcherSelfTest
        tests/ResponseMatcherSelfTest.cpp
    )
    target_link_libraries(ResponseMatcherSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME ResponseMatcherSelfTest COMMAND ResponseMatcherSelfTest)

    add_executable(PoseRefinerSelfTest
        tests/PoseRefinerSelfTest.cpp
    )
    target_link_libraries(PoseRefinerSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME PoseRefinerSelfTest COMMAND PoseRefinerSelfTest)

    add_executable(MatchFinalizerSelfTest
        tests/MatchFinalizerSelfTest.cpp
    )
    target_link_libraries(MatchFinalizerSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME MatchFinalizerSelfTest COMMAND MatchFinalizerSelfTest)

    add_executable(ShapeMatchDebugUiSelfTest
        tests/ShapeMatchDebugUiSelfTest.cpp
    )
    target_link_libraries(ShapeMatchDebugUiSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME ShapeMatchDebugUiSelfTest COMMAND ShapeMatchDebugUiSelfTest)

    add_executable(ShapeMatchPerformanceSelfTest
        tests/ShapeMatchPerformanceSelfTest.cpp
    )
    target_link_libraries(ShapeMatchPerformanceSelfTest
        PRIVATE VisionTools
    )
    add_test(NAME ShapeMatchPerformanceSelfTest COMMAND ShapeMatchPerformanceSelfTest)
endif()
