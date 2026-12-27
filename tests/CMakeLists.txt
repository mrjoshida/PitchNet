# Unit tests.
#
# Each test is a standalone executable with its own main(), matching the style
# the files were already written in. They link pitchnet_core, which exposes the
# JUCE modules PUBLIC, so a test gets every include path it needs by linking
# that one target.
#
# Built only when PITCHNET_BUILD_TESTS=ON, so a normal build and CI are
# unaffected:
#
#   cmake -B build -DPITCHNET_BUILD_TESTS=ON
#   cmake --build build
#   ctest --test-dir build --output-on-failure

set(PITCHNET_TEST_SOURCES
    AnalysisModeSerializationTests.cpp
    PolyphonicSerializationTests.cpp
    AraRegionMergeTests.cpp
    AraRegionSliceTests.cpp
    AraChordTrackTests.cpp
    AraTempoMapTests.cpp
    BreathSibilanceTests.cpp
    CommitPhaseAlignTests.cpp
    DrawnNoteCentreTests.cpp
    FileNameMusicInfoTests.cpp
    FormantShiftTests.cpp
    HostSyncTempoTests.cpp
    MidiReferenceTests.cpp
    NavigationShortcutsTests.cpp
    NoteGainCurveTests.cpp
    NonAraLifecycleTests.cpp
    NoteUndoTests.cpp
    OctaveErrorRepairTests.cpp
    OriginalWaveformRestoreTests.cpp
    PitchDrawingTests.cpp
    PitchCurveGapTests.cpp
    PitchCurveEdgeTests.cpp
    PitchDriftTests.cpp
    PluginStateArchiveTests.cpp
    ProjectModificationRangeTests.cpp
    TimelineCoordinateTests.cpp
    VisualWaveformEnvelopeTests.cpp
    VocoderChunkingTests.cpp)

foreach(test_source IN LISTS PITCHNET_TEST_SOURCES)
    get_filename_component(test_name ${test_source} NAME_WE)

    add_executable(${test_name} ${test_source})
    target_link_libraries(${test_name} PRIVATE pitchnet_core)
    target_compile_features(${test_name} PRIVATE cxx_std_17)

    # The tests assert on results rather than returning a failure code, so a
    # failed assertion aborts the process and CTest sees a non-zero exit.
    add_test(NAME ${test_name} COMMAND ${test_name})

    # NOTE: assert() compiles to nothing under NDEBUG, which release
    # configurations set - so a test written with bare assert() passes
    # vacuously there. Undefining NDEBUG for the target is not the fix: it
    # changes the compile flags for every JUCE source the target pulls in,
    # forcing a full rebuild of JUCE per test. Tests should use a check macro
    # that does not depend on NDEBUG instead; see TestAssert.h.
endforeach()

# Splitting and merging notes live in the piano roll, outside pitchnet_core.
target_sources(PitchCurveEdgeTests PRIVATE
    ../Source/UI/PianoRoll/NoteSplitter.cpp)
target_sources(NoteUndoTests PRIVATE
    ../Source/UI/PianoRoll/NoteSplitter.cpp)

# The capture state machine belongs to the plug-in rather than pitchnet_core.
target_sources(NonAraLifecycleTests PRIVATE
    ../Source/Plugin/NonAraCaptureController.cpp)

# Polyphonic note editing (Source/Audio/Polyphonic). The engine has no
# JUCE dependency; the test links pitchnet_core like the others because the
# sources are compiled into it. tools/polyphonic/CMakeLists.txt builds the same
# test without JUCE.
add_executable(PolyphonicTests PolyphonicTests.cpp)
target_link_libraries(PolyphonicTests PRIVATE pitchnet_core)
target_compile_features(PolyphonicTests PRIVATE cxx_std_17)
add_test(NAME PolyphonicTests COMMAND PolyphonicTests)

add_executable(PolyChordTests PolyChordTests.cpp)
target_link_libraries(PolyChordTests PRIVATE pitchnet_core)
target_compile_features(PolyChordTests PRIVATE cxx_std_17)
add_test(NAME PolyChordTests COMMAND PolyChordTests)

add_executable(BasicPitchEvidenceTests BasicPitchEvidenceTests.cpp)
target_link_libraries(BasicPitchEvidenceTests PRIVATE pitchnet_core)
target_compile_features(BasicPitchEvidenceTests PRIVATE cxx_std_17)
add_test(NAME BasicPitchEvidenceTests COMMAND BasicPitchEvidenceTests)

add_executable(AnalysisModeTests AnalysisModeTests.cpp)
target_link_libraries(AnalysisModeTests PRIVATE pitchnet_core)
target_compile_features(AnalysisModeTests PRIVATE cxx_std_17)
add_test(NAME AnalysisModeTests COMMAND AnalysisModeTests)

add_executable(InputTypeClassifierTests InputTypeClassifierTests.cpp)
target_link_libraries(InputTypeClassifierTests PRIVATE pitchnet_core)
target_compile_features(InputTypeClassifierTests PRIVATE cxx_std_17)
add_test(NAME InputTypeClassifierTests COMMAND InputTypeClassifierTests)

add_executable(PitchMacroScopeTests PitchMacroScopeTests.cpp)
target_link_libraries(PitchMacroScopeTests PRIVATE pitchnet_core)
target_compile_features(PitchMacroScopeTests PRIVATE cxx_std_17)
add_test(NAME PitchMacroScopeTests COMMAND PitchMacroScopeTests)

add_executable(TrackUndoTests TrackUndoTests.cpp)
target_link_libraries(TrackUndoTests PRIVATE pitchnet_core)
target_compile_features(TrackUndoTests PRIVATE cxx_std_17)
add_test(NAME TrackUndoTests COMMAND TrackUndoTests)

add_executable(TrackGestureTests TrackGestureTests.cpp)
target_link_libraries(TrackGestureTests PRIVATE pitchnet_ui)
target_compile_features(TrackGestureTests PRIVATE cxx_std_17)
add_test(NAME TrackGestureTests COMMAND TrackGestureTests)

add_executable(PitchMacroRenderTests PitchMacroRenderTests.cpp)
target_link_libraries(PitchMacroRenderTests PRIVATE pitchnet_ui)
target_compile_features(PitchMacroRenderTests PRIVATE cxx_std_17)
add_test(NAME PitchMacroRenderTests COMMAND PitchMacroRenderTests)

add_executable(AccessibilityTests AccessibilityTests.cpp)
target_link_libraries(AccessibilityTests PRIVATE pitchnet_ui)
target_compile_features(AccessibilityTests PRIVATE cxx_std_17)
add_test(NAME AccessibilityTests COMMAND AccessibilityTests)

add_executable(NoteUndoUiTests NoteUndoUiTests.cpp)
target_link_libraries(NoteUndoUiTests PRIVATE pitchnet_ui)
target_compile_features(NoteUndoUiTests PRIVATE cxx_std_17)
add_test(NAME NoteUndoUiTests COMMAND NoteUndoUiTests)

add_executable(ProjectFileUiTests ProjectFileUiTests.cpp)
target_link_libraries(ProjectFileUiTests PRIVATE pitchnet_ui)
target_compile_features(ProjectFileUiTests PRIVATE cxx_std_17)
add_test(NAME ProjectFileUiTests COMMAND ProjectFileUiTests)

add_executable(GhostNoteOverlayTests GhostNoteOverlayTests.cpp)
target_link_libraries(GhostNoteOverlayTests PRIVATE pitchnet_ui pitchnet_core)
target_compile_features(GhostNoteOverlayTests PRIVATE cxx_std_17)
add_test(NAME GhostNoteOverlayTests COMMAND GhostNoteOverlayTests)

add_executable(MultiRegionCaptureTests MultiRegionCaptureTests.cpp)
target_link_libraries(MultiRegionCaptureTests PRIVATE pitchnet_core)
target_compile_features(MultiRegionCaptureTests PRIVATE cxx_std_17)
add_test(NAME MultiRegionCaptureTests COMMAND MultiRegionCaptureTests)

add_executable(HttpControlBridgeTests HttpControlBridgeTests.cpp
    ../Source/UI/PianoRoll/NoteSplitter.cpp)
target_link_libraries(HttpControlBridgeTests PRIVATE pitchnet_ipc pitchnet_core)
target_compile_features(HttpControlBridgeTests PRIVATE cxx_std_17)
add_test(NAME HttpControlBridgeTests COMMAND HttpControlBridgeTests)

add_executable(ProcessorIpcTests ProcessorIpcTests.cpp)
if(ARA_AVAILABLE)
    target_sources(ProcessorIpcTests PRIVATE
        ${ARA_SDK_PATH}/ARA_Library/PlugIn/ARAPlug.cpp
        ${ARA_SDK_PATH}/ARA_Library/Dispatch/ARAPlugInDispatch.cpp
        ${ARA_SDK_PATH}/ARA_Library/Utilities/ARAPitchInterpretation.cpp
        ${ARA_SDK_PATH}/ARA_Library/Utilities/ARAChannelFormat.cpp)
    target_include_directories(ProcessorIpcTests PRIVATE
        ${ARA_SDK_PATH}
        ${ARA_SDK_PATH}/ARA_API
        ${ARA_SDK_PATH}/ARA_Library)
    target_compile_definitions(ProcessorIpcTests PRIVATE JucePlugin_Enable_ARA=1)
endif()
target_link_libraries(ProcessorIpcTests PRIVATE PitchNetPlugin pitchnet_ipc pitchnet_ui pitchnet_core)
target_compile_features(ProcessorIpcTests PRIVATE cxx_std_17)
if(PITCHNET_DEV_BUILD)
    set(_pitchnet_test_plugin_code 0x50544431)
else()
    set(_pitchnet_test_plugin_code 0x50544531)
endif()
target_compile_definitions(ProcessorIpcTests PRIVATE
    JUCE_VST3_CAN_REPLACE_VST2=0
    JUCE_APPLICATION_NAME_STRING="${PITCHNET_PRODUCT_NAME}"
    JUCE_APPLICATION_VERSION_STRING="${PROJECT_VERSION}"
    JucePlugin_Name="${PITCHNET_PRODUCT_NAME}"
    JucePlugin_Manufacturer="Session Loops"
    JucePlugin_ManufacturerCode=0x534c5053
    JucePlugin_PluginCode=${_pitchnet_test_plugin_code}
    JucePlugin_VersionString="${PROJECT_VERSION}"
    JucePlugin_Desc="${PITCHNET_PRODUCT_NAME}"
    JucePlugin_IsSynth=0
    JucePlugin_WantsMidiInput=0
    JucePlugin_ProducesMidiOutput=0
    JucePlugin_IsMidiEffect=0
    JucePlugin_EditorRequiresKeyboardFocus=1
    JucePlugin_CFBundleIdentifier=${PITCHNET_BUNDLE_ID}
    JucePlugin_ARAFactoryID="${PITCHNET_BUNDLE_ID}.arafactory.${PROJECT_VERSION}"
    JucePlugin_ARADocumentArchiveID="${PITCHNET_BUNDLE_ID}.aradocumentarchive.1"
    JucePlugin_ARACompatibleArchiveIDs=""
    JucePlugin_ARAContentTypes=1
    JucePlugin_ARATransformationFlags=0)
if(APPLE AND ONNXRUNTIME_LIBRARY)
    get_filename_component(_pitchnet_ort_dir "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
    set_target_properties(ProcessorIpcTests PROPERTIES BUILD_RPATH "${_pitchnet_ort_dir}")
    # OnnxRuntime.cpp loads ../Frameworks/libonnxruntime.dylib relative to the binary parent dir.
    add_custom_command(TARGET ProcessorIpcTests POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ProcessorIpcTests>/../Frameworks"
        COMMAND ${CMAKE_COMMAND} -E create_symlink "${ONNXRUNTIME_LIBRARY}" "$<TARGET_FILE_DIR:ProcessorIpcTests>/../Frameworks/libonnxruntime.dylib")
elseif(UNIX AND NOT APPLE AND ONNXRUNTIME_LIBRARY)
    get_filename_component(_pitchnet_ort_dir "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
    set_target_properties(ProcessorIpcTests PROPERTIES BUILD_RPATH "${_pitchnet_ort_dir}")
elseif(WIN32 AND ONNXRUNTIME_LIBRARY)
    if(MSVC)
        target_link_options(ProcessorIpcTests PRIVATE "/DELAYLOAD:onnxruntime.dll")
        target_link_libraries(ProcessorIpcTests PRIVATE delayimp)
    endif()
    get_filename_component(_pitchnet_ort_dir "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
    file(GLOB _pitchnet_ort_dlls "${_pitchnet_ort_dir}/*.dll")
    if(NOT _pitchnet_ort_dlls)
        file(GLOB _pitchnet_ort_dlls "${_pitchnet_ort_dir}/../bin/*.dll")
    endif()
    foreach(_dll IN LISTS _pitchnet_ort_dlls)
        add_custom_command(TARGET ProcessorIpcTests POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:ProcessorIpcTests>")
    endforeach()
endif()
add_test(NAME ProcessorIpcTests COMMAND ProcessorIpcTests)
