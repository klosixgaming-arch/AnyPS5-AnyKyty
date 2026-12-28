cmake_minimum_required(VERSION 3.20)

if(NOT DEFINED TEST_ROOT OR NOT IS_ABSOLUTE "${TEST_ROOT}" OR
   NOT EXISTS "${STAMP_SCRIPT}" OR NOT EXISTS "${GUARD_SCRIPT}" OR
   NOT EXISTS "${SOURCE_MODULE}" OR NOT IS_ABSOLUTE "${ACTUAL_SOURCE_ROOT}")
    message(FATAL_ERROR "Shader store stamp test needs an absolute test root, source root and all scripts")
endif()

file(TO_CMAKE_PATH "${ACTUAL_SOURCE_ROOT}" actual_root)
include("${SOURCE_MODULE}")
kyty_shader_store_sources(selected "${actual_root}")
foreach(relative IN ITEMS
        graphics/shader/recompiler/ShaderRecompiler.cpp
        graphics/host_gpu/renderer/pipeline/pipelineShaderModule.cpp
        graphics/host_gpu/renderer/pipeline/pipelineStoreFormat.h
        graphics/host_gpu/renderer/pipeline/pipelineStoreTypes.h
        graphics/guest_gpu/gpu_format.cpp
        graphics/host_gpu/renderer/renderTargetLimits.h)
    if(NOT "${actual_root}/${relative}" IN_LIST selected)
        message(FATAL_ERROR "Translation or store source missing from the production stamp: ${relative}")
    endif()
endforeach()
foreach(relative IN ITEMS
        graphics/host_gpu/renderer/pipeline/descriptors.cpp
        graphics/host_gpu/renderer/pipeline/pipelineShaderDiagnostics.cpp
        graphics/host_gpu/renderer/pipeline/pipelineCache.cpp
        graphics/host_gpu/renderer/pipeline/pipelineCache.h
        graphics/host_gpu/renderer/pipeline/pipelineManifest.cpp
        graphics/host_gpu/renderer/pipeline/pipelineSerialization.cpp
        graphics/host_gpu/renderer/pipeline/warmManifest.cpp
        graphics/host_gpu/renderer/pipeline/warmManifest.h
        graphics/shader/recompiler/ir/passes/SrtWalker.cpp)
    if("${actual_root}/${relative}" IN_LIST selected)
        message(FATAL_ERROR "Operational or separately hashed source entered the production stamp: ${relative}")
    endif()
endforeach()

string(RANDOM LENGTH 12 ALPHABET 0123456789abcdef nonce)
file(TO_CMAKE_PATH "${TEST_ROOT}/${nonce}" root)
set(pipeline "${root}/graphics/host_gpu/renderer/pipeline")
set(shader "${root}/graphics/shader/recompiler/translation.cpp")
set(key "${pipeline}/pipelineCache.h")
set(format "${pipeline}/pipelineStoreFormat.h")
set(types "${pipeline}/pipelineStoreTypes.h")
set(operational "${pipeline}/pipelineShaderDiagnostics.cpp")
set(sources "${root}/sources.txt")
set(output "${root}/stamp.h")
file(MAKE_DIRECTORY "${pipeline}" "${root}/graphics/shader/recompiler")
file(WRITE "${shader}" "translation=1\n")
file(WRITE "${format}" "")
file(WRITE "${types}" "")
file(WRITE "${operational}" "void queue_only() {}\n")
file(WRITE "${sources}" "${shader}\n${format}\n${types}\n")

set(packed [=[#pragma pack(push, 1)
struct PipelineStaticParameters {};
struct PipelineRenderingState {};
struct PipelineVertexInputState {};
struct GraphicsPipelineKey {};
#pragma pack(pop)
]=])
file(WRITE "${key}" "outside=1\n${packed}")

function(stamp result)
    execute_process(COMMAND "${CMAKE_COMMAND}"
        "-DLIST_FILE=${sources}" "-DROOT=${root}" "-DOUTPUT=${output}"
        -P "${STAMP_SCRIPT}" RESULT_VARIABLE status OUTPUT_VARIABLE printed ERROR_VARIABLE error)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "Shader store stamp failed: ${printed}${error}")
    endif()
    file(READ "${output}" value)
    set(${result} "${value}" PARENT_SCOPE)
endfunction()

function(guard expected)
    execute_process(COMMAND "${CMAKE_COMMAND}" "-DLIST_FILE=${sources}" "-DROOT=${root}"
        -P "${GUARD_SCRIPT}" RESULT_VARIABLE status OUTPUT_VARIABLE printed ERROR_VARIABLE error)
    if(expected STREQUAL "pass")
        if(NOT status EQUAL 0)
            message(FATAL_ERROR "Shader store source guard rejected a valid fixture: ${printed}${error}")
        endif()
    elseif(status EQUAL 0 OR NOT "${printed}${error}" MATCHES "${expected}")
        message(FATAL_ERROR "Shader store source guard did not reject ${expected}: ${printed}${error}")
    endif()
endfunction()

file(WRITE "${shader}" "translation=1\n")
stamp(initial)
guard(pass)
file(WRITE "${shader}" "// comment only\n// second comment\n   \n  translation=1   \n\n// trailing comment\n")
stamp(comment_ws_edit)
if(NOT comment_ws_edit STREQUAL initial)
    message(FATAL_ERROR "A comment-only or whitespace-only edit changed the shader store stamp")
endif()
file(WRITE "${shader}" "// comment \\\ntranslation=1\n")
stamp(comment_cont_edit)
if(comment_cont_edit STREQUAL initial)
    message(FATAL_ERROR "A line-continued // comment collapsed into uncommented code in the shader store stamp")
endif()
file(WRITE "${shader}" "translation=1\n")
file(WRITE "${operational}" "void queue_only_again() {}\n")
stamp(operational_edit)
if(NOT operational_edit STREQUAL initial)
    message(FATAL_ERROR "An operational pipeline edit changed the shader store stamp")
endif()

file(WRITE "${key}" "outside=2\n${packed}")
stamp(outside_packed_edit)
if(NOT outside_packed_edit STREQUAL initial)
    message(FATAL_ERROR "A change outside the packed graphics key changed the shader store stamp")
endif()

file(WRITE "${shader}" "translation=2\n")
stamp(translation_edit)
if(translation_edit STREQUAL initial)
    message(FATAL_ERROR "A translation source edit did not change the shader store stamp")
endif()

string(REPLACE "struct GraphicsPipelineKey {};" "struct GraphicsPipelineKey { int variant; };"
    changed_packed "${packed}")
file(WRITE "${key}" "outside=2\n${changed_packed}")
stamp(packed_edit)
if(NOT packed_edit STREQUAL translation_edit)
    message(FATAL_ERROR "A packed graphics key edit changed the shader store stamp: the key layout is pinned by ShaderStoreFormatVersion")
endif()

file(WRITE "${operational}" "void update() { options.mode = 1; }\n")
guard("Shader translation input written in an unstamped pipeline source")
file(WRITE "${operational}" "void persist() { SaveResourcePlan(); }\n")
guard("Shader store serialization in an unstamped pipeline source")

file(REMOVE_RECURSE "${root}")
