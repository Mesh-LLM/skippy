cmake_minimum_required(VERSION 3.28)
project(onnxruntime_static_lib)

# Adapted from pykeio/ort-artifacts src/static-build/CMakeLists.txt (Apache-2.0).
# ONNX Runtime defines its internal static library targets when building the
# shared target; bundle those static archives into one libonnxruntime.a for
# ort-sys (ORT_LIB_LOCATION) on Ubuntu 22.04 without pyke.io's glibc 2.38 build.
set(onnxruntime_BUILD_SHARED_LIB ON)

add_subdirectory(${ONNXRUNTIME_SOURCE_DIR}/cmake onnxruntime EXCLUDE_FROM_ALL)

function(bundle_static_library bundled_target_name)
    set(extension_blocklist .so .dylib .dll .tbd)

    function(recursively_collect_dependencies input_target)
        if(NOT TARGET ${input_target})
            if(EXISTS ${input_target})
                get_filename_component(extension "${input_target}" EXT)
                if(NOT extension IN_LIST extension_blocklist)
                    list(APPEND static_libs "${input_target}")
                    set(static_libs ${static_libs} PARENT_SCOPE)
                endif()
            endif()
            return()
        endif()

        get_target_property(alias ${input_target} ALIASED_TARGET)
        if(TARGET ${alias})
            set(input_target ${alias})
        endif()

        get_property(already_added GLOBAL PROPERTY ${bundled_target_name}_bundle_${input_target})
        if(already_added)
            return()
        endif()
        set_property(GLOBAL PROPERTY ${bundled_target_name}_bundle_${input_target} ON)

        get_target_property(input_type ${input_target} TYPE)
        if(${input_type} STREQUAL "STATIC_LIBRARY")
            list(APPEND static_libs "$<TARGET_FILE:${input_target}>")
            get_target_property(dependencies ${input_target} LINK_LIBRARIES)
        elseif(${input_type} STREQUAL "INTERFACE_LIBRARY")
            get_target_property(dependencies ${input_target} INTERFACE_LINK_LIBRARIES)
        else()
            get_target_property(dependencies ${input_target} LINK_LIBRARIES)
        endif()

        if(dependencies)
            foreach(dependency IN LISTS dependencies)
                recursively_collect_dependencies(${dependency})
            endforeach()
        endif()

        set(static_libs ${static_libs} PARENT_SCOPE)
    endfunction()

    foreach(target_name IN ITEMS ${ARGN})
        recursively_collect_dependencies(${target_name})
    endforeach()

    list(REMOVE_DUPLICATES static_libs)
    set(bundled_path
        ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}${bundled_target_name}${CMAKE_STATIC_LIBRARY_SUFFIX})

    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/${bundled_target_name}.ar.in "CREATE ${bundled_path}\n")
    foreach(static_lib IN LISTS static_libs)
        file(APPEND ${CMAKE_CURRENT_BINARY_DIR}/${bundled_target_name}.ar.in "ADDLIB ${static_lib}\n")
    endforeach()
    file(APPEND ${CMAKE_CURRENT_BINARY_DIR}/${bundled_target_name}.ar.in "SAVE\nEND\n")

    file(GENERATE
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${bundled_target_name}.ar
        INPUT ${CMAKE_CURRENT_BINARY_DIR}/${bundled_target_name}.ar.in)

    add_custom_command(
        COMMAND ${CMAKE_AR} -M < ${CMAKE_CURRENT_BINARY_DIR}/${bundled_target_name}.ar
        OUTPUT ${bundled_path}
        COMMENT "Bundling ${bundled_target_name}"
        VERBATIM)

    add_custom_target(bundling_${bundled_target_name} ALL DEPENDS ${bundled_path})
    foreach(target_name IN ITEMS ${ARGN})
        if(TARGET ${target_name})
            add_dependencies(bundling_${bundled_target_name} ${target_name})
        endif()
    endforeach()
endfunction()

bundle_static_library(${PROJECT_NAME} onnxruntime)

install(
    FILES ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}${PROJECT_NAME}${CMAKE_STATIC_LIBRARY_SUFFIX}
    RENAME ${CMAKE_STATIC_LIBRARY_PREFIX}onnxruntime${CMAKE_STATIC_LIBRARY_SUFFIX}
    TYPE LIB
)
