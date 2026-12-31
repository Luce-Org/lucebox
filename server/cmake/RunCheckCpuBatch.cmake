# Executes one batch of CppUnitTestFramework cases and verifies that the
# number of passed cases matches EXPECTED_COUNT. If any selected case skipped
# (including via an included header or helper outside the test .cpp file),
# writes the batch's keywords to SKIP_REPORT_FILE so RunCheckCpu.cmake re-runs
# the skipped case(s) individually under CTest with SKIP_RETURN_CODE 77.

foreach(_var IN ITEMS TEST_EXECUTABLE WORKING_DIR BATCH_KEYWORDS_FILE EXPECTED_COUNT SKIP_REPORT_FILE)
    if(NOT DEFINED ${_var} OR "${${_var}}" STREQUAL "")
        message(FATAL_ERROR "${_var} is required")
    endif()
endforeach()

file(STRINGS "${BATCH_KEYWORDS_FILE}" _keywords)
file(REMOVE "${SKIP_REPORT_FILE}")

execute_process(
    COMMAND "${TEST_EXECUTABLE}" --exact ${_keywords}
    WORKING_DIRECTORY "${WORKING_DIR}"
    RESULT_VARIABLE _rc
    OUTPUT_VARIABLE _out
    ERROR_VARIABLE _err
)

if(NOT _rc EQUAL 0)
    if(_rc EQUAL 77)
        # All cases in this batch skipped; hand them back for individual reporting.
        file(WRITE "${SKIP_REPORT_FILE}" "")
        foreach(_kw IN LISTS _keywords)
            file(APPEND "${SKIP_REPORT_FILE}" "${_kw}\n")
        endforeach()
        return()
    endif()
    message(STATUS "${_out}")
    if(_err)
        message(STATUS "${_err}")
    endif()
    message(FATAL_ERROR "Batch execution failed with exit code ${_rc}")
endif()

if(NOT _out MATCHES "Passed:[ \t]+([0-9]+)")
    message(STATUS "${_out}")
    message(FATAL_ERROR "Could not parse Passed count from CppUnitTestFramework output")
endif()
set(_passed "${CMAKE_MATCH_1}")

if(NOT _passed EQUAL EXPECTED_COUNT)
    # At least one selected case skipped inside this batch. Re-run with -v to
    # identify the exact skipped case(s) without relying on source-text regexes.
    execute_process(
        COMMAND "${TEST_EXECUTABLE}" -v --exact ${_keywords}
        WORKING_DIRECTORY "${WORKING_DIR}"
        RESULT_VARIABLE _v_rc
        OUTPUT_VARIABLE _v_out
        ERROR_VARIABLE _v_err
    )
    if(NOT _v_rc EQUAL 0 AND NOT _v_rc EQUAL 77)
        message(STATUS "${_v_out}")
        if(_v_err)
            message(STATUS "${_v_err}")
        endif()
        message(FATAL_ERROR "Verbose skip-inspection run failed with exit code ${_v_rc}")
    endif()
    string(REPLACE "\r\n" "\n" _v_out "${_v_out}")
    string(REPLACE "\r" "\n" _v_out "${_v_out}")
    string(REPLACE "\n" ";" _v_lines "${_v_out}")
    set(_entered_test "")
    set(_skipped_cases)
    foreach(_l IN LISTS _v_lines)
        if(_l MATCHES "^Test: (.+)$")
            set(_entered_test "${CMAKE_MATCH_1}")
        elseif(_l MATCHES "^Skip: (.+)$")
            if("${CMAKE_MATCH_1}" STREQUAL "${_entered_test}")
                list(APPEND _skipped_cases "${CMAKE_MATCH_1}")
            endif()
            set(_entered_test "")
        elseif(_l MATCHES "^Complete\\.$")
            set(_entered_test "")
        endif()
    endforeach()
    math(EXPR _expected_skips "${EXPECTED_COUNT} - ${_passed}")
    list(LENGTH _skipped_cases _found_skips)
    if(NOT _found_skips EQUAL _expected_skips)
        # Fallback: re-run all cases from this batch individually whenever
        # verbose parsing could not account for every skipped case (e.g., if a
        # test printed to stdout without a trailing newline before skipping).
        set(_skipped_cases ${_keywords})
    endif()
    file(WRITE "${SKIP_REPORT_FILE}" "")
    foreach(_kw IN LISTS _skipped_cases)
        file(APPEND "${SKIP_REPORT_FILE}" "${_kw}\n")
    endforeach()
endif()
