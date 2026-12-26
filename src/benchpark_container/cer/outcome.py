# SPDX-License-Identifier: Apache-2.0
"""Execution facts shared by CER readers and parallel group validation.

Callers check the envelope, evidence and any group-specific claims separately.
Omitted optional observations in older records cannot prove a failure.
"""
from ..util import ValidationError


def runtime_cleanup_failed(events):
    """Any failed or unconfirmed cleanup cancels a successful workload."""
    return any(event.get("cleanup") in ("failed", "unconfirmed") for event in events)


def validate_outcome(status, result, observed):
    if not isinstance(result, dict) or not isinstance(observed, dict):
        raise ValidationError("Invalid CER sections")
    for field in ("exit_code", "runtime_process_exit_code", "application_exit_code", "profiler_worker_exit_code"):
        if field in result and (type(result[field]) is not int or
                                (status == "COMPLETED" and result[field] != 0)):
            raise ValidationError("Invalid CER exit code for status")
    if status == "COMPLETED":
        _check_completion(result, observed)


def _check_completion(result, observed):
    """Check the optional producer observations without requiring new fields in old records."""
    if "application_exit_codes" in result:
        codes = result["application_exit_codes"]
        if (not isinstance(codes, list) or not codes
                or any(type(code) is not int or code != 0 for code in codes)):
            raise ValidationError("Invalid CER application_exit_codes for COMPLETED")
    if result.get("profiler_accepted", True) is not True:
        raise ValidationError("Invalid CER profiler_accepted for COMPLETED")
    if result.get("profiler_workload_status", "COMPLETED") != "COMPLETED":
        raise ValidationError("Invalid CER profiler_workload_status for COMPLETED")
    if "profiler_status" in result:
        # Workload-only capture and explicitly allowed unverified reports can
        # accompany a successful workload. Do not promote them to COLLECTED.
        from ..profiler_observation import _OPTIONAL_REPORT_FAILURES
        allowed = ("COLLECTED", "UNVERIFIED", *_OPTIONAL_REPORT_FAILURES)
        if result["profiler_status"] not in allowed:
            raise ValidationError("Invalid CER profiler_status for COMPLETED")
    if result.get("parallel_probe", "not-requested") not in ("passed", "not-requested"):
        raise ValidationError("Invalid CER parallel_probe for COMPLETED")
    for field in ("disposable_integrity", "prepared_environment_integrity_after"):
        if field in observed and observed[field] != "verified":
            raise ValidationError(f"Invalid CER {field} for COMPLETED")
    # A missing or false summary cannot override individual cleanup failures.
    events = observed.get("runtime_invocations", [])
    if (not isinstance(events, list) or not all(isinstance(event, dict) for event in events)
            or runtime_cleanup_failed(events)):
        raise ValidationError("Invalid CER runtime_invocations for COMPLETED")
    if result.get("runtime_cleanup_failed", False) is not False:
        raise ValidationError("Invalid CER runtime_cleanup_failed for COMPLETED")
    # The worker emits these keys only on exceptions. Even str(exc) == ""
    # means that the operation failed.
    for field in ("runtime_close_error", "image_cleanup_error", "generation_release_error",
                  "prepared_environment_error", "disposable_error", "failure_phase"):
        if field in result:
            raise ValidationError(f"Invalid CER {field} for COMPLETED")
    if "environment_integrity_after" in observed:
        check = observed["environment_integrity_after"]
        if not isinstance(check, dict) or check.get("status") != "verified":
            raise ValidationError("Invalid CER environment_integrity_after for COMPLETED")
    if "profiler_registration" in result:
        registration = result["profiler_registration"]
        if not isinstance(registration, dict) or registration.get("status") == "FAILED":
            raise ValidationError("Invalid CER profiler_registration for COMPLETED")
