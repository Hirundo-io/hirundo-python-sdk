"""Owner-only access for configuration files that can hold the API key."""

import ctypes
import sys
from pathlib import Path

_TOKEN_QUERY = 0x0008
_TOKEN_USER_INFORMATION_CLASS = 1
_ERROR_INSUFFICIENT_BUFFER = 122
_SDDL_REVISION_1 = 1
_SE_FILE_OBJECT = 1
_DACL_SECURITY_INFORMATION = 0x00000004
_PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000


def restrict_to_owner(path: Path) -> None:
    """Allow only the current user to read or write a file.

    POSIX systems get mode 0600. On Windows, `chmod` only toggles the read-only
    flag, so the file instead gets a protected access-control list that grants
    the current user full control and drops every inherited entry.

    Args:
        path: File to restrict.

    Raises:
        OSError: The permissions could not be changed.
    """
    if sys.platform == "win32":
        _restrict_to_current_user_on_windows(path)
    else:
        path.chmod(0o600)


def current_user_sid() -> str:
    """Return the current Windows user's security identifier, e.g. `S-1-5-21-…`.

    Raises:
        OSError: The process token could not be read, or this is not Windows.
    """
    if sys.platform != "win32":
        raise OSError("Security identifiers exist only on Windows.")

    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.LocalFree.restype = wintypes.HLOCAL
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL
    advapi32.ConvertSidToStringSidW.argtypes = [
        wintypes.LPVOID,
        ctypes.POINTER(wintypes.LPWSTR),
    ]

    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(
        kernel32.GetCurrentProcess(), _TOKEN_QUERY, ctypes.byref(token)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        required_size = wintypes.DWORD()
        advapi32.GetTokenInformation(
            token, _TOKEN_USER_INFORMATION_CLASS, None, 0, ctypes.byref(required_size)
        )
        last_error = ctypes.get_last_error()
        if last_error != _ERROR_INSUFFICIENT_BUFFER:
            raise ctypes.WinError(last_error)
        token_user = ctypes.create_string_buffer(required_size.value)
        if not advapi32.GetTokenInformation(
            token,
            _TOKEN_USER_INFORMATION_CLASS,
            token_user,
            required_size,
            ctypes.byref(required_size),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel32.CloseHandle(token)

    # TOKEN_USER starts with the user's SID pointer, which points into the buffer.
    user_sid = ctypes.c_void_p.from_buffer(token_user).value
    sid_text = wintypes.LPWSTR()
    if not advapi32.ConvertSidToStringSidW(user_sid, ctypes.byref(sid_text)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return str(sid_text.value)
    finally:
        kernel32.LocalFree(ctypes.cast(sid_text, wintypes.HLOCAL))


def _restrict_to_current_user_on_windows(path: Path) -> None:
    if sys.platform != "win32":
        raise OSError("Access-control lists are only set on Windows.")

    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.restype = wintypes.HLOCAL
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    convert_descriptor = advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert_descriptor.restype = wintypes.BOOL
    convert_descriptor.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.LPVOID),
        ctypes.POINTER(wintypes.ULONG),
    ]
    advapi32.GetSecurityDescriptorDacl.restype = wintypes.BOOL
    advapi32.GetSecurityDescriptorDacl.argtypes = [
        wintypes.LPVOID,
        ctypes.POINTER(wintypes.BOOL),
        ctypes.POINTER(wintypes.LPVOID),
        ctypes.POINTER(wintypes.BOOL),
    ]
    advapi32.SetNamedSecurityInfoW.restype = wintypes.DWORD
    advapi32.SetNamedSecurityInfoW.argtypes = [
        wintypes.LPWSTR,
        ctypes.c_int,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.LPVOID,
        wintypes.LPVOID,
        wintypes.LPVOID,
    ]

    # "P" blocks inherited entries; the one entry grants the user full access.
    owner_only_descriptor = f"D:P(A;;FA;;;{current_user_sid()})"
    security_descriptor = wintypes.LPVOID()
    if not convert_descriptor(
        owner_only_descriptor,
        _SDDL_REVISION_1,
        ctypes.byref(security_descriptor),
        None,
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        is_dacl_present = wintypes.BOOL()
        dacl = wintypes.LPVOID()
        is_dacl_defaulted = wintypes.BOOL()
        if not advapi32.GetSecurityDescriptorDacl(
            security_descriptor,
            ctypes.byref(is_dacl_present),
            ctypes.byref(dacl),
            ctypes.byref(is_dacl_defaulted),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        status = advapi32.SetNamedSecurityInfoW(
            str(path),
            _SE_FILE_OBJECT,
            _DACL_SECURITY_INFORMATION | _PROTECTED_DACL_SECURITY_INFORMATION,
            None,
            None,
            dacl,
            None,
        )
        if status != 0:
            raise ctypes.WinError(status)
    finally:
        kernel32.LocalFree(security_descriptor)
