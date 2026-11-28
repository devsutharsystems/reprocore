"""Read the three Task 025 hardware fields directly from the macOS kernel."""

import ctypes
import errno
import os
from time import perf_counter


class HardwareIdentityError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def kernel_hardware(timings=None):
    """Issue fixed-size read-only queries. The enclosing worker owns the deadline."""
    timings = {} if timings is None else timings
    started = perf_counter()
    try:
        sysctl = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True).sysctlbyname
    except (OSError, AttributeError) as exc:
        raise HardwareIdentityError("FAILED", "cannot load macOS sysctlbyname") from exc
    finally:
        timings["library_load"] = perf_counter() - started
    sysctl.argtypes = (
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_size_t,
    )
    sysctl.restype = ctypes.c_int

    def read(name, buffer):
        capacity = ctypes.sizeof(buffer)
        size = ctypes.c_size_t(capacity)
        started = perf_counter()
        try:
            ctypes.set_errno(0)
            result = sysctl(
                name.encode("ascii"), ctypes.byref(buffer), ctypes.byref(size), None, 0
            )
            native_errno = ctypes.get_errno()
        finally:
            timings[name] = perf_counter() - started
        if result == -1:
            status = (
                "INCOMPLETE"
                if native_errno
                in {errno.ENOENT, errno.ENOTSUP, errno.ENOSYS, errno.EOPNOTSUPP}
                else "FAILED"
            )
            reason = os.strerror(native_errno) if native_errno else "errno missing"
            raise HardwareIdentityError(
                status, f"sysctlbyname {name}: errno {native_errno} ({reason})"
            )
        if result != 0:
            raise HardwareIdentityError(
                "FAILED", f"sysctlbyname {name}: invalid return code {result}"
            )
        if size.value == 0:
            raise HardwareIdentityError("INCOMPLETE", f"missing bytes for {name}")
        if size.value > capacity:
            raise HardwareIdentityError("FAILED", f"invalid byte count for {name}")
        return size.value

    def text(name):
        buffer = ctypes.create_string_buffer(256)
        size = read(name, buffer)
        raw = buffer.raw[:size]
        if not raw.endswith(b"\0") or b"\0" in raw[:-1]:
            raise HardwareIdentityError(
                "FAILED", f"invalid string termination for {name}"
            )
        try:
            value = raw[:-1].decode("ascii")
        except UnicodeDecodeError as exc:
            raise HardwareIdentityError(
                "FAILED", f"non-ASCII identity for {name}"
            ) from exc
        if not value:
            raise HardwareIdentityError("INCOMPLETE", f"empty identity for {name}")
        if not value.isprintable() or value != value.strip():
            raise HardwareIdentityError("FAILED", f"malformed identity for {name}")
        return value

    memory = ctypes.c_uint64()
    if read("hw.memsize", memory) != ctypes.sizeof(memory):
        raise HardwareIdentityError("FAILED", "invalid byte count for hw.memsize")
    gibibytes, remainder = divmod(memory.value, 2**30)
    mebibytes, fractional = divmod(memory.value, 2**20)
    if not memory.value:
        raise HardwareIdentityError(
            "INCOMPLETE", "zero physical memory from hw.memsize"
        )
    if fractional:
        raise HardwareIdentityError("FAILED", "hw.memsize is not a positive whole MiB")
    return {
        "cpu": text("machdep.cpu.brand_string"),
        "memory": f"{mebibytes} MB" if remainder else f"{gibibytes} GB",
        "hardware_model": text("hw.model"),
    }
