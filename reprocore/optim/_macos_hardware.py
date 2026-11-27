"""Standalone, read-only macOS hardware probe for the timed study fallback."""

import ctypes
import json
import os


def kernel_hardware():
    sysctl = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True).sysctlbyname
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
        if sysctl(
            name.encode("ascii"), ctypes.byref(buffer), ctypes.byref(size), None, 0
        ):
            raise OSError(f"sysctlbyname {name}: {os.strerror(ctypes.get_errno())}")
        if not 0 < size.value <= capacity:
            raise ValueError(f"invalid byte count for {name}")
        return size.value

    def text(name):
        buffer = ctypes.create_string_buffer(256)
        size = read(name, buffer)
        raw = buffer.raw[:size]
        if not raw.endswith(b"\0") or b"\0" in raw[:-1]:
            raise ValueError(f"invalid string for {name}")
        return raw[:-1].decode("ascii")

    memory = ctypes.c_uint64()
    if read("hw.memsize", memory) != ctypes.sizeof(memory):
        raise ValueError("invalid byte count for hw.memsize")
    gibibytes, remainder = divmod(memory.value, 2**30)
    mebibytes, fractional = divmod(memory.value, 2**20)
    if not mebibytes or fractional:
        raise ValueError("hw.memsize is not a positive whole MiB")
    return {
        "cpu": text("machdep.cpu.brand_string"),
        "memory": f"{mebibytes} MB" if remainder else f"{gibibytes} GB",
        "hardware_model": text("hw.model"),
    }


if __name__ == "__main__":
    print(json.dumps(kernel_hardware()))
