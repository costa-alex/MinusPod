"""GPU (via NVML) and system memory helpers."""

import ctypes
import functools
import gc
import logging
import os
import threading

try:
    import pynvml
except ImportError:
    pynvml = None

logger = logging.getLogger(__name__)

_GIB = 1024 ** 3
_CGROUP_V2_ROOT = "/sys/fs/cgroup"
_nvml_ready = None  # None unknown, True initialised, False unavailable
_gpu_logged = False
_gpu_log_lock = threading.Lock()


def _get_host_available_system_memory_gb() -> float | None:
    """Available host/system RAM in GB from /proc/meminfo or psutil."""
    # Try reading from /proc/meminfo (Linux)
    try:
        with open('/proc/meminfo', 'r') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    # Value is in KB
                    kb = int(line.split()[1])
                    return kb / (1024 * 1024)
    except (OSError, ValueError):
        pass

    # Fall back to psutil if available
    try:
        import psutil
        mem = psutil.virtual_memory()
        return mem.available / _GIB
    except ImportError:
        pass
    except Exception as e:
        logger.warning(f"Failed to get system memory via psutil: {e}")

    return None


def _unescape_mountinfo_path(path: str) -> str:
    """Decode the octal escapes used for paths in /proc/self/mountinfo."""
    return (path.replace("\\040", " ")
                .replace("\\011", "\t")
                .replace("\\012", "\n")
                .replace("\\134", "\\"))


def _get_cgroup_v2_memory_paths() -> list[str]:
    """Return the current cgroup v2 directory and its visible ancestors.

    Resolving /proc/self/cgroup against the cgroup2 mount also works when the
    process is not at the root of a non-namespaced cgroup mount. In a private
    cgroup namespace, the process path is normally '/' and the mount root is
    the container's cgroup root.
    """
    try:
        cgroup_path = None
        with open("/proc/self/cgroup", "r") as f:
            for line in f:
                hierarchy, controllers, path = line.rstrip().split(":", 2)
                if hierarchy == "0" and not controllers:
                    cgroup_path = os.path.normpath(path)
                    break

        if cgroup_path is None:
            return [_CGROUP_V2_ROOT]

        mount_root = None
        mount_point = None
        with open("/proc/self/mountinfo", "r") as f:
            for line in f:
                before, separator, after = line.partition(" - ")
                if not separator:
                    continue
                filesystem = after.split()
                if not filesystem or filesystem[0] != "cgroup2":
                    continue
                mount_fields = before.split()
                if len(mount_fields) < 5:
                    continue
                mount_root = os.path.normpath(
                    _unescape_mountinfo_path(mount_fields[3]))
                mount_point = os.path.normpath(
                    _unescape_mountinfo_path(mount_fields[4]))
                break

        if mount_root is None or mount_point is None:
            return [_CGROUP_V2_ROOT]

        if cgroup_path == mount_root or cgroup_path == "/":
            relative_path = ""
        elif mount_root == "/":
            relative_path = cgroup_path.lstrip("/")
        elif cgroup_path.startswith(mount_root.rstrip("/") + "/"):
            relative_path = cgroup_path[len(mount_root):].lstrip("/")
        else:
            logger.debug(
                "Could not resolve cgroup path %s under cgroup2 mount root %s",
                cgroup_path, mount_root)
            return [_CGROUP_V2_ROOT]

        current_path = os.path.normpath(os.path.join(mount_point, relative_path))
        if os.path.commonpath((current_path, mount_point)) != mount_point:
            return [_CGROUP_V2_ROOT]

        paths = []
        while True:
            paths.append(current_path)
            if current_path == mount_point:
                break
            parent = os.path.dirname(current_path)
            if parent == current_path:
                break
            current_path = parent
        return paths

    except (OSError, ValueError) as e:
        logger.debug("Could not resolve cgroup v2 memory paths: %s", e)
        return [_CGROUP_V2_ROOT]


def _read_cgroup_memory_value(directory: str, filename: str) -> int | None:
    """Read a numeric cgroup v2 memory value; return None for 'max' or errors."""
    try:
        with open(os.path.join(directory, filename), "r") as f:
            value = f.read().strip()
        if value == "max":
            return None
        parsed = int(value)
        return parsed if parsed >= 0 else None
    except (OSError, ValueError):
        return None


def _get_cgroup_available_memory_gb() -> float | None:
    """Available memory in cgroup v2, considering current and ancestor limits.

    memory.high is a reclaim/throttling threshold rather than a hard limit;
    it is included as a conservative planning budget when explicitly set.
    """
    available_values = []

    for directory in _get_cgroup_v2_memory_paths():
        current = _read_cgroup_memory_value(directory, "memory.current")
        if current is None:
            continue

        for filename in ("memory.max", "memory.high"):
            limit = _read_cgroup_memory_value(directory, filename)
            if limit is not None:
                available_values.append(max(0, limit - current) / _GIB)

    if not available_values:
        return None

    return min(available_values)


def get_available_system_memory_gb() -> float | None:
    """Available RAM in GB, capped by any visible cgroup v2 memory budget.

    /proc/meminfo and psutil may report host memory from inside a container.
    The cgroup budget prevents chunk sizing from exceeding the memory actually
    available to this process.
    """
    system_available = _get_host_available_system_memory_gb()
    cgroup_available = _get_cgroup_available_memory_gb()

    if cgroup_available is None:
        return system_available
    if system_available is None:
        return cgroup_available

    if cgroup_available < system_available:
        logger.debug(
            "Cgroup v2 memory budget limits available system memory: "
            "%.2fGB cgroup vs %.2fGB system",
            cgroup_available, system_available)
    return min(system_available, cgroup_available)


def _cuda_device0_bus_id():
    """PCI bus ID of CUDA device 0, the device CTranslate2 and ONNX Runtime use."""
    try:
        cuda = ctypes.CDLL('libcuda.so.1')
    except OSError:
        return None
    dev = ctypes.c_int()
    buf = ctypes.create_string_buffer(32)
    if (cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(dev), 0)
            or cuda.cuDeviceGetPCIBusId(buf, len(buf), dev)):
        return None
    return buf.value.decode()


@functools.cache
def _bus_id():
    """CUDA device 0's PCI bus ID, resolved once per process (None is cached too)."""
    return _cuda_device0_bus_id()


def _nvml_query(fn):
    """Run fn(handle) against CUDA device 0; None without a usable GPU."""
    global _nvml_ready
    if pynvml is None or _nvml_ready is False:
        return None
    # The CUDA driver applies CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER itself.
    first = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()
    mig = first.startswith('MIG-')  # a MIG slice shares the card's bus ID
    if not mig and _bus_id() is None:
        return None
    if _nvml_ready is None:
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError as e:
            _nvml_ready = False
            logger.warning(f"NVML unavailable, GPU memory and name will not be reported: {e}")
            return None
        _nvml_ready = True
    try:
        if mig:
            handle = pynvml.nvmlDeviceGetHandleByUUID(first)
        else:
            handle = pynvml.nvmlDeviceGetHandleByPciBusId(_bus_id())
        return fn(handle)
    except pynvml.NVMLError as e:
        logger.debug(f"NVML query failed: {e}")
        return None


def cuda_available() -> bool:
    """True when CUDA device 0 is usable by this process."""
    return _nvml_query(lambda h: True) is True


def get_available_gpu_memory_gb() -> float | None:
    """Free GPU VRAM in GB, or None without a usable GPU."""
    # Device-wide free memory, so ctranslate2 and ONNX Runtime allocations count.
    return _nvml_query(lambda h: pynvml.nvmlDeviceGetMemoryInfo(h).free / _GIB)


def _gpu_summary(handle) -> str:
    try:
        index = f"NVML index {pynvml.nvmlDeviceGetIndex(handle)}, "
    except pynvml.NVMLError:
        index = ""  # a MIG slice has no index of its own
    name = pynvml.nvmlDeviceGetName(handle)
    bus = pynvml.nvmlDeviceGetPciInfo(handle).busId
    total = pynvml.nvmlDeviceGetMemoryInfo(handle).total
    name = name.decode() if isinstance(name, bytes) else name
    bus = bus.decode() if isinstance(bus, bytes) else bus
    return f"GPU: {name} ({index}bus {bus}, {total / _GIB:.1f} GiB)"


def log_selected_gpu() -> None:
    """Log the selected GPU once per process; a transient NVML failure is retried on the next call."""
    global _gpu_logged
    with _gpu_log_lock:
        if _gpu_logged:
            return
        summary = _nvml_query(_gpu_summary)
        if summary is not None:
            logger.info(summary)
        # Only a missing pynvml or a failed init is final.
        _gpu_logged = summary is not None or pynvml is None or _nvml_ready is False


def get_available_memory_gb(device: str = "cuda") -> tuple[float | None, str]:
    """Memory available for transcription as (GB, "gpu" | "system" | "unknown")."""
    if device == "cuda":
        gpu_mem = get_available_gpu_memory_gb()
        if gpu_mem is not None:
            sys_mem = get_available_system_memory_gb()
            if sys_mem is not None:
                logger.info(f"Memory available - GPU: {gpu_mem:.1f}GB, System: {sys_mem:.1f}GB")
            log_selected_gpu()
            # VRAM is the limit; system RAM is not the bottleneck for faster-whisper
            return gpu_mem, "gpu"
        logger.warning("GPU memory unreadable, sizing chunks from system RAM")

    sys_mem = get_available_system_memory_gb()
    if sys_mem is not None:
        return sys_mem, "system"

    return None, "unknown"


def clear_gpu_memory() -> None:
    """Collect garbage; ctranslate2 and ONNX Runtime free VRAM on unload."""
    gc.collect()


def get_gpu_memory_info() -> dict:
    """Device-wide GPU memory in bytes as used/total, or {} without a GPU."""
    info = _nvml_query(lambda h: pynvml.nvmlDeviceGetMemoryInfo(h))
    if info is None:
        return {}
    return {'used': info.used, 'total': info.total}


def get_gpu_device_name() -> str:
    """The active GPU's name, or 'cpu' when none is available."""
    name = _nvml_query(lambda h: pynvml.nvmlDeviceGetName(h))
    if name is None:
        return 'cpu'
    return name.decode() if isinstance(name, bytes) else name
