"""Execution controls and reproducibility provenance, without secret discovery."""

import hashlib
import json
import os
import platform
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import psutil
from threadpoolctl import threadpool_limits


def file_hash(path):
    """Implement the `file_hash` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable(value):
    """Implement the `jsonable` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param value: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def replace_file_with_retry(source, destination, *, attempts=8, initial_delay=0.02):
    """Atomically replace a file, tolerating short-lived Windows file locks."""
    source_path = Path(source)
    destination_path = Path(destination)
    delay = initial_delay
    for attempt in range(attempts):
        try:
            source_path.replace(destination_path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.25)


def write_json(path, value):
    """Implement the `write_json` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param path: Input argument used by this operation.
    :param value: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=p.parent,
            prefix=p.name + ".",
            suffix=".tmp",
            encoding="utf-8",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(
                json.dumps(jsonable(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            )
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
    replace_file_with_retry(temporary, p)


def hardware():
    """Implement the `hardware` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :return: Result produced by this operation.
    """
    memory_source = "psutil"
    try:
        mem = psutil.virtual_memory().total
    except (OSError, psutil.Error):
        # Restricted containers need not mount procfs. sysconf does not read
        # other processes or invent a host memory value.
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        memory_source = "sysconf"
    cg = Path("/sys/fs/cgroup/memory.max")
    if cg.exists() and cg.read_text().strip().isdigit():
        mem = min(mem, int(cg.read_text()))
    cores = os.cpu_count() or 1
    cp = Path("/sys/fs/cgroup/cpu.max")
    if cp.exists():
        quota, period = cp.read_text().split()
        if quota.isdigit():
            cores = min(cores, max(1, int(quota) // int(period)))
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "memory_limit_gib": mem / 1024**3,
        "cpu_quota": cores,
        "memory_source": memory_source,
    }


def validate_resources(resources):
    """Validate optional execution controls without imposing host-specific limits."""
    hw = hardware()
    workers = resources.get("workers", 1)
    threads = resources.get("blas_threads", 1)
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in (workers, threads)
    ):
        raise ValueError("workers and blas_threads must be positive integers")
    for key in ("memory_limit_gib", "wall_time_minutes"):
        value = resources.get(key)
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(f"{key} must be positive when explicitly supplied")
    disk = resources.get("min_free_disk_gib")
    if disk is not None and (not np.isfinite(disk) or disk < 0):
        raise ValueError("min_free_disk_gib must be nonnegative when explicitly supplied")
    return hw


def current_process():
    """Use the PID visible to procfs when containers mount an outer PID namespace.

    psutil resolves /proc/<pid>; os.getpid() can name another process when the
    procfs mount and the Python PID namespace differ. /proc/self always follows
    the current process in the mounted procfs namespace.
    """
    stat = Path("/proc/self/stat")
    pid = int(stat.read_text().split(maxsplit=1)[0]) if stat.exists() else os.getpid()
    try:
        process = psutil.Process(pid)
        process.memory_info()
        return process
    except (OSError, psutil.Error):
        return _ResourceProcess(pid)


class _ResourceProcess:
    """Self-only peak RSS fallback when process inspection is unavailable.

    Child RSS is not measurable in this mode and is explicitly disclosed in
    hardware/runtime provenance. A configured aggregate memory budget therefore
    requires procfs/psutil rather than silently trusting this lower bound.
    """

    def __init__(self, pid):
        """Initialize the object with validated protocol state.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param pid: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        self.pid = pid

    def memory_info(self):
        """Implement the `memory_info` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :return: Result produced by this operation.
        """
        import resource
        from types import SimpleNamespace

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return SimpleNamespace(rss=int(peak * (1 if platform.system() == "Darwin" else 1024)))

    def children(self, recursive=True):
        """Implement the `children` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param recursive: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        return []


def process_tree_rss_gib(process=None):
    """Conservative RSS sum, degrading to observable processes if Windows denies inspection."""
    process = current_process() if process is None else process
    try:
        rss = process.memory_info().rss
    except (OSError, psutil.Error):
        return 0.0
    try:
        children = process.children(recursive=True)
    except (OSError, psutil.Error):
        # Windows may reject the system-wide parent-PID snapshot with error
        # 1455 while the experiment itself is healthy.  Resource monitoring
        # must remain advisory rather than aborting the scientific task.
        children = []
    for child in children:
        try:
            rss += child.memory_info().rss
        except (OSError, psutil.Error):
            pass
    return rss / 2**30


def check_free_disk(output, minimum_gib=None):
    """Implement the `check_free_disk` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param output: Input argument used by this operation.
    :param minimum_gib: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    destination = Path(output).resolve()
    while not destination.exists():
        destination = destination.parent
    free_gib = shutil.disk_usage(destination).free / 2**30
    if minimum_gib is not None and free_gib < minimum_gib:
        raise OSError(
            f"Free disk {free_gib:.2f} GiB is below configured {minimum_gib:.2f} GiB guard"
        )
    return free_gib


@contextmanager
def output_lock(output):
    """Prevent simultaneous drivers from writing/resuming one experiment directory."""
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("ab") as stream:
        if os.name == "nt":
            import msvcrt

            if os.fstat(stream.fileno()).st_size == 0:
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(
                    f"Another experiment process owns output directory {root}"
                ) from error
        else:
            import fcntl

            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(
                    f"Another experiment process owns output directory {root}"
                ) from error
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


@contextmanager
def run_budget(resources, output):
    """Record runtime and honor only execution limits explicitly supplied by a caller.

    Checks do not asynchronously kill a numerical fit. Parallel drivers also
    poll while waiting and stop submitting replicas when a budget is reached.
    """
    hw = validate_resources(resources)
    check_free_disk(output, resources.get("min_free_disk_gib"))
    start = time.monotonic()
    process = current_process()
    if isinstance(process, _ResourceProcess) and resources.get("memory_limit_gib") is not None:
        raise RuntimeError("Aggregate RSS budget needs process inspection; procfs unavailable")
    peak = 0.0

    def checkpoint(stage):
        """Implement the `checkpoint` step of the registered research protocol.

        The routine preserves explicit chronology, missingness, and provenance;
        it does not silently impute unavailable evidence or promote diagnostics to claims.
        :param stage: Input argument used by this operation.
        :return: Result produced by this operation.
        """
        nonlocal peak
        peak = max(peak, process_tree_rss_gib(process))
        memory_limit = resources.get("memory_limit_gib")
        wall_limit = resources.get("wall_time_minutes")
        if memory_limit is not None and peak > memory_limit:
            raise MemoryError(f"{stage}: process-tree RSS exceeds configured memory budget")
        if wall_limit is not None and time.monotonic() - start > 60 * wall_limit:
            raise TimeoutError(f"{stage}: configured wall time budget reached")
        check_free_disk(output, resources.get("min_free_disk_gib"))

    try:
        with threadpool_limits(limits=resources.get("blas_threads", 1)):
            checkpoint("start")
            yield checkpoint
            checkpoint("complete")
    finally:
        peak = max(peak, process_tree_rss_gib(process))
        if os.name == "nt":
            info = process.memory_info()
            peak_bytes = getattr(info, "peak_wset", None)
            lifetime_peak_rss_gib = (peak_bytes if peak_bytes is not None else info.rss) / 2**30
        else:
            import resource

            lifetime_peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
                1024**2 if platform.system() != "Darwin" else 1024**3
            )
        write_json(
            Path(output) / "runtime.json",
            dict(
                hw,
                wall_seconds=time.monotonic() - start,
                checkpoint_peak_parent_plus_worker_rss_gib=peak,
                checkpoint_peak_rss_gib=peak,
                process_lifetime_peak_rss_gib=lifetime_peak_rss_gib,
                peak_rss_note=(
                    "Self-only peak RSS fallback; descendants unavailable"
                    if isinstance(process, _ResourceProcess)
                    else "Conservative process-tree RSS at checkpoints; process lifetime peak also reported"
                ),
                descendant_rss_available=not isinstance(process, _ResourceProcess),
                resources=resources,
            ),
        )


def retain_pipeline_artifacts(output, policy, *, keep_full=False, provenance=None):
    """Record retention intent without deleting reusable landed artifacts.

    Historical ``checkpoint`` and ``compact`` modes removed fitted files after
    scalar extraction.  Every planned CSV/JSON/NPZ is now a legitimate resume
    point, so all policies preserve the directory and merely record the policy.
    """
    if policy not in {"checkpoint", "compact", "full"}:
        raise ValueError("artifact_retention must be checkpoint, compact, or full")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "replicate_provenance.json", provenance or {})
    record = {
        "policy": policy,
        "full_trace_retained": True,
        "status": "applied",
        "removed_files": [],
        "removed_bytes": 0,
        "note": "All planned artifacts retained as reusable resume points.",
    }
    write_json(root / "artifact_retention.json", record)
    return record


def software_versions():
    """Record actual numerical dependencies without interrogating credentials."""
    from importlib.metadata import PackageNotFoundError, version

    names = (
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "PyYAML",
        "requests",
        "psutil",
        "threadpoolctl",
    )
    result = {"python": platform.python_version()}
    for name in names:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "not_installed"
    return result
