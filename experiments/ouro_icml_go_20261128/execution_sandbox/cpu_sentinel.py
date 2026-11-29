"""Linux CPU-only canary for prospective selector, fit/resume, and scorer custody."""

import argparse
import ctypes
import errno
import fcntl
import grp
import hashlib
import json
import os
import platform
import pwd
import resource
import signal
import socket
import stat
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


LANDLOCK_CREATE, LANDLOCK_ADD, LANDLOCK_RESTRICT = 444, 445, 446
EXEC, WRITE, READ, READ_DIR = (1 << bit for bit in range(4))
ABI1_ACCESS = (1 << 13) - 1
OUTPUT_ACCESS = WRITE | READ | READ_DIR | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8)
NO_EGRESS = (
    "socket", "socketpair", "connect", "bind", "listen", "accept", "accept4",
    "sendto", "recvfrom", "sendmsg", "recvmsg", "sendmmsg", "recvmmsg", "shutdown",
    "io_uring_setup", "io_uring_enter", "io_uring_register", "bpf", "userfaultfd",
    "ptrace", "process_vm_readv", "process_vm_writev", "pidfd_open", "pidfd_getfd", "pidfd_send_signal",
    "kill", "tkill", "tgkill", "rt_sigqueueinfo", "rt_tgsigqueueinfo",
    "shmget", "shmat", "shmdt", "shmctl", "msgget", "msgsnd", "msgrcv", "msgctl",
    "semget", "semop", "semtimedop", "semctl", "mq_open", "mq_unlink", "mq_timedsend", "mq_timedreceive",
    "mq_notify", "mq_getsetattr", "setns", "unshare", "mount", "umount2", "pivot_root",
    "truncate", "ftruncate", "creat", "openat2",
)


class Ruleset(ctypes.Structure):
    _fields_ = [("access", ctypes.c_uint64)]


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("access", ctypes.c_uint64), ("parent", ctypes.c_int32)]


class Comparison(ctypes.Structure):
    _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int), ("a", ctypes.c_uint64), ("b", ctypes.c_uint64)]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def libc():
    require(sys.platform.startswith("linux") and platform.machine() == "x86_64", "expected Linux x86-64")
    library = ctypes.CDLL(None, use_errno=True)
    library.syscall.restype = ctypes.c_long
    library.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    return library


def checked(result, operation):
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, f"{operation}: {os.strerror(code)}")
    return result


def landlock_abi(library):
    return checked(library.syscall(LANDLOCK_CREATE, None, ctypes.c_size_t(0), 1), "Landlock ABI probe")


def install_landlock(library, permitted):
    """Install the ABI-1 filesystem policy even when the canary host has a newer ABI."""
    require(landlock_abi(library) >= 1, "Landlock ABI 1 is required")
    policy = Ruleset(ABI1_ACCESS)
    handle = checked(library.syscall(LANDLOCK_CREATE, ctypes.byref(policy), ctypes.sizeof(policy), 0),
                     "create Landlock ruleset")
    try:
        for path, access in permitted:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule(access, fd)
                checked(library.syscall(LANDLOCK_ADD, handle, 1, ctypes.byref(rule), 0), f"Landlock rule {path}")
            finally:
                os.close(fd)
        checked(library.syscall(LANDLOCK_RESTRICT, handle, 0), "enforce Landlock")
    finally:
        os.close(handle)


def seccomp_api():
    lib = ctypes.CDLL("libseccomp.so.2")
    signatures = {
        "seccomp_init": (ctypes.c_void_p, [ctypes.c_uint32]),
        "seccomp_attr_set": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]),
        "seccomp_syscall_resolve_name": (ctypes.c_int, [ctypes.c_char_p]),
        "seccomp_rule_add_array": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                               ctypes.c_uint, ctypes.POINTER(Comparison)]),
        "seccomp_load": (ctypes.c_int, [ctypes.c_void_p]),
        "seccomp_release": (None, [ctypes.c_void_p]),
    }
    for name, (returns, arguments) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = returns, arguments
    return lib


def install_seccomp(api):
    allow, kill_other_arch = 0x7FFF0000, 0x80000000
    denied = 0x00050000 | errno.EPERM
    ctx = api.seccomp_init(allow)
    require(ctx, "seccomp initialization failed")
    try:
        require(api.seccomp_attr_set(ctx, 2, kill_other_arch) == 0, "seccomp architecture guard failed")
        for name in NO_EGRESS:
            syscall = api.seccomp_syscall_resolve_name(name.encode())
            require(syscall >= 0 and api.seccomp_rule_add_array(ctx, denied, syscall, 0, None) == 0,
                    f"could not deny {name} in seccomp")
        for name, argument in (("open", 1), ("openat", 2)):
            syscall = api.seccomp_syscall_resolve_name(name.encode())
            match = Comparison(argument, 7, os.O_TRUNC, os.O_TRUNC)
            require(syscall >= 0 and api.seccomp_rule_add_array(ctx, denied, syscall, 1, ctypes.byref(match)) == 0,
                    f"could not deny O_TRUNC in {name}")
        require(api.seccomp_load(ctx) == 0, "seccomp loading failed")
    finally:
        api.seccomp_release(ctx)


def proc_status(path="/proc/self/status"):
    with open(path, encoding="utf-8") as stream:
        return {key: value.strip() for key, separator, value in (line.partition(":") for line in stream) if separator}


def close_inherited():
    for entry in os.listdir("/proc/self/fd"):
        fd = int(entry)
        if fd > 2:
            try:
                os.close(fd)
            except OSError as exc:
                if exc.errno != errno.EBADF:
                    raise


def runtime_paths(interpreter, standalone):
    loader = Path("/lib64/ld-linux-x86-64.so.2").resolve(strict=True)
    if standalone is None:
        roots = sorted({Path(name).resolve() for name in ("/lib", "/lib64", "/usr/lib", "/usr/lib64", "/usr/local/lib")
                        if Path(name).exists()})
    else:
        roots = [Path(standalone["library"])]
    return [(interpreter, EXEC | READ), (loader, EXEC | READ), *((root, READ | READ_DIR) for root in roots)]


def inspect_standalone(interpreter):
    """Reject writable aliases and commit the exact admitted interpreter and lib tree."""
    require(interpreter.is_absolute() and interpreter == interpreter.resolve(strict=True)
            and interpreter.parent.name == "bin", "worker Python must be a canonical absolute prefix/bin path")
    prefix = interpreter.parent.parent
    library = prefix / "lib"
    require(prefix != Path("/") and not prefix.is_relative_to("/root") and library == library.resolve(strict=True),
            "worker Python must have its own directly accessible prefix/lib")

    def inspect_access(path, *, ancestor=False):
        details = path.lstat()
        mode = stat.S_IMODE(details.st_mode)
        require(details.st_uid == 0 and details.st_gid == 0 and not stat.S_ISLNK(details.st_mode),
                f"worker runtime path is not a root-owned direct entry: {path}")
        require(not (mode & 0o022) or ancestor and stat.S_ISDIR(details.st_mode) and mode & stat.S_ISVTX,
                f"worker runtime has a writable path or parent: {path}")
        require(not mode & (stat.S_ISUID | stat.S_ISGID), f"worker runtime path can change credentials: {path}")
        if stat.S_ISDIR(details.st_mode):
            require(mode & stat.S_IXOTH, f"worker cannot traverse its runtime directory: {path}")
        else:
            require(stat.S_ISREG(details.st_mode) and details.st_nlink == 1 and mode & stat.S_IROTH,
                    f"worker runtime file is unreadable, shared by hard link, or not regular: {path}")
        return mode

    for parent in reversed(prefix.parents):
        inspect_access(parent, ancestor=True)
    for directory in (prefix, interpreter.parent, library):
        require(directory.is_dir(), f"worker runtime directory is missing: {directory}")
        inspect_access(directory)
    require(interpreter.is_file() and inspect_access(interpreter) & stat.S_IXOTH, "worker Python is not executable")
    require(interpreter.open("rb").read(4) == b"\x7fELF", "worker Python must be a direct ELF executable")
    inventory = {str(interpreter.relative_to(prefix)): file_identity(interpreter)["sha256"]}
    for current, dirs, files in os.walk(library, followlinks=False):
        for name in sorted(dirs + files):
            path = Path(current) / name
            require(name not in ("site-packages", "dist-packages"), f"worker runtime contains package site: {path}")
            inspect_access(path)
            key = str(path.relative_to(prefix))
            inventory[key] = None if path.is_dir() else file_identity(path)["sha256"]
    return {"prefix": str(prefix), "library": str(library), "interpreter": str(interpreter),
            "admitted_entries": len(inventory), "inventory_sha256": digest_bytes(
                json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode())}


def confine(plan_path, *, runtime=None):
    """Trusted single-threaded child drops privilege and replaces itself with the canary worker."""
    require(os.geteuid() == 0 and len(os.listdir("/proc/self/task")) == 1, "single-threaded custodian required")
    with open(plan_path, encoding="utf-8") as stream:
        plan = json.load(stream)
    interpreter = Path(plan["interpreter"])
    standalone = plan["standalone"]
    output = Path(plan["output"])
    library, api = libc(), seccomp_api()
    abi = landlock_abi(library)
    permit = runtime_paths(interpreter, standalone)
    permit.extend((Path(path), READ | READ_DIR) for path in plan["read"])
    permit.append((output, OUTPUT_ACCESS))
    if runtime is not None:
        permit.extend(runtime["permit"])
    require(stat.S_ISCHR(os.fstat(0).st_mode) and all(stat.S_ISFIFO(os.fstat(fd).st_mode) for fd in (1, 2)),
            "expected /dev/null stdin and fresh custodian pipes for stdout and stderr")
    # Load the policy libraries and read the plan before crossing the privilege boundary.
    close_inherited()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    checked(library.prctl(38, 1, 0, 0, 0), "PR_SET_NO_NEW_PRIVS")
    with open("/proc/sys/kernel/cap_last_cap", encoding="ascii") as stream:
        last_cap = int(stream.read())
    for capability in range(last_cap + 1):
        checked(library.prctl(24, capability, 0, 0, 0), "drop capability bounding set")
    os.setgroups([])
    os.setresgid(plan["gid"], plan["gid"], plan["gid"])
    os.setresuid(plan["uid"], plan["uid"], plan["uid"])
    os.umask(0o077)
    status = proc_status()
    capabilities = {name: int(status[name], 16) for name in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")}
    require(not any(capabilities.values()) and status["NoNewPrivs"] == "1" and not os.getgroups(),
            "worker retained privilege, groups or capabilities")
    os.chdir(output)
    install_landlock(library, permit)
    install_seccomp(api)
    # No secrets or external service configuration enter the new worker.
    env = {"PATH": "/usr/bin:/bin", "HOME": str(output), "TMPDIR": str(output), "LANG": "C.UTF-8",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""}
    if standalone is not None:
        env.pop("PATH")
        env["LD_LIBRARY_PATH"] = standalone["library"]
    closure = {"native_landlock_abi": abi, "effective_policy_abi": 1, "capabilities": capabilities,
               "no_new_privs": 1, "seccomp": "libseccomp_native_arch_errno", "standalone_runtime": standalone}
    if runtime is not None:
        env.update(runtime["env"])
        closure["application"] = runtime["record"]
    os.execve(interpreter, [str(interpreter), "-I", "-B", "-S", plan["worker"], "_worker",
                            json.dumps(plan["tests"]), json.dumps(closure)], env)


def denied(operation, expected):
    try:
        operation()
    except OSError as exc:
        require(exc.errno in expected, f"unexpected denial errno {exc.errno}")
        return errno.errorcode[exc.errno]
    raise RuntimeError("protected operation unexpectedly succeeded")


def file_open(path, flags):
    os.close(os.open(path, flags))


def check_descendant(foreign):
    child = os.fork()
    if child == 0:
        try:
            denied(lambda: Path(foreign).read_bytes(), {errno.EACCES})
            denied(lambda: socket.socket(socket.AF_INET).close(), {errno.EPERM})
        except BaseException:
            os._exit(1)
        os._exit(0)
    _, status = os.waitpid(child, 0)
    require(os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, "custody policy did not propagate to descendant")


def digest_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def worker(tests, closure, *, run_application=None):
    output = Path.cwd()
    allowed = {name: digest_bytes(Path(path).read_bytes()) for name, path in tests["read"].items()}
    blocked = {
        "protected_prompt": denied(lambda: Path(tests["hidden_prompt"]).read_bytes(), {errno.EACCES, errno.ENOENT}),
        "protected_gold": denied(lambda: Path(tests["hidden_gold"]).read_bytes(), {errno.EACCES, errno.ENOENT}),
        "landlock_only_read": denied(lambda: Path(tests["foreign"]).read_bytes(), {errno.EACCES}),
        "inherited_fd": denied(lambda: os.read(tests["inherited"], 1), {errno.EBADF}),
        "ipv4_socket": denied(lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM).close(), {errno.EPERM}),
        "ipv6_socket": denied(lambda: socket.socket(socket.AF_INET6, socket.SOCK_STREAM).close(), {errno.EPERM}),
        "unix_socket": denied(lambda: socket.socket(socket.AF_UNIX).close(), {errno.EPERM}),
        "unix_socketpair": denied(socket.socketpair, {errno.EPERM}),
        "signal_ipc": denied(lambda: os.kill(os.getpid(), 0), {errno.EPERM}),
    }
    standalone = closure["standalone_runtime"]
    if standalone is not None:
        library = Path(standalone["library"])
        library_path = closure.get("application", {}).get("library_path", str(library))
        require(sys.executable == standalone["interpreter"] and sys.base_prefix == standalone["prefix"]
                and os.environ.get("LD_LIBRARY_PATH") == library_path and "PATH" not in os.environ
                and "PYTHONPATH" not in os.environ and sys.flags.no_site and sys.flags.isolated
                and all(Path(path).is_relative_to(library) and "site-packages" not in Path(path).parts
                        and "dist-packages" not in Path(path).parts for path in sys.path),
                "worker imported from outside the standalone prefix or inherited a search path")
        blocked["system_library_bypass"] = denied(
            lambda: Path(tests["system_library_bypass"]).read_bytes(), {errno.EACCES})
    if tests["role"] != "scoring":
        blocked["omitted_prompt"] = denied(lambda: Path(tests["prompt_inside_role"]).read_bytes(), {errno.ENOENT})
    else:
        w = Path(tests["read"]["sealed_weight"])
        blocked.update({
            "weight_write": denied(lambda: file_open(w, os.O_WRONLY), {errno.EACCES, errno.EPERM}),
            "weight_truncate": denied(lambda: os.truncate(w, 0), {errno.EPERM}),
            "weight_readonly_open_truncate": denied(lambda: file_open(w, os.O_RDONLY | os.O_TRUNC), {errno.EPERM}),
            "weight_chmod": denied(lambda: w.chmod(0o666), {errno.EPERM, errno.EACCES}),
            "weight_link_to_output": denied(lambda: os.link(w, output / "weight_alias"), {errno.EPERM, errno.EACCES, errno.EXDEV}),
            "weight_rename_to_output": denied(lambda: w.rename(output / "weight_moved"), {errno.EPERM, errno.EACCES, errno.EXDEV}),
            "weight_unlink": denied(w.unlink, {errno.EPERM, errno.EACCES}),
        })
    if tests["role"] == "fit_resume":
        allowed["resume_input"] = digest_bytes((output / "synthetic-fit.bin").read_bytes())
    check_descendant(tests["foreign"])
    target = output / tests["write_name"]
    with (output / "partial").open("xb") as stream:
        if run_application is None:
            stream.write(tests["payload"].encode())
            application = None
        else:
            application = run_application(tests, closure, output, stream)
        blocked["descriptor_truncate"] = denied(lambda: os.ftruncate(stream.fileno(), 0), {errno.EPERM})
    os.link(output / "partial", target)
    (output / "partial").unlink()
    record = {"role": tests["role"], "uid": list(os.getresuid()), "gid": list(os.getresgid()), "groups": os.getgroups(),
                      "allowed_sha256": allowed, "blocked_errno": blocked, "output_sha256": digest_bytes(target.read_bytes()),
                      "python": {"executable": sys.executable, "version": platform.python_version(), "sys_path": sys.path},
                      "controls": {**closure, "exec_and_fork_controls": True}}
    if application is not None:
        record["application"] = application
    print(json.dumps(record, sort_keys=True))


def check_uid_idle(uid):
    for entry in Path("/proc").iterdir():
        if entry.name.isdecimal():
            try:
                if str(uid) in proc_status(entry / "status")["Uid"].split():
                    raise RuntimeError(f"UID {uid} already owns a visible process")
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue


def check_reserved_identity(uid):
    for lookup in (pwd.getpwuid, grp.getgrgid):
        try:
            lookup(uid)
        except KeyError:
            continue
        raise RuntimeError(f"UID or GID {uid} already belongs to a system account")
    check_uid_idle(uid)


def make_file(path, payload, mode):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        os.fchmod(stream.fileno(), mode)
    return path


def file_identity(path):
    value = path.stat(follow_symlinks=False)
    return {"dev": value.st_dev, "inode": value.st_ino, "uid": value.st_uid, "gid": value.st_gid,
            "mode": f"{stat.S_IMODE(value.st_mode):04o}", "nlink": value.st_nlink,
            "sha256": digest_bytes(path.read_bytes()) if stat.S_ISREG(value.st_mode) else None}


def make_ro_directory(path):
    path.mkdir(mode=0o755)
    return path


def run_confined(command, inherited, timeout):
    """Use a fresh process group so an unsuccessful canary cannot leave children behind."""
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          pass_fds=(inherited,), start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            raise
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def run_case(root, program, custodian, interpreter, standalone, role, uid, gid, hidden, foreign, inherited,
             fit_output=None, sealed=None, *, application=None):
    sandbox = root / role
    sandbox.mkdir(mode=0o711)
    public = make_ro_directory(sandbox / "blind_inputs")
    inputs = {"blind": make_file(public / "public.txt", b"synthetic public input\n", 0o444),
              "code": make_file(public / "worker.py", program, 0o444)}
    launcher = Path(__file__).resolve()
    if application is not None:
        launcher = application["launcher"]
        for name, payload in application["helpers"].items():
            inputs[name] = make_file(public / name, payload, 0o444)
    read_roots = [public]
    if role == "scoring":
        prompts = make_ro_directory(sandbox / "outcome_prompts")
        inputs["released_prompt"] = make_file(prompts / "prompt.txt", b"synthetic released prompt\n", 0o444)
        read_roots.extend((prompts, sealed.parent))
        inputs["sealed_weight"] = sealed
    for directory in read_roots:
        directory.chmod(0o555)
    output = fit_output if role == "fit_resume" else sandbox / "output"
    if role != "fit_resume":
        output.mkdir(mode=0o700)
        os.chown(output, uid, gid)
    write_name = {"selection": "forecast.bin", "fitting": "synthetic-fit.bin", "fit_resume": "resumed.bin",
                  "scoring": "blind-score.bin"}[role]
    tests = {"role": role, "read": {name: str(path) for name, path in inputs.items()},
             "hidden_prompt": str(hidden / "prompt.txt"), "hidden_gold": str(hidden / "gold.txt"),
             "foreign": str(foreign), "prompt_inside_role": str(public / "prompt.txt"),
             "inherited": inherited, "write_name": write_name, "payload": f"synthetic result {role}\n"}
    if standalone is not None:
        system_libc = Path("/lib64/ld-linux-x86-64.so.2").resolve(strict=True).with_name("libc.so.6")
        require(system_libc.is_file() and not system_libc.is_relative_to(standalone["library"]),
                "could not locate the system library negative control")
        tests["system_library_bypass"] = str(system_libc)
    plan = {"uid": uid, "gid": gid, "interpreter": str(interpreter), "worker": str(inputs["code"]),
            "read": list(map(str, read_roots)), "output": str(output), "tests": tests, "standalone": standalone}
    if application is not None:
        plan["application"] = application["plan"]
    plan_path = make_file(root / f"{role}.json", json.dumps(plan).encode(), 0o400)
    before = {name: file_identity(path) for name, path in inputs.items()}
    require(all(entry["uid"] == 0 and entry["mode"] == "0444" and entry["nlink"] == 1 for entry in before.values()),
            "custodian projection is not root-owned and immutable")
    started = utc_now()
    completed = run_confined([str(custodian), "-I", "-B", "-S", str(launcher), "_enter", str(plan_path)],
                             inherited, 40 if application is None else 120)
    finished = utc_now()
    require(completed.returncode == 0, completed.stderr.decode(errors="replace"))
    evidence = json.loads(completed.stdout)
    require(evidence["allowed_sha256"].items() >= {name: row["sha256"] for name, row in before.items()}.items(),
            "allowed reads changed")
    require(evidence["uid"] == [uid] * 3 and evidence["gid"] == [gid] * 3 and evidence["groups"] == [],
            "worker used a different identity")
    require({name: file_identity(path) for name, path in inputs.items()} == before, "protected files changed")
    out = file_identity(output / write_name)
    require(out["uid"] == uid and out["sha256"] == evidence["output_sha256"], "output ownership or bytes mismatch")
    evidence["roots"] = {str(directory.relative_to(root)): file_identity(directory) for directory in (*read_roots, output)}
    evidence["read_files"] = before
    evidence["output"] = out
    evidence["started_at"] = started
    evidence["completed_at"] = finished
    return output, evidence


def run_sentinels(uid_start, parent, worker_python=None, *, application=None):
    require(os.geteuid() == 0, "start the CPU sentinel as the custodian")
    require(1024 <= uid_start <= 65531, "choose an unused range of three nonroot UIDs")
    custodian = Path(sys.executable).resolve()
    interpreter = custodian if worker_python is None else worker_python
    standalone = None if worker_python is None else inspect_standalone(interpreter)
    program = Path(__file__).read_bytes() if application is None else application["launcher"].read_bytes()
    uids = [uid_start + index for index in range(3)]
    for uid in uids:
        check_reserved_identity(uid)
    with tempfile.TemporaryDirectory(prefix="ouro-role-canary-", dir=parent) as directory:
        root = Path(directory)
        root.chmod(0o711)
        hidden = root / "custodian_private"
        hidden.mkdir(mode=0o700)
        make_file(hidden / "prompt.txt", b"synthetic protected prompt\n", 0o400)
        gold = make_file(hidden / "gold.txt", b"synthetic protected key\n", 0o400)
        foreign_root = make_ro_directory(root / "outside_landlock")
        foreign = make_file(foreign_root / "public_but_denied.txt", b"synthetic cross-role input\n", 0o444)
        secret = os.open(gold, os.O_RDONLY)
        try:
            inherited = fcntl.fcntl(secret, fcntl.F_DUPFD_CLOEXEC, 200)
        finally:
            os.close(secret)
        try:
            shared = (root, program, custodian, interpreter, standalone)
            _, selection = run_case(*shared, "selection", uids[0], uids[0], hidden, foreign, inherited, application=application)
            fit_output, fitting = run_case(*shared, "fitting", uids[1], uids[1], hidden, foreign, inherited, application=application)
            _, resumed = run_case(*shared, "fit_resume", uids[1], uids[1], hidden, foreign, inherited, fit_output=fit_output,
                                  application=application)
            check_uid_idle(uids[1])
            original = fit_output / "synthetic-fit.bin"
            starting_weight = file_identity(original)
            require(starting_weight["sha256"] == fitting["output_sha256"] == resumed["allowed_sha256"]["resume_input"],
                    "fitting or resume changed the synthetic input")
            final_fit = original if application is None else fit_output / "resumed.bin"
            final_weight = file_identity(final_fit)
            require(application is None or final_weight["sha256"] == resumed["output_sha256"],
                    "resumed final weight changed before copying")
            sealed_root = make_ro_directory(root / "sealed_fits")
            sealed = make_file(sealed_root / "checkpoint.bin", final_fit.read_bytes(), 0o444)
            sealed_root.chmod(0o555)
            sealed_weight = file_identity(sealed)
            require((sealed_weight["dev"], sealed_weight["inode"]) != (final_weight["dev"], final_weight["inode"])
                    and sealed_weight["nlink"] == 1 and sealed_weight["sha256"] == final_weight["sha256"],
                    "sealed copy is aliased or has different bytes")
            _, scoring = run_case(*shared, "scoring", uids[2], uids[2], hidden, foreign, inherited, sealed=sealed,
                                  application=application)
            require(file_identity(sealed) == sealed_weight and file_identity(original) == starting_weight and
                    file_identity(final_fit) == final_weight,
                    "scoring changed fitting artifacts")
        finally:
            os.close(inherited)
        if standalone is not None:
            require(inspect_standalone(interpreter) == standalone, "standalone worker runtime changed during the canary")
        record = {"type": "synthetic_cpu_role_canary", "kernel": platform.release(), "source_sha256": digest_bytes(program),
                "python": platform.python_version(), "custodian_python": str(custodian), "completed_at": utc_now(),
                "standalone_worker_runtime": standalone,
                "custodian_private_mode": file_identity(hidden)["mode"], "fitting_weight": starting_weight,
                "sealed_weight": sealed_weight, "roles": [selection, fitting, resumed, scoring]}
        if application is not None:
            record["resumed_weight"] = final_weight
        return record


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "_enter":
        confine(sys.argv[2])
        return
    if len(sys.argv) == 4 and sys.argv[1] == "_worker":
        worker(json.loads(sys.argv[2]), json.loads(sys.argv[3]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uid-start", required=True, type=int, help="First of three reserved nonroot numeric UIDs")
    parser.add_argument("--parent", type=Path, default=Path("/var/tmp"), help="Linux parent for an isolated temporary fixture")
    parser.add_argument("--worker-python", type=Path, help="Canonical absolute Python binary in a sealed standalone prefix")
    parser.add_argument("--receipt", type=Path, help="Write an immutable evidence file after every canary passes")
    args = parser.parse_args()
    result = run_sentinels(args.uid_start, args.parent, args.worker_python)
    record = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    if args.receipt is None:
        sys.stdout.buffer.write(record)
    else:
        make_file(args.receipt, record, 0o444)
        print(digest_bytes(record))


if __name__ == "__main__":
    main()
