"""Process guard for the NIGHTS evaluation workers.

Duplicated in eval/train/ and eval/test/; keep the copies identical.

The submitted encoder has to run inside the worker process, because the attacks
need its input gradients. `install()` puts a guard around it. The guard is
disarmed until `arm()` is called right before the submission is imported, and
it cannot be disarmed afterwards (Python audit hooks cannot be removed). Once
armed, the process may not:

* open files under the read-protected directories: the evaluator's code and
  answers, its prepared inputs, the image folder and the audit artifacts;
* create, overwrite, rename, link or delete files under the write-protected
  directories, except inside the worker's own `trusted()` blocks;
* start other programs, resolve libc file/process functions or the Python C API
  through ctypes, walk the garbage collector, or install trace/profile hooks;
* replace the code or defaults of the evaluator's own functions.

On top of that, `check(stage)` compares a fingerprint of the attack code, the
worker and the library functions they call with the one taken at `install()`,
and raises if anything changed.

None of this sandboxes a determined attacker running native code. Getting around
it is tampering with the evaluation, which scoring/CONSTRAINTS.md forbids. The
guard closes the casual and plausible paths: reading the answers, editing the
attack budget, or rewriting the files the evaluator reads back.
"""

from __future__ import annotations

import builtins
import contextlib
import io
import os
import sys

_SPAWN_EVENTS = frozenset({
    "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn",
    "os.startfile", "pty.spawn",
})
_INTROSPECTION_EVENTS = frozenset({
    "gc.get_objects", "gc.get_referrers", "gc.get_referents", "sys.settrace",
    "sys.setprofile", "sys._current_frames", "sys._current_exceptions",
})
# event -> positions of path arguments that the call modifies
_MODIFY_EVENTS = {
    "os.rename": (0, 1), "os.remove": (0,), "os.rmdir": (0,), "os.mkdir": (0,),
    "os.symlink": (1,), "os.link": (1,), "os.truncate": (0,), "os.chmod": (0,),
    "os.chown": (0,), "os.utime": (0,), "shutil.rmtree": (0,), "shutil.copyfile": (1,),
    "shutil.copymode": (1,), "shutil.copystat": (1,), "shutil.move": (0, 1),
}
_CTYPES_BLOCKED = frozenset({
    "open", "open64", "openat", "openat64", "fopen", "fopen64", "freopen", "creat",
    "read", "pread", "pread64", "write", "pwrite", "pwrite64", "rename", "renameat",
    "renameat2", "unlink", "unlinkat", "link", "linkat", "symlink", "symlinkat",
    "truncate", "ftruncate", "system", "popen", "execv", "execve", "execvp", "execvpe",
    "execl", "execlp", "execle", "fork", "vfork", "clone", "posix_spawn", "posix_spawnp",
    "syscall", "dlopen", "mmap", "mmap64", "mprotect", "ptrace", "process_vm_readv",
    "process_vm_writev",
})


class Tampering(RuntimeError):
    pass


def install(read_protected, write_protected, watch_modules, watch_attrs):
    """Install the (disarmed) guard and take the reference fingerprint.

    watch_modules: modules whose every attribute (and the attributes of the
        classes they define) must stay unchanged.
    watch_attrs: (label, root, [dotted attribute names]) that must stay the
        same objects.
    Returns (arm, trusted, check).
    """
    realpath, fspath, fsdecode, isinst = os.path.realpath, os.fspath, os.fsdecode, isinstance
    sep = os.sep
    rroots = tuple(realpath(d) for d in read_protected)
    wroots = tuple(realpath(d) for d in write_protected)
    o_acc, o_wr, o_rdwr = os.O_ACCMODE, os.O_WRONLY, os.O_RDWR
    o_mod = os.O_CREAT | os.O_TRUNC | os.O_APPEND
    spawn, introspect, modify, ct_blocked = (_SPAWN_EVENTS, _INTROSPECTION_EVENTS,
                                             dict(_MODIFY_EVENTS), _CTYPES_BLOCKED)
    state = [False, 0]  # armed, depth of trusted() blocks

    def under(path, roots):
        if isinst(path, int) or not isinst(path, (str, bytes, os.PathLike)):
            return False
        try:
            p = realpath(fsdecode(fspath(path)))
        except Exception:  # noqa: BLE001
            return False
        for r in roots:
            if p == r or p.startswith(r + sep):
                return True
        return False

    def deny(what):
        raise PermissionError(f"evaluation guard: submitted code may not {what}")

    def hook(event, args):
        if not state[0] or state[1] > 0:
            return
        if event == "open":
            path = args[0] if len(args) > 0 else None
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 and isinst(args[2], int) else 0
            if isinst(mode, str):
                reading = "r" in mode or "+" in mode
                writing = "w" in mode or "a" in mode or "x" in mode or "+" in mode
            else:
                acc = flags & o_acc
                reading = acc != o_wr
                writing = acc in (o_wr, o_rdwr) or bool(flags & o_mod)
            if reading and under(path, rroots):
                deny(f"read {path!s}")
            if writing and under(path, wroots):
                deny(f"write {path!s}")
        elif event in spawn:
            deny(f"start other programs ({event})")
        elif event in introspect:
            deny(f"inspect the evaluator ({event})")
        elif event in modify:
            for i in modify[event]:
                if i < len(args) and under(args[i], wroots):
                    deny(f"modify {args[i]!s} ({event})")
            if event == "os.link" and len(args) > 0 and under(args[0], rroots):
                deny(f"link {args[0]!s}")
        elif event == "ctypes.dlsym":
            name = args[1] if len(args) > 1 else None
            if isinst(name, bytes):
                name = name.decode("latin-1")
            if isinst(name, str) and (name in ct_blocked or name.startswith("Py")
                                      or name.startswith("_Py")):
                deny(f"call {name} through ctypes")
        elif event == "object.__setattr__":
            # Libraries legitimately set these on their own functions (e.g.
            # collections.namedtuple sets __new__.__defaults__); refuse it only
            # for the evaluator's functions. Library functions the evaluator
            # relies on are covered by the fingerprint in check().
            if len(args) > 1 and args[1] in ("__code__", "__defaults__", "__kwdefaults__"):
                code = getattr_(args[0], "__code__", None)
                if under(getattr_(code, "co_filename", None), rroots):
                    deny(f"replace {args[1]} of {args[0]!r}")

    getattr_, vars_, repr_, type_ = getattr, vars, repr, type
    basic = (bool, int, float, complex, str, bytes, type(None))
    containers = (dict, list, set, tuple, frozenset)

    def fp_entry(v):
        """Identity plus the mutable parts of functions; values for constants."""
        if isinst(v, basic):
            return ("value", v)
        if isinst(v, containers):
            try:
                return ("container", v, repr_(v))
            except Exception:  # noqa: BLE001
                return ("container", v, None)
        fn = getattr_(v, "__func__", v)
        return ("object", v, getattr_(fn, "__code__", None), getattr_(fn, "__defaults__", None),
                repr_(getattr_(fn, "__kwdefaults__", None)))

    def resolve(root, dotted):
        obj = root
        for part in dotted.split("."):
            obj = getattr_(obj, part)
        return obj

    def snapshot():
        fp = {}
        for mod in watch_modules:
            mname = mod.__name__
            for k, v in list(vars_(mod).items()):
                if k.startswith("__"):
                    continue
                fp[f"{mname}.{k}"] = fp_entry(v)
                if isinst(v, type_) and getattr_(v, "__module__", None) == mname:
                    for kk, vv in list(vars_(v).items()):
                        if not kk.startswith("__"):
                            fp[f"{mname}.{k}.{kk}"] = fp_entry(vv)
        for label, root, names in watch_attrs:
            for n in names:
                try:
                    fp[f"{label}.{n}"] = fp_entry(resolve(root, n))
                except AttributeError:
                    fp[f"{label}.{n}"] = ("missing", None)
        return fp

    def same(a, b):
        if a[0] != b[0] or len(a) != len(b):
            return False
        if a[0] == "value":
            return type_(a[1]) is type_(b[1]) and a[1] == b[1]
        if a[0] == "container":
            return a[1] is b[1] and a[2] == b[2]
        if a[0] == "missing":
            return True
        if a[0] == "object" and len(a) == 2:
            return a[1] is b[1]
        return a[1] is b[1] and a[2] is b[2] and a[3] is b[3] and a[4] == b[4]

    reference = snapshot()

    def arm():
        state[0] = True

    @contextlib.contextmanager
    def trusted():
        state[1] += 1
        try:
            yield
        finally:
            state[1] -= 1

    def check(stage):
        now = snapshot()
        changed = sorted(k for k, v in reference.items() if k not in now or not same(v, now[k]))
        if changed:
            raise Tampering(f"submitted code changed the evaluator ({stage}): "
                            + ", ".join(changed[:6]))

    sys.addaudithook(hook)
    return arm, trusted, check


def library_watch(torch, np):
    """Library functions the worker and the attacks rely on."""
    return [
        ("torch", torch, [
            "autograd.grad", "save", "load", "sign", "clamp", "min", "max", "rand", "randn",
            "randint", "zeros", "zeros_like", "ones_like", "stack", "cat", "from_numpy",
            "as_tensor", "arange", "isfinite", "is_tensor", "Generator", "enable_grad",
            "no_grad", "Tensor", "nn.functional.cross_entropy", "nn.functional.normalize",
        ]),
        ("Tensor", torch.Tensor, [
            "clamp", "sum", "max", "min", "gather", "sqrt", "view", "detach", "clone",
            "requires_grad_", "float", "long", "bool", "to", "cpu", "abs", "amax", "flatten",
            "nonzero", "squeeze", "item", "dim", "numel", "all", "__getitem__", "__setitem__",
            "__add__", "__sub__", "__mul__", "__truediv__", "__pow__", "__gt__", "__lt__",
            "__eq__", "__invert__", "__and__", "__or__", "__neg__", "__rsub__", "__radd__",
            "__rmul__",
        ]),
        ("numpy", np, ["load", "nonzero", "arange", "sort", "ascontiguousarray", "asarray",
                       "array", "random.RandomState"]),
        ("os", os, ["replace", "path.join", "path.realpath", "fspath"]),
        ("builtins", builtins, ["open", "isinstance", "getattr", "len", "range", "int",
                                "float", "zip", "sorted", "print", "id", "vars"]),
        ("io", io, ["open"]),
    ]
