"""Add-on packs (PKL): the .rblpack format, its checks, the pack
folder, and the isolated module loader.

This module is Qt-free on purpose (like geometry and
inspector_data): the format rules, the file operations, and the
import machinery are all testable headless, and the Qt side
(PackManager + PackAPI + the packs dialog) lives in pack_api.py
on top of this.

The format is DOSSIER.md §5.1 v1, and the manifest checks here
return the same plain-words messages as the Dev Suite's
validator (devsuite/packing/manifest.py) — the two ends of the
format agree word for word, so a pack the suite accepts is a
pack Reblend accepts, and a refusal reads the same in both.

Standing rules (§5.1): install and uninstall are file
operations only — no pack code ever runs at install time. A
pack is invisible when it is not installed. A malformed pack is
reported in plain words and never crashes the base. Packs get
no network and no files outside the project folder and their
own folder; the API in pack_api.py is the only way in.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

# -- the format contract (§5.1) ------------------------------------

REQUIRED_FIELDS = (
    "id",
    "name",
    "version",
    "reblend",
    "entry",
    "contributions",
)

OPTIONAL_TEXT_FIELDS = ("description", "author", "icon")

KNOWN_CONTRIBUTION_KINDS = (
    "wheel",
    "menu",
    "inspector",
    "brushes",
    "materials",
    "simulations",
)

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9.-]*$")
_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")

# The file in the packs folder that remembers which packs the
# user turned off. Everything not listed is on.
STATE_FILE_NAME = "pack-state.json"

# Tests and the Dev Suite harness point the loader at a scratch
# folder with this, so a test run never touches the real packs.
PACKS_DIR_ENV_VAR = "REBLEND_PACKS_DIR"


class PackError(Exception):
    """A pack problem stated in plain words. Raised for refused
    installs and undeclared registrations; the message is always
    fit to show the user as it is."""


# -- manifest checks (the suite validator's rules + words) ---------


def validate_manifest_data(data) -> tuple[bool, list[str]]:
    """Check an already-loaded manifest (a dict from JSON).

    Returns ``(ok, errors)``: ``ok`` is True only when every
    check passed, and ``errors`` is a list of plain-words
    messages, empty when ``ok``. Never raises. Cannot check that
    the entry file exists — use validate_manifest_file for that.
    """
    errors: list[str] = []

    if not isinstance(data, dict):
        return False, [
            "The manifest should hold one pack description, "
            "a set of named fields, not a list or a single value."
        ]

    for field in REQUIRED_FIELDS:
        if field not in data:
            errors.append(
                f"The manifest is missing the '{field}' field. "
                "Every pack needs one."
            )

    if "id" in data:
        errors.extend(_check_id(data["id"]))
    if "name" in data:
        errors.extend(_check_name(data["name"]))
    if "version" in data:
        errors.extend(_check_version(data["version"]))
    if "reblend" in data:
        errors.extend(_check_reblend(data["reblend"]))
    if "entry" in data:
        errors.extend(_check_entry(data["entry"]))
    if "contributions" in data:
        errors.extend(_check_contributions(data["contributions"]))
    for field in OPTIONAL_TEXT_FIELDS:
        if field in data:
            errors.extend(_check_optional_text(field, data[field]))
    if "permissions" in data:
        errors.extend(_check_permissions(data["permissions"]))

    return (not errors), errors


def validate_manifest_file(path) -> tuple[bool, list[str]]:
    """Load and check the manifest.json at ``path``.

    Same contract as validate_manifest_data, plus the entry
    file must sit beside the manifest — a pack pointing at a
    missing entry file is broken. Never raises.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return False, [
            "I could not find the manifest file. "
            "A pack needs a manifest.json file in its folder."
        ]
    except OSError:
        return False, [
            "I could not read the manifest file. "
            "Check the file is there and can be opened."
        ]
    except UnicodeDecodeError:
        return False, [
            "The manifest file is not readable text. "
            "It should be a plain text file in the usual UTF-8 form."
        ]

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return False, [
            "The manifest file has a mistake in it, so I could not read it. "
            f"Check near line {exc.lineno} for a missing comma, "
            "quote, or bracket."
        ]

    ok, errors = validate_manifest_data(data)
    if ok:
        entry = data.get("entry")
        if isinstance(entry, str) and entry.endswith(".py"):
            entry_path = Path(path).parent / entry
            if not entry_path.is_file():
                return False, [
                    f"The entry file '{entry}' is missing from the pack. "
                    "It should sit in the pack folder, next to manifest.json."
                ]
    return ok, errors


def _check_id(value) -> list[str]:
    if not isinstance(value, str) or not value:
        return ["The pack id should be written as text, like 'surprise'."]
    if not _ID_RE.match(value):
        return [
            f"The pack id '{value}' is not allowed. "
            "Use only lowercase letters, numbers, dashes and dots, "
            "and start with a letter or number."
        ]
    return []


def _check_name(value) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return ["The pack name should be written as text, like 'Surprise'."]
    return []


def _check_version(value) -> list[str]:
    if not isinstance(value, str) or not _VERSION_RE.match(value):
        return [
            f"The version '{value}' is not in the form 1.2.3. "
            "Use three numbers separated by dots."
        ]
    return []


def _check_reblend(value) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return [
            "The reblend field should say which Reblend versions "
            "the pack works with, written as text, like '>=0.2'."
        ]
    return []


def _check_entry(value) -> list[str]:
    if not isinstance(value, str) or not value:
        return ["The entry should be a Python file name, like addon.py."]
    if "/" in value or "\\" in value:
        return [
            f"The entry '{value}' should be a file name on its own, "
            "like addon.py, not a path into a folder."
        ]
    if not value.endswith(".py") or value == ".py":
        return [
            f"The entry '{value}' should be a Python file name, "
            "like addon.py."
        ]
    return []


def _check_contributions(value) -> list[str]:
    if not isinstance(value, dict):
        return [
            "The contributions field should list what the pack adds, "
            "grouped by kind."
        ]
    errors = []
    kinds = ", ".join(KNOWN_CONTRIBUTION_KINDS)
    for kind, items in value.items():
        if kind not in KNOWN_CONTRIBUTION_KINDS:
            errors.append(
                f"The contribution kind '{kind}' is not one I know. "
                f"Use one of: {kinds}."
            )
            continue
        if not isinstance(items, list):
            errors.append(
                f"The contributions for '{kind}' should be a list."
            )
            continue
        for item in items:
            if not isinstance(item, dict):
                errors.append(
                    f"Every contribution under '{kind}' "
                    "should be an object with named fields, "
                    "like a wheel button with a label and an action."
                )
                break
        if kind == "wheel":
            for item in items:
                if not isinstance(item, dict):
                    continue
                if (not isinstance(item.get("label"), str)
                        or not item["label"].strip()):
                    errors.append(
                        "Every wheel button needs a label, written as text."
                    )
                if (not isinstance(item.get("action"), str)
                        or not item["action"].strip()):
                    errors.append(
                        "Every wheel button needs an action, written as text, "
                        "saying what it runs."
                    )
    return errors


def _check_optional_text(field, value) -> list[str]:
    if not isinstance(value, str):
        return [
            f"The '{field}' field should be written as text."
        ]
    return []


def _check_permissions(value) -> list[str]:
    if not isinstance(value, dict):
        return [
            "The permissions field should list what the pack is allowed "
            "to do, as named fields."
        ]
    errors = []
    if "network" in value and value["network"] is not False:
        errors.append(
            "Packs cannot use the network. "
            "The network permission must be false."
        )
    if "files" in value and value["files"] != "project-only":
        errors.append(
            "The files permission can only be 'project-only'. "
            "A pack reads and writes inside the project and its own "
            "folder, and nowhere else."
        )
    return errors


# -- the reblend range (§5.1: the loader enforces the range) -------
#
# The full range grammar is a later item (§5.1 v0.3); what the
# loader understands today is the common shape: one or more
# comma-separated clauses of an optional operator (>=, <=, >,
# <, ==, !=) and a dotted number version, compared against the
# running version's numbers (the tag suffix, "-pkl" and its
# kin, is not part of the numbers). A range written some other
# way is a warning, not a refusal: the validator accepted the
# pack, so the loader loads it and says it could not check the
# range. A range the loader CAN read that leaves the running
# version out is a refusal, in plain words (§5.1 identity rule).

_CLAUSE_RE = re.compile(r"^(>=|<=|==|!=|>|<)?\s*(\d+(?:\.\d+)*)$")


def _version_numbers(text):
    """(0, 2) for "0.2-pkl" or "0.2.0"; None when the text does
    not start with dotted numbers."""
    match = re.match(r"^(\d+(?:\.\d+)*)", str(text).strip())
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def _padded(numbers, width):
    return tuple(numbers) + (0,) * max(0, width - len(numbers))


def requirement_status(requirement, running_version):
    """Where a pack's reblend range leaves the running version.

    Returns (status, message): status is "ok" (the range covers
    the running version, message None), "refused" (the range
    leaves it out; message says so in plain words), or "warning"
    (the range is written in a shape the loader does not read
    yet; message says the check was skipped). Never raises.
    """
    running = _version_numbers(running_version)
    if running is None:
        return "warning", None
    clauses = [part.strip() for part in str(requirement).split(",")]
    parsed = []
    for clause in clauses:
        if not clause:
            continue
        match = _CLAUSE_RE.match(clause)
        if match is None:
            return "warning", (
                f"I could not read the pack's Reblend range "
                f"('{requirement}'), so I did not check it. "
                "The pack was written for the versions it names "
                "in its manifest."
            )
        parsed.append((match.group(1) or "==",
                       _version_numbers(match.group(2))))
    if not parsed:
        return "warning", None
    for operator, wanted in parsed:
        width = max(len(running), len(wanted))
        have = _padded(running, width)
        need = _padded(wanted, width)
        holds = {
            ">=": have >= need,
            "<=": have <= need,
            ">": have > need,
            "<": have < need,
            "==": have == need,
            "!=": have != need,
        }[operator]
        if not holds:
            return "refused", (
                f"This pack needs Reblend {requirement}, and this "
                f"is Reblend {running_version}. It was not loaded."
            )
    return "ok", None


# -- where packs live -----------------------------------------------


def packs_dir() -> Path:
    """The packs folder: the app's data folder, with a "packs"
    subfolder. The environment override wins (tests and the Dev
    Suite harness use it); then Qt's app-data location when an
    application is running; then the plain XDG home, so headless
    callers still land in the same place."""
    override = os.environ.get(PACKS_DIR_ENV_VAR)
    if override:
        return Path(override)
    try:
        from PySide6 import QtCore
        base = QtCore.QStandardPaths.writableLocation(
            QtCore.QStandardPaths.AppDataLocation)
    except Exception:
        base = ""
    if base:
        return Path(base) / "packs"
    data_home = os.environ.get("XDG_DATA_HOME") or str(
        Path.home() / ".local" / "share")
    return Path(data_home) / "BrokeNBored" / "Reblend" / "packs"


# -- the pack folder: list, install, uninstall ----------------------


class PackStore:
    """The packs folder on disk. Listing reads manifests only —
    no pack code ever runs here. Installing extracts a .rblpack
    into a folder named by the pack id; uninstalling deletes.
    Both are pure file operations (§5.1)."""

    def __init__(self, root=None):
        self.root = Path(root) if root is not None else packs_dir()

    # -- listing ---------------------------------------------------

    def list_installed(self):
        """One record per installed pack, in folder order. A
        record is a plain dict: id, name, version, description,
        author, manifest (dict or None), errors (plain words,
        empty when the manifest is fine), source ("folder" or
        "file"), path (the folder, or the .rblpack file),
        disabled (the user's off switch). A pack whose manifest
        is broken is still listed, with its errors — the pack
        list is where the user reads what is wrong."""
        records = []
        seen = set()
        if not self.root.is_dir():
            return records
        disabled = self._disabled_ids()
        for child in sorted(self.root.iterdir(),
                            key=lambda p: p.name.lower()):
            if child.name == STATE_FILE_NAME or child.name.startswith("."):
                continue
            if child.is_dir():
                manifest_path = child / "manifest.json"
                if not manifest_path.is_file():
                    continue
                record = self._record_from_manifest_file(
                    manifest_path, "folder", child)
            elif child.suffix == ".rblpack":
                record = self._record_from_pack_file(child)
                if record is None:
                    continue
            else:
                continue
            pack_id = record["id"]
            if pack_id is not None:
                if pack_id in seen:
                    continue
                seen.add(pack_id)
            record["disabled"] = pack_id in disabled
            records.append(record)
        return records

    def _record_from_manifest_file(self, manifest_path, source, path):
        ok, errors = validate_manifest_file(manifest_path)
        data = None
        if ok:
            try:
                data = json.loads(
                    manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                ok, errors = False, [
                    "I could not read the manifest file. "
                    "Check the file is there and can be opened."
                ]
        return self._record(data, errors, source, path)

    def _record_from_pack_file(self, path):
        """A loose .rblpack file copied into the folder by hand
        (§5.1: doing it by hand works identically). The manifest
        is read out of the zip; nothing is extracted here."""
        try:
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
                if "manifest.json" not in names:
                    return self._record(None, [
                        "I could not find the manifest file. "
                        "A pack needs a manifest.json file in its folder."
                    ], "file", path)
                raw = archive.read("manifest.json")
        except (OSError, zipfile.BadZipFile):
            return self._record(None, [
                "That file is not a pack I can open. "
                "A pack is a .rblpack file, a zip with a "
                "manifest.json inside."
            ], "file", path)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return self._record(None, [
                "The manifest file has a mistake in it, "
                "so I could not read it."
            ], "file", path)
        ok, errors = validate_manifest_data(data)
        if ok:
            entry = data.get("entry")
            if isinstance(entry, str) and entry not in names:
                ok, errors = False, [
                    f"The entry file '{entry}' is missing from the pack. "
                    "It should sit in the pack folder, next to manifest.json."
                ]
        return self._record(data if ok else None, errors, "file", path)

    @staticmethod
    def _record(data, errors, source, path):
        data = data or {}
        return {
            "id": data.get("id") if isinstance(data.get("id"), str)
                  else None,
            "name": data.get("name") or "Unnamed pack",
            "version": data.get("version") or "",
            "description": data.get("description") or "",
            "author": data.get("author") or "",
            "manifest": data or None,
            "errors": list(errors),
            "source": source,
            "path": Path(path),
            "disabled": False,
        }

    def record_for(self, pack_id):
        for record in self.list_installed():
            if record["id"] == pack_id:
                return record
        return None

    # -- install / uninstall ----------------------------------------

    def install_pack(self, source):
        """Install a .rblpack file: check it, then extract it
        into a folder named by its id. Returns the installed
        record. Raises PackError (plain words) when the file is
        not a valid pack or the pack is already installed. No
        pack code runs — this is files only."""
        source = Path(source)
        record = self._record_from_pack_file(source)
        if record is None or record["errors"]:
            errors = record["errors"] if record else [
                "That file is not a pack I can open."]
            raise PackError(errors[0])
        pack_id = record["id"]
        target = self.root / pack_id
        if target.exists():
            raise PackError(
                f"'{record['name']}' is already installed. "
                "Remove it first if you want to install it again."
            )
        self.root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(
            prefix=".install-", dir=self.root))
        try:
            with zipfile.ZipFile(source) as archive:
                for member in archive.infolist():
                    self._extract_member(archive, member, staging)
            os.replace(staging, target)
        except PackError:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        except (OSError, zipfile.BadZipFile) as exc:
            shutil.rmtree(staging, ignore_errors=True)
            raise PackError(
                "I could not unpack that pack file. "
                "It may be damaged; try building it again."
            ) from exc
        return self.record_for(pack_id)

    @staticmethod
    def _extract_member(archive, member, staging):
        """One zip member into the staging folder, refusing any
        name that would land outside it (zip-slip)."""
        name = member.filename
        if not name or name.endswith("/"):
            return
        target = (staging / name).resolve()
        if not str(target).startswith(str(staging.resolve()) + os.sep):
            raise PackError(
                f"The pack file holds a file named '{name}' that "
                "would land outside the pack folder. "
                "It was not installed."
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)

    def uninstall_pack(self, pack_id):
        """Delete an installed pack: its folder, or its loose
        .rblpack file. Raises PackError when it is not there."""
        record = self.record_for(pack_id)
        if record is None:
            raise PackError(
                f"There is no pack with the id '{pack_id}' installed."
            )
        path = record["path"]
        if record["source"] == "folder":
            shutil.rmtree(path)
        else:
            path.unlink()
        self.set_disabled(pack_id, False)

    # -- the off switch ----------------------------------------------

    def _state_path(self):
        return self.root / STATE_FILE_NAME

    def _disabled_ids(self):
        try:
            data = json.loads(
                self._state_path().read_text(encoding="utf-8"))
            disabled = data.get("disabled", [])
            if isinstance(disabled, list):
                return {str(item) for item in disabled}
        except (OSError, ValueError, AttributeError):
            pass
        return set()

    def set_disabled(self, pack_id, disabled):
        ids = self._disabled_ids()
        if disabled:
            ids.add(pack_id)
        else:
            ids.discard(pack_id)
        self.root.mkdir(parents=True, exist_ok=True)
        self._state_path().write_text(
            json.dumps({"disabled": sorted(ids)}, indent=2) + "\n",
            encoding="utf-8")

    # -- reading a pack's own words -----------------------------------

    def read_readme(self, record):
        """The pack's README.md text, or "" when it has none.
        Read for display in the pack list; never executed."""
        try:
            if record["source"] == "folder":
                readme = record["path"] / "README.md"
                if readme.is_file():
                    return readme.read_text(
                        encoding="utf-8", errors="replace")
            else:
                with zipfile.ZipFile(record["path"]) as archive:
                    if "README.md" in archive.namelist():
                        return archive.read("README.md").decode(
                            "utf-8", errors="replace")
        except (OSError, zipfile.BadZipFile):
            pass
        return ""


# -- loading a pack's code, in isolation -----------------------------


class PackLoadError(Exception):
    """A pack's code could not be loaded, in plain words."""


class _ImportSession:
    """One pack's import world, open for the length of a load or
    a callback (§5.1 imports rule).

    While the session is open, the pack's code/ folder is at the
    front of sys.path (flat imports: `import pick` finds the
    pack's own pick.py) and the pack's already-loaded modules
    are in sys.modules under their flat names. When it closes,
    both are taken back out: modules loaded from the pack's
    folder move into the pack's private stash, and anything the
    session displaced is restored. Two packs can both ship a
    `pick` module because only one pack's world is ever open at
    a time, and nothing of either is left on the shared path.
    """

    def __init__(self, pack_dir, stash):
        self._pack_dir = Path(pack_dir)
        self._code_dir = self._pack_dir / "code"
        self.stash = stash
        self._before = None
        self._displaced = {}

    def __enter__(self):
        self._before = set(sys.modules)
        for name, module in self.stash.items():
            if name in sys.modules:
                self._displaced[name] = sys.modules[name]
            sys.modules[name] = module
        if self._code_dir.is_dir():
            sys.path.insert(0, str(self._code_dir))
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        if self._code_dir.is_dir():
            try:
                sys.path.remove(str(self._code_dir))
            except ValueError:
                pass
        pack_root = str(self._pack_dir) + os.sep
        for name in list(sys.modules):
            if name in self._before or name in self.stash:
                continue
            module = sys.modules[name]
            file = getattr(module, "__file__", None)
            if file and str(file).startswith(pack_root):
                self.stash[name] = module
                del sys.modules[name]
        for name in list(self.stash):
            if name in self._displaced:
                sys.modules[name] = self._displaced[name]
            else:
                sys.modules.pop(name, None)
        self._displaced = {}
        return False


class LoadedPackModule:
    """A loaded pack entry point: the module object plus the
    private module stash its flat imports resolved into."""

    def __init__(self, pack_dir, module, stash, temp_dir=None):
        self.pack_dir = Path(pack_dir)
        self.module = module
        self.stash = stash
        self._temp_dir = temp_dir

    def session(self):
        """An import session for calling into this pack (its
        register/unregister, and any later callback)."""
        return _ImportSession(self.pack_dir, self.stash)

    def cleanup(self):
        """Drop the temporary extraction of a loose .rblpack
        file, if that is what this load came from."""
        if self._temp_dir is not None:
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None


_load_counter = [0]


def load_pack_module(record):
    """Load a pack's entry module, in isolation.

    ``record`` is a PackStore record. Folder packs load in
    place; a loose .rblpack file is extracted to a temporary
    folder first (files only — the entry runs when register()
    is called by the manager, never here). Returns a
    LoadedPackModule. Raises PackLoadError in plain words when
    the entry cannot be read or run at import time.
    """
    temp_dir = None
    if record["source"] == "file":
        temp_dir = tempfile.mkdtemp(prefix="reblend-pack-")
        try:
            with zipfile.ZipFile(record["path"]) as archive:
                for member in archive.infolist():
                    PackStore._extract_member(
                        archive, member, Path(temp_dir))
        except (OSError, zipfile.BadZipFile, PackError) as exc:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise PackLoadError(
                "I could not unpack that pack file. "
                "It may be damaged; try building it again."
            ) from exc
        pack_dir = Path(temp_dir)
    else:
        pack_dir = Path(record["path"])
    manifest = record["manifest"] or {}
    entry_name = manifest.get("entry", "addon.py")
    entry_path = pack_dir / entry_name
    if not entry_path.is_file():
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise PackLoadError(
            f"The entry file '{entry_name}' is missing from the pack. "
            "It should sit in the pack folder, next to manifest.json."
        )
    _load_counter[0] += 1
    unique_name = "_reblend_pack_%s_%d" % (
        re.sub(r"[^a-z0-9]+", "_", str(record.get("id") or "pack")),
        _load_counter[0])
    stash: dict = {}
    session = _ImportSession(pack_dir, stash)
    try:
        with session:
            spec = importlib.util.spec_from_file_location(
                unique_name, entry_path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[unique_name] = module
            stash[unique_name] = module
            spec.loader.exec_module(module)
    except Exception as exc:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise PackLoadError(
            f"The pack's entry file could not be read as code: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    return LoadedPackModule(pack_dir, module, stash, temp_dir)
