"""The pack API and loader (PKL): what register(api) gets, and
the manager that loads, runs, and unloads packs in the window.

The format and the file operations live in packs.py (Qt-free);
this module is the Qt side. The API object is a pack's only way
into Reblend (§5.2): it is deliberately narrow, every addition
is checked against what the pack declared in its manifest
(§5.1: an undeclared addition is a bug the loader reports, in
plain words, as a failed load), and every scene change a pack
makes through it is an ordinary edit — a dispatched pack action
runs inside the window's live-edit gesture, so the whole action
lands as ONE undo step when it changed anything, and no step
when it changed nothing, exactly like a drag.

Standing rules (§5.1): the base never depends on a pack — the
manager is inert with zero packs installed. A pack whose code
raises, at load or later, is reported in plain words on the
status line and in the pack list, and never takes the window
down. Unloading leaves no trace: the manager tracks everything
a pack registered (buttons, slices, menu items, sections,
brushes, simulations, overlays, styles, families) and removes
it all itself, whether or not the pack's unregister() tidied
up. Scene changes made through the API stay — they went
through undo like user edits.
"""
from __future__ import annotations

import re
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from . import packs as packs_mod
from . import textures as textures_mod
from .inspector_data import FIELD_HELP, PARAM_UI
from .packs import PackError, PackLoadError
from .scene import default_material, find_object, new_object
from .wheel import WHEEL_PAGES, WheelSlice

_WHEEL_PAGE_KEYS = tuple(key for key, _label, _help in WHEEL_PAGES)


def _plain(exc):
    """An exception as a plain-words tail: 'ValueError: message'."""
    return f"{type(exc).__name__}: {exc}"


def _delete_widget(widget):
    """Remove a widget for real. deleteLater does not fire under
    processEvents pumping in this PySide6 build (standing
    lesson), so pack teardown deletes through shiboken when it
    is available and falls back to deleteLater in the real app,
    where the event loop does run."""
    if widget is None:
        return
    try:
        widget.setParent(None)
        widget.hide()
    except RuntimeError:
        return  # already deleted by the pack's own unregister
    try:
        import shiboken6
        shiboken6.delete(widget)
    except Exception:
        widget.deleteLater()


class _LoadedPack:
    """One loaded pack and everything it registered, so unload
    can remove all of it even when the pack's own unregister()
    is sloppy or raises."""

    def __init__(self, record, loaded_module):
        self.record = record
        self.id = record["id"]
        self.name = record["name"]
        self.module = loaded_module
        self.api = None
        self.wheel_buttons = {}    # label -> QPushButton
        self.wheel_slices = {}     # action -> (page, label, callback)
        self.menu_actions = {}     # label -> QAction
        self.sections = {}         # label -> CollapsibleSection
        self.brushes = {}          # name -> dict
        self.simulations = {}      # name -> callable(frame)
        self.overlays = {}         # name -> viewport callback wrapper
        self.styles = []           # textures.STYLES keys added
        self.families = []         # family keys added
        self.help_keys = []        # FIELD_HELP keys added
        self.errors = []           # plain words, latest last
        self.warnings = []         # plain words (range not checked)
        self.failed_overlays = set()


class PackManager:
    """Owns the packs for one window: the store, the loaded
    set, dispatch, and teardown. Created with the window; inert
    until a pack is installed and loaded."""

    def __init__(self, window, store=None):
        self.window = window
        self.store = store if store is not None else packs_mod.PackStore()
        self.loaded = {}           # pack id -> _LoadedPack
        self.load_errors = {}      # pack id -> plain-words error
        self.brushes = {}          # pack id -> {name: brush dict}
        self.families = {}         # family key -> display name
        self._dialog = None

    # -- queries -----------------------------------------------------

    def installed(self):
        return self.store.list_installed()

    def is_loaded(self, pack_id):
        return pack_id in self.loaded

    def family_display(self, family_key):
        return self.families.get(family_key)

    def extra_style_entries(self):
        """Style-page entries for pack styles whose family is a
        pack family: the window's own loop only walks the base
        families, so these ride along behind them."""
        entries = []
        for pack in self.loaded.values():
            for key in pack.styles:
                entry = textures_mod.STYLES.get(key)
                if entry is not None \
                        and entry["family"] in self.families:
                    entries.append((key, entry["display"],
                                    entry["base_color"]))
        return entries

    # -- loading -------------------------------------------------------

    def load_enabled_packs(self):
        """Launch loading: every installed pack the user has not
        turned off gets a chance to load. A failure is recorded
        per pack and never stops the others or the app (§5.1)."""
        for record in self.installed():
            if record["disabled"] or record["id"] is None:
                if record["errors"] and record["id"] is not None:
                    self.load_errors[record["id"]] = record["errors"][0]
                continue
            self.load_pack(record)

    def install_and_load(self, source):
        """Install a .rblpack file and load it. Returns the
        record. Raises PackError when the install is refused;
        a pack that installs but fails to load comes back with
        its error in load_errors instead."""
        record = self.store.install_pack(source)
        self.load_pack(record)
        return record

    def load_pack(self, record):
        """Load one installed pack: checks, module, register().
        Returns True when the pack is live. Every failure path
        records a plain-words error and returns False; nothing
        here raises."""
        pack_id = record["id"]
        if pack_id in self.loaded:
            return True
        if record["errors"]:
            self.load_errors[pack_id] = record["errors"][0]
            return False
        manifest = record["manifest"] or {}
        from . import __version__
        status, message = packs_mod.requirement_status(
            manifest.get("reblend", ""), __version__)
        if status == "refused":
            self.load_errors[pack_id] = message
            return False
        try:
            module = packs_mod.load_pack_module(record)
        except PackLoadError as exc:
            self.load_errors[pack_id] = str(exc)
            return False
        pack = _LoadedPack(record, module)
        if status == "warning" and message:
            pack.warnings.append(message)
        pack.api = PackAPI(self, pack)
        register = getattr(module.module, "register", None)
        if not callable(register):
            self.load_errors[pack_id] = (
                "The pack's entry file has no register(api) step, "
                "so there is nothing to start it with. It was not "
                "loaded."
            )
            module.cleanup()
            return False
        try:
            with module.session():
                register(pack.api)
        except Exception as exc:
            self._teardown(pack, call_unregister=False)
            module.cleanup()
            self.load_errors[pack_id] = (
                f"'{pack.name}' could not start: {_plain(exc)}"
            )
            return False
        self.loaded[pack_id] = pack
        self.load_errors.pop(pack_id, None)
        self._attach_wheel_buttons(pack)
        return True

    def unload_pack(self, pack_id):
        """Unload one pack and remove everything it added.
        Returns True when it was loaded. The pack's own
        unregister() runs first; the manager's teardown runs
        regardless, so a sloppy or raising unregister() cannot
        leave anything behind."""
        pack = self.loaded.pop(pack_id, None)
        if pack is None:
            return False
        unregister = getattr(pack.module.module, "unregister", None)
        if callable(unregister):
            try:
                with pack.module.session():
                    unregister(pack.api)
            except Exception as exc:
                pack.errors.append(
                    f"Its stop step hit a problem: {_plain(exc)}")
        self._teardown(pack, call_unregister=True)
        pack.module.cleanup()
        return True

    def unload_all(self):
        for pack_id in list(self.loaded):
            self.unload_pack(pack_id)

    def uninstall_pack(self, pack_id):
        """Unload, then delete the files. Raises PackError when
        the pack is not installed."""
        self.unload_pack(pack_id)
        self.store.uninstall_pack(pack_id)
        self.load_errors.pop(pack_id, None)

    def set_enabled(self, pack_id, enabled):
        """The user's on/off switch: off unloads and remembers;
        on forgets the off state and loads."""
        self.store.set_disabled(pack_id, not enabled)
        if enabled:
            record = self.store.record_for(pack_id)
            if record is not None:
                self.load_pack(record)
        else:
            self.unload_pack(pack_id)

    # -- teardown ------------------------------------------------------

    def _teardown(self, pack, call_unregister):
        """Remove everything a pack registered. call_unregister
        is True when unregister() already ran (normal unload);
        the removals are idempotent, so entries the pack removed
        itself are simply not found."""
        window = self.window
        for button in pack.wheel_buttons.values():
            _delete_widget(button)
        pack.wheel_buttons.clear()
        for action in pack.menu_actions.values():
            if window._packs_menu is not None:
                window._packs_menu.removeAction(action)
            action.deleteLater()
        pack.menu_actions.clear()
        for section in pack.sections.values():
            window._remove_pack_section(section)
        pack.sections.clear()
        viewport = window._viewport
        for wrapper in pack.overlays.values():
            viewport.remove_overlay_callback(wrapper)
        pack.overlays.clear()
        for key in pack.styles:
            textures_mod.STYLES.pop(key, None)
            textures_mod._PATTERNS.pop(key, None)
            PARAM_UI.pop(key, None)
        pack.styles.clear()
        for key in pack.families:
            self.families.pop(key, None)
        pack.families.clear()
        for key in pack.help_keys:
            FIELD_HELP.pop(key, None)
        pack.help_keys.clear()
        self.brushes.pop(pack.id, None)
        pack.brushes.clear()
        pack.simulations.clear()
        pack.wheel_slices.clear()
        if window._wheel is not None:
            window._sync_wheel()
        window._refresh_inspector()

    # -- wheel ----------------------------------------------------------

    def _attach_wheel_buttons(self, pack):
        wheel = self.window._wheel
        if wheel is None:
            return
        for button in pack.wheel_buttons.values():
            if button.parent() is None:
                wheel.add_bottom_button(button)

    def attach_wheel(self, wheel):
        """The window opened the wheel: any loaded pack's
        bottom-row buttons join it now."""
        for pack in self.loaded.values():
            self._attach_wheel_buttons(pack)

    def extend_wheel_model(self, model):
        """Append each loaded pack's declared wheel slices to
        their pages in the window's freshly built model."""
        for pack in self.loaded.values():
            for action, (page, label, _cb) in pack.wheel_slices.items():
                slices, _note = model.get(page, ([], None))
                help_key = f"pack_{pack.id}_{action}"
                slices.append(WheelSlice(
                    f"pack:{pack.id}:{action}", label, kind="action",
                    enabled=True, help_key=help_key,
                    payload={"pack_action": (pack.id, action)}))
                model[page] = (slices, _note)

    def run_pack_slice(self, pack_id, action):
        pack = self.loaded.get(pack_id)
        if pack is None or action not in pack.wheel_slices:
            return
        _page, _label, callback = pack.wheel_slices[action]
        self.run_pack_action(pack, callback)

    # -- dispatch ---------------------------------------------------------

    def run_pack_action(self, pack, callback, *args):
        """Run one pack callback as one user action: the
        window's live-edit gesture wraps it, so every scene
        change the callback makes lands as a single undo step
        (and a callback that changes nothing pushes none). A
        raise is reported in plain words, never propagated."""
        window = self.window
        window._arm_live_edit()
        try:
            with pack.module.session():
                return callback(*args)
        except Exception as exc:
            self.report_error(pack, _plain(exc))
            return None
        finally:
            window._commit_live_edit()
            window._refresh_inspector()
            if window._wheel is not None:
                window._sync_wheel()

    def report_error(self, pack, message):
        """A pack problem, shown: on the status line now, and
        kept on the pack's record for the pack list."""
        pack.errors.append(message)
        self.window.statusBar().showMessage(
            f"{pack.name}: {message}")

    # -- per-frame work -----------------------------------------------------

    def step_simulations(self, frame):
        """Playback advanced a frame: each loaded pack's step
        functions get it. A simulation that raises is reported
        once and removed, so a broken sim cannot spam the status
        line or stall playback."""
        for pack in list(self.loaded.values()):
            for name, step in list(pack.simulations.items()):
                try:
                    with pack.module.session():
                        step(frame)
                except Exception as exc:
                    pack.simulations.pop(name, None)
                    self.report_error(
                        pack,
                        f"the '{name}' simulation stopped: "
                        f"{_plain(exc)}")

    # -- the dialog -----------------------------------------------------------

    def open_dialog(self):
        if self._dialog is None:
            self._dialog = PacksDialog(self, self.window)
        self._dialog.refresh()
        self._dialog.show()
        self._dialog.raise_()
        self._dialog.activateWindow()


class PackAPI:
    """The object register(api) receives: one attribute per
    §5.2 area. The areas check the pack's manifest declarations
    as they go — an undeclared addition raises PackError, which
    the loader turns into a plain-words failed load."""

    def __init__(self, manager, pack):
        self._manager = manager
        self._pack = pack
        self.scene = _SceneAPI(manager, pack)
        self.materials = _MaterialsAPI(manager, pack)
        self.wheel = _WheelAPI(manager, pack)
        self.menus = _MenusAPI(manager, pack)
        self.panels = _PanelsAPI(manager, pack)
        self.brushes = _BrushesAPI(manager, pack)
        self.simulations = _SimulationsAPI(manager, pack)
        self.viewport = _ViewportAPI(manager, pack)
        self.files = _FilesAPI(manager, pack)
        self.ui = _UIAPI(manager, pack)

    @property
    def pack_id(self):
        return self._pack.id

    @property
    def pack_name(self):
        return self._pack.name

    def _declared(self, kind):
        manifest = self._pack.record["manifest"] or {}
        contributions = manifest.get("contributions") or {}
        items = contributions.get(kind) or []
        return items if isinstance(items, list) else []

    def _require_kind(self, kind, what):
        if not self._declared(kind):
            raise PackError(
                f"The pack did not declare any {kind} in its "
                f"manifest, so it cannot add {what}. "
                "Declare it under contributions and rebuild the pack."
            )


class _Area:
    def __init__(self, manager, pack):
        self._manager = manager
        self._pack = pack
        self._window = manager.window

    @property
    def _api(self):
        return self._pack.api


class _SceneAPI(_Area):
    """Scene (§5.2): read and find freely; changes land in the
    scene like user edits — dispatched actions wrap them in one
    undo step (see PackManager.run_pack_action)."""

    def objects(self):
        """Every object in the scene, as a list of the scene's
        own dicts (read them; change them through this API so
        the change is a proper edit)."""
        return list(self._window.scene["objects"])

    def find(self, object_id):
        """The object with this id, or None."""
        return find_object(self._window.scene, object_id)

    def selected_id(self):
        """The selected object's id, or None."""
        return self._window.selected_id

    def add_object(self, shape, name=None, position=None,
                   material=None):
        """Add a primitive object (box, sphere, cylinder, cone,
        torus, plane). Returns the new object's id."""
        obj = new_object(shape, name=name, position=position,
                         material=material)
        self._window.scene["objects"].append(obj)
        self._window._refresh_counts()
        self._window._viewport.refresh()
        return obj["id"]

    def set_transform(self, object_id, position=None, rotation=None,
                      scale=None):
        obj = self._must_find(object_id)
        if position is not None:
            obj["position"] = [float(v) for v in position]
        if rotation is not None:
            obj["rotation"] = [float(v) for v in rotation]
        if scale is not None:
            obj["scale"] = [float(v) for v in scale]
        self._window._viewport.update()

    def set_visible(self, object_id, visible):
        obj = self._must_find(object_id)
        obj["visible"] = bool(visible)
        self._window._viewport.update()

    def is_visible(self, object_id):
        obj = self._must_find(object_id)
        return bool(obj.get("visible", True))

    def set_material(self, object_id, material):
        """Replace an object's material (a dict like the scene
        format's; missing values take the defaults)."""
        obj = self._must_find(object_id)
        obj["material"] = default_material(material)
        self._window._refresh_inspector()
        self._window._viewport.update()

    def material_of(self, object_id):
        """A copy of an object's material dict."""
        obj = self._must_find(object_id)
        return dict(obj.get("material", {}))

    def _must_find(self, object_id):
        obj = find_object(self._window.scene, object_id)
        if obj is None:
            raise PackError(
                f"There is no object with the id '{object_id}'.")
        return obj


class _MaterialsAPI(_Area):
    """Materials (§5.2): apply by style and layout, read and
    set knob values, and register families and styles. A
    registered style joins the same registry the built-in
    styles live in, so the wheel, the breadcrumb, and the
    renderer treat it as a style — and unload takes it back
    out, so a scene saved with a pack style renders as a plain
    color once the pack is gone (the base never depends on a
    pack)."""

    def selected_material(self):
        """(object id, material copy) for the selection, or
        None with no selection."""
        window = self._window
        if not window.selected_id:
            return None
        obj = find_object(window.scene, window.selected_id)
        if obj is None:
            return None
        return obj["id"], dict(obj.get("material", {}))

    def apply_style(self, object_id, style, layout=None):
        """Apply a style (and optionally a layout) to an
        object, the way picking it on the wheel does: the
        style's look comes with it, and its knobs, layout
        sizes, and wear start from the style's defaults."""
        window = self._window
        obj = self._api.scene._must_find(object_id)
        if style != "none" and style not in textures_mod.STYLES:
            raise PackError(f"There is no style called '{style}'.")
        mat = obj.setdefault("material", {})
        mat["style"] = style
        mat["texture"] = style
        mat["params"] = {}
        mat["layout"] = layout if layout is not None \
            else textures_mod.default_layout(style)
        mat["layout_size"] = {}
        mat["wear"] = {}
        look = textures_mod.style_look(style)
        if look is not None:
            mat["base_color"] = look["base_color"]
            mat["roughness"] = look["roughness"]
            mat["metalness"] = look["metalness"]
        window._refresh_inspector()
        window._viewport.update()

    def get_knob(self, object_id, param):
        """A style knob's current value for an object (its
        stored override, or the style's default)."""
        obj = self._api.scene._must_find(object_id)
        mat = obj.get("material", {})
        merged = textures_mod.merged_params(
            mat.get("style", "none"), mat.get("params"))
        if param not in merged:
            raise PackError(
                f"The style has no knob called '{param}'.")
        return merged[param]

    def set_knob(self, object_id, param, value):
        """Set a style knob. A value equal to the style's
        default stores nothing, like the wheel's knobs."""
        window = self._window
        obj = self._api.scene._must_find(object_id)
        mat = obj.setdefault("material", {})
        style = mat.get("style", "none")
        defaults = textures_mod.style_params(style)
        if param not in defaults:
            raise PackError(
                f"The style has no knob called '{param}'.")
        params = dict(mat.get("params") or {})
        if float(value) == float(defaults[param]):
            params.pop(param, None)
        else:
            params[param] = float(value)
        mat["params"] = params
        window._param_rebake_timer.start()
        window._viewport.update()

    def register_family(self, key, display):
        """Register a material family (a group on the wheel's
        Style page). The key is lowercase letters, numbers, and
        underscores; the display is the plain-words name."""
        self._api._require_kind("materials", "a material family")
        if not isinstance(key, str) \
                or not re.match(r"^[a-z0-9][a-z0-9_]*$", key):
            raise PackError(
                f"The family key '{key}' is not allowed. Use "
                "lowercase letters, numbers, and underscores, "
                "starting with a letter or number.")
        known = {k for k, _d in textures_mod.FAMILIES} \
            | set(self._manager.families)
        if key in known:
            raise PackError(
                f"There is already a material family called '{key}'.")
        self._manager.families[key] = str(display)
        self._pack.families.append(key)

    def register_style(self, key, display=None, family=None,
                       base_color="#b0b0b0", roughness=0.6,
                       metalness=0.0, params=None, pattern=None,
                       knobs=None, layouts=("solid",), wear=()):
        """Register a material style. ``params`` maps knob names
        to their default values; ``pattern`` is an optional
        callable (u, v, params) returning a brightness factor
        near 1.0 — without one the style is its flat look.
        ``knobs`` optionally describes the Detail-page knobs as
        dicts with param, label, low, high, step; without it,
        one knob per param is made with a range around the
        default. The style's family must exist (a base family
        or one this pack registered first)."""
        self._api._require_kind("materials", "a material style")
        if not isinstance(key, str) \
                or not re.match(r"^[a-z0-9][a-z0-9_]*$", key):
            raise PackError(
                f"The style key '{key}' is not allowed. Use "
                "lowercase letters, numbers, and underscores, "
                "starting with a letter or number.")
        if key in textures_mod.STYLES:
            raise PackError(
                f"There is already a style called '{key}'.")
        family_keys = {k for k, _d in textures_mod.FAMILIES} \
            | set(self._manager.families)
        if family is None:
            family = self._pack.families[0] if self._pack.families \
                else "wood"
        if family not in family_keys:
            raise PackError(
                f"There is no material family called '{family}'. "
                "Register the family first, or use one Reblend "
                "already has.")
        params = dict(params or {})
        for name, value in params.items():
            if not isinstance(value, (int, float)) \
                    or isinstance(value, bool):
                raise PackError(
                    f"The knob '{name}' needs a number for its "
                    "default value.")
        textures_mod.STYLES[key] = {
            "family": family,
            "display": str(display or key),
            "base_color": str(base_color),
            "roughness": float(roughness),
            "metalness": float(metalness),
            "params": {name: float(value)
                       for name, value in params.items()},
            "layouts": tuple(layouts),
            "wear": tuple(wear),
        }
        if pattern is None:
            textures_mod._PATTERNS[key] = \
                lambda _u, _v, _p: 1.0
        else:
            textures_mod._PATTERNS[key] = pattern
        PARAM_UI[key] = self._knob_rows(key, params, knobs)
        self._pack.styles.append(key)

    def _knob_rows(self, style_key, params, knobs):
        rows = []
        specs = {}
        for spec in knobs or ():
            if isinstance(spec, dict) and "param" in spec:
                specs[spec["param"]] = spec
        for name, default in params.items():
            spec = specs.get(name, {})
            label = str(spec.get("label")
                        or name.replace("_", " ").capitalize())
            low = float(spec.get("low", 0.0))
            high = float(spec.get(
                "high", max(1.0, float(default) * 2.0)))
            step = float(spec.get(
                "step", max(0.01, (high - low) / 20.0)))
            help_key = f"pack_{self._pack.id}_{style_key}_{name}"
            FIELD_HELP[help_key] = (
                f"The {label.lower()} of this style, from the "
                f"{self._pack.name} pack.")
            self._pack.help_keys.append(help_key)
            rows.append({
                "param": name, "label": label, "kind": "value",
                "low": low, "high": high, "step": step,
                "decimals": 2, "help": help_key, "simple": True,
            })
        return tuple(rows)


class _WheelAPI(_Area):
    """Wheel (§5.2): bottom-row buttons and extra slices, only
    as declared. (Adding a whole new page is not in the v1 API:
    the wheel's ten pages are the app's own, and a pack page
    key would have no home in the window's model.)"""

    def add_bottom_button(self, label, callback):
        """Add a button to the wheel's bottom row — the
        Surprise slot. The manifest must declare a wheel entry
        with slot "bottom-row" and this label."""
        declared = [item for item in self._api._declared("wheel")
                    if item.get("slot") == "bottom-row"
                    and item.get("label") == label]
        if not declared:
            raise PackError(
                f"The pack did not declare a wheel button "
                f"labelled '{label}' in its manifest, so it "
                "cannot add one. Declare it under contributions "
                "and rebuild the pack.")
        if label in self._pack.wheel_buttons:
            raise PackError(
                f"The pack already added its '{label}' button.")
        button = QtWidgets.QPushButton(label)
        button.setToolTip(f"From the {self._pack.name} pack")
        pack = self._pack
        button.clicked.connect(
            lambda _checked=False: self._manager.run_pack_action(
                pack, callback))
        self._pack.wheel_buttons[label] = button
        wheel = self._window._wheel
        if wheel is not None:
            wheel.add_bottom_button(button)

    def add_slice(self, page, label, action, callback):
        """Add a slice to one of the wheel's existing pages.
        The manifest must declare a wheel entry with this
        action."""
        declared = [item for item in self._api._declared("wheel")
                    if item.get("action") == action
                    and item.get("slot") != "bottom-row"]
        if not declared:
            raise PackError(
                f"The pack did not declare a wheel entry with "
                f"the action '{action}' in its manifest, so it "
                "cannot add one. Declare it under contributions "
                "and rebuild the pack.")
        if page not in _WHEEL_PAGE_KEYS:
            raise PackError(
                f"There is no wheel page called '{page}'. "
                f"Use one of: {', '.join(_WHEEL_PAGE_KEYS)}.")
        if action in self._pack.wheel_slices:
            raise PackError(
                f"The pack already added its '{action}' slice.")
        help_key = f"pack_{self._pack.id}_{action}"
        FIELD_HELP[help_key] = f"From the {self._pack.name} pack."
        self._pack.help_keys.append(help_key)
        self._pack.wheel_slices[action] = (page, label, callback)


class _MenusAPI(_Area):
    """Menus (§5.2): items land in the window's Packs menu —
    a pack adds to the app, it never replaces the app's own
    menus (§5.2 cannot-list)."""

    def add_item(self, label, callback):
        declared = [item for item in self._api._declared("menu")
                    if item.get("label") == label]
        if not declared:
            raise PackError(
                f"The pack did not declare a menu item labelled "
                f"'{label}' in its manifest, so it cannot add "
                "one. Declare it under contributions and rebuild "
                "the pack.")
        if label in self._pack.menu_actions:
            raise PackError(
                f"The pack already added its '{label}' menu item.")
        action = QtGui.QAction(label, self._window)
        pack = self._pack
        action.triggered.connect(
            lambda _checked=False: self._manager.run_pack_action(
                pack, callback))
        self._pack.menu_actions[label] = action
        if self._window._packs_menu is not None:
            self._window._packs_menu.addAction(action)


class _PanelsAPI(_Area):
    """Panels (§5.2): an inspector section with the declared
    label. Returns the section's body layout — the pack fills
    it with its own widgets."""

    def add_inspector_section(self, label):
        declared = [item for item in self._api._declared("inspector")
                    if item.get("label") == label]
        if not declared:
            raise PackError(
                f"The pack did not declare an inspector section "
                f"labelled '{label}' in its manifest, so it "
                "cannot add one. Declare it under contributions "
                "and rebuild the pack.")
        if label in self._pack.sections:
            raise PackError(
                f"The pack already added its '{label}' section.")
        section = self._window._add_pack_section(label)
        self._pack.sections[label] = section
        return section.body_layout


class _BrushesAPI(_Area):
    """Brushes (§5.2): registration only in v1 — the registry
    is real (validated, listed on the manager, removed on
    unload), and the sculpt and scatter tools read it when
    they land. There is no brush tool in the base yet, so a
    registered brush has no painter until then."""

    def register(self, name, radius=10.0, strength=0.5,
                 falloff="smooth"):
        self._api._require_kind("brushes", "a brush")
        if name in self._pack.brushes:
            raise PackError(
                f"The pack already registered a brush "
                f"called '{name}'.")
        brush = {
            "name": str(name),
            "radius": float(radius),
            "strength": float(strength),
            "falloff": str(falloff),
            "pack": self._pack.id,
        }
        self._pack.brushes[name] = brush
        self._manager.brushes.setdefault(self._pack.id, {})[name] \
            = brush

    def registered(self):
        """This pack's brushes, as a list of dicts."""
        return list(self._pack.brushes.values())


class _SimulationsAPI(_Area):
    """Simulations (§5.2): a per-frame step function with a
    plain name. Steps run while the timeline plays, with the
    frame number; scene changes a step makes are playback,
    not edits, so they push no undo steps."""

    def add(self, name, step):
        self._api._require_kind("simulations", "a simulation")
        if name in self._pack.simulations:
            raise PackError(
                f"The pack already added a simulation "
                f"called '{name}'.")
        if not callable(step):
            raise PackError(
                "A simulation step must be something callable, "
                "called with the frame number.")
        self._pack.simulations[str(name)] = step


class _ViewportAPI(_Area):
    """Viewport (§5.2): an overlay drawn in the draw pass,
    after the scene and the gizmo. The draw function receives
    (gl, proj, view) — the viewport's GL functions object and
    the frame's matrices. An overlay that raises is reported
    once and removed, so it cannot break every frame."""

    def add_overlay(self, name, draw):
        if not callable(draw):
            raise PackError(
                "An overlay must be something callable, called "
                "with (gl, proj, view) each frame.")
        if name in self._pack.overlays:
            raise PackError(
                f"The pack already added an overlay "
                f"called '{name}'.")
        pack = self._pack
        manager = self._manager

        def wrapper(gl, proj, view):
            if name in pack.failed_overlays:
                return
            try:
                with pack.module.session():
                    draw(gl, proj, view)
            except Exception as exc:
                pack.failed_overlays.add(name)
                manager.report_error(
                    pack, f"the '{name}' overlay stopped: "
                    f"{_plain(exc)}")

        self._pack.overlays[name] = wrapper
        self._window._viewport.add_overlay_callback(wrapper)


class _FilesAPI(_Area):
    """Files (§5.2): the pack's own folder and the project
    folder, and nothing else — reads and writes resolve the
    path first and refuse anything that lands outside the two
    (§5.2 cannot-list)."""

    @property
    def pack_folder(self):
        """This pack's own folder (where its files live)."""
        return Path(self._pack.module.pack_dir)

    @property
    def project_folder(self):
        """The folder the open scene was loaded from, or None
        when the scene has not been saved yet."""
        scene_path = self._window.scene_path
        if scene_path is None:
            return None
        return Path(scene_path).parent

    def _resolve_allowed(self, path):
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.pack_folder / candidate
        resolved = candidate.resolve()
        roots = [self.pack_folder.resolve()]
        project = self.project_folder
        if project is not None:
            roots.append(project.resolve())
        for root in roots:
            if resolved == root \
                    or str(resolved).startswith(str(root) + "/"):
                return resolved
        raise PackError(
            "A pack can only read and write inside the project "
            "folder and its own folder. That path is outside "
            "both, so it was refused.")

    def read_text(self, path):
        resolved = self._resolve_allowed(path)
        return resolved.read_text(encoding="utf-8")

    def write_text(self, path, text):
        resolved = self._resolve_allowed(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(str(text), encoding="utf-8")


class _UIAPI(_Area):
    """UI feedback (§5.2): the status line, a progress bar
    with cancel, and plain-words errors."""

    def show_status(self, text):
        self._window.statusBar().showMessage(str(text))

    def show_error(self, text):
        self._manager.report_error(self._pack, str(text))

    def progress(self, title, maximum=100):
        """A progress bar for a long pack action. Returns a
        handle: set_value(n) moves it, .cancelled says whether
        the user pressed Cancel, .close() takes it away."""
        return _PackProgress(self._window, str(title),
                             int(maximum))


class _PackProgress:
    def __init__(self, window, title, maximum):
        self._dialog = QtWidgets.QProgressDialog(
            title, "Cancel", 0, maximum, window)
        self._dialog.setWindowTitle("Reblend")
        self._dialog.setAutoClose(False)
        self._dialog.setAutoReset(False)
        self._dialog.show()

    def set_value(self, value):
        self._dialog.setValue(int(value))
        QtWidgets.QApplication.processEvents()

    @property
    def cancelled(self):
        return self._dialog.wasCanceled()

    def close(self):
        self._dialog.close()
        self._dialog.deleteLater()


class PacksDialog(QtWidgets.QDialog):
    """The pack list: what is installed, what state each pack
    is in, and the file operations — install, turn on or off,
    remove. Plain words throughout; a pack's problem shows in
    its own words, from the checks or from its last run."""

    def __init__(self, manager, parent=None):
        super().__init__(parent)
        self._manager = manager
        self.setWindowTitle("Packs")
        self.resize(560, 420)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel(
            "Packs add new tools and materials to Reblend. "
            "Installing a pack only copies its files; a pack "
            "runs only while it is turned on."))
        self._list = QtWidgets.QListWidget()
        self._list.currentItemChanged.connect(
            self._on_selection_changed)
        layout.addWidget(self._list, 1)
        self._details = QtWidgets.QLabel("")
        self._details.setWordWrap(True)
        layout.addWidget(self._details)
        row = QtWidgets.QHBoxLayout()
        self._install_btn = QtWidgets.QPushButton("Install a pack…")
        self._install_btn.clicked.connect(self._on_install)
        row.addWidget(self._install_btn)
        self._toggle_btn = QtWidgets.QPushButton("Turn off")
        self._toggle_btn.clicked.connect(self._on_toggle)
        row.addWidget(self._toggle_btn)
        self._remove_btn = QtWidgets.QPushButton("Remove")
        self._remove_btn.clicked.connect(self._on_remove)
        row.addWidget(self._remove_btn)
        row.addStretch(1)
        close_btn = QtWidgets.QPushButton("Close")
        close_btn.clicked.connect(self.close)
        row.addWidget(close_btn)
        layout.addLayout(row)
        self.refresh()

    # -- list state ---------------------------------------------------

    def refresh(self):
        current_id = self._selected_id()
        self._list.clear()
        for record in self._manager.installed():
            item = QtWidgets.QListWidgetItem(
                self._item_text(record))
            item.setData(QtCore.Qt.UserRole, record["id"])
            self._list.addItem(item)
        if self._list.count() == 0:
            self._details.setText(
                "No packs are installed yet. A pack is a "
                ".rblpack file; install one to add it here.")
            self._toggle_btn.setEnabled(False)
            self._remove_btn.setEnabled(False)
            return
        row = 0
        for index in range(self._list.count()):
            if self._list.item(index).data(
                    QtCore.Qt.UserRole) == current_id:
                row = index
                break
        self._list.setCurrentRow(row)

    def _item_text(self, record):
        state = self._state_of(record)
        version = f" {record['version']}" if record["version"] else ""
        return f"{record['name']}{version}: {state}"

    def _state_of(self, record):
        pack_id = record["id"]
        if record["errors"]:
            return "Could not load"
        if pack_id in self._manager.load_errors:
            return "Could not load"
        if record["disabled"]:
            return "Off"
        if pack_id is not None and self._manager.is_loaded(pack_id):
            return "On"
        return "Off"

    def _selected_id(self):
        item = self._list.currentItem()
        if item is None:
            return None
        return item.data(QtCore.Qt.UserRole)

    def _selected_record(self):
        pack_id = self._selected_id()
        if pack_id is None:
            return None
        return self._manager.store.record_for(pack_id)

    def _on_selection_changed(self, _current, _previous):
        record = self._selected_record()
        if record is None:
            self._details.setText("")
            self._toggle_btn.setEnabled(False)
            self._remove_btn.setEnabled(False)
            return
        self._toggle_btn.setEnabled(True)
        self._remove_btn.setEnabled(True)
        self._toggle_btn.setText(
            "Turn on" if self._state_of(record) == "Off"
            else "Turn off")
        parts = []
        if record["description"]:
            parts.append(record["description"])
        if record["author"]:
            parts.append(f"By {record['author']}.")
        problem = None
        if record["errors"]:
            problem = record["errors"][0]
        elif record["id"] in self._manager.load_errors:
            problem = self._manager.load_errors[record["id"]]
        elif record["id"] in self._manager.loaded:
            pack = self._manager.loaded[record["id"]]
            if pack.errors:
                problem = pack.errors[-1]
            elif pack.warnings:
                parts.append(pack.warnings[-1])
        if problem:
            parts.append(f"Problem: {problem}")
        readme = self._manager.store.read_readme(record)
        if readme.strip():
            parts.append(readme.strip().splitlines()[0])
        self._details.setText("\n".join(parts))

    # -- operations ------------------------------------------------------

    def _on_install(self):
        path, _filter = QtWidgets.QFileDialog.getOpenFileName(
            self, "Install a pack", "",
            "Reblend packs (*.rblpack)")
        if not path:
            return
        try:
            record = self._manager.install_and_load(path)
        except PackError as exc:
            QtWidgets.QMessageBox.warning(self, "Reblend", str(exc))
            return
        self.refresh()
        self._select(record["id"])
        if record["id"] in self._manager.load_errors:
            QtWidgets.QMessageBox.warning(
                self, "Reblend",
                self._manager.load_errors[record["id"]])

    def _on_toggle(self):
        record = self._selected_record()
        if record is None:
            return
        enabled = self._state_of(record) == "Off"
        self._manager.set_enabled(record["id"], enabled)
        self.refresh()
        self._select(record["id"])

    def _on_remove(self):
        record = self._selected_record()
        if record is None:
            return
        answer = QtWidgets.QMessageBox.question(
            self, "Reblend",
            f"Remove '{record['name']}'? Its files are deleted. "
            "Scenes you made with it keep their materials, "
            "shown as plain colors.")
        if answer != QtWidgets.QMessageBox.Yes:
            return
        try:
            self._manager.uninstall_pack(record["id"])
        except PackError as exc:
            QtWidgets.QMessageBox.warning(self, "Reblend", str(exc))
            return
        self.refresh()

    def _select(self, pack_id):
        for index in range(self._list.count()):
            if self._list.item(index).data(
                    QtCore.Qt.UserRole) == pack_id:
                self._list.setCurrentRow(index)
                return
