"""The main window: outliner left, viewport center, inspector right,
timeline along the bottom. Plain labels, no marketing copy.

Budgets warn, never refuse: the triangle readout turns to a warning past
the soft budget, and nothing is ever blocked for size.
"""
from __future__ import annotations

import math
import os
import threading
from datetime import datetime
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from . import animation as anim_mod
from . import image_maps as image_maps_mod
from . import meshedit as meshedit_mod
from . import meshfile as meshfile_mod
from . import meshio as meshio_mod
from . import meshio_glb as meshio_glb_mod
from . import meshio_obj as meshio_obj_mod
from . import particles as particles_mod
from . import style as style_mod
from . import texture_cache as texture_cache_mod
from . import thumbnails as thumbnails_mod
from . import updater as updater_mod
from .pack_api import PackManager
from . import video as video_mod
from .geometry import (apply_matrix, compose_matrix, mat_inverse,
                       mat_mul, tessellate, tessellate_indexed)
from .inspector_data import (FIELD_HELP, LIGHT_HELP,
                             LIGHT_TYPE_DISPLAY, LIGHT_UI, _is_light,
                             _physics_enabled)
from .inspector_data import layout_rows_for, param_knobs_for
from .inspector_data import wear_rows_for
from .scene import (AREA_LIGHT_TYPES, EMITTER_COLLIDE,
                    EMITTER_PRESETS, EMITTER_SHAPES, FILM_LOOKS,
                    MATERIAL_PRESETS, default_light_params,
                    default_smooth_shading,
                    film_settings, find_object, geometry_objects,
                    light_objects,
                    load_scene,
                    material_preset_for, new_emitter, new_light,
                    new_object, new_scene, resolve_material_style,
                    save_scene, scene_copy, total_triangles)
from .textures import (FAMILIES, LAYOUT_DISPLAY, STYLES,
                       count_to_spacing, default_layout,
                       layouts_for_style, merged_layout_size,
                       merged_params, merged_wear, resolve_layout,
                       spacing_to_count, style_look, style_params)
from .viewport import QUALITY_LEVEL_LABELS, SHADING_MODES, Viewport
from .wheel import Wheel, WheelSlice

SOFT_TRI_BUDGET = 100000

# Section open/close animation (UI1, library entry 002): 250 ms with
# an OutBack settle — spring physics on user-caused panel motion.
SECTION_ANIMATION_MS = 250

# Emitter editor morph (UI2, library entry 009): the window grows
# from the control that opened it in 150 ms — under the 400 ms
# ceiling with room to spare (a 250 ms morph measured 300 ms
# wall-clock idle and 448 ms under sandbox load, too close to the
# ceiling; 150 ms is a standard fast transition and still reads
# as a morph, not a pop). The animation can be interrupted
# (opening again mid-flight retargets from the current geometry).
EMITTER_MORPH_MS = 150

# Per-material knobs (PO2): the re-bake debounce. A knob drag
# re-bakes the texture, and a bake costs 100-300 ms in the sandbox
# on every style — re-baking on every value change would stall
# the drag (the spin itself would lag behind the mouse). The
# timer waits for a 150 ms pause, then repaints once: the spin
# stays responsive and the texture follows within a frame or two
# of the last change. 150 ms is under the 300 ms ceiling the
# morph and the done-moment already use, and the value is already
# in the scene, so an export mid-drag still bakes the latest
# value (render_frame_to renders the current scene, not the
# debounced viewport).
PARAM_REBAKE_MS = 150

# The wheel's Colour page (R2): plain base-color chips, one click
# each — the quick colors, with the picker beside them for anything
# else. Plain words, no brand names.
WHEEL_COLOR_CHIPS = (
    ("White", "#ffffff"),
    ("Light grey", "#b0b0b0"),
    ("Dark grey", "#4a4a4a"),
    ("Black", "#1a1a1a"),
    ("Red", "#a03030"),
    ("Brown", "#8a5a2b"),
    ("Green", "#4a7a2a"),
    ("Blue", "#2a5a8a"),
)

# UI3 (U5): the default window size — 1280x700 fits 1366x768 with
# room for window decorations and the taskbar.
DEFAULT_WINDOW_WIDTH = 1280
DEFAULT_WINDOW_HEIGHT = 700

# The Build tools' Amount (M3), in cm. The tools themselves take
# any amount their geometry allows; these numbers are only what
# the two controls can show. The slider covers the sizes a hand
# drags through, two metres each way in tenths of a centimetre,
# so a drag stays controllable. The spin beside it is the real
# entry: Qt needs finite ends on a spin box, so it gets ten
# kilometres each way, far past the transform spins' one
# kilometre. Typing past the slider's end leaves the slider
# sitting at that end and keeps the typed amount; dragging the
# slider again picks a slider amount.
BUILD_AMOUNT_DEFAULT_CM = 10.0
BUILD_AMOUNT_SLIDER_CM = 200.0
BUILD_AMOUNT_SPIN_CM = 1000000.0

# UI7 (U16, entry 008): the video export's one-shot completion
# moment — how long the done state shows in the status bar. 200 ms
# is under the 300 ms ceiling with room for event-loop latency
# (the UI2 morph lesson: wall-clock stretches under sandbox load,
# so the margin matters). The dot is amber while work runs, green
# for the done moment.
VIDEO_DONE_MS = 200
# UPD: the silent update check runs this long after the window
# opens — late enough never to slow launch, soon enough to
# catch an update while the user is still settling in.
UPDATE_CHECK_DELAY_MS = 2000
# The dot colors live in style.py now (UI8): one look, one place —
# style_mod.BUSY_DOT_COLOR (amber while work runs) and
# style_mod.DONE_DOT_COLOR (green done moment).


def app_icon_path():
    """The app icon file (assets/reblend.png, the provisional cube
    until the logo is picked), resolved relative to this package so
    it works from the installed location too."""
    return Path(__file__).resolve().parent.parent / "assets" / "reblend.png"

# Plain-words explanations under each emitter editor field (U20),
# in the UI1 inspector style. No em-dashes, no bare "&" — both are
# swept by the suite. Each line ends with a period.
EMITTER_HELP = {
    "preset": "A starting point. Picking one fills every setting below.",
    "shape": "Where new particles appear. Point is one spot, box and "
             "sphere fill a volume, cone sprays from a tip.",
    "box_size": "How wide, deep, and tall the box is, in centimeters.",
    "sphere_radius": "How big the sphere is, in centimeters.",
    "rate": "How many particles start each second.",
    "lifetime": "How long each particle lives, in seconds.",
    "lifetime_spread": "How much lifetimes vary. 0 means all the same, "
                       "1 means fully mixed.",
    "speed": "How fast new particles leave, in centimeters per second.",
    "speed_spread": "How much speeds vary. 0 means all the same, "
                    "1 means fully mixed.",
    "spread": "How wide the spray cone opens, in degrees. "
              "0 is a straight jet.",
    "size": "How big a particle starts, in centimeters.",
    "size_over_life": "How big a particle ends, compared to its start. "
                      "1 means unchanged, 3 means three times bigger, "
                      "0 means it shrinks away.",
    "color_start": "The color a particle starts with.",
    "color_end": "The color a particle ends with. "
                 "Colors blend over its life.",
    "fade_in": "How much of its life a particle spends fading in. "
               "0 means it appears at full strength.",
    "fade_out": "How much of its life a particle spends fading out. "
                "0 means it vanishes at the end.",
    "gravity_factor": "How much gravity pulls these particles. 1 is "
                      "normal, 0 floats, a negative value rises.",
    "drag": "How fast the air slows particles down. 0 means no drag.",
    "wind_response": "How much the scene wind pushes these particles. "
                     "0 ignores the wind, 1 follows it fully.",
    "turbulence": "How much particles wobble as they fly, in "
                  "centimeters. 0 is a straight path.",
    "attract": "Pull particles toward another object. None means no "
               "pull. The pull bends how particles fly.",
    "attract_strength": "How hard the pull is. A negative value pushes "
                        "away instead.",
    "collide": "What happens when a particle reaches the floor. None "
               "lets it fall through, Kill removes it on impact, "
               "Bounce bounces it back up.",
    "seed": "The same seed and settings always make the same "
            "particles. Change it for a different pattern.",
}

# Qt's QWIDGETSIZE_MAX (no maximum height): this PySide6 build does
# not expose the constant, so the value is written out.
NO_MAX_HEIGHT = 16777215


class _HeightDriver(QtCore.QObject):
    """Drives a widget's maximumHeight through an animation, clamped
    at zero — OutBack overshoots below 0 on a collapse, and Qt warns
    on a negative maximum size. The animation targets this driver's
    height property, never the widget's maximumHeight directly."""

    def __init__(self, widget):
        super().__init__(widget)
        self._widget = widget
        self._height = 0

    @QtCore.Property(int)
    def height(self):
        return self._height

    @height.setter
    def height(self, value):
        self._height = value
        self._widget.setMaximumHeight(max(0, value))


class CollapsibleSection(QtWidgets.QWidget):
    """One inspector section (UI1): a header that opens and closes
    the body with a 250 ms OutBack settle (library entry 002 —
    spring physics on user-caused panel motion). The logical
    expanded state changes at once; only the height animates, so
    callers can read is_expanded() without waiting for the
    animation. The animation caps the body's maximumHeight while it
    runs and releases the cap when it finishes, so a later window
    resize never clips the body. Toggling mid-flight retargets
    from the current height."""

    def __init__(self, title, parent=None):
        super().__init__(parent)
        self._title = title
        self._expanded = True
        self._header = QtWidgets.QPushButton()
        self._header.setFlat(True)
        self._header.setStyleSheet("text-align: left; font-weight: bold;")
        self._header.setText("\u25be " + title)
        self._header.clicked.connect(self.toggle)
        self.body = QtWidgets.QWidget()
        self.body_layout = QtWidgets.QVBoxLayout(self.body)
        # A small indent under the header — the pane is narrow, so
        # the indent stays small enough that the spin rows still fit.
        self.body_layout.setContentsMargins(6, 2, 6, 6)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._header)
        layout.addWidget(self.body)
        self._driver = _HeightDriver(self.body)
        self._anim = QtCore.QPropertyAnimation(
            self._driver, b"height", self)
        self._anim.setDuration(SECTION_ANIMATION_MS)
        self._anim.setEasingCurve(QtCore.QEasingCurve.OutBack)
        self._anim.finished.connect(self._on_animation_finished)

    def is_expanded(self):
        return self._expanded

    def toggle(self):
        self.set_expanded(not self._expanded)

    def set_expanded(self, expanded, animate=True):
        if expanded == self._expanded:
            return
        # UI8 (reduced motion): animations off, state changes stay —
        # the section jumps to its final state instead of settling.
        if style_mod.reduced_motion():
            animate = False
        self._expanded = expanded
        self._header.setText(("\u25be " if expanded else "\u25b8 ")
                             + self._title)
        self._anim.stop()
        if expanded:
            was_hidden = self.body.isHidden()
            self.body.setVisible(True)
            target = self._target_height()
            if animate:
                # From zero when the body was hidden (its height is
                # stale then), from the current height mid-flight.
                start = 0 if was_hidden else self.body.height()
                self.body.setMaximumHeight(start)
                self._anim.setStartValue(start)
                self._anim.setEndValue(target)
                self._anim.start()
            else:
                self.body.setMaximumHeight(NO_MAX_HEIGHT)
        else:
            if animate:
                start = self.body.height()
                self.body.setMaximumHeight(start)
                self._anim.setStartValue(start)
                self._anim.setEndValue(0)
                self._anim.start()
            else:
                self.body.setMaximumHeight(0)
                self.body.setVisible(False)

    def _target_height(self):
        # The body holds word-wrapped help lines, so its height
        # depends on its width — totalHeightForWidth accounts for
        # that; sizeHint alone would clip the wrapped lines.
        layout = self.body.layout()
        width = self.body.width()
        if layout is not None and width > 0:
            height = layout.totalHeightForWidth(width)
            if height > 0:
                return height
        return self.body.sizeHint().height()

    def _on_animation_finished(self):
        if self._expanded:
            self.body.setMaximumHeight(NO_MAX_HEIGHT)
        else:
            self.body.setVisible(False)


def _help_label(text):
    # A plain-words line under a dialog field (U20), in the UI1
    # inspector style: muted grey, word-wrapped, so it reads as
    # help, not as another control.
    label = QtWidgets.QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet(f"color: {style_mod.MUTED};")
    return label


class ImportDialog(QtWidgets.QDialog):
    """Scale + report preview before an import is confirmed (T8).
    The report comes from parsing the file; the scale starts at the
    meters-to-cm default and is editable here, before anything is
    written. scale() returns the chosen value after accept()."""

    def __init__(self, parent, report, scale=meshio_mod.DEFAULT_SCALE):
        super().__init__(parent)
        self.setWindowTitle("Import mesh")
        layout = QtWidgets.QVBoxLayout(self)
        summary = (f"{report['objects']} object(s) · "
                   f"{report['triangles']:,} triangles")
        layout.addWidget(QtWidgets.QLabel(summary))
        warnings = report.get("warnings") or []
        if warnings:
            box = QtWidgets.QLabel("\n".join(warnings))
            box.setWordWrap(True)
            layout.addWidget(box)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Scale (file units to cm):"))
        self._scale_spin = QtWidgets.QDoubleSpinBox()
        self._scale_spin.setRange(0.01, 10000.0)
        self._scale_spin.setDecimals(2)
        self._scale_spin.setValue(float(scale))
        row.addWidget(self._scale_spin)
        layout.addLayout(row)
        layout.addWidget(_help_label(
            "One file unit becomes this many centimeters. "
            "100 fits files measured in meters."))
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def scale(self):
        return self._scale_spin.value()


class ExportDialog(QtWidgets.QDialog):
    """Scale + report preview before an export is confirmed (T10
    .obj, T11 .glb). Mirrors ImportDialog: the report comes from
    planning the export (counts of what will actually be written,
    warnings for skipped objects); the scale starts at the
    cm-to-meters default and is editable here, before anything is
    written. scale() returns the chosen value after accept(). The
    title names the format; it defaults to .obj so the T10 callers
    are untouched."""

    def __init__(self, parent, report,
                 scale=meshio_obj_mod.DEFAULT_EXPORT_SCALE,
                 title="Export .obj"):
        super().__init__(parent)
        self.setWindowTitle(title)
        layout = QtWidgets.QVBoxLayout(self)
        summary = (f"{report['objects']} object(s) · "
                   f"{report['triangles']:,} triangles")
        layout.addWidget(QtWidgets.QLabel(summary))
        warnings = report.get("warnings") or []
        if warnings:
            box = QtWidgets.QLabel("\n".join(warnings))
            box.setWordWrap(True)
            layout.addWidget(box)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Scale (cm to file units):"))
        self._scale_spin = QtWidgets.QDoubleSpinBox()
        self._scale_spin.setRange(0.0001, 10000.0)
        self._scale_spin.setDecimals(4)
        self._scale_spin.setSingleStep(0.01)
        self._scale_spin.setValue(float(scale))
        row.addWidget(self._scale_spin)
        layout.addLayout(row)
        layout.addWidget(_help_label(
            "One centimeter becomes this much in the file. "
            "0.01 fits files measured in meters."))
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def scale(self):
        return self._scale_spin.value()


class VideoExportDialog(QtWidgets.QDialog):
    """Format / resolution / frame range before a video export (T15).
    Mirrors ExportDialog: plain rows, Ok/Cancel, the choices read back
    after accept(). The resolution options are fractions of the
    viewport size (aspect preserved); the sizes shown are the
    even-rounded export sizes ffmpeg will actually get. The frame
    range defaults to the scene's full animation range. fps comes
    from the scene and is shown, not edited. validate() returns an
    error string or None — accept() shows it and stays open, and
    tests call validate() directly so no message box ever opens
    under test."""

    def __init__(self, parent, viewport_width, viewport_height,
                 end_frame, fps=24):
        super().__init__(parent)
        self.setWindowTitle("Export video")
        self._end_frame = int(end_frame)
        layout = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Format:"))
        self._format_combo = QtWidgets.QComboBox()
        for key in ("mp4", "webm"):
            self._format_combo.addItem(video_mod.FORMATS[key]["label"],
                                       key)
        row.addWidget(self._format_combo)
        layout.addLayout(row)
        layout.addWidget(_help_label(
            "MP4 plays almost everywhere. WebM is smaller and plays "
            "in browsers."))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Resolution:"))
        self._size_combo = QtWidgets.QComboBox()
        for scale, label in ((1.0, "Full size"),
                             (0.5, "Half size"),
                             (0.25, "Quarter size")):
            width, height = video_mod.export_size(viewport_width,
                                                  viewport_height,
                                                  scale)
            self._size_combo.addItem(f"{label} ({width}×{height})",
                                     (width, height))
        row.addWidget(self._size_combo)
        layout.addLayout(row)
        layout.addWidget(_help_label(
            "Smaller sizes export faster and make smaller files."))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Frames:"))
        self._start_spin = QtWidgets.QSpinBox()
        self._start_spin.setRange(0, self._end_frame)
        self._start_spin.setValue(0)
        row.addWidget(self._start_spin)
        row.addWidget(QtWidgets.QLabel("to"))
        self._end_spin = QtWidgets.QSpinBox()
        self._end_spin.setRange(0, self._end_frame)
        self._end_spin.setValue(self._end_frame)
        row.addWidget(self._end_spin)
        layout.addLayout(row)
        layout.addWidget(_help_label(
            "Which frames go into the video, first to last."))
        layout.addWidget(
            QtWidgets.QLabel(f"{fps} frames per second (from the scene)"))
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def validate(self):
        if self._start_spin.value() > self._end_spin.value():
            return "The start frame must not be after the end frame."
        return None

    def accept(self):
        error = self.validate()
        if error is not None:
            QtWidgets.QMessageBox.warning(self, "Export video", error)
            return
        super().accept()

    def format(self):
        return self._format_combo.currentData()

    def size(self):
        return self._size_combo.currentData()

    def frame_range(self):
        return self._start_spin.value(), self._end_spin.value()


class EmitterEditorWindow(QtWidgets.QWidget):
    """The dedicated emitter editor (UI2): a closable window that
    edits one emitter object's full T16 parameter set — preset,
    shape, emission, appearance over life, forces, seed — grouped
    and explained in plain words, in the UI1 inspector style.

    The window edits the live emitter dict: every change lands in
    the scene at once, so the viewport shows it immediately. Undo
    follows the inspector's pattern — a spin edit arms the live
    snapshot on the first change and commits on editingFinished,
    a combo pick or a color pick pushes one discrete step — so
    each parameter change, and each preset pick, is one undo
    step. Hand-editing any parameter flips the preset picker to
    custom (the preset rule); picking a preset fills every
    parameter from that preset.

    The window opens with a morph (library entry 009): it grows
    from the control that opened it to its full size in
    EMITTER_MORPH_MS, under the 400 ms ceiling. The logical state
    flips at once — the window is shown immediately — and only
    the geometry animates, following the UI1 section pattern.
    Opening again mid-flight stops the animation and retargets
    from the current geometry, so the morph is interruptible.

    The editor never holds an object reference: it re-finds the
    emitter by id on every access, so an undo or redo (which
    replaces the whole scene) cannot leave it editing a stale
    copy. When the emitter is gone, the main window closes this
    window (see _sync_emitter_editor)."""

    # Full size the morph ends at.
    _WIDTH = 440
    _HEIGHT = 620

    def __init__(self, main):
        super().__init__(main, QtCore.Qt.Window)
        self._main = main
        self.object_id = None
        self._refreshing = False
        self.setWindowTitle("Emitter editor")
        # No minimum size on the window itself: the morph starts
        # from a small rect, and a minimum would clamp it to full
        # size before the animation ever ran.
        self._anim = QtCore.QPropertyAnimation(self, b"geometry", self)
        self._anim.setDuration(EMITTER_MORPH_MS)
        self._anim.setEasingCurve(QtCore.QEasingCurve.OutCubic)
        self._spins = {}
        self._color_btns = {}
        self._color_swatches = {}
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        inner = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(inner)
        layout.setContentsMargins(10, 10, 10, 10)
        self._build_preset(layout)
        self._build_shape(layout)
        self._build_emission(layout)
        self._build_appearance(layout)
        self._build_forces(layout)
        self._build_seed(layout)
        layout.addStretch(1)
        scroll.setWidget(inner)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    # -- construction ------------------------------------------------
    @staticmethod
    def _help(key):
        # A plain-words line under a field (U20), in the UI1 style:
        # muted, word-wrapped, a sentence, not another control.
        label = QtWidgets.QLabel(EMITTER_HELP[key])
        label.setWordWrap(True)
        label.setStyleSheet(f"color: {style_mod.MUTED};")
        return label

    @staticmethod
    def _group(layout, title):
        header = QtWidgets.QLabel(title)
        header.setStyleSheet("font-weight: bold;")
        layout.addWidget(header)

    def _add_spin(self, layout, key, label, low, high, decimals, step):
        layout.addWidget(QtWidgets.QLabel(label))
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.valueChanged.connect(
            lambda _v, k=key: self._on_spin_changed(k))
        spin.editingFinished.connect(self._on_spin_finished)
        self._spins[key] = spin
        layout.addWidget(spin)
        return spin

    def _build_preset(self, layout):
        self._group(layout, "Preset")
        self._preset_combo = QtWidgets.QComboBox()
        for name in particles_mod.preset_names():
            self._preset_combo.addItem(name.capitalize(), name)
        self._preset_combo.currentIndexChanged.connect(
            self._on_preset_changed)
        layout.addWidget(self._preset_combo)
        layout.addWidget(self._help("preset"))

    def _build_shape(self, layout):
        self._group(layout, "Shape")
        layout.addWidget(QtWidgets.QLabel("Shape"))
        self._shape_combo = QtWidgets.QComboBox()
        for shape in EMITTER_SHAPES:
            self._shape_combo.addItem(shape.capitalize(), shape)
        self._shape_combo.currentIndexChanged.connect(
            self._on_shape_changed)
        layout.addWidget(self._shape_combo)
        layout.addWidget(self._help("shape"))
        layout.addWidget(QtWidgets.QLabel("Box size"))
        row = QtWidgets.QHBoxLayout()
        for i, axis in enumerate(("x", "y", "z")):
            row.addWidget(QtWidgets.QLabel(axis.upper()))
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(0.0, 100000.0)
            spin.setDecimals(1)
            spin.setSingleStep(10.0)
            spin.valueChanged.connect(
                lambda _v, k=("box_size", i): self._on_spin_changed(k))
            spin.editingFinished.connect(self._on_spin_finished)
            self._spins[("box_size", i)] = spin
            row.addWidget(spin)
        layout.addLayout(row)
        layout.addWidget(self._help("box_size"))
        self._add_spin(layout, "sphere_radius", "Sphere radius",
                       0.0, 100000.0, 1, 5.0)
        layout.addWidget(self._help("sphere_radius"))

    def _build_emission(self, layout):
        self._group(layout, "Emission")
        for key, label, low, high, decimals, step in (
                ("rate", "Rate", 0.0, 100000.0, 1, 10.0),
                ("lifetime", "Lifetime", 0.01, 10000.0, 2, 0.1),
                ("lifetime_spread", "Lifetime spread", 0.0, 1.0, 2, 0.1),
                ("speed", "Speed", 0.0, 100000.0, 1, 10.0),
                ("speed_spread", "Speed spread", 0.0, 1.0, 2, 0.1),
                ("spread", "Spread", 0.0, 180.0, 1, 5.0)):
            self._add_spin(layout, key, label, low, high, decimals, step)
            layout.addWidget(self._help(key))

    def _build_appearance(self, layout):
        self._group(layout, "Appearance over life")
        for key, label, low, high, decimals, step in (
                ("size", "Size", 0.01, 10000.0, 2, 1.0),
                ("size_over_life", "Size over life", 0.0, 100.0, 2, 0.1)):
            self._add_spin(layout, key, label, low, high, decimals, step)
            layout.addWidget(self._help(key))
        for key, label in (("color_start", "Start color"),
                           ("color_end", "End color")):
            layout.addWidget(QtWidgets.QLabel(label))
            row = QtWidgets.QHBoxLayout()
            btn = QtWidgets.QPushButton("Pick…")
            btn.clicked.connect(
                lambda _c=False, k=key: self._on_color_clicked(k))
            self._color_btns[key] = btn
            swatch = QtWidgets.QLabel("      ")
            self._color_swatches[key] = swatch
            row.addWidget(btn)
            row.addWidget(swatch)
            row.addStretch(1)
            layout.addLayout(row)
            layout.addWidget(self._help(key))
        for key, label in (("fade_in", "Fade in"),
                           ("fade_out", "Fade out")):
            self._add_spin(layout, ("opacity", key), label,
                           0.0, 1.0, 2, 0.05)
            layout.addWidget(self._help(key))

    def _build_forces(self, layout):
        self._group(layout, "Forces")
        for key, label, low, high, decimals, step in (
                ("gravity_factor", "Gravity factor",
                 -100.0, 100.0, 2, 0.1),
                ("drag", "Drag", 0.0, 100.0, 2, 0.1),
                ("wind_response", "Wind response", 0.0, 1.0, 2, 0.1),
                ("turbulence", "Turbulence", 0.0, 1000.0, 1, 1.0)):
            self._add_spin(layout, key, label, low, high, decimals, step)
            layout.addWidget(self._help(key))
        layout.addWidget(QtWidgets.QLabel("Attract to"))
        self._attract_combo = QtWidgets.QComboBox()
        self._attract_combo.currentIndexChanged.connect(
            self._on_attract_changed)
        layout.addWidget(self._attract_combo)
        layout.addWidget(self._help("attract"))
        self._add_spin(layout, "attract_strength", "Attract strength",
                       -100000.0, 100000.0, 1, 10.0)
        layout.addWidget(self._help("attract_strength"))
        layout.addWidget(QtWidgets.QLabel("At the floor"))
        self._collide_combo = QtWidgets.QComboBox()
        for mode, display in (("none", "None"),
                              ("kill", "Kill at the floor"),
                              ("bounce", "Bounce off the floor")):
            self._collide_combo.addItem(display, mode)
        self._collide_combo.currentIndexChanged.connect(
            self._on_collide_changed)
        layout.addWidget(self._collide_combo)
        layout.addWidget(self._help("collide"))

    def _build_seed(self, layout):
        self._group(layout, "Seed")
        layout.addWidget(QtWidgets.QLabel("Seed"))
        spin = QtWidgets.QSpinBox()
        spin.setRange(0, 999999999)
        spin.setSingleStep(1)
        spin.valueChanged.connect(
            lambda _v: self._on_spin_changed("seed"))
        spin.editingFinished.connect(self._on_spin_finished)
        self._spins["seed"] = spin
        layout.addWidget(spin)
        layout.addWidget(self._help("seed"))

    # -- open / close / morph -----------------------------------------
    def _end_rect(self):
        # Full size, centered on the main window.
        center = self._main.geometry().center()
        return QtCore.QRect(center.x() - self._WIDTH // 2,
                            center.y() - self._HEIGHT // 2,
                            self._WIDTH, self._HEIGHT)

    def open_for(self, object_id, anchor_rect=None):
        """Open the editor for an emitter, morphing from the control
        that opened it (anchor_rect, in global coordinates) to the
        full window. The window shows at once — only the geometry
        animates — and a mid-flight open retargets from the current
        geometry, so the morph is interruptible."""
        self.object_id = object_id
        self._load_params()
        end = self._end_rect()
        if self._anim.state() != QtCore.QAbstractAnimation.Stopped:
            self._anim.stop()
            start = self.geometry()
        elif anchor_rect is not None:
            start = QtCore.QRect(anchor_rect)
        else:
            start = QtCore.QRect(end.center().x() - 20,
                                 end.center().y() - 20, 40, 40)
        if style_mod.reduced_motion():
            # UI8 (reduced motion): no morph — the editor appears
            # at its full size at once.
            self.setGeometry(end)
            self.show()
            self.raise_()
            return
        self.setGeometry(start)
        self.show()
        self.raise_()
        self._anim.setStartValue(start)
        self._anim.setEndValue(end)
        self._anim.start()

    def refresh(self):
        """Re-read the emitter's parameters into the controls (after
        an undo, a redo, or a scene change). If the emitter is gone,
        the window closes instead."""
        if self._params() is None:
            self.close()
            return
        self._load_params()

    def closeEvent(self, event):
        self._anim.stop()
        super().closeEvent(event)

    # -- scene access ---------------------------------------------------
    def _object(self):
        if self.object_id is None:
            return None
        obj = find_object(self._main.scene, self.object_id)
        if obj is None or obj.get("kind") != "emitter":
            return None
        return obj

    def _params(self):
        obj = self._object()
        if obj is None:
            return None
        return obj.get("emitter")

    @staticmethod
    def _param_value(params, key):
        # A tuple key reads a nested value (box_size components,
        # opacity fades); a plain key reads a top-level parameter.
        if isinstance(key, tuple):
            return params[key[0]][key[1]]
        if key == "attract_strength":
            attract = params.get("attract") or {}
            return attract.get("strength", 0.0)
        return params[key]

    @staticmethod
    def _set_param_value(params, key, value):
        if isinstance(key, tuple):
            params[key[0]][key[1]] = value
        elif key == "attract_strength":
            attract = params.get("attract")
            if isinstance(attract, dict):
                attract["strength"] = value
        else:
            params[key] = value

    def _load_params(self):
        """Fill every control from the emitter's stored parameters.
        The attract combo is rebuilt from the scene's objects each
        time, so a renamed or deleted object cannot leave a stale
        entry behind."""
        obj = self._object()
        params = obj.get("emitter") if obj else None
        self._refreshing = True
        if obj is not None:
            self.setWindowTitle(f"Emitter editor - {obj['name']}")
        if params is not None:
            idx = self._preset_combo.findData(params.get("preset",
                                                         "custom"))
            self._preset_combo.setCurrentIndex(max(0, idx))
            idx = self._shape_combo.findData(params.get("shape",
                                                        "point"))
            self._shape_combo.setCurrentIndex(max(0, idx))
            for key, spin in self._spins.items():
                spin.setValue(self._param_value(params, key))
            for key, swatch in self._color_swatches.items():
                swatch.setStyleSheet(
                    f"background: {params.get(key, '#ffffff')};")
            idx = self._collide_combo.findData(params.get("collide",
                                                          "none"))
            self._collide_combo.setCurrentIndex(max(0, idx))
            self._attract_combo.clear()
            self._attract_combo.addItem("None", None)
            for other in self._main.scene["objects"]:
                if other["id"] != self.object_id:
                    self._attract_combo.addItem(other["name"],
                                                other["id"])
            attract = params.get("attract") or {}
            target = attract.get("target")
            idx = self._attract_combo.findData(target) if target else -1
            # A stored target that is no longer in the scene (its
            # object was deleted) shows as None; the stored value
            # is left alone until the user picks something.
            self._attract_combo.setCurrentIndex(max(0, idx))
            self._update_shape_rows(params)
            self._update_attract_rows(params)
        self._refreshing = False

    def _update_shape_rows(self, params):
        # Box size matters only for a box, sphere radius only for a
        # sphere — the other row stays visible but disabled, so the
        # layout never jumps when the shape changes.
        shape = params.get("shape", "point")
        for i in range(3):
            self._spins[("box_size", i)].setEnabled(shape == "box")
        self._spins["sphere_radius"].setEnabled(shape == "sphere")

    def _update_attract_rows(self, params):
        # Strength only applies while a target is picked.
        has_target = isinstance(params.get("attract"), dict)
        self._spins["attract_strength"].setEnabled(has_target)

    # -- edits ------------------------------------------------------------
    def _flip_custom(self, params):
        # Hand-editing any parameter flips the picker to custom (the
        # preset rule). The flip rides inside the same undo step as
        # the edit itself — the snapshot was taken before either.
        if params.get("preset") != "custom":
            params["preset"] = "custom"
            self._preset_combo.blockSignals(True)
            self._preset_combo.setCurrentIndex(
                self._preset_combo.findData("custom"))
            self._preset_combo.blockSignals(False)

    def _after_edit(self):
        # The viewport shows the change at once, and the inspector's
        # Emitter facts follow the edit.
        self._main._viewport.update()
        self._main._refresh_inspector()

    def _on_spin_changed(self, key):
        if self._refreshing:
            return
        params = self._params()
        if params is None:
            return
        # Strength has no stored value without a target (the spin
        # is disabled then); a programmatic set must not flip the
        # preset to custom for a change that stores nothing.
        if key == "attract_strength" and params.get("attract") is None:
            return
        value = self._spins[key].value()
        if self._param_value(params, key) != value:
            self._main._arm_live_edit()
            self._set_param_value(params, key, value)
            self._flip_custom(params)
            self._after_edit()

    def _on_spin_finished(self):
        # The gesture ends: commit the armed snapshot as one undo
        # step (the inspector pattern — a change that ends where it
        # started pushes no step).
        self._main._commit_live_edit()

    def _on_preset_changed(self, index):
        if self._refreshing:
            return
        params = self._params()
        if params is None:
            return
        name = self._preset_combo.itemData(index)
        if name is None or params.get("preset") == name:
            return
        # Picking a preset fills EVERY parameter (one undo step).
        # "Custom" keeps the current values and just renames them.
        self._main._push_undo()
        new_params = particles_mod.apply_preset(params, name)
        params.clear()
        params.update(new_params)
        self._load_params()
        self._after_edit()

    def _on_shape_changed(self, index):
        if self._refreshing:
            return
        params = self._params()
        if params is None:
            return
        shape = self._shape_combo.itemData(index)
        if shape is None or params.get("shape") == shape:
            return
        self._main._push_undo()
        params["shape"] = shape
        self._flip_custom(params)
        self._update_shape_rows(params)
        self._after_edit()

    def _on_collide_changed(self, index):
        if self._refreshing:
            return
        params = self._params()
        if params is None:
            return
        mode = self._collide_combo.itemData(index)
        if mode is None or params.get("collide") == mode:
            return
        self._main._push_undo()
        params["collide"] = mode
        self._flip_custom(params)
        self._after_edit()

    def _on_attract_changed(self, index):
        if self._refreshing:
            return
        params = self._params()
        if params is None:
            return
        target = self._attract_combo.itemData(index)
        current = params.get("attract") or {}
        if target is None:
            if params.get("attract") is None:
                return
            self._main._push_undo()
            params["attract"] = None
        else:
            if current.get("target") == target:
                return
            self._main._push_undo()
            params["attract"] = {"target": target,
                                 "strength": current.get("strength", 0.0)}
        self._flip_custom(params)
        self._update_attract_rows(params)
        self._after_edit()

    def _on_color_clicked(self, key):
        params = self._params()
        if params is None:
            return
        current = QtGui.QColor(params.get(key, "#ffffff"))
        color = QtWidgets.QColorDialog.getColor(current, self,
                                               "Pick a color")
        if color.isValid():
            self._set_color(key, color.name())

    def _set_color(self, key, hex_value):
        """Set a color parameter (the dialog handler's path, and the
        testable path — no modal dialog involved). One undo step."""
        params = self._params()
        if params is None or params.get(key) == hex_value:
            return
        self._main._push_undo()
        params[key] = hex_value
        self._flip_custom(params)
        self._color_swatches[key].setStyleSheet(
            f"background: {hex_value};")
        self._after_edit()


def update_check_enabled():
    """UPD: whether the automatic startup check runs. It is on
    for every real launch. It is off under the test flag: the
    suite and the verify scripts construct windows by the
    dozen, and a live check in each would hit the network and
    could pop an update dialog into a screenshot. The manual
    Help-menu check is unaffected — it only runs when asked.
    Tests drive the startup flow directly with fake checkers."""
    return os.environ.get("LIGHT_ENGINE_QT_TESTS") != "1"


class UpdateChecker(QtCore.QObject):
    """UPD: the background update check. The network call runs
    on a daemon thread (never the UI thread, never slowing
    launch) and the result arrives on the finished signal,
    which Qt delivers on the main thread. check_fn is a test
    seam — pass a fake and no network is touched."""

    finished = QtCore.Signal(dict)

    def __init__(self, parent=None, check_fn=None):
        super().__init__(parent)
        self._check_fn = check_fn or updater_mod.check_for_update
        self._thread = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run,
                                        daemon=True)
        self._thread.start()

    def _run(self):
        try:
            result = self._check_fn()
        except Exception as exc:  # a checker that raises is unknown
            result = {"state": "unknown", "latest": None,
                      "release": None,
                      "reason": "the update check failed: %s" % exc}
        try:
            self.finished.emit(result)
        except RuntimeError:
            pass  # the window went away mid-check; drop it


class UpdateDownloader(QtCore.QObject):
    """UPD: the download + verify + stage worker. Same shape as
    UpdateChecker: the work runs on a daemon thread, progress
    arrives on the progress signal as (downloaded, total),
    total 0 when the size is unknown, and the outcome on the
    finished signal as {"ok": bool, "staging": str} or
    {"ok": False, "error": "<plain words>"} (or "cancelled":
    True). cancel() stops the download at the next chunk.
    download_fn is a test seam."""

    progress = QtCore.Signal(int, int)
    finished = QtCore.Signal(dict)

    def __init__(self, parent, release, download_fn=None):
        super().__init__(parent)
        self._release = release
        self._download_fn = (download_fn
                             or updater_mod.download_and_stage)
        self._cancelled = False
        self._thread = None

    def cancel(self):
        self._cancelled = True

    def start(self):
        self._thread = threading.Thread(target=self._run,
                                        daemon=True)
        self._thread.start()

    def _on_progress(self, downloaded, total):
        if self._cancelled:
            raise updater_mod.DownloadCancelled()
        try:
            self.progress.emit(downloaded, total or 0)
        except RuntimeError:
            raise updater_mod.DownloadCancelled()

    def _run(self):
        try:
            staging = self._download_fn(
                self._release, progress=self._on_progress)
        except updater_mod.DownloadCancelled:
            result = {"ok": False, "cancelled": True}
        except updater_mod.UpdaterError as exc:
            result = {"ok": False, "error": str(exc)}
        except Exception as exc:
            result = {"ok": False,
                      "error": "The download failed: %s" % exc}
        else:
            result = {"ok": True, "staging": str(staging)}
        try:
            self.finished.emit(result)
        except RuntimeError:
            pass  # the window went away mid-download; drop it


class _QualityControl(QtWidgets.QWidget):
    """UI15's Draft / Balanced / Final / Auto buttons as one
    segmented control.

    It reports no minimum width on purpose. The buttons, the
    longest shadow words, the frame readout, and the counts
    cannot all hold one row in a 900 px window (measured: the
    window minimum would pass 900 px styled and unstyled), so
    a normal minimum here would stop the window shrinking at
    all. Instead the window measures the centre pane and moves
    this whole control to the line under the info row before
    anything could clip, and back into the row, between the
    shadow words and the readout, when there is room again.
    The control is never squeezed into the row it left.
    """

    def minimumSizeHint(self):
        return QtCore.QSize(0, super().sizeHint().height())


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, scene=None, scene_path=None, settings=None):
        super().__init__()
        # UI5 (U31): the [*] placeholder is Qt's modified marker —
        # the window manager shows a * here when isWindowModified()
        # is true. (The em-dash is pre-existing; UI6 owns the
        # visible-text sweep.)
        self.setWindowTitle("Reblend v0.2[*]")
        self.resize(DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT)
        # UI3 (U27): the app icon in the window chrome. Missing file
        # is not an error — the window just has no icon.
        icon_path = app_icon_path()
        if icon_path.exists():
            self.setWindowIcon(QtGui.QIcon(str(icon_path)))
        # UI3 (U5): the QSettings object that remembers the window
        # geometry + splitter positions. main.py passes the app's
        # settings; None means no remembering (tests and verify
        # scripts construct windows without settings, and tests
        # that do care pass an isolated QSettings file).
        self._settings = settings
        self.scene = scene or new_scene()
        self.scene_path = scene_path
        self.selected_id = None
        self._undo_stack = []
        # Redo (T14): the scene as it was before an undo, so redo
        # restores it. Same scene-copy model as undo, same 50 cap.
        # Any new edit clears it — redo only replays undone edits.
        self._redo_stack = []
        self._live_edit_snapshot = None  # pre-edit scene for live controls
        self._playing = False
        self._frame = 0
        # The progress dialog while a video export runs (T15); None
        # otherwise. Held as an attribute so tests and the verify
        # script can press Cancel on it mid-export.
        self._video_progress = None
        # The frame-export progress dialog (UI7); None otherwise.
        # The same pattern as _video_progress.
        self._frame_progress = None
        # UI7 (U16/entry 008): the activity indicator's generation.
        # Every busy-state change bumps it, so the done moment's
        # hide only clears the state it scheduled for — never a
        # newer busy state that started while the moment showed.
        self._busy_generation = 0
        self._done_generation = 0
        # UI7 (entry 008): how many times the video done moment has
        # fired — one per completed export; tests + the verify
        # script count it to prove the moment is one-shot.
        self._video_done_count = 0
        self._refreshing = False
        # C3: whether the measured light cost has already been
        # said in the status bar for this heavy stretch. The cost
        # is re-read on every measured paint, and a warning that
        # repeated itself each time would bury every other
        # message; it says so once when the lights turn heavy
        # and arms again when they stop being heavy.
        self._light_cost_warned = False
        # The emitter editor window (UI2); None until first opened,
        # then one shared instance, re-targeted per emitter.
        self._emitter_editor = None
        # The wheel (R2); None until first opened, then one shared
        # instance, re-opened docked bottom-centre each time. The
        # model is the window's copy of the wheel's pages (page key
        # to (slices, empty-note)); _sync_wheel rebuilds it from
        # the selected material. _wheel_param is the centre dial's
        # binding (the last-touched knob); None binds roughness.
        # _material_advanced is the Simple / Advanced mode (PO3)
        # and _material_look the "Also set look" tick (T19): both
        # session-only, never in the scene. _wheel_search is the
        # wheel search box's text (filters the Style page).
        self._wheel = None
        self._wheel_model = {}
        self._wheel_param = None
        self._wheel_search = ""
        self._material_advanced = False
        self._material_look = False
        # The image-maps dialog (TX); None until first opened,
        # then one shared non-modal instance that follows the
        # selection, so the viewport stays usable (and the maps
        # stay visible) while it is up. The control dicts are
        # filled when it is built; _image_maps_spin_shown holds
        # the value each spin last showed, so a spin only ever
        # writes a value the user actually changed (a stored
        # value past a spin's finite ends, or finer than its
        # decimals, is never clamped or rounded by a focus-out).
        self._image_maps_dialog = None
        self._image_maps_file_labels = {}
        self._image_maps_thumb_labels = {}
        self._image_maps_choose_btns = {}
        self._image_maps_clear_btns = {}
        # P1: the thumbnail bank (materials by picture) and its
        # pump timer. The bank is built lazily on first use; the
        # timer bakes one queued picture at a time while the
        # wheel or the maps dialog is up, so opening either never
        # waits on a page of bakes.
        self._thumb_bank = None
        self._thumb_timer = None
        self._image_maps_spins = {}
        self._image_maps_spin_shown = {}
        self._image_maps_status = None
        self._image_maps_clear_cache_btn = None
        # The centre-pane shortcuts (W/E/R/Q): the wheel disables
        # them while a text field inside it has focus, so typing
        # in the search box never switches the gizmo.
        self._pane_shortcuts = []
        # UPD: the update flow's state. The checker and the
        # downloader live only while their work runs; the
        # release is the one the check found; the restart flag
        # is set when the user says Yes to restarting, and the
        # relaunch helper spawns only when the app is actually
        # quitting (aboutToQuit), so cancelling the
        # unsaved-work prompt leaves no stray relaunch.
        self._update_checker = None
        self._update_manual = False
        self._update_release = None
        self._update_downloader = None
        self._update_progress = None
        self._restart_after_quit = False
        # PKL: the pack manager (§5.1/§5.2). Inert with zero
        # packs installed — the base never depends on a pack.
        # Created before the UI so the Packs menu and the wheel
        # hooks can reach it; packs load after the UI is up,
        # at the end of __init__ (real launches only).
        self._pack_manager = PackManager(self)
        self._packs_menu = None
        self._play_timer = QtCore.QTimer(self)
        self._play_timer.timeout.connect(self._advance_frame)
        self._build_ui()
        # UI3 (U5): reopen where the last run left off, when
        # settings were passed in. No saved values means the
        # default size above stands.
        self._restore_window_state()
        # A scene opened on the command line can carry mesh objects
        # whose files are missing — resolve them before the viewport
        # ever sees the scene. Warnings go to the status bar here
        # (the window is not shown yet, so no dialog); _open_scene
        # shows the dialog as well.
        missing = self._resolve_meshes()
        self._apply_scene_to_ui()
        if missing:
            self.statusBar().showMessage(missing[0])
        self._update_play_timer()
        # UPD: the silent update check — one background check
        # per launch, a few seconds after the window opens so
        # it never slows launch. Up to date (or no network)
        # means nothing happens at all. Off under the test
        # flag (see update_check_enabled).
        if update_check_enabled():
            QtCore.QTimer.singleShot(UPDATE_CHECK_DELAY_MS,
                                     self._start_update_check)
        # PKL: load the enabled packs. Real launches only: a
        # window with settings is the app (main.py passes them);
        # test and verify windows pass none, and the test flag
        # keeps the suite's dozens of windows from loading the
        # user's real packs into screenshots. Tests drive the
        # manager directly with a scratch packs folder.
        if settings is not None and update_check_enabled():
            self._pack_manager.load_enabled_packs()

    def closeEvent(self, event):
        # UI5 (U31): a close from the window system (the X button,
        # Alt+F4) asks about unsaved changes first. A programmatic
        # close() never prompts — there is no user to answer, and
        # the test suite + verify scripts close windows freely
        # (probed: close() gives spontaneous() False). File > Quit
        # prompts through _quit before it ever calls close(). The
        # prompt runs before any cleanup, and a Cancel leaves the
        # window exactly as it was.
        if event.spontaneous() and self.isWindowModified():
            if not self._confirm_unsaved():
                event.ignore()
                return
        self._play_timer.stop()
        if self._emitter_editor is not None:
            self._emitter_editor.close()
        if self._wheel is not None:
            self._wheel.close_wheel()
        # PKL: packs stop with the window — unregister runs and
        # every trace comes out, so nothing outlives the app.
        self._pack_manager.unload_all()
        self._viewport.cleanup_gl()
        # UI3 (U5): remember where the window was for the next run.
        self._save_window_state()
        super().closeEvent(event)

    def _restore_window_state(self):
        """UI3 (U5): restore the saved geometry + splitter positions.
        Nothing saved (or no settings at all) leaves the default
        size and stretch factors in place."""
        if self._settings is None:
            return
        geometry = self._settings.value("window/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        state = self._settings.value("window/splitter")
        if state is not None:
            self._splitter.restoreState(state)
        # R2: the quality mode from the wheel's Depth page, the
        # same one setting UI15's info-row buttons pick. No
        # stored value is a fresh install: Auto. An unknown
        # stored value (an old build, a hand edit) falls back
        # to auto rather than raising.
        mode = self._settings.value("quality/mode", "auto")
        if mode in ("auto", "final", "balanced", "draft"):
            self._viewport.set_quality_mode(mode)
        self._refresh_quality_buttons()

    def _save_window_state(self):
        """UI3 (U5): save the geometry + splitter positions now, and
        flush them to disk so a relaunch reads them back."""
        if self._settings is None:
            return
        self._settings.setValue("window/geometry", self.saveGeometry())
        self._settings.setValue("window/splitter",
                                self._splitter.saveState())
        self._settings.sync()

    # -- layout ----------------------------------------------------------
    def _build_ui(self):
        self._build_menu()
        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_center())
        splitter.addWidget(self._build_right())
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 1)
        # UI3 (U5): kept so the splitter positions can be saved and
        # restored with the window geometry.
        self._splitter = splitter
        main = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(main)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter, 1)
        layout.addWidget(self._build_timeline())
        self.setCentralWidget(main)
        self.statusBar().showMessage("Ready")
        self._build_activity_indicator()

    def _build_activity_indicator(self):
        """UI7 (U16): the busy dot + status text in the status bar.
        Both are permanent widgets, hidden while idle — a hidden
        widget takes no space, so the idle window looks exactly as
        before (the full-window shot stays byte-identical). The
        done timer is a child of the window, so closing the window
        mid-moment destroys it and the hide slot never fires on a
        deleted window."""
        dot = QtWidgets.QLabel()
        dot.setFixedSize(10, 10)
        dot.setStyleSheet(
            f"background-color: {style_mod.BUSY_DOT_COLOR}; border-radius: 5px;")
        dot.hide()
        self._busy_dot = dot
        text = QtWidgets.QLabel()
        text.hide()
        self._busy_text = text
        bar = self.statusBar()
        bar.addPermanentWidget(dot)
        bar.addPermanentWidget(text)
        self._done_timer = QtCore.QTimer(self)
        self._done_timer.setSingleShot(True)
        self._done_timer.timeout.connect(self._hide_done_moment)

    def _set_busy(self, text):
        """UI7 (U16): show the busy dot + status text (plain words).
        Call before a long operation; _clear_busy hides them
        again. The dot is amber while work runs."""
        self._busy_generation += 1
        self._busy_dot.setStyleSheet(
            f"background-color: {style_mod.BUSY_DOT_COLOR}; border-radius: 5px;")
        self._busy_text.setText(text)
        self._busy_dot.show()
        self._busy_text.show()

    def _clear_busy(self):
        """UI7 (U16): hide the busy dot + status text."""
        self._busy_generation += 1
        self._busy_dot.hide()
        self._busy_text.hide()

    def _show_video_done_moment(self):
        """UI7 (entry 008): the video export's one-shot completion
        moment — the dot turns green and the text reads "Video
        saved" for VIDEO_DONE_MS, then hides. One-shot by
        construction: one single-shot timer per call, and the hide
        only clears the state this call scheduled (the generation
        guard), so a busy state that starts while the moment shows
        is never cleared by the moment's timer."""
        self._busy_generation += 1
        self._done_generation = self._busy_generation
        self._video_done_count += 1
        self._busy_dot.setStyleSheet(
            f"background-color: {style_mod.DONE_DOT_COLOR}; border-radius: 5px;")
        self._busy_text.setText("Video saved")
        self._busy_dot.show()
        self._busy_text.show()
        self._done_timer.start(VIDEO_DONE_MS)

    def _hide_done_moment(self):
        """Hide the done moment — only if no newer busy state has
        started since it was scheduled."""
        if self._done_generation != self._busy_generation:
            return
        self._busy_dot.hide()
        self._busy_text.hide()

    def _build_menu(self):
        file_menu = self.menuBar().addMenu("File")
        for label, slot in (("New", self._new_scene),
                            ("Open…", self._open_scene),
                            ("Save", self._save_scene),
                            ("Save As…", self._save_scene_as),
                            ("Import mesh…", self._import_mesh),
                            ("Export mesh…", self._export_mesh),
                            ("Export scene as .obj…",
                             self._export_scene_obj),
                            ("Export mesh as .glb…",
                             self._export_mesh_glb),
                            ("Export scene as .glb…",
                             self._export_scene_glb)):
            action = QtGui.QAction(label, self)
            action.triggered.connect(slot)
            file_menu.addAction(action)
        file_menu.addSeparator()
        render_action = QtGui.QAction("Render still to PNG…", self)
        render_action.triggered.connect(self._render_still)
        file_menu.addAction(render_action)
        export_action = QtGui.QAction("Export frames to folder…", self)
        export_action.triggered.connect(self._export_frames)
        file_menu.addAction(export_action)
        video_action = QtGui.QAction("Export video…", self)
        video_action.triggered.connect(self._export_video)
        file_menu.addAction(video_action)
        file_menu.addSeparator()
        quit_action = QtGui.QAction("Quit", self)
        quit_action.setShortcut(QtGui.QKeySequence.Quit)
        quit_action.triggered.connect(self._quit)
        file_menu.addAction(quit_action)
        edit_menu = self.menuBar().addMenu("Edit")
        undo_action = QtGui.QAction("Undo", self)
        undo_action.setShortcut(QtGui.QKeySequence.Undo)
        undo_action.triggered.connect(self.undo)
        edit_menu.addAction(undo_action)
        redo_action = QtGui.QAction("Redo", self)
        redo_action.setShortcut(QtGui.QKeySequence.Redo)
        redo_action.triggered.connect(self.redo)
        edit_menu.addAction(redo_action)
        # PKL: the Packs menu — the pack list lives here, and
        # packs add their declared menu items here too (a pack
        # adds to the app; it never replaces the app's own
        # menus, §5.2).
        packs_menu = self.menuBar().addMenu("Packs")
        manage_action = QtGui.QAction("Manage packs…", self)
        manage_action.triggered.connect(self._open_packs_dialog)
        packs_menu.addAction(manage_action)
        packs_menu.addSeparator()
        self._packs_menu = packs_menu
        # UPD: the Help menu starts here with the update check.
        # UI4 adds the How to Use index to this menu; it keeps
        # this entry where it is.
        help_menu = self.menuBar().addMenu("Help")
        check_action = QtGui.QAction("Check for updates…", self)
        check_action.triggered.connect(self._on_check_updates_menu)
        help_menu.addAction(check_action)
        self._check_updates_action = check_action

    def _build_left(self):
        pane = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(pane)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(QtWidgets.QLabel("Objects"))
        self._outliner = QtWidgets.QListWidget()
        self._outliner.currentItemChanged.connect(self._on_outliner_changed)
        # Double-clicking an emitter opens its editor (UI2); other
        # objects ignore a double-click.
        self._outliner.itemDoubleClicked.connect(
            self._on_outliner_double_clicked)
        layout.addWidget(self._outliner, 1)
        layout.addWidget(QtWidgets.QLabel("Add"))
        grid = QtWidgets.QGridLayout()
        for i, shape in enumerate(("box", "sphere", "cylinder", "cone",
                                   "torus", "plane")):
            btn = QtWidgets.QPushButton(shape.capitalize())
            btn.clicked.connect(lambda _c=False, s=shape: self._add_object(s))
            grid.addWidget(btn, i // 2, i % 2)
        # Emitter (UI2): without this, emitters cannot be created in
        # the app at all — they only arrived from a loaded scene.
        self._add_emitter_btn = QtWidgets.QPushButton("Emitter")
        self._add_emitter_btn.clicked.connect(self._add_emitter)
        grid.addWidget(self._add_emitter_btn, 3, 0)
        # Lights (C3): one menu button in the grid cell beside
        # Emitter, so the pane asks for no more height or width
        # than it already did and the outliner keeps every row
        # it had on a 1366x768 screen. The five types are the
        # menu; nothing is picked by default.
        self._add_light_menu = QtWidgets.QMenu(self)
        self._add_light_menu.setToolTipsVisible(True)
        self._add_light_actions = {}
        for light_type, label in LIGHT_TYPE_DISPLAY:
            action = QtGui.QAction(label, self)
            action.setData(light_type)
            action.setToolTip({
                "sun": "Add a sun. It shines one way everywhere, "
                       "and rotation aims it.",
                "point": "Add a point light. It shines every way "
                         "from one spot.",
                "spot": "Add a spot light. It shines in a cone, "
                        "and rotation aims it.",
                "disc": "Add an area disc. It shines softly "
                        "from one face, and rotation aims it. "
                        "Area lights do not make shadows.",
                "sphere": "Add an area sphere. It shines softly "
                          "every way. Area lights do not make "
                          "shadows.",
            }[light_type])
            action.triggered.connect(
                lambda _checked=False, t=light_type: self._add_light(t))
            self._add_light_actions[light_type] = action
            self._add_light_menu.addAction(action)
        self._add_light_btn = QtWidgets.QPushButton("Light")
        self._add_light_btn.setToolTip(
            "Add a sun, point, spot, area disc, or area sphere. "
            "It lands in the "
            "object list, selected, with its controls in the "
            "inspector.")
        self._add_light_btn.setMenu(self._add_light_menu)
        grid.addWidget(self._add_light_btn, 3, 1)
        layout.addLayout(grid)
        row = QtWidgets.QHBoxLayout()
        dup_btn = QtWidgets.QPushButton("Duplicate")
        dup_btn.clicked.connect(self._duplicate_selected)
        del_btn = QtWidgets.QPushButton("Delete")
        del_btn.clicked.connect(self._delete_selected)
        row.addWidget(dup_btn)
        row.addWidget(del_btn)
        layout.addLayout(row)
        return pane

    def _build_center(self):
        pane = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(pane)
        layout.setContentsMargins(6, 6, 6, 6)
        self._viewport = Viewport()
        self._viewport.object_selected.connect(self._on_viewport_selected)
        # Live measurements (UI10): the FPS readout follows the
        # viewport's rolling average, one label update per paint.
        self._viewport.frame_stats_changed.connect(
            self._refresh_frame_stats)
        # Live inspector during a gizmo drag (T13): the viewport fires
        # transform_changed on every drag step, and the inspector
        # re-reads the object. _refresh_inspector sets _refreshing
        # while it writes the spin boxes, so the values cannot feed
        # back into _on_transform_edited.
        self._viewport.transform_changed.connect(self._refresh_inspector)
        # Gizmo-drag undo (T14): one undo step per drag gesture, via
        # the existing live-edit pattern — arm on drag start (the
        # snapshot holds the pre-drag scene), commit on release.
        self._viewport.gizmo_drag_started.connect(self._arm_live_edit)
        self._viewport.gizmo_drag_finished.connect(self._commit_live_edit)
        self._viewport.gizmo_drag_finished.connect(self._refresh_counts)
        self._viewport.edit_selection_changed.connect(
            self._sync_edit_controls)
        self._viewport.knife_status.connect(
            self.statusBar().showMessage)
        self._viewport.knife_finished.connect(self._on_knife_finished)
        # Gizmo toolbar (T12): mode buttons above the viewport + W/E/R
        # shortcuts (Blender convention). The shortcuts live on the
        # centre pane with WidgetWithChildrenShortcut, so they fire
        # when the viewport or the camera row has focus — and never
        # while the user is typing a name or a number in another pane.
        gizmo_row = QtWidgets.QHBoxLayout()
        gizmo_row.setSpacing(4)
        self._mode_buttons = {}
        mode_group = QtWidgets.QButtonGroup(self)
        mode_group.setExclusive(True)
        for mode, label, tip in (
                ("object", "Object", "Work with whole objects."),
                ("edit", "Edit", "Edit vertices, edges, and faces. Press Tab.")):
            btn = QtWidgets.QPushButton(label)
            btn.setToolTip(tip)
            btn.setCheckable(True)
            btn.setChecked(mode == "object")
            btn.clicked.connect(
                lambda _c=False, m=mode: self._set_work_mode(m))
            mode_group.addButton(btn)
            self._mode_buttons[mode] = btn
            gizmo_row.addWidget(btn)
        self._gizmo_buttons = {}
        group = QtWidgets.QButtonGroup(self)
        group.setExclusive(True)
        for mode, label, key, tip in (
                ("move", "Move (W)", "W",
                 "Move the selected object. Press W."),
                ("rotate", "Rotate (E)", "E",
                 "Rotate the selected object. Press E."),
                ("scale", "Scale (R)", "R",
                 "Scale the selected object. Press R.")):
            btn = QtWidgets.QPushButton(label)
            btn.setToolTip(tip)
            btn.setCheckable(True)
            btn.setChecked(mode == "move")
            btn.clicked.connect(
                lambda _c=False, m=mode: self._set_gizmo_mode(m))
            group.addButton(btn)
            self._gizmo_buttons[mode] = btn
            gizmo_row.addWidget(btn)
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), pane)
            shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(
                lambda m=mode: self._set_gizmo_mode(m))
            self._pane_shortcuts.append(shortcut)
        # The wheel (R2): Q opens it, docked bottom-centre over
        # the viewport. Same pane context as W/E/R — it fires
        # when the viewport or the camera row has focus, never
        # while typing in another pane. The wheel disables these
        # shortcuts while one of its own text fields has focus
        # (see _on_wheel_text_focus).
        wheel_shortcut = QtGui.QShortcut(QtGui.QKeySequence("Q"), pane)
        wheel_shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        wheel_shortcut.activated.connect(self._toggle_wheel)
        self._pane_shortcuts.append(wheel_shortcut)
        self._center_pane = pane
        for key, slot in (
                ("Tab", self._toggle_edit_mode),
                ("1", lambda: self._set_element_mode("vertex")),
                ("2", lambda: self._set_element_mode("edge")),
                ("3", lambda: self._set_element_mode("face")),
                ("B", self._toggle_box_select),
                # SHD: Z steps the viewport shading mode. Same pane
                # context as the rest, so it never fires while a
                # name or a number is being typed, and Ctrl+Z stays
                # Undo — a plain Z is a different sequence.
                ("Z", self._cycle_shading_mode),
                ("X", self._delete_edit_selection),
                ("Delete", self._delete_edit_selection)):
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), pane)
            shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)
            self._pane_shortcuts.append(shortcut)
        gizmo_row.addStretch(1)
        layout.addLayout(gizmo_row)
        self._edit_row = QtWidgets.QWidget()
        edit_layout = QtWidgets.QHBoxLayout(self._edit_row)
        edit_layout.setContentsMargins(0, 0, 0, 0)
        edit_layout.setSpacing(4)
        self._element_buttons = {}
        element_group = QtWidgets.QButtonGroup(self)
        element_group.setExclusive(True)
        for mode, label in (("vertex", "Vertex (1)"),
                            ("edge", "Edge (2)"),
                            ("face", "Face (3)")):
            btn = QtWidgets.QPushButton(label)
            btn.setCheckable(True)
            btn.setChecked(mode == "vertex")
            btn.setToolTip(f"Select {mode}s in the viewport.")
            btn.clicked.connect(
                lambda _c=False, m=mode: self._set_element_mode(m))
            element_group.addButton(btn)
            self._element_buttons[mode] = btn
            edit_layout.addWidget(btn)
        self._box_select_btn = QtWidgets.QPushButton("Box select (B)")
        self._box_select_btn.setCheckable(True)
        self._box_select_btn.setToolTip(
            "Drag a box in the viewport. Shift adds to the selection.")
        self._box_select_btn.clicked.connect(
            lambda checked=False: self._viewport.set_box_select_enabled(
                checked))
        edit_layout.addWidget(self._box_select_btn)
        clear_btn = QtWidgets.QPushButton("Clear")
        clear_btn.setToolTip("Clear the element selection.")
        clear_btn.clicked.connect(self._viewport.clear_edit_selection)
        edit_layout.addWidget(clear_btn)
        self._delete_elements_btn = QtWidgets.QPushButton("Delete selected")
        self._delete_elements_btn.setToolTip(
            "Delete the selected elements. Press X or Delete.")
        self._delete_elements_btn.clicked.connect(
            self._delete_edit_selection)
        edit_layout.addWidget(self._delete_elements_btn)
        self._edit_status = QtWidgets.QLabel("Nothing selected")
        edit_layout.addWidget(self._edit_status, 1)
        self._edit_row.hide()
        layout.addWidget(self._edit_row)
        layout.addWidget(self._build_build_row())
        layout.addWidget(self._viewport, 1)
        cam_row = QtWidgets.QHBoxLayout()
        frame_btn = QtWidgets.QPushButton("Frame")
        frame_btn.clicked.connect(self._viewport.frame)
        cam_row.addWidget(frame_btn)
        # Viewport shading (SHD): one picker in the camera row,
        # under the viewport it changes. It lives here, not in the
        # gizmo row above, on purpose: that row already sets the
        # centre pane's minimum width, and one more control there
        # would push the window's minimum past a remembered 900 px
        # geometry. This row has the room. Shaded is picked at
        # launch, always; the mode is session view state, never
        # scene data and never remembered.
        self._shading_combo = QtWidgets.QComboBox()
        for mode, label in (("wireframe", "Wireframe"),
                            ("solid", "Solid"),
                            ("shaded", "Shaded"),
                            ("matcap", "Matcap")):
            self._shading_combo.addItem(label, mode)
        self._shading_combo.setCurrentIndex(
            self._shading_combo.findData("shaded"))
        self._shading_combo.setToolTip(
            "How the viewport draws the scene. Wireframe shows the "
            "mesh edges, Solid is fast flat colour, Shaded is the "
            "full materials, Matcap is studio light for reading "
            "form. Press Z to step through them. Renders and "
            "exports always use Shaded.")
        self._shading_combo.currentIndexChanged.connect(
            lambda _index: self._set_shading_mode(
                self._shading_combo.currentData()))
        cam_row.addWidget(self._shading_combo)
        self._camera_combo = QtWidgets.QComboBox()
        self._camera_combo.currentIndexChanged.connect(self._on_camera_chosen)
        cam_row.addWidget(self._camera_combo, 1)
        save_cam_btn = QtWidgets.QPushButton("Save camera")
        save_cam_btn.clicked.connect(self._save_camera)
        cam_row.addWidget(save_cam_btn)
        layout.addLayout(cam_row)
        info_row = QtWidgets.QHBoxLayout()
        self._tri_label = QtWidgets.QLabel("")
        # SH5: the counts are the one part of this row that can
        # grow without end, so they wrap when a narrow window
        # needs the room instead of clipping the shadow label
        # or the frame readout, or forcing the window wider.
        self._tri_label.setWordWrap(True)
        info_row.addWidget(self._tri_label, 1)
        # SH5: the current ladder rung in plain words, display
        # only — no new setting. It shows the viewport's own
        # level from the first paint, moves in the same call
        # that steps the tuner or pins a mode, and an export's
        # temporary top level never touches it.
        self._quality_label = QtWidgets.QLabel(
            self._viewport.quality_label())
        self._quality_label.setToolTip(
            "The shadow level the viewport is using right now. "
            "It steps down on its own when frames run slow and "
            "back up when they are fast, and Draft, Balanced, "
            "and Final pin it. Renders and exports always use "
            "the top level.")
        info_row.addWidget(self._quality_label)
        self._viewport.quality_level_changed.connect(
            self._refresh_quality_label)
        # Live measurements (UI10): the measured FPS + ms/frame
        # readout, next to the object/triangle counts. Hidden until
        # the viewport has measured enough paints — a hidden widget
        # takes no space, so the row looks exactly as before until
        # the first real numbers arrive.
        self._frame_stats_label = QtWidgets.QLabel("")
        self._frame_stats_label.setVisible(False)
        info_row.addWidget(self._frame_stats_label)
        self._info_row = info_row
        layout.addLayout(info_row)
        # UI15: one tap trades the picture for speed, right in
        # this row between the shadow words and the readout.
        # This is the same one setting the wheel's Depth page
        # already picks (R2) — the viewport's mode, persisted
        # in QSettings — never a second one: every surface goes
        # through _apply_quality_mode, which puts them all back
        # in step. Draft, Balanced, and Final pin rungs 4, 1,
        # and 0 until the user picks again; Auto is the tuner,
        # free across all six rungs, and the fresh-install
        # default. A pick is app state only: no scene change,
        # no undo step, no unsaved mark, and renders and
        # exports still use the top level.
        self._quality_control = _QualityControl()
        self._quality_control.setObjectName("qualityControl")
        control_row = QtWidgets.QHBoxLayout(self._quality_control)
        control_row.setContentsMargins(0, 0, 0, 0)
        control_row.setSpacing(0)
        self._quality_buttons = {}
        quality_group = QtWidgets.QButtonGroup(self)
        quality_group.setExclusive(True)
        for mode, label, tip in (
                ("draft", "Draft",
                 "Fastest. Shadows off and a smaller picture, "
                 "until you pick again. Renders and exports "
                 "still use the top level."),
                ("balanced", "Balanced",
                 "A full-size picture with high shadows, until "
                 "you pick again. Renders and exports still "
                 "use the top level."),
                ("final", "Final",
                 "Sharpest. Full shadows and a full-size "
                 "picture, until you pick again."),
                ("auto", "Auto",
                 "Reblend steps the shadows and the picture "
                 "size down when frames run slow and back up "
                 "when they are fast. Renders and exports "
                 "still use the top level.")):
            btn = QtWidgets.QPushButton(label)
            btn.setCheckable(True)
            btn.setToolTip(tip)
            btn.clicked.connect(
                lambda _checked=False, m=mode:
                self._apply_quality_mode(m))
            quality_group.addButton(btn)
            self._quality_buttons[mode] = btn
            control_row.addWidget(btn)
        self._refresh_quality_buttons()
        # The line the control wraps to when the centre pane is
        # too narrow for the whole row (see _QualityControl).
        # Hidden while the control sits in the row, so a normal
        # window looks exactly like one info row.
        self._quality_wrap = QtWidgets.QWidget()
        wrap_row = QtWidgets.QHBoxLayout(self._quality_wrap)
        wrap_row.setContentsMargins(0, 0, 0, 0)
        wrap_row.addStretch(1)
        wrap_row.addWidget(self._quality_control)
        self._quality_inline = False
        layout.addWidget(self._quality_wrap)
        pane.installEventFilter(self)
        # The soft-budget warning gets its own line, only while
        # it has something to say (SH5): in the row it was the
        # longest text there, and a heavy scene in a narrow
        # window would have squeezed the counts, the shadow
        # label, and the frame readout into clips.
        self._budget_label = QtWidgets.QLabel("")
        self._budget_label.setWordWrap(True)
        self._budget_label.setVisible(False)
        layout.addWidget(self._budget_label)
        return pane

    def _build_build_row(self):
        """The mesh construction row (M3), under the edit row and
        over the viewport it works on. Edit mode only, hidden the
        rest of the time, so Object mode looks exactly as before.

        Extrude and Inset stand out as buttons because they are
        the tools a shape is mostly built with; every tool, those
        two included, is also in the Build menu, and Join is its
        own menu because it needs an object picked. Eight buttons
        beside the Amount would push the centre pane's minimum
        past the edit row's, and the window's minimum with it:
        this row stays narrower than the edit row above it, so
        entering Edit mode asks for no more width than M1 did.
        No tool gets a letter shortcut: E already means Rotate
        in this pane, and a second meaning for one key is a trap.
        The buttons stay clickable with nothing selected, so a
        click says in plain words what the tool needs instead of
        sitting greyed out with no reason given.
        """
        self._build_row = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self._build_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        amount_tip = ("How far the mesh tools go, in centimeters: "
                      "Extrude, Inset, and Duplicate distance, bevel "
                      "width, a loop cut from the edge middle, and "
                      "the proportional radius. Drag the slider, or "
                      "type any amount in the box. Changing it "
                      "changes nothing until a tool runs.")
        amount_label = QtWidgets.QLabel("Amount")
        amount_label.setToolTip(amount_tip)
        row.addWidget(amount_label)
        # Tenths of a centimetre, so the slider and the one-decimal
        # spin always say the same amount inside the slider's reach.
        self._build_amount_slider = QtWidgets.QSlider(
            QtCore.Qt.Horizontal)
        reach = int(BUILD_AMOUNT_SLIDER_CM * 10)
        self._build_amount_slider.setRange(-reach, reach)
        self._build_amount_slider.setSingleStep(10)
        self._build_amount_slider.setPageStep(100)
        self._build_amount_slider.setMinimumWidth(80)
        self._build_amount_slider.setValue(
            int(BUILD_AMOUNT_DEFAULT_CM * 10))
        self._build_amount_slider.setToolTip(amount_tip)
        row.addWidget(self._build_amount_slider, 1)
        self._build_amount_spin = QtWidgets.QDoubleSpinBox()
        self._build_amount_spin.setRange(-BUILD_AMOUNT_SPIN_CM,
                                         BUILD_AMOUNT_SPIN_CM)
        self._build_amount_spin.setDecimals(1)
        self._build_amount_spin.setSingleStep(1.0)
        self._build_amount_spin.setSuffix(" cm")
        self._build_amount_spin.setValue(BUILD_AMOUNT_DEFAULT_CM)
        self._build_amount_spin.setToolTip(amount_tip)
        amount_label.setBuddy(self._build_amount_spin)
        row.addWidget(self._build_amount_spin)
        self._build_amount_controls = {
            "label": amount_label,
            "slider": self._build_amount_slider,
            "spin": self._build_amount_spin,
        }
        self._build_amount_slider.valueChanged.connect(
            self._on_build_amount_slider)
        self._build_amount_spin.valueChanged.connect(
            self._on_build_amount_spin)

        self._build_actions = {}
        self._build_tools_menu = QtWidgets.QMenu(self)
        self._build_tools_menu.setToolTipsVisible(True)
        for name, label, tip in (
                ("extrude", "Extrude",
                 "Pull the selected faces out by the Amount. "
                 "A negative Amount pushes them in."),
                ("inset", "Inset",
                 "Shrink the selected faces in by the Amount, "
                 "with a new border around them. The Amount must "
                 "be above zero."),
                ("merge", "Merge",
                 "Weld the selected vertices into one vertex at "
                 "their middle."),
                ("subdivide", "Subdivide",
                 "Split each selected face into smaller faces."),
                ("duplicate", "Duplicate",
                 "Copy the selected faces inside this object. "
                 "The copy moves by the Amount along X, so it "
                 "stands clear of the original and the gizmo "
                 "can move it."),
                ("separate", "Separate",
                 "Move the selected faces into a new object. "
                 "This object keeps the rest."),
                ("create_face", "Make face",
                 "Make a face from the selected vertices or "
                 "edges. If the selection cannot make one, "
                 "nothing changes.")):
            action = QtGui.QAction(label, self)
            action.setToolTip(tip)
            action.setData(name)
            action.triggered.connect(
                lambda _checked=False, n=name: self._apply_mesh_tool(n))
            self._build_actions[name] = action
            self._build_tools_menu.addAction(action)

        self._build_buttons = {}
        for name in ("extrude", "inset"):
            action = self._build_actions[name]
            btn = QtWidgets.QPushButton(action.text())
            btn.setToolTip(action.toolTip())
            btn.clicked.connect(
                lambda _checked=False, n=name: self._apply_mesh_tool(n))
            self._build_buttons[name] = btn
            row.addWidget(btn)
        build_btn = QtWidgets.QPushButton("Build")
        build_btn.setToolTip(
            "Every mesh tool: Extrude, Inset, Merge, Subdivide, "
            "Duplicate, Separate, and Make face.")
        build_btn.setMenu(self._build_tools_menu)
        self._build_buttons["build"] = build_btn
        row.addWidget(build_btn)

        # M4 precision, in this row and nowhere else: one menu
        # button, so the viewport keeps its height and the row
        # stays one row. The slider gives up the width, not the
        # centre pane. Tools that run at once, the knife that
        # waits for two clicks, and the session choices a gizmo
        # drag reads all live here, grouped the way they are used.
        self._precision_actions = {}
        self._precision_menu = QtWidgets.QMenu(self)
        self._precision_menu.setToolTipsVisible(True)

        def precision_action(name, label, tip, menu=None):
            action = QtGui.QAction(label, self)
            action.setToolTip(tip)
            action.setData(name)
            action.triggered.connect(
                lambda _checked=False, n=name:
                self._start_knife() if n == "knife"
                else self._apply_mesh_tool(n))
            self._precision_actions[name] = action
            (menu or self._precision_menu).addAction(action)
            return action

        precision_action(
            "loop_cut", "Loop cut",
            "Cut a loop all the way around the shape, square to "
            "the one selected edge. The Amount is centimetres "
            "from the edge middle, so zero cuts the middle.")
        precision_action(
            "knife", "Knife",
            "Cut the selected faces along a straight line. Click "
            "two points on them in the viewport. Escape stops.")
        precision_action(
            "bevel", "Bevel",
            "Chamfer the selected edges. The Amount is the bevel "
            "width in centimetres, measured into each face "
            "beside the edge.")
        self._precision_menu.addSeparator()
        self._proportional_action = QtGui.QAction(
            "Proportional editing", self)
        self._proportional_action.setCheckable(True)
        self._proportional_action.setToolTip(
            "A gizmo drag also moves nearby vertices, less the "
            "farther away they are. The Amount is the radius in "
            "centimetres.")
        self._proportional_action.triggered.connect(
            self._on_proportional_toggled)
        self._precision_menu.addAction(self._proportional_action)
        self._pivot_actions = {}
        self._orientation_actions = {}
        self._precision_menus = {}
        for key, label, choices, store, slot in (
                ("pivot", "Pivot",
                 (("selection", "Selection centre",
                   "Turn and scale around the middle of the "
                   "selected vertices."),
                  ("bounds", "Bounds centre",
                   "Turn and scale around the middle of the box "
                   "around the selection."),
                  ("origin", "Object origin",
                   "Turn and scale around the point the object "
                   "was built on.")),
                 self._pivot_actions, self._set_edit_pivot),
                ("orientation", "Axes",
                 (("world", "World",
                   "The edit gizmo uses the scene axes."),
                  ("local", "Local",
                   "The edit gizmo uses the object axes, turned "
                   "with the object.")),
                 self._orientation_actions,
                 self._set_edit_orientation)):
            menu = self._precision_menu.addMenu(label)
            menu.setToolTipsVisible(True)
            self._precision_menus[key] = menu
            group = QtGui.QActionGroup(self)
            group.setExclusive(True)
            for name, text, tip in choices:
                action = QtGui.QAction(text, self)
                action.setCheckable(True)
                action.setToolTip(tip)
                action.setData(name)
                action.setChecked(name in ("selection", "world"))
                action.triggered.connect(
                    lambda _checked=False, n=name, f=slot: f(n))
                group.addAction(action)
                store[name] = action
                menu.addAction(action)
        snap_menu = self._precision_menu.addMenu("Snap selection")
        snap_menu.setToolTipsVisible(True)
        self._precision_menus["snap"] = snap_menu
        for target in ("vertex", "edge", "face"):
            precision_action(
                f"snap_{target}", f"To nearest {target}",
                f"Move the whole selection so its centre lands on "
                f"the nearest {target} it does not touch. Its "
                f"shape does not change.", snap_menu)
        self._precision_menu.addSeparator()
        precision_action(
            "recalculate", "Recalculate normals",
            "Make every connected surface face one way, outward "
            "when the shape is closed.")
        precision_action(
            "flip", "Flip faces",
            "Turn the selected faces the other way round.")
        precision_action(
            "shade_smooth", "Shade smooth",
            "Shade the selected faces smooth across their "
            "vertices, keeping their texture seams.")
        precision_action(
            "shade_flat", "Shade flat",
            "Shade each selected face flat, with a normal of "
            "its own.")
        self._precision_button = QtWidgets.QPushButton("Precision")
        self._precision_button.setToolTip(
            "Loop cut, Knife, Bevel, proportional editing, pivot "
            "and axes, snapping, normals, and smooth or flat "
            "shading.")
        self._precision_button.setMenu(self._precision_menu)
        row.addWidget(self._precision_button)
        # Join picks from the scene as it is when the menu opens,
        # so the menu is filled on the way up, never kept in step
        # behind the user's back.
        self._join_menu = QtWidgets.QMenu(self)
        self._join_menu.setToolTipsVisible(True)
        self._join_actions = {}
        self._join_menu.aboutToShow.connect(self._refresh_join_menu)
        join_btn = QtWidgets.QPushButton("Join")
        join_btn.setToolTip(
            "Join another object into this one, where it stands. "
            "Both objects need the same material and no "
            "animation keys.")
        join_btn.setMenu(self._join_menu)
        self._build_buttons["join"] = join_btn
        row.addWidget(join_btn)
        self._build_row.hide()
        return self._build_row

    @staticmethod
    def _help(key):
        # A plain-words line under a field (U20), muted so it reads
        # as help, not as another control. Word-wrapped: the
        # inspector is narrow and the lines are sentences.
        label = QtWidgets.QLabel(FIELD_HELP[key])
        label.setWordWrap(True)
        label.setStyleSheet(f"color: {style_mod.MUTED};")
        return label

    def _build_right(self):
        # Inspector (UI1): collapsible sections inside a scroll area,
        # so the pane can grow without crowding the window.
        # Always-visible sections: Object, Transform. The Material
        # section is gone (R2): the wheel is the material editor,
        # and the inspector keeps only a one-line summary plus an
        # "Edit material" button that opens it. Just-in-time
        # sections (entry 004): Light (light objects only, C3,
        # under the transform that aims one), Emitter (emitter
        # objects only), Physics (objects with physics enabled,
        # nothing yet, T20 fills it).
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        # The pane must never squeeze below the width its content
        # needs: with no horizontal scrollbar, a narrower pane would
        # clip the spin boxes and the help lines instead of
        # scrolling. 250 px holds the three-spin rows at their
        # minimum width with room to spare.
        scroll.setMinimumWidth(250)
        self._inspector_scroll = scroll
        inner = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(inner)
        layout.setContentsMargins(6, 6, 6, 6)
        # PKL: pack inspector sections join this layout, above
        # the stretch (see _add_pack_section).
        self._inspector_layout = layout
        layout.addWidget(QtWidgets.QLabel("Inspector"))
        self._sections = {}
        self._section_conditions = {}
        self._build_film_section(layout)
        self._build_object_section(layout)
        self._build_transform_section(layout)
        self._build_light_section(layout)
        self._build_material_summary(layout)
        self._build_emitter_section(layout)
        self._build_physics_section(layout)
        layout.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def _build_film_section(self, layout):
        # C4, until R4 gives Render its own workspace: the scene
        # picture controls sit at the top of the inspector, where
        # they are reachable with nothing selected and never hide
        # behind an object type. Collapsing the section gives the
        # room back to Object and Transform.
        section = CollapsibleSection("Look and export")
        self._sections["film"] = section
        layout.addWidget(section)
        body = section.body_layout
        body.addWidget(QtWidgets.QLabel("Look"))
        self._film_look_combo = QtWidgets.QComboBox()
        for key, label in FILM_LOOKS:
            self._film_look_combo.addItem(label, key)
        self._film_look_combo.setToolTip(FIELD_HELP["film_look"])
        self._film_look_combo.currentIndexChanged.connect(
            self._on_film_look_changed)
        body.addWidget(self._film_look_combo)
        body.addWidget(self._help("film_look"))
        body.addWidget(QtWidgets.QLabel("Exposure"))
        row = QtWidgets.QHBoxLayout()
        # Hundredths of a stop. -3..+3 is only the drag travel:
        # the text box beside it is the real entry and takes any
        # finite number, so Qt spin-box ends never become a
        # Reblend cap. A typed value past the travel leaves the
        # slider at that end and keeps the typed stops exactly.
        self._film_exposure_slider = QtWidgets.QSlider(
            QtCore.Qt.Horizontal)
        self._film_exposure_slider.setRange(-300, 300)
        self._film_exposure_slider.setSingleStep(5)
        self._film_exposure_slider.setPageStep(50)
        self._film_exposure_slider.setToolTip(
            FIELD_HELP["film_exposure"])
        self._film_exposure_slider.valueChanged.connect(
            self._on_film_exposure_slider)
        self._film_exposure_slider.sliderReleased.connect(
            self._commit_live_edit)
        row.addWidget(self._film_exposure_slider, 1)
        self._film_exposure_edit = QtWidgets.QLineEdit("0.0")
        self._film_exposure_edit.setMaximumWidth(76)
        self._film_exposure_edit.setAlignment(QtCore.Qt.AlignRight)
        self._film_exposure_edit.setToolTip(
            FIELD_HELP["film_exposure"])
        self._film_exposure_edit.editingFinished.connect(
            self._on_film_exposure_typed)
        row.addWidget(self._film_exposure_edit)
        row.addWidget(QtWidgets.QLabel("stops"))
        body.addLayout(row)
        body.addWidget(self._help("film_exposure"))
        self._film_transparent_check = QtWidgets.QCheckBox(
            "Transparent PNG background")
        self._film_transparent_check.setToolTip(
            FIELD_HELP["film_transparent"])
        self._film_transparent_check.toggled.connect(
            self._on_film_transparent_changed)
        body.addWidget(self._film_transparent_check)
        body.addWidget(self._help("film_transparent"))

    def _stored_film(self):
        """The film dict an edit writes into, whole. Call only
        after undo is armed or pushed."""
        self.scene["film"] = film_settings(self.scene)
        return self.scene["film"]

    def _refresh_film_controls(self):
        film = film_settings(self.scene)
        self._refreshing = True
        try:
            index = self._film_look_combo.findData(film["look"])
            if index >= 0:
                self._film_look_combo.setCurrentIndex(index)
            self._film_exposure_slider.setValue(max(
                -300, min(300, round(film["exposure_stops"] * 100))))
            self._film_exposure_edit.setText(
                repr(film["exposure_stops"]))
            self._film_transparent_check.setChecked(
                film["transparent_background"])
        finally:
            self._refreshing = False

    def _on_film_look_changed(self, index):
        if self._refreshing:
            return False
        key = self._film_look_combo.itemData(index)
        if key not in dict(FILM_LOOKS) \
                or film_settings(self.scene)["look"] == key:
            return False
        self._push_undo()
        self._stored_film()["look"] = key
        self._viewport.update()
        self.statusBar().showMessage(
            f"{self._film_look_combo.currentText()} look")
        return True

    def _on_film_exposure_slider(self, value):
        if self._refreshing:
            return False
        stops = value / 100.0
        if film_settings(self.scene)["exposure_stops"] == stops:
            return False
        self._arm_live_edit()
        self._stored_film()["exposure_stops"] = stops
        self._film_exposure_edit.setText(repr(stops))
        self._viewport.update()
        if not self._film_exposure_slider.isSliderDown():
            # A keyboard step is a finished change of its own; a
            # mouse drag commits once, on release.
            self._commit_live_edit()
        return True

    def _on_film_exposure_typed(self):
        if self._refreshing:
            return False
        try:
            stops = float(self._film_exposure_edit.text().strip())
        except (TypeError, ValueError, OverflowError):
            stops = None
        if stops is None or not math.isfinite(stops):
            self._refresh_film_controls()
            self.statusBar().showMessage(
                "Exposure needs a number of stops, like 1 or -2.5")
            return False
        if film_settings(self.scene)["exposure_stops"] == stops:
            self._refresh_film_controls()
            return False
        self._push_undo()
        self._stored_film()["exposure_stops"] = stops
        self._refresh_film_controls()
        self._viewport.update()
        return True

    def _on_film_transparent_changed(self, checked):
        if self._refreshing or film_settings(
                self.scene)["transparent_background"] == bool(checked):
            return False
        self._push_undo()
        self._stored_film()["transparent_background"] = bool(checked)
        self.statusBar().showMessage(
            "Transparent PNG background on" if checked
            else "Transparent PNG background off")
        return True

    def _build_object_section(self, layout):
        section = CollapsibleSection("Object")
        self._sections["object"] = section
        layout.addWidget(section)
        body = section.body_layout
        body.addWidget(QtWidgets.QLabel("Name"))
        self._name_edit = QtWidgets.QLineEdit()
        self._name_edit.editingFinished.connect(self._on_name_edited)
        body.addWidget(self._name_edit)
        body.addWidget(self._help("name"))
        self._cast_check = QtWidgets.QCheckBox("Cast shadow")
        self._cast_check.toggled.connect(self._on_cast_shadow_changed)
        body.addWidget(self._cast_check)
        body.addWidget(self._help("cast_shadow"))
        self._receive_check = QtWidgets.QCheckBox("Receive shadow")
        self._receive_check.toggled.connect(self._on_receive_shadow_changed)
        body.addWidget(self._receive_check)
        body.addWidget(self._help("receive_shadow"))

    def _build_transform_section(self, layout):
        section = CollapsibleSection("Transform")
        self._sections["transform"] = section
        layout.addWidget(section)
        body = section.body_layout
        self._spins = {}
        for group in ("position", "rotation", "scale"):
            body.addWidget(QtWidgets.QLabel(group.capitalize()))
            row = QtWidgets.QHBoxLayout()
            for axis in ("x", "y", "z"):
                row.addWidget(QtWidgets.QLabel(axis.upper()))
                spin = QtWidgets.QDoubleSpinBox()
                # Narrow by design: three spins plus their axis
                # labels share one row in a ~250 px pane. At 48 px
                # each the row fits with room to spare; a wider
                # minimum would push the inner widget past the
                # pane and clip the Z spin (no horizontal scrollbar).
                spin.setMinimumWidth(48)
                spin.setRange(-100000.0, 100000.0)
                spin.setDecimals(1)
                spin.setSingleStep(10.0 if group != "scale" else 0.1)
                spin.valueChanged.connect(
                    lambda _v, g=group, a=axis: self._on_transform_edited(g, a))
                spin.editingFinished.connect(self._commit_live_edit)
                self._spins[(group, axis)] = spin
                row.addWidget(spin)
            body.addLayout(row)
            body.addWidget(self._help(group))

    def _build_light_section(self, layout):
        # Just-in-time (C3, entry 004): only light objects have
        # one, under the Transform section because rotation is
        # what aims a sun or a spot. The rows are data
        # (inspector_data.LIGHT_UI), so the labels, ranges, and
        # which type each number applies to live in one place.
        # A row that does not apply to the picked type stays
        # visible but disabled, the emitter editor's rule, so
        # the layout never jumps and the stored number is still
        # there to read. The pane scrolls, so the section costs
        # the window no height on a 1366x768 screen.
        section = CollapsibleSection("Light")
        self._sections["light"] = section
        self._section_conditions["light"] = _is_light
        layout.addWidget(section)
        body = section.body_layout
        body.addWidget(QtWidgets.QLabel("Type"))
        self._light_type_combo = QtWidgets.QComboBox()
        for light_type, label in LIGHT_TYPE_DISPLAY:
            self._light_type_combo.addItem(label, light_type)
        self._light_type_combo.currentIndexChanged.connect(
            self._on_light_type_changed)
        body.addWidget(self._light_type_combo)
        body.addWidget(_help_label(LIGHT_HELP["type"]))
        # Where the light goes, in plain words, following the
        # type: a sun or a spot is aimed by rotation, a point
        # shines every way. Filled on every refresh.
        self._light_direction_label = _help_label("")
        body.addWidget(self._light_direction_label)
        body.addWidget(QtWidgets.QLabel("Color"))
        row = QtWidgets.QHBoxLayout()
        self._light_color_swatch = QtWidgets.QLabel("      ")
        row.addWidget(self._light_color_swatch)
        self._light_color_btn = QtWidgets.QPushButton("Pick color\u2026")
        self._light_color_btn.setToolTip("Pick the color of the light.")
        self._light_color_btn.clicked.connect(self._pick_light_color)
        row.addWidget(self._light_color_btn, 1)
        body.addLayout(row)
        body.addWidget(_help_label(LIGHT_HELP["color"]))
        self._light_spins = {}
        self._light_rows = {}
        for entry in LIGHT_UI:
            key = entry["key"]
            label = QtWidgets.QLabel(entry["label"])
            body.addWidget(label)
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(entry["low"], entry["high"])
            spin.setDecimals(entry["decimals"])
            spin.setSingleStep(entry["step"])
            if entry["suffix"]:
                spin.setSuffix(entry["suffix"])
            # The finite end a Qt spin needs is a billion, and a
            # spin that asked for the width of that number would
            # push the inspector past its pane (no horizontal
            # scrollbar). The box takes the pane's width and
            # scrolls its own text, like every other field.
            spin.setMinimumWidth(80)
            spin.valueChanged.connect(
                lambda _v, k=key: self._on_light_spin_changed(k))
            spin.editingFinished.connect(self._commit_live_edit)
            self._light_spins[key] = spin
            body.addWidget(spin)
            help_label = _help_label(LIGHT_HELP[entry["help"]])
            body.addWidget(help_label)
            self._light_rows[key] = (label, spin, help_label)
        # C5: this light's own Cast shadow switch, then the
        # scene-level picker for the one map. Both live here so
        # the whole shadow choice is in one place.
        self._light_shadow_check = QtWidgets.QCheckBox("Cast shadow")
        self._light_shadow_check.toggled.connect(
            self._on_light_shadow_changed)
        body.addWidget(self._light_shadow_check)
        self._light_shadow_label = _help_label(LIGHT_HELP["shadow"])
        body.addWidget(self._light_shadow_label)
        body.addWidget(QtWidgets.QLabel("Scene shadow light"))
        self._shadow_light_combo = QtWidgets.QComboBox()
        self._shadow_light_combo.setMinimumWidth(80)
        self._shadow_light_combo.currentIndexChanged.connect(
            self._on_shadow_light_changed)
        body.addWidget(self._shadow_light_combo)
        body.addWidget(_help_label(LIGHT_HELP["shadow_picker"]))
        # The measured light cost (C3), when the viewport can
        # say what the lights really cost on this machine. A
        # measurement, never a cap: hidden while there is
        # nothing measured to say.
        self._light_cost_label = QtWidgets.QLabel("")
        self._light_cost_label.setWordWrap(True)
        self._light_cost_label.setVisible(False)
        body.addWidget(self._light_cost_label)

    def _build_material_summary(self, layout):
        # R2: the inspector's Material section is gone — the wheel
        # is the material editor (plan §2.3). What stays in the
        # inspector is a one-line summary (a swatch + the style
        # name) and the way in: an "Edit material" button that
        # opens the wheel. Not a section: it never collapses, and
        # "material" is not in _sections.
        layout.addWidget(QtWidgets.QLabel("Material"))
        row = QtWidgets.QHBoxLayout()
        self._material_swatch = QtWidgets.QLabel("      ")
        row.addWidget(self._material_swatch)
        self._material_name = QtWidgets.QLabel("")
        row.addWidget(self._material_name, 1)
        self._edit_material_btn = QtWidgets.QPushButton("Edit material")
        self._edit_material_btn.clicked.connect(self._open_wheel)
        row.addWidget(self._edit_material_btn)
        layout.addLayout(row)
        # The re-bake debounce (see PARAM_REBAKE_MS): a knob
        # change restarts it, and the repaint fires once, 150 ms
        # after the last change. It lived in the Material section
        # before R2; the wheel's dial drives the same knobs, so
        # the timer lives here now.
        self._param_rebake_timer = QtCore.QTimer(self)
        self._param_rebake_timer.setSingleShot(True)
        self._param_rebake_timer.setInterval(PARAM_REBAKE_MS)
        self._param_rebake_timer.timeout.connect(self._viewport.update)

    def _build_emitter_section(self, layout):
        # Just-in-time (entry 004): only emitter objects have one.
        # Read-only facts plus a live button into the dedicated
        # editor window (UI2) — the button opens the window, so
        # nothing here is dead.
        section = CollapsibleSection("Emitter")
        self._sections["emitter"] = section
        self._section_conditions["emitter"] = (
            lambda obj: obj is not None
            and obj.get("kind") == "emitter")
        layout.addWidget(section)
        body = section.body_layout
        body.addWidget(self._help("emitter"))
        self._emitter_facts = QtWidgets.QLabel("")
        body.addWidget(self._emitter_facts)
        self._edit_emitter_btn = QtWidgets.QPushButton("Edit emitter")
        self._edit_emitter_btn.clicked.connect(self._open_emitter_editor)
        body.addWidget(self._edit_emitter_btn)

    def _build_physics_section(self, layout):
        # Just-in-time (entry 004): only objects with physics
        # enabled. No physics exists yet (T20), so this shows for
        # nothing today — the section and its condition are the home
        # T20's controls land in. No controls are invented here.
        section = CollapsibleSection("Physics")
        self._sections["physics"] = section
        self._section_conditions["physics"] = _physics_enabled
        layout.addWidget(section)

    def _add_pack_section(self, title):
        """PKL: a declared inspector section for a pack — a real
        CollapsibleSection, above the stretch, like the built-in
        sections. Returns the section; the pack fills
        section.body_layout."""
        section = CollapsibleSection(title)
        layout = self._inspector_layout
        layout.insertWidget(layout.count() - 1, section)
        return section

    def _remove_pack_section(self, section):
        """PKL: take a pack's section out of the inspector, for
        real (see _delete_widget in pack_api — deleteLater does
        not fire under test pumping)."""
        if section is None:
            return
        layout = self._inspector_layout
        layout.removeWidget(section)
        try:
            import shiboken6
            section.setParent(None)
            shiboken6.delete(section)
        except Exception:
            section.setParent(None)
            section.deleteLater()

    def _open_packs_dialog(self):
        """PKL: the pack list, from the Packs menu."""
        self._pack_manager.open_dialog()

    def _build_timeline(self):
        bar = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(bar)
        layout.setContentsMargins(6, 6, 6, 6)
        self._play_btn = QtWidgets.QPushButton("Play")
        self._play_btn.setToolTip("Play the animation from the current frame.")
        self._play_btn.clicked.connect(self._toggle_play)
        layout.addWidget(self._play_btn)
        self._frame_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self._frame_slider.setToolTip(
            "Scrub through the animation. Drag to move between frames.")
        self._frame_slider.setRange(0, self.scene["animation"]["end_frame"])
        self._frame_slider.valueChanged.connect(self._on_slider_frame)
        layout.addWidget(self._frame_slider, 1)
        self._frame_label = QtWidgets.QLabel("Frame 0 / 48")
        layout.addWidget(self._frame_label)
        self._fps_label = QtWidgets.QLabel("24 fps")
        layout.addWidget(self._fps_label)
        add_key_btn = QtWidgets.QPushButton("Add key")
        add_key_btn.setToolTip("Save the current position, rotation, and "
                               "scale as a keyframe.")
        add_key_btn.clicked.connect(self._add_key)
        layout.addWidget(add_key_btn)
        self._add_key_btn = add_key_btn
        del_key_btn = QtWidgets.QPushButton("Delete key")
        del_key_btn.setToolTip("Remove the keyframe at the current frame.")
        del_key_btn.clicked.connect(self._delete_key)
        layout.addWidget(del_key_btn)
        self._del_key_btn = del_key_btn
        end_spin = QtWidgets.QSpinBox()
        end_spin.setToolTip("The last frame of the animation.")
        end_spin.setRange(1, 10000)
        end_spin.setValue(self.scene["animation"]["end_frame"])
        end_spin.setPrefix("End ")
        end_spin.valueChanged.connect(self._on_end_frame_changed)
        layout.addWidget(end_spin)
        self._end_spin = end_spin
        return bar

    # -- scene <-> UI -----------------------------------------------------
    def _scene_base_path(self):
        """Folder the scene was loaded from, or None for a fresh
        unsaved scene. Mesh files resolve against this (T7)."""
        if not self.scene_path:
            return None
        return os.path.dirname(os.path.abspath(self.scene_path))

    def _resolve_meshes(self):
        """Drop mesh objects whose asset file is missing or unreadable,
        and return a list of plain warnings — one per dropped object,
        each naming the file. The rest of the scene loads untouched;
        a missing mesh is skipped, never faked. Pure scene work: it
        does not show anything itself, so the caller decides how the
        warnings are presented (status bar always, dialog on Open).
        Saving never moves mesh files, so a scene saved into another
        folder warns about its meshes on the next load — that is the
        design, not a bug."""
        warnings = []
        base = self._scene_base_path()
        kept = []
        for obj in self.scene["objects"]:
            if obj.get("shape") != "mesh":
                kept.append(obj)
                continue
            name = obj.get("name") or obj["id"]
            if isinstance(obj.get("mesh_data"), dict):
                try:
                    meshfile_mod.validate_mesh(obj["mesh_data"])
                except ValueError as exc:
                    warnings.append(
                        f"Edited mesh could not be read ({exc}), so "
                        f"object '{name}' was skipped.")
                    continue
                kept.append(obj)
                continue
            mesh_file = obj.get("mesh_file")
            if not mesh_file:
                warnings.append(
                    f"Mesh object '{name}' has no mesh file, so it was "
                    "skipped.")
                continue
            path = mesh_file if os.path.isabs(mesh_file) else (
                os.path.join(base, mesh_file) if base else None)
            if path is None or not os.path.isfile(path):
                warnings.append(
                    f"Mesh file not found: {mesh_file}, so object "
                    f"'{name}' was skipped.")
                continue
            try:
                meshfile_mod.load_mesh(path)
            except (OSError, ValueError) as exc:
                warnings.append(
                    f"Mesh file could not be read: {mesh_file} ({exc}), "
                    f"so object '{name}' was skipped.")
                continue
            kept.append(obj)
        if warnings:
            self.scene["objects"] = kept
            if self.selected_id and not find_object(self.scene,
                                                    self.selected_id):
                self.selected_id = None
        return warnings

    def _apply_scene_to_ui(self):
        self._viewport.set_scene(self.scene,
                                 base_path=self._scene_base_path())
        self._viewport.set_frame(self._frame)
        self._refresh_outliner()
        self._refresh_cameras()
        self._refresh_inspector()
        self._refresh_film_controls()
        self._refresh_counts()
        self._frame_slider.setRange(0, self.scene["animation"]["end_frame"])
        self._frame_slider.setValue(self._frame)
        self._update_frame_label()
        self._sync_emitter_editor()
        self._sync_edit_controls()

    def _sync_emitter_editor(self):
        # After a scene-level change (undo, redo, new, open,
        # delete): close the editor if its emitter is gone, else
        # reload it from the restored scene.
        editor = self._emitter_editor
        if editor is None:
            return
        obj = (find_object(self.scene, editor.object_id)
               if editor.object_id else None)
        if obj is None or obj.get("kind") != "emitter":
            editor.close()
        else:
            editor.refresh()

    # -- lights (C3): reading one ------------------------------------
    @staticmethod
    def _light_params(obj):
        """One light's whole parameter set, read through the
        scene's own normalizing, so a missing or partial dict in
        a hand-edited file still shows real numbers. A copy:
        reading a light never writes one."""
        return default_light_params(
            obj.get("light") if isinstance(obj, dict) else None)

    @classmethod
    def _stored_light_params(cls, obj):
        """The light dict an edit writes into: the whole set,
        stored, so an edit on a partial dict leaves a whole one
        behind. Call only after undo is armed or pushed, so the
        snapshot holds the file as it was."""
        obj["light"] = cls._light_params(obj)
        return obj["light"]

    def _selected_light(self):
        """The selected object when it is a light, else None."""
        obj = find_object(self.scene, self.selected_id) \
            if self.selected_id else None
        return obj if _is_light(obj) else None

    def _material_target(self):
        """The selected object when a material edit may touch it,
        else None. A light has no material, no mesh, and no
        surface for a shadow to fall on, so every material,
        shading, and shadow-flag handler reads its target
        through here: a disabled control, a dial drag, or a
        direct call can never write a material onto a light."""
        obj = find_object(self.scene, self.selected_id) \
            if self.selected_id else None
        return None if _is_light(obj) else obj

    @classmethod
    def _outliner_text(cls, obj):
        """One object list row. A light names its type, because
        its shape alone says nothing a person can use; every
        other object keeps the row it always had."""
        if _is_light(obj):
            light_type = cls._light_params(obj)["type"]
            return f"{obj['name']} ({light_type} light)"
        return f"{obj['name']} ({obj['shape']})"

    def _refresh_outliner(self):
        # Update items in place (U28): a clear + rebuild resets the
        # scroll position and drops the selection, so an edit in a
        # long list used to yank the view back to the top. Rows are
        # matched by index and replaced only when the object id at
        # that row changed; the scroll value is saved and restored
        # regardless, because setting the current row can scroll the
        # list to the selection.
        self._refreshing = True
        scroll = self._outliner.verticalScrollBar().value()
        objects = self.scene["objects"]
        for i, obj in enumerate(objects):
            text = self._outliner_text(obj)
            if i < self._outliner.count():
                item = self._outliner.item(i)
                if item.data(QtCore.Qt.UserRole) != obj["id"]:
                    self._outliner.takeItem(i)
                    item = QtWidgets.QListWidgetItem(text)
                    item.setData(QtCore.Qt.UserRole, obj["id"])
                    self._outliner.insertItem(i, item)
                elif item.text() != text:
                    item.setText(text)
            else:
                item = QtWidgets.QListWidgetItem(text)
                item.setData(QtCore.Qt.UserRole, obj["id"])
                self._outliner.addItem(item)
        while self._outliner.count() > len(objects):
            self._outliner.takeItem(self._outliner.count() - 1)
        target = -1
        for i in range(self._outliner.count()):
            if self._outliner.item(i).data(
                    QtCore.Qt.UserRole) == self.selected_id:
                target = i
                break
        if self._outliner.currentRow() != target:
            self._outliner.setCurrentRow(target)
        self._outliner.verticalScrollBar().setValue(scroll)
        self._refreshing = False

    def _refresh_cameras(self):
        self._refreshing = True
        self._camera_combo.clear()
        self._camera_combo.addItem("Free view")
        for cam in self.scene.get("cameras", []):
            self._camera_combo.addItem(cam["name"])
        self._refreshing = False

    def _refresh_inspector(self):
        # Any scene or selection change invalidates a preview
        # (UI12): the previewed object may be gone, or its stored
        # material may have changed under the preview.
        self._clear_material_preview()
        self._refreshing = True
        obj = find_object(self.scene, self.selected_id) if self.selected_id else None
        enabled = obj is not None
        self._name_edit.setEnabled(enabled)
        for spin in self._spins.values():
            spin.setEnabled(enabled)
        # R2: the material lives on the wheel now. The inspector
        # keeps only the summary + the button that opens the
        # wheel, enabled with a selection. C3: a light has no
        # material, no mesh to edit, and no surface to throw or
        # catch a shadow with, so those controls go quiet for
        # one instead of pretending to work. Its name and its
        # whole transform stay live: rotation aims it, and the
        # timeline keys it like anything else.
        light = _is_light(obj)
        self._edit_material_btn.setEnabled(enabled and not light)
        self._cast_check.setEnabled(enabled and not light)
        self._receive_check.setEnabled(enabled and not light)
        self._mode_buttons["edit"].setEnabled(not light)
        # Just-in-time sections (UI1, entry 004): a section shows
        # only where its condition holds. Light for light
        # objects, Emitter for emitter objects, Physics for
        # physics-enabled objects.
        for name, condition in self._section_conditions.items():
            self._sections[name].setVisible(condition(obj))
        if obj is None:
            self._name_edit.setText("")
            # No selection: the summary clears and the wheel (if
            # open) rebuilds with its material slices disabled.
            self._material_name.setText("")
            self._material_swatch.setStyleSheet("background: #b0b0b0;")
            self._sync_wheel()
            self._refreshing = False
            return
        self._name_edit.setText(obj["name"])
        for group in ("position", "rotation", "scale"):
            for i, axis in enumerate(("x", "y", "z")):
                self._spins[(group, axis)].setValue(obj[group][i])
        mat = obj.get("material", {})
        if light:
            # The plain default material a light carries so
            # object-shaped code never trips is not a look the
            # user picked, so the summary says what is true and
            # the swatch shows the light's own color.
            self._material_name.setText("No material")
            color = self._light_params(obj)["color"]
        else:
            # The summary (R2): the style's plain-words name + its
            # base color. "none" is a plain color, not a style.
            style = resolve_material_style(mat)
            entry = STYLES.get(style)
            self._material_name.setText(
                entry["display"] if entry is not None else "Plain color")
            color = mat.get("base_color", "#b0b0b0")
        self._material_swatch.setStyleSheet(f"background: {color};")
        # The wheel follows the selection (R2): a selection
        # change, an undo, or an open rebuilds its pages from
        # the stored material, so they never show another
        # object's values. A no-op while the wheel is closed.
        self._sync_wheel()
        self._cast_check.setChecked(
            bool(obj.get("cast_shadow", True)) and not light)
        self._receive_check.setChecked(
            bool(obj.get("receive_shadow", True)) and not light)
        if light:
            self._refresh_light_inspector(obj)
        if obj.get("kind") == "emitter":
            # Emitter facts (UI1): read-only, refreshed with the
            # selection. The values come from the validated T16
            # parameter set, so they are numbers by construction.
            params = obj.get("emitter", {})
            self._emitter_facts.setText(
                f"Preset: {str(params.get('preset', 'custom')).capitalize()}\n"
                f"Rate: {params.get('rate', 0):g} per second\n"
                f"Lifetime: {params.get('lifetime', 0):g} seconds\n"
                f"Shape: {params.get('shape', 'point')}")
        self._refreshing = False

    def _refresh_light_inspector(self, obj):
        """Fill the Light section from one light (C3). Called
        inside _refresh_inspector, with _refreshing already on,
        so writing the controls can never feed back into an
        edit. A number that does not apply to the type stays
        visible but disabled, with its stored value showing."""
        params = self._light_params(obj)
        light_type = params["type"]
        index = self._light_type_combo.findData(light_type)
        if index >= 0:
            self._light_type_combo.setCurrentIndex(index)
        self._light_direction_label.setText(LIGHT_HELP[
            {"point": "direction_point",
             "sphere": "direction_sphere",
             "disc": "direction_disc"}.get(light_type, "direction")])
        self._light_color_swatch.setStyleSheet(
            f"background: {params['color']};")
        for entry in LIGHT_UI:
            key = entry["key"]
            self._light_spins[key].setValue(float(params[key]))
            applies = light_type in entry["types"]
            for widget in self._light_rows[key]:
                widget.setEnabled(applies)
        self._light_shadow_check.setChecked(bool(params["shadow"]))
        area = light_type in AREA_LIGHT_TYPES
        self._light_shadow_check.setEnabled(not area)
        self._light_shadow_label.setText(
            LIGHT_HELP["shadow_area"] if area else LIGHT_HELP["shadow"])
        self._refresh_shadow_light_picker()
        self._refresh_light_cost()

    def _refresh_shadow_light_picker(self):
        """Rebuild the scene picker from every light, in scene
        order. Hidden and unchecked lights stay pickable and say
        why they cannot cast yet; no light is silently omitted.
        Called with _refreshing on by the inspector refresh."""
        combo = self._shadow_light_combo
        combo.clear()
        combo.addItem("No shadow light", None)
        for obj in light_objects(self.scene):
            params = self._light_params(obj)
            notes = []
            if obj.get("visible", True) is False:
                notes.append("hidden")
            if params["type"] in AREA_LIGHT_TYPES:
                notes.append("area, no shadows")
            elif not params["shadow"]:
                notes.append("cast off")
            label = obj["name"] + (f" ({', '.join(notes)})"
                                   if notes else "")
            combo.addItem(label, obj["id"])
        wanted = self.scene.get("shadow_light_id")
        index = combo.findData(wanted)
        # A stale hand-built id is not a row; showing No shadow
        # light would lie because the renderer uses the old
        # fallback, so show that fallback light when there is one.
        if index < 0:
            from .scene import designated_shadow_light
            chosen = designated_shadow_light(self.scene)
            index = combo.findData(chosen["id"]) if chosen else 0
        combo.setCurrentIndex(max(0, index))

    def _light_cost(self):
        """(plain words, heavy) for what the lights measured on
        this machine, or ("", False) while the viewport cannot
        say. Read through getattr, because the measurement is
        the viewport's to offer: no method, no measurement yet,
        or a measurement that cannot be read all mean the label
        simply stays hidden. A measurement, never a cap, and
        never a number invented here: the words or the numbers
        come from the viewport, and this only puts them in a
        sentence."""
        info_fn = getattr(self._viewport, "light_cost_info", None)
        if not callable(info_fn):
            return "", False
        try:
            info = info_fn()
        except Exception:
            return "", False
        if not info:
            return "", False
        if isinstance(info, str):
            text = info.strip()
            return text, ("heavy" in text.lower()
                          or "slow" in text.lower())
        if not isinstance(info, dict):
            return "", False
        heavy = any(bool(info.get(key)) for key in
                    ("heavy", "is_heavy", "over_budget", "slow"))
        if isinstance(info.get("warning"), bool):
            heavy = heavy or info["warning"]
        for key in ("warning", "message", "text", "label", "status"):
            words = info.get(key)
            if isinstance(words, str) and words.strip():
                return words.strip(), heavy or key == "warning"
        def number(keys):
            for key in keys:
                value = info.get(key)
                if isinstance(value, (int, float)) \
                        and not isinstance(value, bool) \
                        and math.isfinite(value):
                    return float(value)
            return None
        count = number(("count", "lights", "light_count",
                        "visible_lights", "active_lights"))
        if "last_frame_ms" in info:
            # The viewport's own measurement (C3): the last
            # shaded frame whole, never the lights alone, and
            # only while it was measured with the lights that
            # are on now. A stale frame says nothing here.
            ms = number(("last_frame_ms",))
            measured = number(("measured_count",))
            if ms is None or not count or measured != count:
                return "", False
            noun = "light" if int(count) == 1 else "lights"
            return (f"{int(count)} {noun} on; the last shaded "
                    f"frame took {ms:.1f} ms."), heavy
        ms = number(("light_ms", "cost_ms", "ms", "frame_ms",
                     "average_ms", "avg_ms", "milliseconds"))
        if ms is None:
            if heavy:
                return ("The lights are heavy on this machine, "
                        "but nothing is blocked."), True
            return "", False
        subject = (f"{int(count)} lights" if count is not None
                   else "The lights")
        text = f"{subject} measured at {ms:.1f} ms a frame."
        if heavy:
            text += (" That is heavy on this machine, but "
                     "nothing is blocked.")
        return text, heavy

    def _refresh_light_cost(self):
        """Show the measured light cost in the Light section,
        and say it in the status bar once when the lights turn
        heavy. Nothing is ever refused for it: the same rule
        the triangle budget keeps."""
        if not hasattr(self, "_light_cost_label"):
            return
        text, heavy = self._light_cost()
        self._light_cost_label.setText(text)
        self._light_cost_label.setVisible(bool(text))
        self._light_cost_label.setStyleSheet(
            "color: #d8a020;" if heavy
            else f"color: {style_mod.MUTED};")
        if heavy and text and not self._light_cost_warned:
            self._light_cost_warned = True
            self.statusBar().showMessage(text)
        elif not heavy:
            self._light_cost_warned = False

    # -- wheel (R2): model, sync, dial binding ----------------------
    def _wheel_material(self):
        """(object, material dict) for the selection; (None, {})
        with no selection, and for a light (C3), which has no
        material for the wheel or the image maps to edit. Every
        material slice, the centre dial, and the maps dialog
        read the selection through here, so they all go quiet
        for a light at once, while the Depth page, which is app
        state, stays live."""
        obj = self._material_target()
        return obj, obj.get("material", {}) if obj is not None else {}

    def _wheel_material_value(self, key, default):
        _obj, mat = self._wheel_material()
        return float(mat.get(key, default))

    def _wheel_breadcrumb(self):
        """The material path (PO7): family, style, layout — "Wood
        · Cathedral oak · Herringbone". A plain color has no path."""
        if self._selected_light() is not None:
            return "Light, no material"
        _obj, mat = self._wheel_material()
        style = resolve_material_style(mat)
        entry = STYLES.get(style)
        if entry is None:
            return "Plain color"
        family = dict(FAMILIES).get(
            entry["family"],
            self._pack_manager.family_display(entry["family"])
            or entry["family"])
        parts = [family, entry["display"]]
        layout = resolve_layout(style, mat.get("layout"))
        if layout != "solid":
            parts.append(LAYOUT_DISPLAY[layout])
        return " · ".join(parts)

    @staticmethod
    def _wheel_default_help():
        return ("Q closes the wheel. Click a slice to pick it; "
                "click a knob to load it into the dial.")

    def _style_entries(self):
        """("none" + every style, in family order, with the swatch
        color): the Style page's slices."""
        entries = [("none", "None", None)]
        for family_key, _display in FAMILIES:
            for key, entry in STYLES.items():
                if entry["family"] == family_key:
                    entries.append((key, entry["display"],
                                    entry["base_color"]))
        # PKL: styles a pack registered into its own new family
        # ride along behind the built-in families (styles in a
        # built-in family were already picked up above).
        entries.extend(self._pack_manager.extra_style_entries())
        return entries

    def _wheel_slices(self, page):
        """The wheel model's slices for a page (test hook)."""
        if page not in self._wheel_model:
            self._wheel_model = self._wheel_model_dict()
            # PKL: loaded packs append their declared slices.
            self._pack_manager.extend_wheel_model(self._wheel_model)
        return self._wheel_model[page][0]

    def _find_wheel_slice(self, page, key):
        slices, _note = self._wheel_model.get(page, ([], None))
        for slice_ in slices:
            if slice_.key == key:
                return slice_
        return None

    def _wheel_model_dict(self):
        """The wheel's pages for the selected material: page key to
        (slices, empty-note). Rebuilt from the stored material on
        every sync, so the wheel never shows another object's
        values. The Depth page is app state, not material — it
        stays enabled with no selection, while every material
        slice disables."""
        obj, mat = self._wheel_material()
        enabled = obj is not None
        style = resolve_material_style(mat)
        advanced = self._material_advanced
        model = {}

        # Material: the look knobs, smooth shading, the
        # Simple / Advanced toggle.
        rough = self._look_binding("roughness")
        metal = self._look_binding("metalness")
        smooth = obj.get(
            "smooth_shading",
            default_smooth_shading(obj.get("shape", "box"))) \
            if obj is not None else False
        # Smooth shading has no effect on a mesh object (T7):
        # the asset's stored normals are used as-is, so the
        # toggle is disabled for meshes rather than silently
        # ignored.
        smooth_enabled = enabled and obj.get("shape") != "mesh"
        model["material"] = ([
            WheelSlice("roughness", "Roughness", kind="knob",
                       value=self._format_knob_value(rough),
                       enabled=enabled, help_key="roughness",
                       payload={"bind": rough}),
            WheelSlice("metalness", "Metalness", kind="knob",
                       value=self._format_knob_value(metal),
                       enabled=enabled, help_key="metalness",
                       payload={"bind": metal}),
            WheelSlice("smooth", "Smooth shading", kind="toggle",
                       value="On" if smooth else "Off",
                       checked=smooth, enabled=smooth_enabled,
                       help_key="smooth",
                       payload={"toggle": "smooth"}),
            WheelSlice("advanced", "Show all settings", kind="toggle",
                       value="On" if advanced else "Off",
                       checked=advanced, enabled=enabled,
                       help_key="material_advanced",
                       payload={"toggle": "advanced"}),
        ], None)

        # Style: every style at once, no paging, no cap — plus
        # None first. The search box filters by name. P1: each
        # style carries its picture key — the picture is the
        # style as a pick delivers it (its defaults and the
        # colour its name promises); None's picture is the
        # material's own plain colour, flat, which is all a
        # plain colour has to show.
        query = self._wheel_search.strip().lower()
        plain_color = mat.get("base_color", "#b0b0b0")
        style_slices = []
        for key, display, swatch in self._style_entries():
            if query and query not in display.lower():
                continue
            thumb = ("flat", plain_color) if key == "none" \
                else ("style", key)
            style_slices.append(WheelSlice(
                key, display, kind="pick", swatch=swatch,
                checked=(style == key), enabled=enabled,
                help_key="texture", payload={"apply": ("style", key)},
                thumb=thumb))
        style_note = None
        if not style_slices:
            style_note = 'No style matches "%s".' \
                % self._wheel_search.strip()
        model["style"] = (style_slices, style_note)

        # Layout: the style's layouts, plus the current layout's
        # size knobs in Advanced. A style with one layout shows
        # just that one — there is nothing to choose. P1: each
        # layout carries a picture key spelling the current
        # material (its colour, its knobs, its piece sizes)
        # under that layout, because a layout pick changes the
        # layout and nothing else — the picture shows exactly
        # what the pick would do to this material.
        layout = resolve_layout(style, mat.get("layout"))
        layout_slices = []
        for key in layouts_for_style(style):
            if style == "none":
                thumb = ("flat", plain_color)
            else:
                width, length = merged_layout_size(
                    key, mat.get("layout_size"))
                thumb = ("layout", style, key,
                         mat.get("base_color"),
                         tuple(sorted(merged_params(
                             style, mat.get("params")).items())),
                         (width, length))
            layout_slices.append(WheelSlice(
                key, LAYOUT_DISPLAY[key], kind="pick",
                checked=(layout == key), enabled=enabled,
                help_key="layout",
                payload={"apply": ("layout", key)}, thumb=thumb))
        if advanced:
            for row in layout_rows_for(layout):
                binding = self._layout_size_binding(row)
                layout_slices.append(WheelSlice(
                    "size_" + row["key"], row["label"], kind="knob",
                    value=self._format_knob_value(binding),
                    enabled=enabled, help_key=row["help"],
                    payload={"bind": binding}))
        model["layout"] = (layout_slices, None)

        # Detail: the style's own knobs (PO2). Simple shows only
        # the simple knobs; Advanced shows every knob.
        detail_slices = []
        for knob in param_knobs_for(style, advanced):
            binding = self._param_binding(knob)
            detail_slices.append(WheelSlice(
                knob["param"], knob["label"], kind="knob",
                value=self._format_knob_value(binding),
                enabled=enabled, help_key=knob["help"],
                payload={"bind": binding}))
        detail_note = None
        if not detail_slices:
            if self._selected_light() is not None:
                detail_note = ("Lights have no material. Their "
                               "controls are in the inspector.")
            elif obj is None:
                detail_note = "Select an object first."
            elif style == "none":
                detail_note = ("Pick a style first: a plain color "
                               "has no detail knobs.")
            else:
                detail_note = "This style has no detail knobs."
        model["detail"] = (detail_slices, detail_note)

        # Form: the physics presets (T19) + the "Also set look"
        # tick. The preset name is never stored — the checked
        # slice derives from the numbers on every sync, so a
        # hand-edit flips it to Custom by itself.
        preset = material_preset_for(mat)
        form_slices = [WheelSlice(
            "custom", "Custom", kind="pick",
            checked=(preset == "custom"), enabled=enabled,
            help_key="material_preset",
            payload={"apply": ("preset", "custom")})]
        for name, entry in MATERIAL_PRESETS.items():
            form_slices.append(WheelSlice(
                name, entry["display"], kind="pick",
                checked=(preset == name), enabled=enabled,
                help_key="material_preset",
                payload={"apply": ("preset", name)}))
        form_slices.append(WheelSlice(
            "look", "Also set look", kind="toggle",
            value="On" if self._material_look else "Off",
            checked=self._material_look, enabled=enabled,
            help_key="material_look", payload={"toggle": "look"}))
        model["form"] = (form_slices, None)

        # Surface: the three physics numbers (T19), as dial
        # knobs — the dial's click-to-type path keeps them exact
        # (§2.3's field guidance, via the typed path instead of
        # a spin box).
        surface_slices = []
        for label, key, low, high, step in (
                ("Density", "density", 0.0, 100.0, 0.1),
                ("Friction", "friction", 0.0, 5.0, 0.05),
                ("Restitution", "restitution", 0.0, 1.0, 0.05)):
            binding = self._physics_binding(key, label, low, high,
                                            step)
            surface_slices.append(WheelSlice(
                key, label, kind="knob",
                value=self._format_knob_value(binding),
                enabled=enabled, help_key=key,
                payload={"bind": binding}))
        model["surface"] = (surface_slices, None)

        # Life: the wear knobs (PO5), Advanced-only.
        life_slices = []
        life_note = None
        if self._selected_light() is not None:
            life_note = ("Lights have no material. Their "
                         "controls are in the inspector.")
        elif obj is None:
            life_note = "Select an object first."
        elif not advanced:
            life_note = ("Wear controls live in Advanced: turn on "
                         "Show all settings on the Material page.")
        else:
            for row in wear_rows_for(style):
                binding = self._wear_binding(row)
                life_slices.append(WheelSlice(
                    row["key"], row["label"], kind="knob",
                    value=self._format_knob_value(binding),
                    enabled=enabled, help_key=row["help"],
                    payload={"bind": binding}))
        model["life"] = (life_slices, life_note)

        # Colour: the picker + the quick chips.
        colour_slices = [WheelSlice(
            "picker", "Pick a color…", kind="action",
            enabled=enabled, help_key="color",
            payload={"action": "pick_color"})]
        current_color = mat.get("base_color", "#b0b0b0").lower()
        for label, hex_color in WHEEL_COLOR_CHIPS:
            colour_slices.append(WheelSlice(
                hex_color, label, kind="pick", swatch=hex_color,
                checked=(current_color == hex_color),
                enabled=enabled, help_key="color",
                payload={"apply": ("color", hex_color)}))
        model["colour"] = (colour_slices, None)

        # Depth: the quality toggles (UI15) — the tuner ladder
        # surfaced on the wheel. App state, always enabled.
        mode = self._viewport.quality_mode
        model["depth"] = ([
            WheelSlice(key, label, kind="pick",
                       checked=(mode == key), help_key="quality",
                       payload={"apply": ("quality", key)})
            for key, label in (("draft", "Draft"),
                               ("balanced", "Balanced"),
                               ("final", "Final"),
                               ("auto", "Auto"))], None)

        # Saved: PO10's home. The backend lands later; until
        # then the page says so honestly instead of pretending.
        model["saved"] = ([], "Nothing saved yet: the saved "
                               "library arrives with PO10.")
        return model

    def _sync_wheel(self):
        """Rebuild the wheel's pages from the selected material
        and push the current page to the wheel, with the
        breadcrumb and the centre dial's value. A no-op while
        the wheel has never been opened. The dial's BINDING is
        untouched — the last-touched parameter persists across
        page switches and selection changes; only its value
        re-syncs from the material."""
        # TX: the image-maps dialog follows the same syncs (a
        # selection change, an undo, an open), even in the odd
        # case it is up before the wheel ever opened.
        if self._image_maps_dialog is not None \
                and self._image_maps_dialog.isVisible():
            self._refresh_image_maps_dialog()
        if self._wheel is None:
            return
        # TX: image maps belong to a selected object, like every
        # material slice. No selection, no button.
        material_obj = self._wheel_material()[0]
        self._wheel.image_maps_button.setEnabled(
            material_obj is not None)
        # C3: the centre dial edits a material knob, so it goes
        # quiet with the slices when there is no material to
        # edit, a light included.
        self._wheel.dial.setEnabled(material_obj is not None)
        self._wheel_model = self._wheel_model_dict()
        # PKL: loaded packs append their declared slices.
        self._pack_manager.extend_wheel_model(self._wheel_model)
        page = self._wheel.page
        slices, note = self._wheel_model[page]
        self._wheel.set_slices(slices, note)
        self._wheel.set_breadcrumb(self._wheel_breadcrumb())
        self._sync_wheel_dial()

    # -- the centre dial -------------------------------------------
    def _sync_wheel_dial(self):
        """Sync the centre dial's value from the material. With no
        binding yet, the dial starts on Roughness — the
        most-touched look knob. A binding whose parameter no
        longer exists for this material (a style pick removed
        the knob the dial was showing) falls back to Roughness
        instead of crashing the sync: the dial shows a
        parameter that exists."""
        if self._wheel_param is None:
            self._bind_wheel_dial(self._look_binding("roughness"))
            return
        try:
            value = self._wheel_param["read"]()
        except (TypeError, ValueError, KeyError):
            value = None
        if value is None:
            self._wheel_param = None
            self._bind_wheel_dial(self._look_binding("roughness"))
            return
        dial = self._wheel.dial
        dial.blockSignals(True)
        dial.setValue(value)
        dial.blockSignals(False)

    def _bind_wheel_dial(self, binding):
        """Load a knob into the centre dial: its range, step,
        decimals and unit, its current value, and its name above
        the dial. The binding persists across page switches."""
        self._wheel_param = binding
        dial = self._wheel.dial
        dial.blockSignals(True)
        dial.setRange(binding["min"], binding["max"])
        dial.setStep(binding["step"])
        dial.setDecimals(binding["decimals"])
        dial.setUnit(binding["unit"])
        dial.setValue(binding["read"]())
        dial.blockSignals(False)
        self._wheel.set_dial_label(binding["label"])
        self._wheel.set_help(FIELD_HELP[binding["help"]])

    def _on_wheel_dial_changed(self, value):
        """The centre dial moved: apply the value through the
        binding's write path (the same handlers the inspector
        spins used), then refresh the wheel so the slice value
        texts and the preset's checked state follow live."""
        if self._refreshing or self._wheel_param is None \
                or self._material_target() is None:
            return
        self._wheel_param["write"](value)
        self._sync_wheel()

    @staticmethod
    def _format_knob_value(binding):
        """A knob slice's readout: the value at the binding's
        decimals, with its unit ("75%", "1.6 cm", "0.70")."""
        text = f"{binding['read']():.{binding['decimals']}f}"
        if binding["unit"] == "%":
            return text + "%"
        if binding["unit"]:
            return text + " " + binding["unit"]
        return text

    def _look_binding(self, key):
        label = "Roughness" if key == "roughness" else "Metalness"
        default = 0.6 if key == "roughness" else 0.0
        return {
            "label": label, "help": key,
            "min": 0.0, "max": 1.0, "step": 0.05, "decimals": 2,
            "unit": "",
            "read": lambda: self._wheel_material_value(key, default),
            "write": lambda v: self._on_material_slider(key, v),
        }

    def _param_binding(self, knob):
        """A Detail knob's binding: display units for the dial
        (spacing knobs show centimeters, like the old spins)."""
        def read():
            _obj, mat = self._wheel_material()
            style = resolve_material_style(mat)
            value = merged_params(style, mat.get("params")).get(
                knob["param"])
            if knob["kind"] == "spacing_cm":
                value = count_to_spacing(value)
            return round(value, knob["decimals"])
        return {
            "label": knob["label"], "help": knob["help"],
            "min": knob["low"], "max": knob["high"],
            "step": knob["step"], "decimals": knob["decimals"],
            "unit": "cm" if knob["kind"] == "spacing_cm" else "",
            "read": read,
            "write": lambda v: self._on_material_param_changed(knob, v),
        }

    def _layout_size_binding(self, row):
        def read():
            _obj, mat = self._wheel_material()
            style = resolve_material_style(mat)
            layout = resolve_layout(style, mat.get("layout"))
            width, length = merged_layout_size(
                layout, mat.get("layout_size"))
            sizes = {"board_width": width, "board_length": length}
            return round(sizes[row["key"]], row["decimals"])
        return {
            "label": row["label"], "help": row["help"],
            "min": row["low"], "max": row["high"],
            "step": row["step"], "decimals": row["decimals"],
            "unit": "cm",
            "read": read,
            "write": lambda v: self._on_layout_size_changed(row, v),
        }

    def _wear_binding(self, row):
        def read():
            _obj, mat = self._wheel_material()
            style = resolve_material_style(mat)
            return round(merged_wear(style, mat.get("wear")).get(
                row["key"], 0.0), row["decimals"])
        return {
            "label": row["label"], "help": row["help"],
            "min": row["low"], "max": row["high"],
            "step": row["step"], "decimals": row["decimals"],
            "unit": "%" if row["kind"] == "percent" else "cm",
            "read": read,
            "write": lambda v: self._on_wear_changed(row, v),
        }

    def _physics_binding(self, key, label, low, high, step):
        defaults = {"density": 1.0, "friction": 0.5,
                    "restitution": 0.3}
        return {
            "label": label, "help": key,
            "min": low, "max": high, "step": step, "decimals": 2,
            "unit": "",
            "read": lambda: self._wheel_material_value(
                key, defaults[key]),
            "write": lambda v: self._on_material_physics_changed(
                key, v),
        }

    def _on_material_advanced_toggled(self, checked):
        # Simple / Advanced (PO3): the mode is session state —
        # the flag lives on the window, never in the scene.
        # Toggling rebuilds the wheel's pages for the current
        # material under the new mode, without touching the
        # material (no undo step, no modified flag). A knob
        # hidden in Simple keeps its stored override and shows
        # it again in Advanced.
        if self._refreshing:
            return
        self._material_advanced = bool(checked)
        self._sync_wheel()

    def _refresh_counts(self):
        # Mesh triangles come from the assets' recorded counts via
        # the viewport cache (T7) — no vertex data is built to count.
        tris = total_triangles(
            self.scene,
            mesh_counts=self._viewport.mesh_triangle_counts())
        # C3: lights are objects in the list and nothing in the
        # triangle count, so the readout names them apart
        # instead of letting one number mean two things. The
        # object count is everything that is not a light, the
        # count it always was before lights landed in the list.
        lights = len(light_objects(self.scene))
        objects = len(self.scene["objects"]) - lights
        self._tri_label.setText(f"{objects} objects · "
                                f"{lights} lights · "
                                f"{tris:,} triangles")
        self._refresh_light_cost()
        if tris > SOFT_TRI_BUDGET:
            self._budget_label.setText(
                f"Over the {SOFT_TRI_BUDGET:,} soft budget. "
                "Still fine, just heavier")
            self._budget_label.setStyleSheet("color: #d8a020;")
            self._budget_label.setVisible(True)
        else:
            self._budget_label.setText("")
            self._budget_label.setStyleSheet("")
            self._budget_label.setVisible(False)
        # UI15: longer counts can be what no longer fits.
        self._place_quality_control()

    def _refresh_quality_label(self):
        # SH5: display only. The viewport fires this the moment
        # its level changes, so the words and the rung can
        # never disagree; nothing here touches the scene, the
        # undo stack, or the unsaved mark.
        text = self._viewport.quality_label()
        if self._quality_label.text() != text:
            self._quality_label.setText(text)
            # UI15: the longest words can be what wraps the
            # buttons under the row, and short ones bring them
            # back when there is room.
            self._place_quality_control()

    def _refresh_quality_buttons(self):
        # UI15: the picked button is the viewport's one mode,
        # whoever picked it — these buttons, the wheel's Depth
        # page, or the remembered setting at launch.
        button = self._quality_buttons.get(self._viewport.quality_mode)
        if button is not None and not button.isChecked():
            button.setChecked(True)

    def _place_quality_control(self):
        """UI15: keep the Draft / Balanced / Final / Auto
        buttons in the info row, between the shadow words and
        the frame readout, whenever the whole row really fits
        the centre pane; move the whole control to the line
        under it when it would not.

        Measured, not guessed: the counts at their full text
        width, the longest shadow words there are, the
        buttons, and room for the widest readout, plus the
        row's own spacing and the pane's margins. Reserving
        the longest words and readout from the start is what
        keeps the viewport still: the readout arriving after
        the first paints, or the tuner stepping to longer
        words, never moves the buttons or resizes the picture
        under a drag. Nothing is clipped, the counts still
        wrap whole in the row they keep, and a small margin on
        the way back stops the control hopping lines while a
        splitter sits right on the edge. Display only.
        """
        control = getattr(self, "_quality_control", None)
        if control is None:
            return
        pane = self._center_pane
        margins = pane.layout().contentsMargins()
        counts = self._tri_label
        words = self._quality_label.fontMetrics()
        readout = self._frame_stats_label
        needed = (margins.left() + margins.right()
                  + counts.fontMetrics().horizontalAdvance(
                      counts.text())
                  + max(words.horizontalAdvance(label)
                        for label in QUALITY_LEVEL_LABELS)
                  + control.sizeHint().width()
                  + max(readout.sizeHint().width(),
                        readout.fontMetrics().horizontalAdvance(
                            "1000 fps \u00b7 1000.0 ms"))
                  + 3 * self._info_row.spacing())
        inline = pane.width() >= needed + (
            0 if self._quality_inline else 16)
        if inline == self._quality_inline:
            return
        self._quality_inline = inline
        if inline:
            self._quality_wrap.layout().removeWidget(control)
            # Between the shadow words and the frame readout.
            self._info_row.insertWidget(2, control)
            self._quality_wrap.setVisible(False)
        else:
            self._info_row.removeWidget(control)
            self._quality_wrap.layout().addWidget(control)
            self._quality_wrap.setVisible(True)

    def eventFilter(self, obj, event):
        # UI15: the centre pane resizing — the window, or a
        # splitter drag — is when the info row can stop or
        # start fitting.
        if obj is getattr(self, "_center_pane", None) \
                and event.type() == QtCore.QEvent.Resize:
            self._place_quality_control()
        return super().eventFilter(obj, event)

    def _refresh_frame_stats(self):
        # Live measurements (UI10): the viewport's rolling average,
        # display only. Nothing shows until enough paints are
        # measured — a half-formed number would mislead.
        # C3: a measured paint is also when the light cost can
        # have a new number, so the label follows the same beat.
        self._refresh_light_cost()
        fps, avg_ms, _n = self._viewport.frame_stats()
        was = (self._frame_stats_label.isHidden(),
               self._frame_stats_label.sizeHint().width())
        if fps is None:
            self._frame_stats_label.setVisible(False)
        else:
            self._frame_stats_label.setText(
                f"{fps:.0f} fps · {avg_ms:.1f} ms")
            self._frame_stats_label.setVisible(True)
        # UI15: the readout arriving, leaving, or changing
        # width can be what the row fits around. The numbers
        # move on every paint; the layout only re-measures
        # when their room really changed.
        if was != (self._frame_stats_label.isHidden(),
                   self._frame_stats_label.sizeHint().width()):
            self._place_quality_control()

    def _update_frame_label(self):
        end = self.scene["animation"]["end_frame"]
        fps = self.scene["animation"]["fps"]
        self._frame_label.setText(f"Frame {self._frame} / {end}")
        self._fps_label.setText(f"{fps} fps")

    def _update_play_timer(self):
        fps = max(1, self.scene["animation"]["fps"])
        self._play_timer.setInterval(int(1000 / fps))

    # -- undo ---------------------------------------------------------------
    def _push_undo(self):
        # A live edit still in progress commits first, so the stack stays
        # in time order (live snapshot before this discrete snapshot).
        self._commit_live_edit()
        self._undo_stack.append(scene_copy(self.scene))
        del self._undo_stack[:-50]
        # A new edit invalidates everything undone before it (T14).
        self._redo_stack.clear()
        # UI5 (U31): every discrete edit goes through here, so the
        # modified flag lives here too — one choke point, not twenty
        # call sites. Every caller guards against no-ops before
        # pushing, so a push always precedes a real mutation.
        # (_new_scene / _open_scene clear it again after replacing
        # the scene.)
        self.setWindowModified(True)

    def undo(self):
        self._live_edit_snapshot = None
        if not self._undo_stack:
            self.statusBar().showMessage("Nothing to undo")
            return
        # T14: the current scene goes on the redo stack, so redo
        # restores exactly the state this undo leaves behind.
        self._redo_stack.append(scene_copy(self.scene))
        del self._redo_stack[:-50]
        self.scene = self._undo_stack.pop()
        if self.selected_id and not find_object(self.scene, self.selected_id):
            self.selected_id = None
        self._apply_scene_keep_camera()
        # _apply_scene_to_ui re-points the viewport at the restored
        # scene, and set_scene clears the viewport's selection — so
        # re-sync it, or the gizmo vanishes after an undo even though
        # the window still shows the object selected (T14: found by
        # the redo-cleared test, which drags again after an undo).
        self._viewport.selected_id = self.selected_id
        self._viewport.update()
        # UI5 (U31): an undo is a state change, so the scene counts
        # as modified even if it lands back on the saved state.
        self.setWindowModified(True)
        self.statusBar().showMessage("Undone")

    def _apply_scene_keep_camera(self):
        """Re-apply the scene to the UI without moving the camera
        (T14). set_scene re-fits the view — frame() re-centers on
        the scene centroid and resets the orbit angles — which is
        right for a new or opened scene and wrong for undo/redo:
        undoing a drag must not yank the user's view back to the
        default angles, and a moved object shifts the centroid, so
        without this the view jumps a pixel or two on every undo of
        a move. The camera is the viewer's state, not the scene's,
        so it is saved before the re-apply and restored after."""
        vp = self._viewport
        camera = (vp.target, vp.distance, vp.azimuth, vp.elevation)
        edit = None
        if vp.edit_mode:
            edit = (vp.edit_object_id, vp.edit_element_mode,
                    vp.edit_selection, vp.box_select_enabled)
        self._apply_scene_to_ui()
        vp.target, vp.distance, vp.azimuth, vp.elevation = camera
        if edit is not None and edit[0] == self.selected_id:
            obj = find_object(self.scene, edit[0])
            if obj is not None and isinstance(obj.get("mesh_data"), dict):
                vp.enter_edit_mode(edit[0], edit[1], edit[2])
                vp.set_box_select_enabled(edit[3])
        self._sync_edit_controls()
        vp.update()

    def redo(self):
        """Re-apply the last undone edit (T14). The mirror of undo:
        the current scene goes back on the undo stack, the redo
        stack's top becomes the scene. Added with T14 because drag
        undo is only half the story without it — before T14 there
        was no redo at all."""
        self._live_edit_snapshot = None
        if not self._redo_stack:
            self.statusBar().showMessage("Nothing to redo")
            return
        self._undo_stack.append(scene_copy(self.scene))
        del self._undo_stack[:-50]
        self.scene = self._redo_stack.pop()
        if self.selected_id and not find_object(self.scene, self.selected_id):
            self.selected_id = None
        self._apply_scene_keep_camera()
        # Same re-sync as undo: set_scene clears the viewport's
        # selection, so restore it from the window's.
        self._viewport.selected_id = self.selected_id
        self._viewport.update()
        # UI5 (U31): a redo is a state change, same as an undo.
        self.setWindowModified(True)
        self.statusBar().showMessage("Redone")

    # -- selection ------------------------------------------------------------
    def _select(self, object_id):
        if self._viewport.edit_mode \
                and object_id != self._viewport.edit_object_id:
            self._viewport.exit_edit_mode()
        self.selected_id = object_id
        self._viewport.selected_id = object_id
        self._viewport.update()
        self._refresh_outliner()
        self._refresh_inspector()

    def _set_gizmo_mode(self, mode):
        """Switch the gizmo mode (T12) from a toolbar button or a
        W/E/R shortcut. The viewport owns the mode; the buttons just
        reflect it. setChecked emits toggled, not clicked, so syncing
        the buttons here cannot re-enter this method."""
        self._viewport.set_gizmo_mode(mode)
        self._gizmo_buttons[mode].setChecked(True)

    def _set_shading_mode(self, mode):
        """Switch the viewport shading mode (SHD) from the picker
        or the Z shortcut. The viewport owns the mode; the picker
        just reflects it. View state only — no undo step, no
        unsaved mark, nothing written into the scene."""
        self._viewport.set_shading_mode(mode)
        index = self._shading_combo.findData(mode)
        if index >= 0 and index != self._shading_combo.currentIndex():
            self._shading_combo.blockSignals(True)
            self._shading_combo.setCurrentIndex(index)
            self._shading_combo.blockSignals(False)
        self.statusBar().showMessage(
            "%s view" % self._shading_combo.currentText())

    def _cycle_shading_mode(self):
        """Z (SHD): the next shading mode in the picker's order,
        wrapping around."""
        modes = list(SHADING_MODES)
        self._set_shading_mode(
            modes[(modes.index(self._viewport.shading_mode) + 1)
                  % len(modes)])

    # -- mesh edit mode (M1) -------------------------------------------
    def _sync_edit_controls(self):
        if not hasattr(self, "_edit_row"):
            return
        editing = self._viewport.edit_mode
        self._mode_buttons["object"].setChecked(not editing)
        self._mode_buttons["edit"].setChecked(editing)
        # C3: a light has no mesh elements, so Edit stays quiet
        # for one here as well as in the inspector refresh. Tab
        # still says why in plain words.
        self._mode_buttons["edit"].setEnabled(
            self._selected_light() is None)
        self._edit_row.setVisible(editing)
        self._build_row.setVisible(editing)
        mode = self._viewport.edit_element_mode
        for name, button in self._element_buttons.items():
            button.setChecked(name == mode)
        self._box_select_btn.setChecked(
            self._viewport.box_select_enabled)
        count = len(self._viewport.edit_selection)
        if not count:
            self._edit_status.setText("Nothing selected")
        else:
            noun = {"vertex": "vertex", "edge": "edge",
                    "face": "face"}[mode]
            if count != 1:
                noun = "vertices" if mode == "vertex" else noun + "s"
            self._edit_status.setText(f"{count} {noun} selected")
        self._delete_elements_btn.setEnabled(bool(count))
        if hasattr(self, "_pivot_actions"):
            for name, action in self._pivot_actions.items():
                action.setChecked(name == self._viewport.edit_pivot)
            for name, action in self._orientation_actions.items():
                action.setChecked(
                    name == self._viewport.edit_orientation)
            self._proportional_action.setChecked(
                self._viewport.proportional_enabled)

    def _set_work_mode(self, mode):
        if mode == "edit":
            self._enter_edit_mode()
        else:
            self._viewport.exit_edit_mode()
            self._sync_edit_controls()
            self.statusBar().showMessage("Object mode")

    def _toggle_edit_mode(self):
        self._set_work_mode(
            "object" if self._viewport.edit_mode else "edit")

    def _set_element_mode(self, mode):
        if not self._viewport.edit_mode:
            return
        self._viewport.set_edit_element_mode(mode)
        self._sync_edit_controls()

    def _toggle_box_select(self):
        if not self._viewport.edit_mode:
            return
        self._viewport.set_box_select_enabled(
            not self._viewport.box_select_enabled)
        self._sync_edit_controls()

    def _ensure_editable_mesh(self, obj):
        """Make one object editable, explicitly and undoably.

        A primitive becomes a mesh from the exact geometry path it
        was drawing through, keeping its id, name, transform,
        material, parameters, and shading flags. An imported asset
        is copied into scene mesh data; the original .mesh.json is
        never rewritten. Scene storage is what makes whole-scene
        undo, save, and export agree.
        """
        if _is_light(obj):
            self.statusBar().showMessage(
                "Lights do not have mesh elements to edit. "
                "Their controls are in the inspector")
            return False
        if obj.get("kind") == "emitter":
            self.statusBar().showMessage(
                "Emitters do not have mesh elements to edit")
            return False
        if isinstance(obj.get("mesh_data"), dict):
            try:
                meshfile_mod.validate_mesh(obj["mesh_data"])
            except ValueError as exc:
                self.statusBar().showMessage(
                    f"Edited mesh could not be read: {exc}")
                return False
            return True
        if obj.get("shape") == "mesh":
            mesh_file = obj.get("mesh_file")
            base = self._scene_base_path()
            path = None
            if mesh_file:
                path = mesh_file if os.path.isabs(mesh_file) else (
                    os.path.join(base, mesh_file) if base else None)
            if path is None:
                self.statusBar().showMessage(
                    "This mesh file cannot be found, so it cannot be edited")
                return False
            try:
                mesh = meshfile_mod.load_mesh(path)
            except (OSError, ValueError) as exc:
                self.statusBar().showMessage(
                    f"Mesh file could not be read: {exc}")
                return False
            self._push_undo()
            obj["mesh_data"] = {
                key: list(mesh[key])
                for key in ("positions", "normals", "uvs", "indices")}
            obj["mesh_revision"] = 0
            self.statusBar().showMessage(
                "Edit copy stored in the scene. The imported file is unchanged")
            return True

        shape = obj.get("shape", "box")
        smooth = obj.get("smooth_shading", default_smooth_shading(shape))
        if smooth:
            mesh = tessellate_indexed(shape, obj.get("params", {}))
        else:
            soup = tessellate(shape, obj.get("params", {}))
            mesh = {"positions": soup["positions"],
                    "normals": soup["normals"], "uvs": soup["uvs"],
                    "indices": list(range(len(soup["positions"]) // 3))}
        self._push_undo()
        obj["mesh_data"] = {
            key: list(mesh[key])
            for key in ("positions", "normals", "uvs", "indices")}
        obj["mesh_revision"] = 0
        obj["mesh_source_shape"] = shape
        obj["shape"] = "mesh"
        self.statusBar().showMessage(
            f"Converted {obj['name']} to an editable mesh. Undo restores the primitive")
        return True

    def _enter_edit_mode(self):
        obj = find_object(self.scene, self.selected_id) \
            if self.selected_id else None
        if obj is None:
            self.statusBar().showMessage("Select an object first")
            self._sync_edit_controls()
            return False
        if not self._ensure_editable_mesh(obj):
            self._sync_edit_controls()
            return False
        self._refresh_outliner()
        self._refresh_inspector()
        self._refresh_counts()
        if not self._viewport.enter_edit_mode(obj["id"]):
            self.statusBar().showMessage("This mesh cannot be edited")
            self._sync_edit_controls()
            return False
        self._sync_edit_controls()
        self._viewport.setFocus()
        return True

    def _delete_edit_selection(self):
        if not self._viewport.edit_mode \
                or not self._viewport.edit_selection:
            return False
        self._push_undo()
        if not self._viewport.delete_edit_selection():
            self._undo_stack.pop()
            return False
        self._refresh_counts()
        self._sync_edit_controls()
        self.statusBar().showMessage("Selected elements deleted")
        return True

    # -- mesh construction tools (M3) --------------------------------
    def _build_amount_cm(self):
        """The Amount, in cm. The spin is the truth: the slider
        only reaches the sizes a hand drags through."""
        return float(self._build_amount_spin.value())

    def _on_build_amount_slider(self, value):
        # Session state only: no scene change, no undo step, no
        # unsaved mark until a tool actually runs. Signals are
        # blocked across the pair so the two controls cannot
        # chase each other.
        self._build_amount_spin.blockSignals(True)
        self._build_amount_spin.setValue(value / 10.0)
        self._build_amount_spin.blockSignals(False)
        self._viewport.set_proportional(
            self._viewport.proportional_enabled, value / 10.0)

    def _on_build_amount_spin(self, value):
        # A typed amount past the slider's reach stands as typed;
        # the slider just sits at its end.
        reached = max(-BUILD_AMOUNT_SLIDER_CM,
                      min(BUILD_AMOUNT_SLIDER_CM, float(value)))
        self._build_amount_slider.blockSignals(True)
        self._build_amount_slider.setValue(int(round(reached * 10)))
        self._build_amount_slider.blockSignals(False)
        self._viewport.set_proportional(
            self._viewport.proportional_enabled, float(value))

    @staticmethod
    def _checked_build_mesh(mesh):
        """One tool result as stored scene mesh data, or ValueError.

        The same validation a mesh file and an edited mesh go
        through, run before undo is snapshotted, so a result that
        cannot be stored never becomes an undo step. Only the four
        stored arrays come back, never the counts and bounds the
        validator works out.
        """
        try:
            raw = {key: list(mesh[key]) for key in
                   ("positions", "normals", "uvs", "indices")}
        except (KeyError, TypeError):
            raise ValueError(
                "the tool did not return a whole mesh") from None
        checked = meshfile_mod.validate_mesh(raw)
        return {key: list(checked[key]) for key in raw}

    def _build_target(self):
        """The object being edited, or None with the reason shown."""
        if not self._viewport.edit_mode:
            self.statusBar().showMessage("Enter Edit mode first")
            return None
        obj = find_object(self.scene, self._viewport.edit_object_id)
        if obj is None or _is_light(obj) \
                or not isinstance(obj.get("mesh_data"), dict):
            self.statusBar().showMessage("This mesh cannot be edited")
            return None
        return obj

    def _finish_build_tool(self, message):
        self._refresh_outliner()
        self._refresh_inspector()
        self._refresh_counts()
        self._sync_edit_controls()
        self.statusBar().showMessage(message)

    def _apply_mesh_tool(self, name):
        """Run one Build tool on the edited object. True when it ran.

        The tool works on a copy of the mesh first. An invalid
        selection, an amount the geometry cannot take, or a result
        that cannot be stored says so in plain words and leaves
        the scene, the undo stack, and the unsaved mark exactly as
        they were. Only a finished tool snapshots undo, so every
        tool is one undo step, Separate's new object included.
        """
        obj = self._build_target()
        if obj is None:
            return False
        if name not in self._build_actions \
                and name not in self._precision_actions:
            self.statusBar().showMessage(f"Unknown mesh tool: {name}")
            return False
        mode = self._viewport.edit_element_mode
        selection = self._viewport.edit_selection
        amount = self._build_amount_cm()
        mesh = scene_copy(obj["mesh_data"])
        part = None
        try:
            if name == "extrude":
                result, result_mode, result_selection = \
                    meshedit_mod.extrude_faces(
                        mesh, mode, selection, amount)
            elif name == "inset":
                result, result_mode, result_selection = \
                    meshedit_mod.inset_faces(
                        mesh, mode, selection, amount)
            elif name == "merge":
                result, result_mode, result_selection = \
                    meshedit_mod.merge_vertices(mesh, mode, selection)
            elif name == "subdivide":
                result, result_mode, result_selection = \
                    meshedit_mod.subdivide_faces(mesh, mode, selection)
            elif name == "duplicate":
                # Clear of the original along X, never hidden inside
                # it: the copy comes back selected for the gizmo.
                result, result_mode, result_selection = \
                    meshedit_mod.duplicate_geometry(
                        mesh, mode, selection, (amount, 0.0, 0.0))
            elif name == "create_face":
                result, result_mode, result_selection = \
                    meshedit_mod.create_face(mesh, mode, selection)
            elif name == "loop_cut":
                result, result_mode, result_selection = \
                    meshedit_mod.loop_cut(mesh, mode, selection, amount)
            elif name == "knife":
                start, end, view = self._knife_points
                result, result_mode, result_selection = \
                    meshedit_mod.knife_cut(
                        mesh, mode, selection, start, end, view)
            elif name == "bevel":
                result, result_mode, result_selection = \
                    meshedit_mod.bevel_edges(
                        mesh, mode, selection, amount)
            elif name.startswith("snap_"):
                result, result_mode, result_selection = \
                    meshedit_mod.snap_selection(
                        mesh, mode, selection, name[5:])
            elif name == "recalculate":
                result, result_mode, result_selection = \
                    meshedit_mod.recalculate_normals(mesh)
            elif name == "flip":
                result, result_mode, result_selection = \
                    meshedit_mod.flip_faces(mesh, mode, selection)
            elif name in ("shade_smooth", "shade_flat"):
                result, result_mode, result_selection = \
                    meshedit_mod.shade_faces(
                        mesh, mode, selection,
                        smooth=name == "shade_smooth")
            else:  # separate
                result, separated = meshedit_mod.separate_geometry(
                    mesh, mode, selection)
                result_mode, result_selection = mode, set()
            result = self._checked_build_mesh(result)
            if result_mode not in meshedit_mod.ELEMENT_MODES:
                raise ValueError(
                    f"the tool returned an unknown selection "
                    f"mode: {result_mode!r}")
            if name == "separate":
                # The part is this object with new geometry: same
                # transform, material, and flags, so it stands
                # exactly where the faces were. A new id is also
                # what keeps the original's animation keys off it,
                # because keys are stored by object id. The mesh
                # file goes: the stored mesh is the part, and the
                # file still holds the whole imported object.
                part = scene_copy(obj)
                part["id"] = new_object("mesh")["id"]
                part["name"] = f"{obj['name']} part"
                part["shape"] = "mesh"
                part["mesh_data"] = self._checked_build_mesh(separated)
                part["mesh_revision"] = 0
                part.pop("mesh_file", None)
        except meshedit_mod.MeshEditError as exc:
            self.statusBar().showMessage(
                str(exc) or "That selection cannot do that. "
                            "Nothing changed.")
            return False
        except ValueError as exc:
            self.statusBar().showMessage(
                f"That tool could not finish: {exc}. Nothing changed.")
            return False
        self._push_undo()
        if part is not None:
            self.scene["objects"].append(part)
        # The original stays the edited, selected object, Separate
        # included: its remaining mesh, with nothing selected.
        self._viewport.replace_edit_mesh(
            result, result_mode, result_selection)
        self._finish_build_tool({
            "extrude": f"Extruded {amount:.1f} cm",
            "inset": f"Inset {amount:.1f} cm",
            "merge": "Selected vertices merged",
            "subdivide": "Selected faces subdivided",
            "duplicate": f"Copy made {amount:.1f} cm along X. "
                         "The gizmo can move it",
            "create_face": "Face made",
            "separate": f"Separated into {part['name']}"
                        if part is not None else "Separated",
            "loop_cut": "Loop cut. The new loop is selected",
            "knife": "Knife cut. The cut edges are selected",
            "bevel": f"Bevelled {amount:.1f} cm",
            "snap_vertex": "Snapped to the nearest vertex",
            "snap_edge": "Snapped to the nearest edge",
            "snap_face": "Snapped to the nearest face",
            "recalculate": "Normals recalculated",
            "flip": "Selected faces flipped",
            "shade_smooth": "Selected faces shade smooth",
            "shade_flat": "Selected faces shade flat",
        }[name])
        return True

    # -- mesh precision session (M4) ---------------------------------
    def _set_edit_pivot(self, pivot):
        self._viewport.set_edit_pivot(pivot)
        self._sync_edit_controls()
        self.statusBar().showMessage(
            f"Pivot: {self._pivot_actions[pivot].text().lower()}")

    def _set_edit_orientation(self, orientation):
        self._viewport.set_edit_orientation(orientation)
        self._sync_edit_controls()
        self.statusBar().showMessage(
            "Edit axes: " + ("the object axes, turned with it"
                             if orientation == "local"
                             else "the scene axes"))

    def _on_proportional_toggled(self, checked=False):
        # Session state only, like the Amount itself: no scene
        # change and no undo step until a drag actually moves
        # geometry, and that drag is one step however much of the
        # shape its falloff carried.
        amount = self._build_amount_cm()
        self._viewport.set_proportional(checked, amount)
        self._sync_edit_controls()
        if not checked:
            self.statusBar().showMessage("Proportional editing off")
        elif amount > 0.0:
            self.statusBar().showMessage(
                f"Proportional editing on. A gizmo drag carries "
                f"vertices within {amount:.1f} cm, less the "
                f"farther away they are")
        else:
            self.statusBar().showMessage(
                "Proportional editing on. Set the Amount above "
                "zero for the radius in centimetres")

    def _start_knife(self):
        """Arm the two-click knife, or say what it needs."""
        obj = self._build_target()
        if obj is None:
            return False
        topology = self._viewport.edit_topology()
        faces = meshedit_mod.selected_face_indices(
            topology, self._viewport.edit_element_mode,
            self._viewport.edit_selection)
        if not faces:
            self.statusBar().showMessage(
                "Select the faces to cut first, then click two "
                "points on them with the knife.")
            return False
        if not self._viewport.start_knife():
            return False
        self._viewport.setFocus()
        self.statusBar().showMessage(
            "Knife: click the first point on the selected faces. "
            "Escape stops.")
        return True

    def _on_knife_finished(self, start, end, view):
        self._knife_points = (start, end, view)
        self._apply_mesh_tool("knife")

    def _refresh_join_menu(self):
        """Fill the Join menu from the scene as it is right now.

        Every other object is listed, emitters included: picking
        one that cannot join says why in plain words, which a
        greyed-out name never does. Lights are the one exception
        (C3): a light is not a thing standing in the scene to
        join into a mesh, and every scene now carries some, so
        listing them would bury the real targets under names
        that can only ever be refused.
        """
        self._join_menu.clear()
        self._join_actions = {}
        edit_id = self._viewport.edit_object_id
        if edit_id is None:
            action = QtGui.QAction("Enter Edit mode first", self)
            action.setEnabled(False)
            self._join_menu.addAction(action)
            return
        others = [o for o in self.scene["objects"]
                  if o["id"] != edit_id and not _is_light(o)]
        if not others:
            action = QtGui.QAction("No other object to join", self)
            action.setEnabled(False)
            self._join_menu.addAction(action)
            return
        for obj in others:
            name = obj.get("name") or obj["id"]
            # A bare ampersand in a menu label is a mnemonic marker
            # and eats the letter after it, so a name carrying one
            # is escaped for the label only.
            label = f"{name} ({obj.get('shape', 'box')})".replace(
                "&", "&&")
            action = QtGui.QAction(label, self)
            action.setToolTip(
                f"Join {name} into this object, where it stands.")
            action.setData(obj["id"])
            action.triggered.connect(
                lambda _checked=False, oid=obj["id"]:
                self._join_mesh_object(oid))
            self._join_actions[obj["id"]] = action
            self._join_menu.addAction(action)

    def _has_animation_keys(self, object_id):
        tracks = self.scene.get("animation", {}).get(
            "keys", {}).get(object_id)
        if not isinstance(tracks, dict):
            return bool(tracks)
        return any(bool(keys) for keys in tracks.values())

    def _read_object_mesh(self, obj):
        """(mesh, None) for one object, or (None, plain reason).

        Read-only, through the exact geometry path the object draws
        and _ensure_editable_mesh converts through: stored mesh
        data, the mesh file, or the primitive tessellated the way
        its shading flag draws it. Join validates the other object
        through here, so a refusal never converts, stores, or
        otherwise changes it.
        """
        name = obj.get("name") or obj["id"]
        if _is_light(obj):
            return None, (f"{name} is a light, so it has no mesh "
                          "to join. Nothing changed.")
        try:
            if isinstance(obj.get("mesh_data"), dict):
                return self._checked_build_mesh(obj["mesh_data"]), None
            if obj.get("shape") == "mesh":
                mesh_file = obj.get("mesh_file")
                base = self._scene_base_path()
                path = None
                if mesh_file:
                    path = mesh_file if os.path.isabs(mesh_file) else (
                        os.path.join(base, mesh_file) if base else None)
                if path is None or not os.path.isfile(path):
                    return None, (f"{name} has no mesh file that can "
                                  "be found, so it cannot be joined. "
                                  "Nothing changed.")
                return self._checked_build_mesh(
                    meshfile_mod.load_mesh(path)), None
            shape = obj.get("shape", "box")
            if obj.get("smooth_shading", default_smooth_shading(shape)):
                mesh = tessellate_indexed(shape, obj.get("params", {}))
            else:
                soup = tessellate(shape, obj.get("params", {}))
                mesh = {"positions": soup["positions"],
                        "normals": soup["normals"], "uvs": soup["uvs"],
                        "indices": list(
                            range(len(soup["positions"]) // 3))}
            return self._checked_build_mesh(mesh), None
        except (OSError, ValueError, KeyError, TypeError,
                ZeroDivisionError) as exc:
            return None, (f"{name} could not be read: {exc}. "
                          "Nothing changed.")

    @staticmethod
    def _build_object_matrix(obj):
        """One object's model matrix, or None when it cannot be
        worked with: a transform that is not three finite numbers
        a group, or a zero scale, which has no inverse and flattens
        the object to nothing."""
        values = {}
        for key, fallback in (("position", [0.0, 0.0, 0.0]),
                              ("rotation", [0.0, 0.0, 0.0]),
                              ("scale", [1.0, 1.0, 1.0])):
            try:
                vals = [float(v) for v in obj.get(key, fallback)]
            except (TypeError, ValueError):
                return None
            if len(vals) != 3 or not all(math.isfinite(v) for v in vals):
                return None
            values[key] = vals
        if any(v == 0.0 for v in values["scale"]):
            return None
        matrix = compose_matrix(values["position"], values["rotation"],
                                values["scale"])
        if not all(math.isfinite(v) for row in matrix for v in row):
            return None
        return matrix

    @staticmethod
    def _matrix_inverts(matrix, inverse):
        """True when inverse really inverts matrix. mat_inverse
        falls back to identity on a pivot too small to divide by,
        and an identity quietly standing in for an inverse would
        put joined geometry in the wrong place, so the product is
        checked instead of trusted."""
        product = mat_mul(matrix, inverse)
        return all(math.isfinite(product[i][j])
                   and abs(product[i][j]
                           - (1.0 if i == j else 0.0)) <= 1e-3
                   for i in range(4) for j in range(4))

    @staticmethod
    def _mesh_in_target_space(mesh, relative, relative_inverse):
        """One mesh carried through a relative transform, whole.

        Positions go through the matrix. Normals go through the
        inverse-transpose and are re-normalized, the same rule the
        exporters use, so a rotated or unevenly scaled object
        keeps normals perpendicular to its surface; a stored
        normal with no length stays as stored rather than gaining
        an invented one. A reflection (a negative determinant,
        from a mirrored scale on either object) flips every
        triangle's winding, so each triangle is turned back or
        the joined faces would face inward. UVs are untouched.
        """
        positions = []
        for i in range(0, len(mesh["positions"]), 3):
            positions.extend(apply_matrix(
                relative, mesh["positions"][i:i + 3]))
        inv = relative_inverse
        normals = []
        for i in range(0, len(mesh["normals"]), 3):
            nx, ny, nz = mesh["normals"][i:i + 3]
            turned = (inv[0][0] * nx + inv[1][0] * ny + inv[2][0] * nz,
                      inv[0][1] * nx + inv[1][1] * ny + inv[2][1] * nz,
                      inv[0][2] * nx + inv[1][2] * ny + inv[2][2] * nz)
            length = math.sqrt(sum(v * v for v in turned))
            normals.extend((nx, ny, nz) if length < 1e-12
                           else tuple(v / length for v in turned))
        m = relative
        determinant = (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
        indices = list(mesh["indices"])
        if determinant < 0.0:
            indices = [index for i in range(0, len(indices), 3)
                       for index in (indices[i], indices[i + 2],
                                     indices[i + 1])]
        return {"positions": positions, "normals": normals,
                "uvs": list(mesh["uvs"]), "indices": indices}

    def _join_mesh_object(self, other_id):
        """Join another object into the edited one. True when it ran.

        The edited object keeps its id, name, transform, and
        material; the other object's geometry is carried from its
        own space into the world and back into the edited object's
        space, so it stands exactly where it stood, and the joined
        faces come back selected. One material lives on a whole
        object, and animation keys move a whole object, so a
        different material or keys on either side are refused in
        plain words rather than silently dropped. Keys are also
        why the stored transforms are the drawn ones here: with no
        keys, sampling changes nothing. Everything is validated on
        copies first, so a refusal changes no object, no undo
        step, and no unsaved mark; a finished join is one undo.
        """
        obj = self._build_target()
        if obj is None:
            return False
        other = find_object(self.scene, other_id) if other_id else None
        if other is None or other["id"] == obj["id"]:
            self.statusBar().showMessage(
                "Pick another object to join. Nothing changed.")
            return False
        if _is_light(obj) or _is_light(other):
            self.statusBar().showMessage(
                "Lights cannot be joined into a mesh. "
                "Nothing changed.")
            return False
        if obj.get("kind") == "emitter" \
                or other.get("kind") == "emitter":
            self.statusBar().showMessage(
                "Emitters cannot be joined. Nothing changed.")
            return False
        for candidate in (obj, other):
            if self._has_animation_keys(candidate["id"]):
                self.statusBar().showMessage(
                    f"{candidate.get('name') or candidate['id']} has "
                    "animation keys, so it cannot be joined. "
                    "Nothing changed.")
                return False
        if obj.get("material") != other.get("material"):
            self.statusBar().showMessage(
                "Join needs the same material on both objects. "
                "Nothing changed.")
            return False
        mesh, reason = self._read_object_mesh(other)
        if mesh is None:
            self.statusBar().showMessage(reason)
            return False
        target_matrix = self._build_object_matrix(obj)
        other_matrix = self._build_object_matrix(other)
        if target_matrix is None or other_matrix is None:
            self.statusBar().showMessage(
                "One of the objects has a zero scale or a transform "
                "that cannot be read, so they cannot be joined. "
                "Nothing changed.")
            return False
        target_inverse = mat_inverse(target_matrix)
        other_inverse = mat_inverse(other_matrix)
        relative = mat_mul(target_inverse, other_matrix)
        relative_inverse = mat_mul(other_inverse, target_matrix)
        if not self._matrix_inverts(target_matrix, target_inverse) \
                or not self._matrix_inverts(other_matrix, other_inverse) \
                or not all(math.isfinite(v)
                           for matrix in (relative, relative_inverse)
                           for row in matrix for v in row):
            self.statusBar().showMessage(
                "One of the objects has a scale too extreme to join "
                "safely. Nothing changed.")
            return False
        try:
            other_local = self._checked_build_mesh(
                self._mesh_in_target_space(mesh, relative,
                                           relative_inverse))
            result, result_mode, result_selection = \
                meshedit_mod.join_meshes(
                    scene_copy(obj["mesh_data"]), other_local)
            result = self._checked_build_mesh(result)
            if result_mode not in meshedit_mod.ELEMENT_MODES:
                raise ValueError(
                    f"the tool returned an unknown selection "
                    f"mode: {result_mode!r}")
        except meshedit_mod.MeshEditError as exc:
            self.statusBar().showMessage(
                str(exc) or "Those objects cannot be joined. "
                            "Nothing changed.")
            return False
        except ValueError as exc:
            self.statusBar().showMessage(
                f"Join could not finish: {exc}. Nothing changed.")
            return False
        self._push_undo()
        self.scene["objects"] = [o for o in self.scene["objects"]
                                 if o["id"] != other["id"]]
        # No keys were allowed, but an empty tracks entry can still
        # be sitting there; it goes with the object.
        self.scene.get("animation", {}).get("keys", {}).pop(
            other["id"], None)
        self._viewport.replace_edit_mesh(
            result, result_mode, result_selection)
        self._finish_build_tool(
            f"Joined {other.get('name') or other['id']} into "
            f"{obj['name']}")
        return True

    # -- wheel (R2): open, close, dispatch ----------------------------
    def _toggle_wheel(self):
        """Q: open the wheel, or close it if it is open. Closing
        hands focus back to the viewport so W/E/R keep working."""
        if self._wheel is not None and self._wheel.isVisible():
            self._close_wheel()
            return
        self._open_wheel()

    def _open_wheel(self):
        """Open the wheel docked bottom-centre over the viewport.
        Opening changes nothing — no re-render, no camera move,
        no selection change, no undo step — but it syncs the
        pages from the selected material first."""
        if self._wheel is None:
            self._wheel = Wheel(self._center_pane)
            self._wheel.page_changed.connect(
                self._on_wheel_page_changed)
            self._wheel.slice_activated.connect(
                self._on_wheel_slice_activated)
            self._wheel.slice_hovered.connect(
                self._on_wheel_slice_hovered)
            self._wheel.slice_hover_cleared.connect(
                self._on_wheel_slice_hover_cleared)
            self._wheel.search_changed.connect(
                self._on_wheel_search_changed)
            self._wheel.close_requested.connect(self._close_wheel)
            self._wheel.image_maps_requested.connect(
                self._open_image_maps)
            self._wheel.text_focus_changed.connect(
                self._on_wheel_text_focus)
            self._wheel.dial.valueChanged.connect(
                self._on_wheel_dial_changed)
            self._wheel.dial.editingFinished.connect(
                self._commit_live_edit)
            # P1: the wheel paints the pictures this provider
            # returns for each slice's picture key.
            self._wheel.set_thumbnail_provider(self._thumb_image)
            self._wheel.set_help(self._wheel_default_help())
        # PKL: the wheel now exists — loaded packs put their
        # bottom-row buttons on it.
        self._pack_manager.attach_wheel(self._wheel)
        self._sync_wheel()
        self._wheel.open()

    def _close_wheel(self):
        if self._wheel is None:
            return
        # Closing ends any hover-preview (UI12): the object
        # renders from its stored material again.
        self._clear_material_preview()
        self._wheel.close_wheel()
        self._viewport.setFocus()

    # -- pictures (P1): the thumbnail bank -------------------------

    def _thumbnail_bank(self):
        """The one thumbnail bank for this window, built on first
        use. Its disk cache is the textures' own folder — the
        viewport's override included — so the Image maps dialog's
        measured size and Clear button cover the pictures too."""
        if self._thumb_bank is None:
            bank = thumbnails_mod.ThumbnailBank(
                lambda: texture_cache_mod.texture_cache_dir(
                    self._viewport._texture_cache_dir))
            bank.on_baked = self._on_thumbnails_baked
            self._thumb_bank = bank
        return self._thumb_bank

    def _thumb_image(self, thumb, priority=False):
        """The wheel's thumbnail provider: a slice's picture, or
        None while it is still being made (the slice keeps its
        colour dot meanwhile, and the pump below brings the
        picture). The descriptor is the window's own spelling of
        what the picture must show — a style as a pick delivers
        it, or the current material under one layout — and it is
        resolved here, where the material lives, so the wheel
        never learns what a material is."""
        if not isinstance(thumb, tuple) or not thumb:
            return None
        bank = self._thumbnail_bank()
        kind = thumb[0]
        if kind == "flat":
            return bank.flat_image(thumb[1])
        if kind == "style":
            image = bank.style_image(thumb[1], priority=priority)
        elif kind == "layout":
            _kind, style, layout, color, params, sizes = thumb
            image = bank.style_image(
                style, layout=layout, base_color=color,
                params=dict(params), sizes=sizes, priority=priority)
        else:
            return None
        if image is None:
            self._ensure_thumb_timer()
        return image

    def _ensure_thumb_timer(self):
        """Run the bake pump while pictures are queued: one bake
        per tick, so a page of pictures fills in without the
        wheel ever freezing on a bake."""
        if self._thumb_timer is None:
            self._thumb_timer = QtCore.QTimer(self)
            self._thumb_timer.setInterval(10)
            self._thumb_timer.timeout.connect(self._pump_thumbnails)
        if not self._thumb_timer.isActive():
            self._thumb_timer.start()

    def _pump_thumbnails(self):
        if self._thumb_bank is None \
                or self._thumb_bank.pending_count() == 0:
            if self._thumb_timer is not None:
                self._thumb_timer.stop()
            return
        self._thumb_bank.pump(1)
        if self._thumb_bank.pending_count() == 0 \
                and self._thumb_timer is not None:
            self._thumb_timer.stop()

    def _on_thumbnails_baked(self):
        """A queued picture landed: repaint the wheel (its slices
        ask the provider again on paint), refresh the large
        preview in case the hovered picture was the one baking,
        and refresh the maps dialog if it is showing thumbnails
        of the user's files."""
        if self._wheel is not None:
            self._wheel.canvas.update()
            self._wheel.refresh_preview()
        if self._image_maps_dialog is not None \
                and self._image_maps_dialog.isVisible():
            self._refresh_image_maps_dialog()

    # -- image maps (TX): dialog, picking, live preview --------------
    def _open_image_maps(self):
        """Open the image-maps dialog for the selected object.

        Non-modal on purpose: the whole point is watching the
        maps land on the object in the viewport, and orbiting to
        check them, without closing anything first. The dialog
        follows the selection (through _sync_wheel), so it never
        shows another object's maps. Returns the dialog, or None
        with no selection."""
        obj, _mat = self._wheel_material()
        if obj is None:
            self.statusBar().showMessage("Select an object first")
            return None
        dialog = self._build_image_maps_dialog()
        if not dialog.isVisible():
            # Park it over the right side of the window, clear of
            # most of the viewport, clamped onto the screen.
            point = self.mapToGlobal(QtCore.QPoint(
                max(0, self.width() - dialog.width() - 24), 48))
            screen = self.screen()
            if screen is not None:
                area = screen.availableGeometry()
                point.setX(min(max(area.left(), point.x()),
                               area.right() - dialog.width()))
                point.setY(min(max(area.top(), point.y()),
                               area.bottom() - dialog.height()))
            dialog.move(point)
        # Clicks on the dialog are outside the wheel's rect, and
        # the wheel swallows the click that dismisses it: without
        # this, the first click on the dialog would close the
        # wheel and do nothing else. Suspended while the dialog
        # is up, restored when it closes. The pane shortcuts
        # (W/E/R/Q) need no such care: they are scoped to the
        # centre pane and its children, and the dialog is its own
        # window, so typing in a spin can never fire them.
        if self._wheel is not None:
            self._wheel.suspend_outside_close(True)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def _on_image_maps_closed(self):
        if self._wheel is not None:
            self._wheel.suspend_outside_close(False)

    def _build_image_maps_dialog(self):
        """Build (once) and refresh the image-maps dialog, and
        return it unshown, so tests can drive every control with
        no modal dialog anywhere. Seven map rows, one shared
        placement for all of them, the cutout and glow numbers,
        and a plain memory and warnings line. Sized to fit a
        1366x768 screen with room for decorations."""
        if self._image_maps_dialog is not None:
            self._refresh_image_maps_dialog()
            return self._image_maps_dialog
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Image maps")
        dialog.setModal(False)
        dialog.finished.connect(
            lambda _result: self._on_image_maps_closed())
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.setSpacing(6)
        layout.addWidget(_help_label(
            "Pick a PNG or JPG image for any row and it shows on "
            "the selected object right away. Rows you leave empty "
            "keep the material as it is. A saved scene keeps its "
            "own copies in an assets/textures folder next to the "
            "scene file, so the scene travels whole and your "
            "original images stay where they are."))
        labels = dict(image_maps_mod.MAP_LABELS)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(6)
        grid.setHorizontalSpacing(14)
        grid.setColumnStretch(2, 1)
        for row, role in enumerate(image_maps_mod.MAP_ROLES):
            name = QtWidgets.QLabel(
                str(labels.get(role, role)).replace("&", "&&"))
            grid.addWidget(name, row, 0)
            # P1: each row shows its own picture — the chosen
            # file's thumbnail, or the magenta checker when the
            # file is missing or unreadable, the same stand-in
            # the viewport draws on the object. An empty row
            # shows an empty frame: no picture is no picture.
            thumb = QtWidgets.QLabel("")
            thumb.setFixedSize(52, 52)
            thumb.setAlignment(QtCore.Qt.AlignCenter)
            thumb.setStyleSheet(
                "border: 1px solid %s;" % style_mod.MUTED)
            grid.addWidget(thumb, row, 1)
            file_label = QtWidgets.QLabel("None")
            file_label.setMinimumWidth(180)
            grid.addWidget(file_label, row, 2)
            choose = QtWidgets.QPushButton("Choose…")
            choose.clicked.connect(
                lambda _checked=False, r=role:
                self._choose_material_map(r))
            grid.addWidget(choose, row, 3)
            clear = QtWidgets.QPushButton("Clear")
            clear.clicked.connect(
                lambda _checked=False, r=role:
                self._clear_material_map(r))
            grid.addWidget(clear, row, 4)
            self._image_maps_file_labels[role] = file_label
            self._image_maps_thumb_labels[role] = thumb
            self._image_maps_choose_btns[role] = choose
            self._image_maps_clear_btns[role] = clear
        layout.addLayout(grid)

        # One shared placement for every map (the core keeps no
        # caps; a Qt spin needs finite ends, so these ends sit
        # far past any real placement and only limit what the
        # box can show). Scale may be negative, which flips the
        # maps; zero is refused in the handler, since a spin
        # cannot leave a hole in the middle of its range. Alpha
        # cutoff is a real 0 to 1; emissive strength gets a wide
        # top end for a hard glow.
        def spin(key, low, high, decimals, step):
            box = QtWidgets.QDoubleSpinBox()
            box.setRange(low, high)
            box.setDecimals(decimals)
            box.setSingleStep(step)
            box.setMinimumWidth(110)
            box.valueChanged.connect(
                lambda _value, k=key:
                self._on_image_map_spin_changed(k))
            box.editingFinished.connect(
                lambda k=key: self._on_image_map_spin_finished(k))
            self._image_maps_spins[key] = box
            return box

        layout.addWidget(QtWidgets.QLabel(
            "Placement (all maps together)"))
        place = QtWidgets.QGridLayout()
        place.setSpacing(6)
        place.addWidget(QtWidgets.QLabel("Offset X"), 0, 0)
        place.addWidget(spin("offset_x", -100000.0, 100000.0,
                             3, 0.05), 0, 1)
        place.addWidget(QtWidgets.QLabel("Offset Y"), 0, 2)
        place.addWidget(spin("offset_y", -100000.0, 100000.0,
                             3, 0.05), 0, 3)
        place.addWidget(QtWidgets.QLabel("Scale X"), 1, 0)
        place.addWidget(spin("scale_x", -100000.0, 100000.0,
                             3, 0.1), 1, 1)
        place.addWidget(QtWidgets.QLabel("Scale Y"), 1, 2)
        place.addWidget(spin("scale_y", -100000.0, 100000.0,
                             3, 0.1), 1, 3)
        place.addWidget(QtWidgets.QLabel("Rotation (degrees)"), 2, 0)
        place.addWidget(spin("rotation", -3600.0, 3600.0,
                             2, 1.0), 2, 1)
        layout.addLayout(place)
        layout.addWidget(_help_label(
            "Offset slides the maps across the surface. Scale 2 "
            "repeats them twice as often, 0.5 spreads one copy "
            "wider, and a negative scale flips them. Rotation "
            "turns them, in degrees."))
        numbers = QtWidgets.QGridLayout()
        numbers.setSpacing(6)
        numbers.addWidget(QtWidgets.QLabel("Alpha cutoff"), 0, 0)
        numbers.addWidget(spin("alpha_cutoff", 0.0, 1.0,
                               3, 0.05), 0, 1)
        numbers.addWidget(QtWidgets.QLabel("Emissive strength"), 0, 2)
        numbers.addWidget(spin("emissive_strength", 0.0, 1000.0,
                               2, 0.1), 0, 3)
        layout.addLayout(numbers)
        layout.addWidget(_help_label(
            "Alpha cutoff is how see-through a spot must be "
            "before it is cut away entirely, like the holes in a "
            "leaf picture. Emissive strength is how hard the "
            "emissive map glows."))
        self._image_maps_status = QtWidgets.QLabel("")
        self._image_maps_status.setWordWrap(True)
        layout.addWidget(self._image_maps_status)
        row = QtWidgets.QHBoxLayout()
        # TX2: the disk cache is the user's disk, so its size is
        # shown above and clearing it is one click here — no folder
        # to hunt down, no terminal. It deletes only the copies the
        # program made for itself.
        clear_cache = QtWidgets.QPushButton("Clear texture cache")
        clear_cache.setToolTip(
            "Delete the saved texture copies on disk, so pictures "
            "and built-in styles load faster next time. Your own "
            "images and your scene are not touched, and copies are "
            "made again as they are needed.")
        clear_cache.clicked.connect(self._clear_texture_cache)
        self._image_maps_clear_cache_btn = clear_cache
        row.addWidget(clear_cache)
        row.addStretch(1)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(dialog.close)
        row.addWidget(close)
        layout.addLayout(row)
        dialog.resize(660, 600)
        self._image_maps_dialog = dialog
        self._refresh_image_maps_dialog()
        return dialog

    def _image_map_spin_value(self, mat, key):
        """The stored number one dialog spin shows, defaults and
        all, read through the core's own normalizing."""
        if key == "alpha_cutoff":
            return image_maps_mod.map_number(
                mat.get("alpha_cutoff"),
                image_maps_mod.DEFAULT_ALPHA_CUTOFF, 0.0, 1.0)
        if key == "emissive_strength":
            return image_maps_mod.map_number(
                mat.get("emissive_strength"),
                image_maps_mod.DEFAULT_EMISSIVE_STRENGTH, 0.0)
        transform = image_maps_mod.normalize_map_transform(
            mat.get("map_transform"))
        if key == "rotation":
            return float(transform["rotation"])
        group, axis = key.rsplit("_", 1)
        return float(transform[group][0 if axis == "x" else 1])

    def _refresh_image_map_thumb(self, role, path):
        """One map row's picture (P1): the chosen file's own
        thumbnail while it loads (an empty frame until the bank's
        pump brings it), the magenta checker when the file is
        missing or cannot be read — the same stand-in the
        viewport draws — and an empty frame when no file is
        chosen. The tooltip says which of those it is, in the
        same plain words the viewport's warnings use."""
        thumb = self._image_maps_thumb_labels.get(role)
        if thumb is None:
            return
        if not path:
            thumb.setPixmap(QtGui.QPixmap())
            thumb.setToolTip("")
            return
        resolved = image_maps_mod.resolve_map_path(
            path, self._scene_base_path())
        if not os.path.isfile(resolved):
            thumb.setPixmap(QtGui.QPixmap.fromImage(
                thumbnails_mod.checker_image(52)))
            thumb.setToolTip(
                "This picture is missing, so a magenta checker "
                "stands in for it.")
            return
        bank = self._thumbnail_bank()
        image = bank.map_image(resolved)
        if image is None:
            if bank.map_unreadable(resolved):
                # The bytes cannot be read at all: no bake will
                # ever be queued, so the checker stands in now.
                thumb.setPixmap(QtGui.QPixmap.fromImage(
                    thumbnails_mod.checker_image(52)))
                thumb.setToolTip(
                    "This picture cannot be read, so a magenta "
                    "checker stands in for it.")
            else:
                # Still baking: the frame stays empty for the
                # moment (never a fake picture), the pump runs,
                # and this dialog refreshes when the bake lands.
                self._ensure_thumb_timer()
                thumb.setPixmap(QtGui.QPixmap())
                thumb.setToolTip("Making the picture...")
            return
        pixmap = QtGui.QPixmap.fromImage(image)
        if pixmap.width() > 50 or pixmap.height() > 50:
            pixmap = pixmap.scaled(
                50, 50, QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation)
        thumb.setPixmap(pixmap)
        thumb.setToolTip(path or "")

    def _refresh_image_maps_dialog(self):
        """Show the selected material exactly as stored: file
        names or None, Clear only where a map is set, every spin
        on its stored number, everything disabled with no
        selection. Writes nothing and pushes no undo step."""
        if self._image_maps_dialog is None:
            return
        obj, mat = self._wheel_material()
        maps = image_maps_mod.normalize_maps(mat.get("maps"))
        for role, file_label in self._image_maps_file_labels.items():
            path = maps.get(role)
            file_label.setText(
                os.path.basename(path) if path else "None")
            file_label.setToolTip(path or "")
            self._refresh_image_map_thumb(role, path)
            self._image_maps_choose_btns[role].setEnabled(
                obj is not None)
            self._image_maps_clear_btns[role].setEnabled(
                obj is not None and bool(path))
        for key, box in self._image_maps_spins.items():
            box.blockSignals(True)
            box.setValue(self._image_map_spin_value(mat, key))
            box.blockSignals(False)
            # What the box shows can differ from what is stored
            # (finite ends, shown decimals). Remember the shown
            # value: only a change away from it ever writes.
            self._image_maps_spin_shown[key] = box.value()
            box.setEnabled(obj is not None)
        self._update_image_maps_status()

    @staticmethod
    def _texture_size_words(size):
        """One measured texture size in plain words."""
        size = int(size or 0)
        if size >= 1024 * 1024:
            return "%.1f MB" % (size / (1024 * 1024))
        return "%d KB" % round(size / 1024)

    def _update_image_maps_status(self):
        if self._image_maps_status is None:
            return
        if self._wheel_material()[0] is None:
            self._image_maps_status.setText("Select an object first.")
            return
        lines = []
        stats = getattr(self._viewport, "texture_cache_stats", None)
        if callable(stats):
            # TX2: the measured cost, whole — the card with mipmaps
            # in every number, the saved copies on disk, and the
            # filtering this card really gives. A size, never a
            # limit: nothing here refuses a big picture.
            measured = stats()
            words = self._texture_size_words
            lines.append(
                f"Graphics card: {words(measured['gpu_bytes'])} of "
                f"textures (image maps "
                f"{words(measured['image_gpu_bytes'])}, built-in "
                f"styles {words(measured['procedural_gpu_bytes'])}), "
                f"mipmaps included.")
            if measured["cache_dir"] is None:
                cache_line = "Saved texture cache is off."
            elif measured["disk_files"]:
                files = measured["disk_files"]
                cache_line = (
                    f"Saved texture cache: "
                    f"{words(measured['disk_bytes'])} in {files} "
                    f"file{'s' if files != 1 else ''}, so pictures "
                    f"and styles load faster next time.")
            else:
                cache_line = "Saved texture cache is empty."
            if measured["anisotropy_max"] is not None:
                if measured["anisotropy_max"] > 1.0:
                    cache_line += (
                        f" Anisotropic filtering "
                        f"{measured['anisotropy']:g}x at this quality, "
                        f"so surfaces at an angle stay sharp.")
                else:
                    cache_line += (
                        " This graphics card does not offer "
                        "anisotropic filtering, so mipmaps do that "
                        "work alone.")
            lines.append(cache_line)
        warnings = getattr(self._viewport, "map_warnings", None)
        if callable(warnings):
            lines.extend(str(warning) for warning in warnings())
        self._image_maps_status.setText("\n".join(lines))

    def _clear_texture_cache(self):
        """The dialog's Clear texture cache button (TX2): delete the
        saved copies on disk and say what went. Not scene work — no
        undo step, no modified flag, the textures on screen stay,
        and the user's own images were never in the cache."""
        clear = getattr(self._viewport, "clear_texture_cache", None)
        if not callable(clear):
            return None
        removed = clear()
        files = removed["removed_files"]
        self.statusBar().showMessage(
            f"Texture cache cleared: {files} "
            f"file{'s' if files != 1 else ''}, "
            f"{self._texture_size_words(removed['removed_bytes'])}. "
            f"Copies are made again as they are needed.")
        self._update_image_maps_status()
        return removed

    def _choose_material_map(self, role):
        """The file picker for one map row. Nothing is picked by
        default, and cancelling changes nothing at all."""
        if self._wheel_material()[0] is None:
            self.statusBar().showMessage("Select an object first")
            return False
        label = dict(image_maps_mod.MAP_LABELS).get(role, role)
        if self._wheel is not None:
            self._wheel.suspend_outside_close(True)
        try:
            path, _filter = QtWidgets.QFileDialog.getOpenFileName(
                self._image_maps_dialog or self,
                f"Choose {label} image", "",
                "Images (*.png *.jpg *.jpeg)")
        finally:
            # Back to how the dialog left it: suspended while the
            # maps dialog is up, live again when it is not.
            if self._wheel is not None:
                self._wheel.suspend_outside_close(
                    self._image_maps_dialog is not None
                    and self._image_maps_dialog.isVisible())
        if not path:
            return False
        return self._set_material_map(role, path)

    def _set_material_map(self, role, path):
        """Set one image map on the selected object. Dialog-free,
        so tests drive it directly. One undo step for a real
        change, none for a refusal or the map already set, and
        the viewport repaints at once. A saved scene gets its
        own copy under assets/textures (the original is never
        touched); an unsaved scene remembers the full path and
        the save makes it portable. Returns True on a change."""
        obj, _mat = self._wheel_material()
        if obj is None or role not in image_maps_mod.MAP_ROLES \
                or not path:
            return False
        if os.path.splitext(str(path))[1].lower() \
                not in (".png", ".jpg", ".jpeg"):
            self.statusBar().showMessage(
                "Image maps are PNG or JPG pictures")
            return False
        if not os.path.isfile(path):
            self.statusBar().showMessage(
                f"Image not found: {os.path.basename(str(path))}")
            return False
        scene_dir = self._scene_base_path()
        if scene_dir:
            try:
                stored = image_maps_mod.copy_map_asset(path, scene_dir)
            except OSError as exc:
                self.statusBar().showMessage(
                    f"The image could not be copied into the "
                    f"scene folder ({exc})")
                return False
        else:
            stored = os.path.abspath(path)
        mat = obj.setdefault("material", {})
        maps = image_maps_mod.normalize_maps(mat.get("maps"))
        # Roughness and metalness maps multiply their number, and
        # the default metalness number is 0, so leaving the number
        # alone would hide a map the user just picked. Picking one
        # of those two maps sets its number to 1.0 in the same undo
        # step, so the picture shows at full strength and one undo
        # brings both back. The user can dial it down after.
        factor_role = role if role in ("roughness", "metalness") \
            else None
        if maps.get(role) == stored and (
                factor_role is None
                or image_maps_mod.map_number(
                    mat.get(factor_role), 0.0) == 1.0):
            return False
        self._clear_material_preview()
        self._push_undo()
        maps[role] = stored
        mat["maps"] = maps
        if factor_role is not None:
            mat[factor_role] = 1.0
        self._viewport.update()
        if self._image_maps_dialog is not None:
            self._refresh_image_maps_dialog()
            # The viewport loads the picture on its next paint;
            # read the memory and warnings line again once that
            # paint has happened, so it tells the new truth.
            QtCore.QTimer.singleShot(0, self._update_image_maps_status)
        label = dict(image_maps_mod.MAP_LABELS).get(role, role)
        self.statusBar().showMessage(
            f"{label} map set to {os.path.basename(stored)}")
        return True

    def _clear_material_map(self, role):
        """Clear one image map. Dialog-free, one undo step for a
        real change, none when the row was already empty. The
        copied file stays in the scene folder; only the material
        stops pointing at it. Returns True on a change."""
        obj, _mat = self._wheel_material()
        if obj is None or role not in image_maps_mod.MAP_ROLES:
            return False
        mat = obj.setdefault("material", {})
        maps = image_maps_mod.normalize_maps(mat.get("maps"))
        if role not in maps:
            return False
        self._clear_material_preview()
        self._push_undo()
        del maps[role]
        mat["maps"] = maps
        self._viewport.update()
        if self._image_maps_dialog is not None:
            self._refresh_image_maps_dialog()
            QtCore.QTimer.singleShot(0, self._update_image_maps_status)
        label = dict(image_maps_mod.MAP_LABELS).get(role, role)
        self.statusBar().showMessage(f"{label} map cleared")
        return True

    def _on_image_map_spin_changed(self, key):
        """A dialog spin moved: write it into the material at
        once, so the viewport previews it live, under the same
        live-edit snapshot the inspector spins use. Only a value
        the user actually changed writes (see the shown values),
        and a zero scale never does."""
        if self._refreshing:
            return False
        obj, _mat = self._wheel_material()
        box = self._image_maps_spins.get(key)
        if obj is None or box is None:
            return False
        value = box.value()
        if value == self._image_maps_spin_shown.get(key):
            return False
        if key in ("scale_x", "scale_y") and value == 0.0:
            self.statusBar().showMessage(
                "Map scale cannot be 0. Use a small number, or a "
                "negative number to flip the maps.")
            return False
        mat = obj.setdefault("material", {})
        if self._image_map_spin_value(mat, key) == value:
            self._image_maps_spin_shown[key] = value
            return False
        self._clear_material_preview()
        self._arm_live_edit()
        if key in ("alpha_cutoff", "emissive_strength"):
            mat[key] = value
        else:
            transform = image_maps_mod.normalize_map_transform(
                mat.get("map_transform"))
            transform = {
                "offset": list(transform["offset"]),
                "scale": list(transform["scale"]),
                "rotation": float(transform["rotation"]),
            }
            if key == "rotation":
                transform["rotation"] = value
            else:
                group, axis = key.rsplit("_", 1)
                transform[group][0 if axis == "x" else 1] = value
            mat["map_transform"] = transform
        self._image_maps_spin_shown[key] = value
        self._viewport.update()
        return True

    def _on_image_map_spin_finished(self, key):
        """Editing finished on one spin: apply whatever it shows
        (a typed value can land here without a change signal),
        then commit the live edit, so the whole gesture is
        exactly one undo step, and none at all when nothing
        changed. The refresh puts a refused zero scale back to
        the stored number."""
        self._on_image_map_spin_changed(key)
        self._commit_live_edit()
        self._refresh_image_maps_dialog()

    def _on_wheel_page_changed(self, _key):
        # A page switch shows that page's slices; the centre dial
        # keeps its binding (the last-touched parameter persists).
        self._sync_wheel()

    def _on_wheel_search_changed(self, text):
        # Typing filters the Style page by name — and jumps to
        # it, since the matches are styles. Clearing the search
        # restores every style and stays on the page.
        self._wheel_search = text
        if text and self._wheel.page != "style":
            self._wheel.set_page("style")
        self._sync_wheel()

    def _on_wheel_text_focus(self, focused):
        # A text field inside the wheel (the search box, the
        # dial's type-in editor) has focus: the pane shortcuts
        # (W/E/R/Q) go quiet, so typing "wood" never switches
        # the gizmo. They come back when the field loses focus.
        for shortcut in self._pane_shortcuts:
            shortcut.setEnabled(not focused)

    def _on_wheel_slice_activated(self, page, key):
        """A wheel slice was clicked (or Entered): dispatch on its
        payload — bind a knob to the centre dial, apply a pick,
        flip a toggle, or run an action."""
        slice_ = self._find_wheel_slice(page, key)
        if slice_ is None or not slice_.enabled:
            return
        payload = slice_.payload
        if "pack_action" in payload:
            # PKL: a pack's wheel slice. The manager runs it as
            # one undo-step action, in the pack's own session.
            pack_id, action = payload["pack_action"]
            self._pack_manager.run_pack_slice(pack_id, action)
            return
        if "bind" in payload:
            self._bind_wheel_dial(payload["bind"])
            return
        if "apply" in payload:
            kind, name = payload["apply"]
            if kind == "style":
                self._apply_style(name)
            elif kind == "layout":
                self._apply_layout(name)
            elif kind == "preset":
                self._apply_preset(name)
            elif kind == "color":
                self._apply_color(name)
            elif kind == "quality":
                self._apply_quality_mode(name)
        elif "toggle" in payload:
            name = payload["toggle"]
            if name == "smooth":
                obj, _mat = self._wheel_material()
                if obj is not None:
                    current = obj.get(
                        "smooth_shading",
                        default_smooth_shading(
                            obj.get("shape", "box")))
                    self._on_smooth_shading_changed(not current)
            elif name == "advanced":
                self._on_material_advanced_toggled(
                    not self._material_advanced)
            elif name == "look":
                self._material_look = not self._material_look
        elif payload.get("action") == "pick_color":
            self._pick_color()
        self._refresh_inspector()

    def _on_wheel_slice_hovered(self, page, key):
        """Hovering a slice (UI12): show its plain-words help, and
        preview it when it has a look — a style, a layout, a
        preset, a color chip. Knobs and toggles show help only,
        and end any preview in progress."""
        slice_ = self._find_wheel_slice(page, key)
        if slice_ is None:
            return
        if slice_.thumb is not None:
            # P1: the picture under the pointer jumps the bake
            # queue — it is the one being looked at.
            self._thumb_image(slice_.thumb, priority=True)
        if slice_.help_key:
            self._wheel.set_help(FIELD_HELP[slice_.help_key])
        payload = slice_.payload
        if "apply" in payload:
            kind, name = payload["apply"]
            if kind == "style":
                self._preview_style(name)
            elif kind == "layout":
                self._preview_layout(name)
            elif kind == "preset":
                self._preview_preset(name)
            elif kind == "color":
                self._preview_color(name)
            else:
                self._clear_material_preview()
        else:
            self._clear_material_preview()

    def _on_wheel_slice_hover_cleared(self):
        """The pointer left the ring: the preview ends and the
        help line goes back to the loaded knob (or the default
        hint when no knob is loaded)."""
        self._clear_material_preview()
        if self._wheel_param is not None:
            self._wheel.set_help(
                FIELD_HELP[self._wheel_param["help"]])
        else:
            self._wheel.set_help(self._wheel_default_help())

    def _on_outliner_changed(self, current, _previous):
        if self._refreshing or current is None:
            return
        self._select(current.data(QtCore.Qt.UserRole))

    def _on_outliner_double_clicked(self, item):
        # Double-clicking an emitter opens its editor (UI2); other
        # objects ignore a double-click. The morph starts from the
        # clicked row. QListWidget's signal carries the item only
        # (no column — that is QTreeWidget's signal).
        obj_id = item.data(QtCore.Qt.UserRole)
        obj = find_object(self.scene, obj_id)
        if obj is None or obj.get("kind") != "emitter":
            return
        rect = self._outliner.visualItemRect(item)
        rect.moveTopLeft(self._outliner.mapToGlobal(rect.topLeft()))
        self._open_emitter_editor(object_id=obj_id, anchor=rect)

    def _open_emitter_editor(self, _checked=False, object_id=None,
                             anchor=None):
        """Open the emitter editor for an emitter (UI2): from the
        inspector's Edit button (the selected emitter, morphing
        from the button) or for a given object id (the outliner
        double-click passes its own anchor)."""
        target = object_id or self.selected_id
        obj = find_object(self.scene, target) if target else None
        if obj is None or obj.get("kind") != "emitter":
            return
        if self._emitter_editor is None:
            self._emitter_editor = EmitterEditorWindow(self)
        if anchor is None:
            btn = self._edit_emitter_btn
            anchor = QtCore.QRect(
                btn.mapToGlobal(QtCore.QPoint(0, 0)), btn.size())
        self._emitter_editor.open_for(target, anchor)

    def _on_viewport_selected(self, object_id):
        self._select(object_id or None)

    # -- modeling --------------------------------------------------------------
    def _add_object(self, shape):
        self._push_undo()
        obj = new_object(shape)
        obj["name"] = f"{shape.capitalize()} {len(self.scene['objects']) + 1}"
        self.scene["objects"].append(obj)
        self._select(obj["id"])
        self._refresh_counts()
        self._viewport.refresh()
        self.statusBar().showMessage(f"Added {obj['name']}")

    def _add_emitter(self):
        # Fire by default: the most recognizable preset, and the
        # one the particles demo leads with.
        self._push_undo()
        emitter = new_emitter(
            f"Emitter {len(self.scene['objects']) + 1}")
        emitter["emitter"] = particles_mod.apply_preset(None, "fire")
        self.scene["objects"].append(emitter)
        self._select(emitter["id"])
        self._refresh_counts()
        self._viewport.refresh()
        self.statusBar().showMessage(f"Added {emitter['name']}")

    def _add_light(self, light_type):
        """Add one light (C3), selected, as one undo step. The
        scene owns what a new light starts as; the window only
        names it the way the other Add buttons name theirs. It
        A sun, point, or spot starts able to cast, but the C5
        picker id does not move while a capable light already
        exists, so it cannot steal the one map. The first
        shadow-capable light is designated; an area light never
        is. Returns the
        light, or None for a type the menu never offers."""
        labels = dict(LIGHT_TYPE_DISPLAY)
        if light_type not in labels:
            return None
        self._push_undo()
        obj = new_light(
            light_type,
            name=f"{labels[light_type]} {len(self.scene['objects']) + 1}")
        had_capable = any(
            self._light_params(o)["type"] not in AREA_LIGHT_TYPES
            for o in light_objects(self.scene))
        self.scene["objects"].append(obj)
        if not had_capable and light_type not in AREA_LIGHT_TYPES \
                and self.scene.get("shadow_light_id") is None:
            self.scene["shadow_light_id"] = obj["id"]
        self._select(obj["id"])
        self._refresh_counts()
        self._viewport.refresh()
        self.statusBar().showMessage(f"Added {obj['name']}")
        return obj

    def _duplicate_selected(self):
        obj = find_object(self.scene, self.selected_id) if self.selected_id else None
        if obj is None:
            return
        self._push_undo()
        copy_obj = scene_copy(obj)
        if _is_light(obj):
            # The copy is a whole light with its own new id,
            # Cast shadow and bias included. The picker still
            # names the original id, so the copy cannot steal
            # the map until the user picks it.
            copy_obj["id"] = new_light(
                self._light_params(obj)["type"])["id"]
            copy_obj["light"] = self._light_params(obj)
        else:
            copy_obj["id"] = new_object(obj["shape"])["id"]
        copy_obj["name"] = obj["name"] + " copy"
        copy_obj["position"] = [obj["position"][0] + 30.0,
                                obj["position"][1] + 30.0,
                                obj["position"][2]]
        self.scene["objects"].append(copy_obj)
        self._select(copy_obj["id"])
        self._refresh_counts()
        self._viewport.refresh()

    def _delete_selected(self):
        if not self.selected_id:
            return
        self._viewport.exit_edit_mode()
        self._push_undo()
        if self.scene.get("shadow_light_id") == self.selected_id:
            self.scene["shadow_light_id"] = None
        self.scene["objects"] = [o for o in self.scene["objects"]
                                 if o["id"] != self.selected_id]
        anim_keys = self.scene["animation"]["keys"]
        anim_keys.pop(self.selected_id, None)
        self._select(None)
        self._refresh_counts()
        self._viewport.refresh()
        # The deleted object may have been the editor's emitter, or
        # its attract target — close or reload the editor.
        self._sync_emitter_editor()

    def _on_name_edited(self):
        obj = find_object(self.scene, self.selected_id) if self.selected_id else None
        if obj is None or self._refreshing:
            return
        name = self._name_edit.text().strip()
        if name and name != obj["name"]:
            self._push_undo()
            obj["name"] = name
            self._refresh_outliner()
            if _is_light(obj):
                self._refreshing = True
                self._refresh_shadow_light_picker()
                self._refreshing = False

    def _arm_live_edit(self):
        # Snapshot the pre-edit scene once per edit gesture. Called from
        # the live handlers BEFORE they apply their change, so the
        # snapshot holds the old values; _commit_live_edit pushes it onto
        # the undo stack when the gesture ends.
        if self._live_edit_snapshot is None:
            self._live_edit_snapshot = scene_copy(self.scene)

    def _commit_live_edit(self):
        if self._live_edit_snapshot is not None:
            # A gesture that changed nothing pushes no step (T14):
            # a press on a gizmo handle with no movement, or a drag
            # that ends exactly where it started, leaves the undo
            # stack untouched. Same for a slider grabbed and released
            # without moving. The snapshot is a full scene copy, so
            # the comparison covers keys as well as base transforms.
            if self._live_edit_snapshot != self.scene:
                self._undo_stack.append(self._live_edit_snapshot)
                del self._undo_stack[:-50]
                # A new edit invalidates everything undone before it.
                self._redo_stack.clear()
                # UI5 (U31): a live edit that actually changed
                # something marks the scene modified; a no-op
                # gesture does not.
                self.setWindowModified(True)
            self._live_edit_snapshot = None

    def _on_transform_edited(self, group, axis):
        if self._refreshing:
            return
        obj = find_object(self.scene, self.selected_id) if self.selected_id else None
        if obj is None:
            return
        idx = ("x", "y", "z").index(axis)
        value = self._spins[(group, axis)].value()
        if obj[group][idx] != value:
            self._arm_live_edit()
            obj[group][idx] = value
            self._viewport.update()

    # -- lights (C3): the inspector edits ---------------------------
    def _on_light_type_changed(self, index):
        """Pick a light type: one undo step, and nothing else
        moves. Every number stays stored whatever the type, so
        switching a spot to a sun and back finds its cone
        exactly as it was. Picking the type it already is
        pushes no step."""
        if self._refreshing:
            return False
        obj = self._selected_light()
        light_type = self._light_type_combo.itemData(index)
        if obj is None or light_type not in dict(LIGHT_TYPE_DISPLAY) \
                or self._light_params(obj)["type"] == light_type:
            return False
        self._push_undo()
        stored = self._stored_light_params(obj)
        stored["type"] = light_type
        if light_type in AREA_LIGHT_TYPES and not stored["radius"]:
            # A size is what makes it an area light. Only a zero
            # radius takes the new-light starting size; every
            # number the user set stays exactly as set.
            stored["radius"] = 50.0
        self._refresh_outliner()
        self._refresh_inspector()
        self._viewport.update()
        return True

    def _on_light_spin_changed(self, key):
        """One light number moved (the live-edit pattern the
        transform spins use): the gesture arms on the first
        real change and commits on editingFinished, so a whole
        drag or a typed number is one undo step, and a gesture
        that ends where it started is none. A number that does
        not apply to the type writes nothing, however its
        disabled spin was moved."""
        if self._refreshing:
            return False
        obj = self._selected_light()
        entry = next((row for row in LIGHT_UI if row["key"] == key),
                     None)
        if obj is None or entry is None:
            return False
        params = self._light_params(obj)
        if params["type"] not in entry["types"]:
            return False
        value = self._light_spins[key].value()
        if float(params[key]) == value:
            return False
        self._arm_live_edit()
        self._stored_light_params(obj)[key] = value
        self._viewport.update()
        return True

    def _on_light_shadow_changed(self, checked):
        """This light's Cast shadow switch: one undo step. The
        designation is retained while off, so rechecking the
        designated light restores its shadows."""
        if self._refreshing:
            return False
        obj = self._selected_light()
        if obj is None \
                or self._light_params(obj)["type"] in AREA_LIGHT_TYPES \
                or bool(self._light_params(obj)["shadow"]) == bool(checked):
            return False
        self._push_undo()
        self._stored_light_params(obj)["shadow"] = bool(checked)
        self._refresh_inspector()
        self._viewport.update()
        return True

    def _on_shadow_light_changed(self, index):
        """Pick the scene's one shadow light, or None: one undo
        step, no step for the choice already stored."""
        if self._refreshing or index < 0:
            return False
        wanted = self._shadow_light_combo.itemData(index)
        if wanted is not None and not any(
                o["id"] == wanted for o in light_objects(self.scene)):
            return False
        if self.scene.get("shadow_light_id") == wanted:
            return False
        self._push_undo()
        self.scene["shadow_light_id"] = wanted
        self._refresh_inspector()
        self._viewport.update()
        return True

    def _pick_light_color(self):
        obj = self._selected_light()
        if obj is None:
            return
        current = QtGui.QColor(self._light_params(obj)["color"])
        color = QtWidgets.QColorDialog.getColor(
            current, self, "Light color")
        if color.isValid():
            self._set_light_color(color.name())

    def _set_light_color(self, hex_value):
        """Set the light's color (the dialog handler's path, and
        the testable path, with no modal dialog involved). One
        undo step for a real change, none for the color it
        already is or a color that cannot be read."""
        obj = self._selected_light()
        color = QtGui.QColor(str(hex_value))
        if obj is None or not color.isValid():
            return False
        value = color.name()
        if self._light_params(obj)["color"].lower() == value:
            return False
        self._push_undo()
        self._stored_light_params(obj)["color"] = value
        self._refresh_inspector()
        self._viewport.update()
        return True

    def _on_material_slider(self, key, value):
        if self._refreshing:
            return
        obj = self._material_target()
        if obj is None:
            return
        if obj.get("material", {}).get(key) != round(value, 2):
            self._arm_live_edit()
            obj.setdefault("material", {})[key] = round(value, 2)
            self._viewport.update()

    def _apply_style(self, name):
        """Pick a style (PO1) from the wheel's Style page: one
        undo step. The material stores the internal name; the
        wheel shows plain words."""
        if self._refreshing:
            return
        obj = self._material_target()
        if obj is None:
            return
        if obj.get("material", {}).get("texture") != name:
            self._clear_material_preview()
            self._push_undo()
            # "style" is canonical (PO1); "texture" mirrors it for
            # the viewport — the two stay equal.
            mat = obj.setdefault("material", {})
            mat["style"] = name
            mat["texture"] = name
            # A new style starts from its own defaults (PO2):
            # params holds overrides only, so an empty dict IS
            # the new style's defaults. The reset rides in the
            # same undo step as the pick, and the wheel's pages
            # rebuild for the new style at once.
            mat["params"] = {}
            # A new style starts from its own layout too (PO4):
            # the layout resets to the new style's default and
            # the sizes clear, in the same undo step — a stored
            # herringbone must not follow the material onto a
            # style that takes no layout.
            mat["layout"] = default_layout(name)
            mat["layout_size"] = {}
            # And clean (PO5): wear clears in the same step, so
            # a rusted metal's rust does not follow the material
            # onto a style that cannot rust.
            mat["wear"] = {}
            # And the style's look (F-COLOR): the base color its
            # name promises, plus its roughness and metalness, in
            # the same undo step — oak is brown, brick is
            # red-brown, so the pick reads as its name at once
            # instead of as grey with a pattern on it. Picking
            # "none" leaves the look alone: a plain color is the
            # user's own choice, not a style's. The summary and
            # the wheel sync through _refresh_inspector.
            look = style_look(name)
            if look is not None:
                mat["base_color"] = look["base_color"]
                mat["roughness"] = look["roughness"]
                mat["metalness"] = look["metalness"]
            self._refresh_inspector()
            self._viewport.update()

    def _preview_material(self, overrides):
        """Hover-preview (UI12): show these material values on the
        selected object without touching the scene — the preview
        lives only in the viewport until the popup closes or a
        pick applies. No undo step, no modified flag. Nothing
        happens with no selection."""
        if self._material_target() is None:
            return
        self._viewport.set_material_preview(self.selected_id, overrides)

    def _clear_material_preview(self):
        """End a hover-preview (UI12): the object renders from
        its stored material again. Idempotent — safe to call
        from every exit path (popup close, pick, refresh)."""
        self._viewport.clear_material_preview()

    def _preview_style(self, name):
        """Hovering a style previews it on the selected object
        (UI12, entry 017): see it before you commit. Hovering
        and arrow-key moves preview alike, so keyboard browsing
        previews too."""
        if self._refreshing:
            return
        # The previewed style shows with ITS defaults (PO2): the
        # override pins params to empty, so the stored params of
        # the current style — which may share keys like
        # "strength" — never leak into the preview. Restoring
        # returns the stored params, untouched in the scene.
        # Wear pins the same way (PO5): the previewed style
        # shows clean, and the stored wear survives the hover.
        # The look previews too (F-COLOR): the style's color,
        # roughness, and metalness ride in the override, so the
        # hover shows oak as brown — "none" has no look, so a
        # hover over it shows the stored color with no pattern.
        overrides = {"texture": name, "style": name,
                     "params": {}, "wear": {}}
        look = style_look(name)
        if look is not None:
            overrides.update(look)
        self._preview_material(overrides)

    def _preview_preset(self, name):
        """Hovering a preset previews its look (UI12, entry 017):
        the roughness and metalness from the visual hint. The
        physics numbers change no pixel, so the look is what
        there is to see. Custom has no look: hovering it
        restores. The preview shows the hint whether or not
        "Also set look" is ticked — the tick governs what a
        click applies, not what can be seen (a tick-off click
        applies the numbers only, so the look snaps back)."""
        if self._refreshing:
            return
        if name == "custom":
            self._clear_material_preview()
            return
        preset = MATERIAL_PRESETS[name]
        self._preview_material({"roughness": preset["roughness"],
                                "metalness": preset["metalness"]})

    def _preview_layout(self, name):
        """Hovering a layout previews it on the selected object
        (UI12, entry 017): see it before you commit. The
        previewed layout shows with the stored sizes — the
        sizes are shared across layouts, so there is nothing
        to pin. Restoring returns the stored layout."""
        if self._refreshing:
            return
        self._preview_material({"layout": name})

    def _preview_color(self, hex_color):
        """Hovering a color chip previews it (UI12): the base
        color only — the style, pattern and wear stay as they
        are."""
        if self._refreshing:
            return
        self._preview_material({"base_color": hex_color})

    def _apply_preset(self, name):
        """Pick a preset (T19) from the wheel's Form page: it
        fills the three physics numbers (one undo step) and,
        only with "Also set look" ticked, the roughness and
        metalness from the visual hint. Picking Custom keeps
        the values and just renames them — since the name is
        never stored, the wheel re-derives from the numbers at
        once, so a Custom pick on steel's numbers shows steel
        again."""
        if self._refreshing:
            return
        obj = self._material_target()
        if obj is None:
            return
        mat = obj.setdefault("material", {})
        if name == "custom":
            self._refresh_inspector()
            return
        preset = MATERIAL_PRESETS[name]
        look = self._material_look
        if (mat.get("density") == preset["density"]
                and mat.get("friction") == preset["friction"]
                and mat.get("restitution") == preset["restitution"]
                and (not look
                     or (mat.get("roughness") == preset["roughness"]
                         and mat.get("metalness") == preset["metalness"]))):
            return
        self._clear_material_preview()
        self._push_undo()
        mat["density"] = preset["density"]
        mat["friction"] = preset["friction"]
        mat["restitution"] = preset["restitution"]
        if look:
            mat["roughness"] = preset["roughness"]
            mat["metalness"] = preset["metalness"]
        self._refresh_inspector()
        self._viewport.update()

    def _apply_color(self, hex_color):
        """Pick a color chip from the wheel's Colour page: one
        undo step, the base color only."""
        if self._refreshing:
            return
        obj = self._material_target()
        if obj is None:
            return
        mat = obj.setdefault("material", {})
        if mat.get("base_color", "").lower() == hex_color.lower():
            return
        self._clear_material_preview()
        self._push_undo()
        mat["base_color"] = hex_color
        self._refresh_inspector()
        self._viewport.update()

    def _apply_quality_mode(self, mode):
        """Pick a quality mode (UI15): pin the tuner ladder, or
        hand it back to Auto. The info-row buttons and the
        wheel's Depth page both come through here, so there is
        one setting and every surface shows the same pick. A
        manual pick holds until Auto is picked — the tuner
        never overrides it — and Auto resumes from the rung
        the viewport stands on. The mode persists in QSettings
        for the next launch. App state only: no scene change,
        no undo step, no unsaved mark."""
        self._viewport.set_quality_mode(mode)
        if self._settings is not None:
            self._settings.setValue("quality/mode", mode)
            self._settings.sync()
        self._refresh_quality_buttons()
        self._sync_wheel()

    def _on_material_physics_changed(self, key, value):
        # A hand-edit (live-edit pattern, like the transform spins):
        # the gesture arms on the first change and commits on
        # editingFinished. The wheel re-derives the preset at once
        # (the dial handler syncs it), so an edit away from a
        # preset flips it to custom live. No viewport update —
        # the numbers change no pixel until T20 simulates.
        if self._refreshing:
            return
        obj = self._material_target()
        if obj is None:
            return
        value = round(value, 2)
        mat = obj.setdefault("material", {})
        if mat.get(key) != value:
            self._arm_live_edit()
            mat[key] = value

    def _on_material_param_changed(self, knob, value):
        # A knob edit (PO2, live-edit pattern, like the transform
        # spins): the gesture arms on the first change and commits
        # on editingFinished. The value is converted back to the
        # param's own units — a spacing knob stores the count per
        # tile — and rounded: value knobs to the spin's decimals,
        # counts to 4 places, so the scene file stays tidy. The
        # comparison is against the EFFECTIVE value (defaults
        # merged in), so setting the displayed default on an old
        # scene — whose params dict is empty — is a true no-op:
        # no arm, no re-bake, no undo step. And a value equal to
        # the style's default is not stored at all: params holds
        # overrides only, so a gesture that ends on the default
        # compares equal to its snapshot (T14). The re-render is
        # debounced (see _schedule_param_rebake): a bake costs
        # 100-300 ms, so a drag must not bake on every change.
        if self._refreshing:
            return
        obj = self._material_target()
        if obj is None:
            return
        if knob["kind"] == "spacing_cm":
            param_value = round(spacing_to_count(value), 4)
        else:
            param_value = round(value, knob["decimals"])
        mat = obj.setdefault("material", {})
        params = mat.setdefault("params", {})
        style = resolve_material_style(mat)
        effective = merged_params(style, params).get(knob["param"])
        if effective != param_value:
            self._arm_live_edit()
            if param_value == style_params(style).get(knob["param"]):
                params.pop(knob["param"], None)
            else:
                params[knob["param"]] = param_value
            self._schedule_param_rebake()

    def _schedule_param_rebake(self):
        # Restart the debounce timer: the texture re-bakes once,
        # 150 ms after the last knob change (see
        # PARAM_REBAKE_MS). Starting an already-running
        # single-shot timer restarts it, so a drag coalesces
        # into one repaint.
        self._param_rebake_timer.start()

    def _apply_layout(self, name):
        """Pick a layout (PO4) from the wheel's Layout page: one
        undo step, the wheel's pages rebuild for the new layout
        at once — the wheel's slices are data, not widgets, so
        there is no sender to delete mid-signal (the old combo
        needed a deferred rebuild). A brick pick re-bakes on the
        next paint through the texture cache key — no debounce
        needed for a discrete pick — and a shader layout applies
        through the uniforms at once."""
        if self._refreshing:
            return
        obj = self._material_target()
        if obj is None:
            return
        mat = obj.setdefault("material", {})
        style = resolve_material_style(mat)
        if resolve_layout(style, mat.get("layout")) != name:
            self._clear_material_preview()
            self._push_undo()
            mat["layout"] = name
            self._refresh_inspector()
            self._viewport.update()

    def _on_layout_size_changed(self, row, value):
        # A layout size edit (PO4, live-edit pattern, like the
        # param knobs): the gesture arms on the first change and
        # commits on editingFinished. The comparison is against
        # the EFFECTIVE size (layout defaults merged in), so
        # setting the displayed default is a true no-op, and a
        # value equal to the layout's default is not stored at
        # all: layout_size holds overrides only, so a gesture
        # that ends on the default compares equal to its snapshot
        # (T14). No debounce: a size change is a shader uniform,
        # not a re-bake, so the repaint is instant.
        if self._refreshing:
            return
        obj = self._material_target()
        if obj is None:
            return
        size_value = round(value, row["decimals"])
        mat = obj.setdefault("material", {})
        sizes = mat.setdefault("layout_size", {})
        style = resolve_material_style(mat)
        layout = resolve_layout(style, mat.get("layout"))
        width, length = merged_layout_size(layout, sizes)
        effective = {"board_width": width, "board_length": length}
        if effective[row["key"]] != size_value:
            self._arm_live_edit()
            default_width, default_length = merged_layout_size(layout)
            defaults = {"board_width": default_width,
                        "board_length": default_length}
            if size_value == defaults[row["key"]]:
                sizes.pop(row["key"], None)
            else:
                sizes[row["key"]] = size_value
            self._viewport.update()

    def _on_wear_changed(self, row, value):
        # A wear edit (PO5, live-edit pattern, like the layout
        # sizes): the gesture arms on the first change and
        # commits on editingFinished. Every wear value defaults
        # to 0 (clean, dry, no cracks), so the comparison is
        # against the merged value and a value of 0 is not
        # stored at all: wear holds overrides only, so a gesture
        # that ends at 0 compares equal to its snapshot (T14).
        # No debounce: wear is a shader uniform, not a re-bake,
        # so the repaint is instant.
        if self._refreshing:
            return
        obj = self._material_target()
        if obj is None:
            return
        wear_value = round(value, row["decimals"])
        mat = obj.setdefault("material", {})
        wear = mat.setdefault("wear", {})
        style = resolve_material_style(mat)
        effective = merged_wear(style, wear).get(row["key"], 0.0)
        if effective != wear_value:
            self._arm_live_edit()
            if wear_value == 0.0:
                wear.pop(row["key"], None)
            else:
                wear[row["key"]] = wear_value
            self._viewport.update()

    def _on_smooth_shading_changed(self, checked):
        if self._refreshing:
            return
        obj = self._material_target()
        if obj is None:
            return
        if obj.get("smooth_shading") != checked:
            self._push_undo()
            obj["smooth_shading"] = checked
            self._viewport.update()

    def _on_cast_shadow_changed(self, checked):
        if self._refreshing:
            return
        obj = self._material_target()
        if obj is None:
            return
        if obj.get("cast_shadow", True) != checked:
            self._push_undo()
            obj["cast_shadow"] = checked
            self._viewport.update()

    def _on_receive_shadow_changed(self, checked):
        if self._refreshing:
            return
        obj = self._material_target()
        if obj is None:
            return
        if obj.get("receive_shadow", True) != checked:
            self._push_undo()
            obj["receive_shadow"] = checked
            self._viewport.update()

    def _pick_color(self):
        obj = self._material_target()
        if obj is None:
            return
        current = QtGui.QColor(obj.get("material", {}).get("base_color", "#b0b0b0"))
        # The dialog is its own window: clicks on it must not
        # count as clicks outside the wheel.
        if self._wheel is not None:
            self._wheel.suspend_outside_close(True)
        try:
            color = QtWidgets.QColorDialog.getColor(
                current, self, "Base color")
        finally:
            if self._wheel is not None:
                self._wheel.suspend_outside_close(False)
        if color.isValid():
            self._push_undo()
            obj.setdefault("material", {})["base_color"] = color.name()
            self._refresh_inspector()
            self._viewport.update()

    # -- cameras ---------------------------------------------------------------
    def _on_camera_chosen(self, index):
        if self._refreshing or index <= 0:
            return
        name = self._camera_combo.currentText()
        for cam in self.scene.get("cameras", []):
            if cam["name"] == name:
                self._viewport.set_camera_position(cam["position"],
                                                   cam["look_at"])
                return

    def _save_camera(self):
        name, ok = QtWidgets.QInputDialog.getText(self, "Save camera",
                                                  "Camera name:")
        if not ok or not name.strip():
            return
        name = name.strip()
        self._push_undo()
        cams = self.scene.setdefault("cameras", [])
        cam = self._viewport.current_camera(name)
        for i, existing in enumerate(cams):
            if existing["name"] == name:
                cams[i] = cam
                break
        else:
            cams.append(cam)
        self._refresh_cameras()
        idx = self._camera_combo.findText(name)
        if idx >= 0:
            self._camera_combo.setCurrentIndex(idx)
        self.statusBar().showMessage(f"Camera '{name}' saved")

    # -- file ------------------------------------------------------------------
    def _confirm_unsaved(self):
        """UI5 (U31/U23): ask about unsaved changes. Returns True
        when the caller may proceed (nothing to lose, the user
        saved, or the user chose Discard) and False when it must
        stop (Cancel, or the user cancelled the Save As dialog).
        Cancel is the default and the escape button — the
        destructive choice is never the default."""
        if not self.isWindowModified():
            return True
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Unsaved changes")
        box.setText("This scene has unsaved changes.")
        box.setInformativeText("Save them before continuing?")
        box.setStandardButtons(QtWidgets.QMessageBox.Save
                               | QtWidgets.QMessageBox.Discard
                               | QtWidgets.QMessageBox.Cancel)
        box.setDefaultButton(QtWidgets.QMessageBox.Cancel)
        box.setEscapeButton(QtWidgets.QMessageBox.Cancel)
        choice = box.exec()
        if choice == QtWidgets.QMessageBox.Save:
            return self._save_scene()
        return choice == QtWidgets.QMessageBox.Discard

    def _quit(self):
        """UI5 (U31): File > Quit. Asks about unsaved changes
        first; close() itself never prompts (see closeEvent),
        because a programmatic close has no user to answer."""
        if self._confirm_unsaved():
            self.close()

    # -- updates (UPD) ---------------------------------------------------

    def _on_check_updates_menu(self):
        """Help > Check for updates. A manual check answers
        either way — up to date, or why it could not check —
        where the automatic check stays silent unless an
        update is out."""
        self._start_update_check(manual=True)

    def _start_update_check(self, manual=False, check_fn=None):
        """Start one background update check. A check already
        running is left alone (the menu entry does nothing
        while it runs). check_fn is a test seam."""
        if self._update_checker is not None:
            return
        self._update_manual = manual
        checker = UpdateChecker(self, check_fn=check_fn)
        checker.finished.connect(self._on_update_check_finished)
        self._update_checker = checker
        checker.start()

    def _on_update_check_finished(self, result):
        """The background check answered. An update out means
        the ask popup; current or unknown means silence for
        the automatic check, and a plain answer for a manual
        one."""
        self._update_checker = None
        state = result.get("state")
        if state == "newer":
            self._update_release = result.get("release")
            self._ask_update_available(result.get("latest"))
        elif state == "current":
            if self._update_manual:
                QtWidgets.QMessageBox.information(
                    self, "Reblend is up to date",
                    "You have the latest version of Reblend (%s)."
                    % result.get("latest"))
        elif self._update_manual:
            QtWidgets.QMessageBox.warning(
                self, "Could not check for updates",
                "Reblend could not check for updates: %s"
                % result.get("reason", "unknown reason"))

    def _ask_update_available(self, latest_tag):
        """The update popup. Only a Yes starts the download;
        a No is the end of it — the check runs again next
        launch."""
        answer = QtWidgets.QMessageBox.question(
            self, "Update available",
            "A new version of Reblend is available (%s).\n\n"
            "Update now?" % latest_tag,
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.Yes)
        if answer == QtWidgets.QMessageBox.Yes:
            self._start_update_download()

    def _start_update_download(self, download_fn=None):
        """Download the release the check found, with a
        cancellable progress dialog. A release with no
        checksum sidecar is refused here in plain words —
        never a blind install. download_fn is a test seam."""
        release = self._update_release
        if release is None:
            return
        if not release.get("sha_url"):
            QtWidgets.QMessageBox.warning(
                self, "Update cannot be installed",
                "This update has no checksum file, so Reblend "
                "will not install it. An update without a "
                "checksum cannot be checked, and Reblend never "
                "installs a download it cannot check.")
            return
        progress = QtWidgets.QProgressDialog(
            "Downloading the update…", "Cancel", 0, 0, self)
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        self._update_progress = progress
        worker = UpdateDownloader(self, release,
                                  download_fn=download_fn)
        worker.progress.connect(self._on_update_download_progress)
        worker.finished.connect(self._on_update_download_finished)
        progress.canceled.connect(worker.cancel)
        self._update_downloader = worker
        progress.show()
        worker.start()

    def _on_update_download_progress(self, downloaded, total):
        """The download worker's progress: a known size fills
        the bar, an unknown size keeps it pulsing."""
        progress = self._update_progress
        if progress is None:
            return
        if total > 0:
            progress.setMaximum(total)
            progress.setValue(downloaded)
        progress.setLabelText("Downloading the update…")

    def _on_update_download_finished(self, result):
        """The download ended: cancelled, failed, or staged.
        A staged update asks about the restart — Yes restarts
        into it, No leaves it for the next launch."""
        self._update_downloader = None
        if self._update_progress is not None:
            self._update_progress.close()
            self._update_progress = None
        if result.get("cancelled"):
            self.statusBar().showMessage(
                "Update download cancelled.")
            return
        if not result.get("ok"):
            QtWidgets.QMessageBox.warning(
                self, "Update failed",
                result.get("error") or "The update failed.")
            return
        answer = QtWidgets.QMessageBox.question(
            self, "Update ready",
            "The update is downloaded and checked. Restart "
            "Reblend now to complete the update?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.Yes)
        if answer == QtWidgets.QMessageBox.Yes:
            self._restart_for_update()
        else:
            self.statusBar().showMessage(
                "Update ready. It will install when Reblend "
                "restarts.")

    def _restart_for_update(self):
        """Restart into the staged update. The relaunch helper
        spawns only when the app is actually quitting
        (aboutToQuit), so cancelling the unsaved-work prompt
        leaves the app running with no stray relaunch — the
        staged update then applies at the next launch, as a
        No would have done. With no launcher to return
        through, the restart is skipped and the update simply
        waits for the next launch."""
        if not updater_mod.can_restart():
            QtWidgets.QMessageBox.information(
                self, "Update ready",
                "The update is ready and will install the next "
                "time Reblend starts.")
            return
        self._restart_after_quit = True
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._spawn_restart_helper)
        self._quit()

    def _spawn_restart_helper(self):
        """aboutToQuit: the app is going away, so start the
        helper that waits for it to exit and relaunches
        run.sh into the staged update."""
        if self._restart_after_quit:
            updater_mod.request_restart()

    def _new_scene(self):
        if not self._confirm_unsaved():
            return
        self._push_undo()
        self.scene = new_scene()
        self.scene_path = None
        self.selected_id = None
        self._frame = 0
        self._apply_scene_to_ui()
        # UI5 (U31): a fresh scene has nothing unsaved — clear the
        # flag _push_undo just set.
        self.setWindowModified(False)

    def _open_scene(self):
        if not self._confirm_unsaved():
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open scene", "", "Scene files (*.json)")
        if not path:
            return
        # Load before pushing, so a failed load leaves the undo
        # stack and the modified flag exactly as they were.
        try:
            loaded = load_scene(path)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Open failed", str(exc))
            return
        # UI5 (U31): the current scene goes on the undo stack
        # first, so an accidental Open is recoverable with undo.
        self._push_undo()
        self.scene = loaded
        self.scene_path = path
        self.selected_id = None
        self._frame = 0
        missing = self._resolve_meshes()
        self._apply_scene_to_ui()
        if missing:
            self.statusBar().showMessage(missing[0])
            QtWidgets.QMessageBox.warning(self, "Mesh files missing",
                                          "\n".join(missing))
        else:
            self.statusBar().showMessage(f"Opened {os.path.basename(path)}")
        # UI5 (U31): what is on screen now is what is on disk.
        self.setWindowModified(False)

    def _write_scene(self, path):
        """The one writing path behind Save and Save As (TX).
        Image maps are made portable first, so a map picked
        while the scene was unsaved (remembered by its full
        path) is copied into assets/textures next to the scene
        and stored relative, and the file on disk never points
        back at the original. Returns the core's plain warnings
        (a map whose picture is gone, say); the caller puts them
        in the status bar. Making maps portable is part of
        saving, not an edit, so it pushes no undo step."""
        scene_dir = os.path.dirname(os.path.abspath(path))
        old_dir = self._scene_base_path()
        if old_dir and old_dir != scene_dir:
            # Save As into another folder: a map already stored
            # relative points into the OLD folder, which the core
            # cannot know about from the new one alone. Point
            # each one that still exists at its real file first,
            # so the portable step copies it across like any
            # other full path. A missing one stays as stored and
            # comes back as a warning.
            for obj in self.scene.get("objects", []):
                mat = obj.get("material")
                if not isinstance(mat, dict):
                    continue
                maps = image_maps_mod.normalize_maps(mat.get("maps"))
                changed = False
                for role, stored in maps.items():
                    if not os.path.isabs(stored):
                        real = os.path.join(old_dir, stored)
                        if os.path.isfile(real):
                            maps[role] = real
                            changed = True
                if changed:
                    mat["maps"] = maps
        warnings = list(image_maps_mod.make_maps_portable(
            self.scene, scene_dir) or [])
        save_scene(self.scene, path)
        # The relative maps now resolve against this folder. The
        # viewport has no base-path setter, and set_scene would
        # reset the camera, the selection, and the frame just
        # because the user saved, so its base path is re-pointed
        # directly. Cached mesh files keep the paths they loaded
        # from, which is the standing Save As behaviour.
        self._viewport._base_path = scene_dir
        self._viewport.update()
        if self._image_maps_dialog is not None:
            self._refresh_image_maps_dialog()
        return warnings

    @staticmethod
    def _saved_message(message, warnings):
        if not warnings:
            return message
        text = f"{message}. {warnings[0]}"
        if len(warnings) > 1:
            text += f" ({len(warnings) - 1} more map warnings)"
        return text

    def _save_scene(self):
        """Save to the current path, or Save As when there is none.
        Returns True when the scene was actually written."""
        if self.scene_path:
            warnings = self._write_scene(self.scene_path)
            self.statusBar().showMessage(
                self._saved_message("Saved", warnings))
            self.setWindowModified(False)
            return True
        return self._save_scene_as()

    def _save_scene_as(self):
        """Save under a new name. Returns True when the scene was
        actually written, False when the user cancelled."""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save scene as", "", "Scene files (*.json)")
        if not path:
            return False
        if not path.endswith(".json"):
            path += ".json"
        warnings = self._write_scene(path)
        self.scene_path = path
        self.statusBar().showMessage(self._saved_message(
            f"Saved to {os.path.basename(path)}", warnings))
        self.setWindowModified(False)
        return True

    # -- mesh import (T8 .obj, T9 .glb) --------------------------------------
    def import_mesh_objects(self, parsed, scale):
        """Write a parsed import's assets and add its objects to the
        scene. Dialog-free, so tests can drive it directly. One undo
        step for the whole import (undo removes the objects; the
        .mesh.json files stay on disk, which is fine — they are
        harmless until a scene references them). Returns the created
        objects, empty when the scene has no folder yet (assets live
        next to the scene file) or when no asset could be written."""
        base = self._scene_base_path()
        if base is None:
            return []
        assets_dir = os.path.join(base, "assets")
        try:
            os.makedirs(assets_dir, exist_ok=True)
        except OSError as exc:
            self.statusBar().showMessage(
                f"Could not make the assets folder: {exc}")
            return []
        objects = meshio_mod.build(parsed, scale)
        # TX2: embedded/external textures become portable scene
        # copies before objects are created; warnings are kept for
        # the import dialog path and never stop geometry import.
        self._last_import_texture_warnings = list(
            meshio_mod.materialize_import_textures(objects, base))
        stem = os.path.splitext(os.path.basename(parsed["source"]))[0]
        used = set()
        written = []
        for item in objects:
            filename = meshio_mod.unique_asset_name(
                stem, item["name"], assets_dir, used)
            path = os.path.join(assets_dir, filename)
            try:
                meshfile_mod.save_mesh(
                    path, item["mesh"], source=parsed["source"],
                    imported=datetime.now().isoformat(timespec="seconds"))
            except OSError as exc:
                self.statusBar().showMessage(
                    f"Could not write {filename}: {exc}")
                continue
            written.append((item, filename))
        if not written:
            return []
        self._push_undo()
        created = []
        for item, filename in written:
            obj = new_object("mesh", name=item["name"],
                             material=item["material"])
            obj["mesh_file"] = f"assets/{filename}"
            # .glb items carry their node transform (T9); .obj items
            # do not, and keep the origin default.
            for key in ("position", "rotation", "scale"):
                if key in item:
                    obj[key] = [float(v) for v in item[key]]
            self.scene["objects"].append(obj)
            created.append(obj)
        self._refresh_outliner()
        # The soft triangle budget is checked here (T8): the readout
        # warns past it, never refuses — _refresh_counts does that
        # for every scene change, imports included.
        self._refresh_counts()
        self._viewport.frame()
        self._viewport.refresh()
        self._select(created[0]["id"])
        return created

    def _import_mesh(self):
        if self.scene_path is None:
            QtWidgets.QMessageBox.information(
                self, "Save the scene first",
                "Imported meshes live in an assets folder next to the "
                "scene file, so please save the scene first.")
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Import mesh", "", "Mesh files (*.obj *.glb)")
        if not path:
            return
        # UI7 (U16): the busy dot + text for the parse. One event
        # pump lets the dot paint before the blocking parse — the
        # finally clears it on every exit, success or failure.
        self._set_busy("Reading mesh file")
        QtWidgets.QApplication.processEvents()
        try:
            parsed = meshio_mod.parse(path)
        except (OSError, ValueError) as exc:
            # UI6 (U29): the most technical import errors name file
            # internals, so the dialog leads with plain words a
            # person can act on, then the detail.
            QtWidgets.QMessageBox.warning(
                self, "Import failed",
                "Reblend could not read this mesh file.\n\n"
                f"{exc}")
            return
        finally:
            self._clear_busy()
        report = parsed["report"]
        if meshio_mod.is_heavy(report["triangles"]):
            answer = QtWidgets.QMessageBox.question(
                self, "Heavy mesh",
                f"This mesh has {report['triangles']:,} triangles, "
                "so this will be heavy on this machine. "
                "Import it anyway?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No)
            if answer != QtWidgets.QMessageBox.Yes:
                return
        dialog = ImportDialog(self, report)
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return
        created = self.import_mesh_objects(parsed, dialog.scale())
        if created:
            self.statusBar().showMessage(
                f"Imported {len(created)} object(s), "
                f"{report['triangles']:,} triangles from "
                f"{os.path.basename(path)}")
            warnings = list(report["warnings"])
            for warning in getattr(
                    self, "_last_import_texture_warnings", []):
                if warning not in warnings:
                    warnings.append(warning)
            if warnings:
                QtWidgets.QMessageBox.information(
                    self, "Import warnings", "\n".join(warnings))
        else:
            self.statusBar().showMessage("Nothing was imported")

    # -- mesh export (.obj T10, .glb T11) --------------------------------
    def export_mesh_objects(self, objects, path, scale):
        """Dialog-free export core: write the objects to path (.obj)
        + the .mtl next to it, and return the report {objects,
        triangles, warnings}. Tests drive it directly. Raises
        OSError for an unwritable path — the menu slots turn that
        into a plain warning dialog."""
        return meshio_obj_mod.export_obj(
            objects, path, scale=scale,
            base_path=self._scene_base_path())

    def export_glb_objects(self, objects, path, scale):
        """Dialog-free export core: write the objects to path (.glb)
        and return the report {objects, triangles, warnings}. The
        .glb twin of export_mesh_objects; tests drive it directly.
        Raises OSError for an unwritable path."""
        return meshio_glb_mod.export_glb(
            objects, path, scale=scale,
            base_path=self._scene_base_path())

    def _export_objects(self, objects, title, kind="obj"):
        """File dialog + ExportDialog + write for one export. The
        plan step resolves the geometry first, so the dialog shows
        the real object/triangle counts and names any objects that
        will be skipped (missing mesh files) before anything is
        written. `kind` picks the format: "obj" (T10) or "glb"
        (T11) — the file filter, the plan/write module, and the
        dialog title follow it."""
        if kind == "glb":
            file_filter = "glTF Binary (*.glb)"
            ext = ".glb"
            dialog_title = "Export .glb"
            plan_mod = meshio_glb_mod
            write = self.export_glb_objects
        else:
            file_filter = "Wavefront OBJ (*.obj)"
            ext = ".obj"
            dialog_title = "Export .obj"
            plan_mod = meshio_obj_mod
            write = self.export_mesh_objects
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, title, "", file_filter)
        if not path:
            return
        if not path.endswith(ext):
            path += ext
        _items, plan = plan_mod.plan_export(
            objects, base_path=self._scene_base_path())
        dialog = ExportDialog(self, plan, title=dialog_title)
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return
        try:
            report = write(objects, path, dialog.scale())
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Export failed", str(exc))
            return
        self.statusBar().showMessage(
            f"Exported {report['objects']} object(s), "
            f"{report['triangles']:,} triangles to "
            f"{os.path.basename(path)}")
        # The plan's warnings were already shown in the dialog; only
        # new ones (something changed between the dialog and the
        # write) get a second dialog.
        shown = set(plan["warnings"])
        new = [w for w in report["warnings"] if w not in shown]
        if new:
            QtWidgets.QMessageBox.information(self, "Export warnings",
                                              "\n".join(new))

    def _export_selected(self, title, kind="obj"):
        """Export the selection, or say in plain words why not.
        A light has no mesh (C3), so it gets that sentence
        instead of a file dialog for a file with nothing in it.
        A scene export is the other path: it passes every
        object through, and the exporter skips each light with
        a warning naming it."""
        obj = find_object(self.scene, self.selected_id) \
            if self.selected_id else None
        if obj is None:
            self.statusBar().showMessage("Select an object first")
            return
        if _is_light(obj):
            self.statusBar().showMessage(
                f"{obj['name']} is a light, so it has no mesh to "
                "export. Export the scene for the meshes in it")
            return
        self._export_objects([obj], title, kind=kind)

    def _export_mesh(self):
        self._export_selected("Export mesh")

    def _export_scene_obj(self):
        if not geometry_objects(self.scene):
            self.statusBar().showMessage(
                "Nothing to export. The scene has no meshes")
            return
        self._export_objects(self.scene["objects"],
                             "Export scene as .obj")

    def _export_mesh_glb(self):
        self._export_selected("Export mesh as .glb", kind="glb")

    def _export_scene_glb(self):
        if not geometry_objects(self.scene):
            self.statusBar().showMessage(
                "Nothing to export. The scene has no meshes")
            return
        self._export_objects(self.scene["objects"],
                             "Export scene as .glb", kind="glb")

    # -- render / export --------------------------------------------------------
    def _grab_png_image(self):
        """One full-quality PNG picture, opaque or transparent.

        Opaque is the widget grab Reblend always made, editor
        furniture and all. Transparent (C4) first paints that
        same full-quality frame, so the context, buffers, and
        shadow cache are warm, then paints the scene alone into
        the viewport's RGBA framebuffer. Video never comes here:
        its RGB24 pipe has no alpha to carry.
        """
        with self._viewport.full_quality():
            self._viewport.update()
            QtWidgets.QApplication.processEvents()
            QtCore.QCoreApplication.sendPostedEvents()
            if film_settings(self.scene)["transparent_background"]:
                return self._viewport.grab_transparent_framebuffer()
            return self._viewport.grabFramebuffer()

    def _render_still(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Render still", "", "PNG files (*.png)")
        if not path:
            return
        if not path.endswith(".png"):
            path += ".png"
        # A render is full Shaded quality (SHD), whatever mode the
        # viewport is modelling in and whatever level the tuner
        # sits at. An opaque still keeps the gizmo and selection
        # box, as it always has; a transparent one is the scene
        # alone, because editor marks in a clear background would
        # make the alpha useless.
        image = self._grab_png_image()
        if not image.isNull() and image.save(path):
            self.statusBar().showMessage(f"Rendered {os.path.basename(path)}")
        elif image.isNull():
            QtWidgets.QMessageBox.warning(
                self, "Render failed",
                "This graphics card could not make a transparent "
                "picture, so nothing was saved.")
        else:
            QtWidgets.QMessageBox.warning(self, "Render failed",
                                          f"Could not write {path}")

    def render_frame_to(self, frame, path):
        """Set the frame, grab the viewport, save a PNG. Used by export
        and by the verification script. The gizmo never appears in a
        render (T12): it is interactive-viewport only, so it is
        suppressed for the grab and restored after — even if the
        save fails. (Render still, the File-menu still, keeps the
        gizmo, the same way it already includes the selection box;
        only the frame-export path suppresses it. Both render full
        Shaded quality whatever the viewport mode is, SHD. With
        C4 transparency on, this PNG is the scene alone with real
        alpha instead.)"""
        self.set_frame(frame)
        self._viewport.set_gizmo_suppressed(True)
        try:
            # Exports render at full quality (UI11), whatever level
            # the tuner sits at — a render is not interactive load.
            with self._viewport.full_quality():
                image = self._grab_png_image()
                return not image.isNull() and image.save(path)
        finally:
            self._viewport.set_gizmo_suppressed(False)

    def _export_frames(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Export frames to folder")
        if not folder:
            return
        self._run_frame_export(folder)

    def _run_frame_export(self, folder):
        """The frame-export loop, split from the dialog flow so
        tests can drive it directly (the video export's pattern).
        Renders on the GUI thread with a progress dialog and
        Cancel — frame N of M in the label — pumping events after
        every frame, so the window stays responsive and Cancel
        works. On cancel the frames already written stay, each is
        a complete file, and the status bar says honestly how many
        were kept. Returns the number of frames written."""
        end = self.scene["animation"]["end_frame"]
        total = end + 1
        was_playing = self._playing
        if was_playing:
            self._toggle_play()
        self._set_busy("Exporting frames")
        progress = QtWidgets.QProgressDialog(
            "Exporting frames…", "Cancel", 0, total, self)
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        self._frame_progress = progress
        saved = 0
        # The whole export holds the full-quality override (UI11),
        # so the per-frame grabs nest inside it instead of
        # rebuilding the shadow map once per frame.
        with self._viewport.full_quality():
            try:
                for index, frame in enumerate(range(total)):
                    path = os.path.join(folder, f"frame_{frame:04d}.png")
                    if self.render_frame_to(frame, path):
                        saved += 1
                    progress.setLabelText(
                        f"Exporting frame {index + 1} of {total}")
                    progress.setValue(index + 1)
                    QtWidgets.QApplication.processEvents()
                    if progress.wasCanceled():
                        self.statusBar().showMessage(
                            f"Frame export cancelled. {saved} of {total} "
                            "frames saved.")
                        return saved
            finally:
                self._frame_progress = None
                progress.close()
                self._clear_busy()
        self.statusBar().showMessage(
            f"Exported {saved} of {total} frames to {folder}")
        return saved

    # -- video export (T15) -------------------------------------------------
    def _export_video(self):
        """File > Export video: ffmpeg check, options dialog, save
        dialog, then the export loop. Missing ffmpeg is a plain
        message with the install line — never a crash, never a
        silent failure."""
        ffmpeg = video_mod.find_ffmpeg()
        if ffmpeg is None:
            QtWidgets.QMessageBox.warning(
                self, "ffmpeg is not installed",
                "Video export needs ffmpeg, which is not installed.\n\n"
                "Install it with:\n"
                f"    {video_mod.FFMPEG_INSTALL_LINE}")
            return
        viewport = self._viewport
        dialog = VideoExportDialog(
            self, viewport.width(), viewport.height(),
            self.scene["animation"]["end_frame"],
            self.scene["animation"]["fps"])
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return
        fmt = dialog.format()
        width, height = dialog.size()
        start, end = dialog.frame_range()
        ext = video_mod.FORMATS[fmt]["extension"]
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export video", "",
            f"{fmt.upper()} files (*{ext})")
        if not path:
            return
        if not path.endswith(ext):
            path += ext
        self._run_video_export(ffmpeg, path, width, height, start, end,
                               fmt)

    def _grab_frame_rgb24(self, frame, width, height):
        """Render one frame off the viewport and return packed RGB24
        bytes at (width, height). Same suppression as
        render_frame_to: the gizmo never appears in an export.
        QImage rows can carry padding (bytesPerLine wider than
        width*3), so the rows are packed explicitly. The scene
        look and exposure apply; transparent background does not,
        because this RGB24 pipe carries no alpha and the GUI says
        video keeps its background."""
        self.set_frame(frame)
        self._viewport.set_gizmo_suppressed(True)
        try:
            # Exports render at full quality (UI11), whatever level
            # the tuner sits at — a render is not interactive load.
            with self._viewport.full_quality():
                self._viewport.update()
                QtWidgets.QApplication.processEvents()
                QtCore.QCoreApplication.sendPostedEvents()
                image = self._viewport.grabFramebuffer()
            if image.width() != width or image.height() != height:
                image = image.scaled(
                    width, height, QtCore.Qt.IgnoreAspectRatio,
                    QtCore.Qt.SmoothTransformation)
            rgb = image.convertToFormat(QtGui.QImage.Format_RGB888)
            stride = rgb.bytesPerLine()
            row_bytes = width * 3
            raw = bytes(rgb.constBits())
            if stride == row_bytes:
                return raw
            return b"".join(raw[y * stride:y * stride + row_bytes]
                            for y in range(height))
        finally:
            self._viewport.set_gizmo_suppressed(False)

    def _run_video_export(self, ffmpeg, path, width, height, start, end,
                          fmt):
        """The export loop, split from the dialog flow so tests can
        drive it directly with a fake ffmpeg. Renders on the GUI
        thread (the OpenGL context lives there) and pumps events
        after every frame, so the window stays responsive and Cancel
        works. Returns True on a finished encode, False on cancel
        or failure. A cancelled or failed export leaves no file.
        UI7: the busy dot + text show for the whole export; a
        finished export ends with the one-shot done moment, a
        cancelled or failed one clears the dot with no moment."""
        fps = self.scene["animation"]["fps"]
        total = end - start + 1
        was_playing = self._playing
        if was_playing:
            self._toggle_play()
        exporter = video_mod.VideoExporter(ffmpeg, path, width, height,
                                           fps, fmt)
        if not exporter.start():
            QtWidgets.QMessageBox.warning(
                self, "Video export failed",
                f"Could not start ffmpeg: {exporter.spawn_error()}")
            return False
        # UI7 (U16): the busy dot + text for the whole export. The
        # outer finally clears them on every exit except success,
        # where the done moment takes over instead.
        self._set_busy("Exporting video")
        moment = False
        try:
            progress = QtWidgets.QProgressDialog(
                "Exporting video…", "Cancel", 0, total, self)
            progress.setWindowModality(QtCore.Qt.WindowModal)
            progress.setMinimumDuration(0)
            progress.setValue(0)
            self._video_progress = progress
            failed = None
            # The whole export holds the full-quality override
            # (UI11), so the per-frame grabs nest inside it instead
            # of rebuilding the shadow map once per frame.
            with self._viewport.full_quality():
                try:
                    for index, frame in enumerate(range(start, end + 1)):
                        rgb = self._grab_frame_rgb24(frame, width, height)
                        if not exporter.write_frame(rgb):
                            failed = "ffmpeg stopped accepting frames"
                            break
                        progress.setValue(index + 1)
                        QtWidgets.QApplication.processEvents()
                        if progress.wasCanceled():
                            exporter.cancel()
                            self.statusBar().showMessage(
                                "Video export cancelled")
                            return False
                finally:
                    self._video_progress = None
                    progress.close()
            if failed is not None:
                _ok, detail = exporter.finish()
                exporter.cancel()
                message = failed
                if detail:
                    message += f"\n\n{detail}"
                QtWidgets.QMessageBox.warning(self, "Video export failed",
                                              message)
                return False
            ok, detail = exporter.finish()
            if not ok:
                exporter.cancel()
                message = "ffmpeg failed to write the video."
                if detail:
                    message += f"\n\n{detail}"
                QtWidgets.QMessageBox.warning(self, "Video export failed",
                                              message)
                return False
            # UI7 (entry 008): the one-shot completion moment. The
            # flag flips after the call, so a failure inside it
            # still falls through to the finally's clear.
            self._show_video_done_moment()
            moment = True
            self.statusBar().showMessage(
                f"Exported video to {os.path.basename(path)} "
                f"({total} frames)")
            return True
        finally:
            if not moment:
                self._clear_busy()

    # -- animation ----------------------------------------------------------------
    def set_frame(self, frame):
        self._frame = max(0, min(self.scene["animation"]["end_frame"],
                                 int(frame)))
        self._viewport.set_frame(self._frame)
        self._refreshing = True
        self._frame_slider.setValue(self._frame)
        self._refreshing = False
        self._update_frame_label()

    def _on_slider_frame(self, value):
        if self._refreshing:
            return
        self.set_frame(value)

    def _on_end_frame_changed(self, value):
        self.scene["animation"]["end_frame"] = int(value)
        # UI5 (U31): the one edit path that does not go through the
        # undo choke points (end-frame changes are not undoable),
        # so the flag is set here directly. The End spin is never
        # set programmatically, so this fires only on a real edit.
        self.setWindowModified(True)
        self._frame_slider.setRange(0, int(value))
        if self._frame > int(value):
            self.set_frame(int(value))
        self._update_frame_label()

    def _toggle_play(self):
        self._playing = not self._playing
        if self._playing:
            self._update_play_timer()
            self._play_timer.start()
            self._play_btn.setText("Pause")
        else:
            self._play_timer.stop()
            self._play_btn.setText("Play")

    def _advance_frame(self):
        end = self.scene["animation"]["end_frame"]
        frame = self._frame + 1
        if frame > end:
            frame = 0
        self.set_frame(frame)
        # PKL: pack simulations step with playback (scrubbing
        # the playhead does not step them — a step is a tick of
        # the running simulation, not a pose).
        self._pack_manager.step_simulations(frame)

    def _add_key(self):
        obj = find_object(self.scene, self.selected_id) if self.selected_id else None
        if obj is None:
            self.statusBar().showMessage("Select an object first")
            return
        self._push_undo()
        for track in ("position", "rotation", "scale"):
            anim_mod.set_key(self.scene, obj["id"], track, self._frame,
                             obj[track])
        self.statusBar().showMessage(
            f"Key added for {obj['name']} at frame {self._frame}")

    def _delete_key(self):
        obj = find_object(self.scene, self.selected_id) if self.selected_id else None
        if obj is None:
            return
        self._push_undo()
        for track in ("position", "rotation", "scale"):
            anim_mod.delete_key(self.scene, obj["id"], track, self._frame)
        self.statusBar().showMessage(
            f"Key removed for {obj['name']} at frame {self._frame}")
