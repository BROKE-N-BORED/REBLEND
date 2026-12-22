#!/bin/sh
# Reblend v0.2 tests. Run:  bash test.sh
# The suite runs in groups, not one process: a single run grows too big
# under load (a Qt test process grows about 50 MB per test and gets
# killed), so each group runs in its own process and test.sh fails if
# any group fails. Groups: A2/B2 headless, then the Qt groups when
# LIGHT_ENGINE_QT_TESTS=1 is set (needs a display: xvfb-run -a bash test.sh).
# QtGizmoDragTests runs as two method lists (D1/D2) for the same reason.
cd "$(dirname "$0")"
ROOT="$(pwd)"
if [ -x ".venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="python3"
fi
# PY must be absolute: the groups run from inside tests/, where a
# relative .venv path does not exist.
export PYTHONPATH="$ROOT"
cd tests || exit 1
fail=0
run() {
  echo "=== $1 ==="
  name="$1"
  shift
  if ! "$PY" -m unittest "$@"; then
    echo "FAILED: $name"
    fail=1
  fi
}
run "A2 headless" \
  test_light_engine.SceneTests test_light_engine.GeometryTests \
  test_light_engine.IndexedGeometryTests test_light_engine.SmoothShadingTests \
  test_light_engine.AnimationTests test_light_engine.TextureTests \
  test_light_engine.FileIOTests test_light_engine.ShaderSourceTests \
  test_light_engine.PbrAcesTests test_light_engine.ShadowTests \
  test_light_engine.SceneFormatV2Tests test_light_engine.MeshFileTests \
  test_light_engine.MeshObjectTests test_light_engine.VideoExportTests \
  test_light_engine.ParticleSimTests test_light_engine.ParticleRenderTests \
  test_light_engine.InspectorTextTests test_light_engine.QtFreeImportTests \
  test_light_engine.InstallAndCiTests test_light_engine.StyleDataTests \
  test_light_engine.SteppedParticleTests \
  test_light_engine.MaterialPhysicsTests \
  test_light_engine.MaterialLibraryTests \
  test_light_engine.MaterialParamsTests \
  test_light_engine.MaterialLayoutsTests \
  test_light_engine.MaterialWearTests \
  test_light_engine.UpdaterTests test_light_engine.PackTests \
  test_light_engine.MeshEditTests test_light_engine.ShadingModeTests \
  test_light_engine.MeshConstructionTests \
  test_light_engine.MeshPrecisionTests \
  test_light_engine.ImageMapTests \
  test_light_engine.LightObjectTests \
  test_light_engine.ShadowFilterTests \
  test_light_engine.ShadowBiasTests \
  test_light_engine.ShadowPickerTests \
  test_light_engine.AreaLightTests \
  test_light_engine.FilmLookTests \
  test_light_engine.ThumbnailTests
run "B2 headless" \
  test_light_engine.ObjImportTests test_light_engine.GlbImportTests \
  test_light_engine.ObjExportTests test_light_engine.GlbExportTests \
  test_light_engine.GizmoGeometryTests test_light_engine.GizmoPickTests \
  test_light_engine.TextureIO2Tests
if [ "$LIGHT_ENGINE_QT_TESTS" = "1" ]; then
  # A1 runs one class per process: together its 52 Qt tests OOM-kill
  # under load (proven 2026-12-14, killed on the last test).
  run "A1 QtViewport" test_light_engine.QtViewportTests
  run "A1 QtMesh" test_light_engine.QtMeshTests
  run "A1 QtGlbImport" test_light_engine.QtGlbImportTests
  run "A1 QtGlbExport" test_light_engine.QtGlbExportTests
  run "A1 QtGizmoUndo" test_light_engine.QtGizmoUndoTests
  run "C1 QtObjImport" test_light_engine.QtObjImportTests
  run "C2 QtObjExport" test_light_engine.QtObjExportTests
  run "C3 QtGizmo" test_light_engine.QtGizmoTests
  run "D1 QtGizmoDrag first 14" \
    test_light_engine.QtGizmoDragTests.test_pick_gizmo_move_handles \
    test_light_engine.QtGizmoDragTests.test_pick_gizmo_rotate_handles \
    test_light_engine.QtGizmoDragTests.test_pick_gizmo_scale_handles \
    test_light_engine.QtGizmoDragTests.test_pick_gizmo_misses_empty_space \
    test_light_engine.QtGizmoDragTests.test_pick_gizmo_none_without_selection \
    test_light_engine.QtGizmoDragTests.test_pick_gizmo_none_when_suppressed \
    test_light_engine.QtGizmoDragTests.test_hover_highlights_handle \
    test_light_engine.QtGizmoDragTests.test_hover_clears_when_leaving \
    test_light_engine.QtGizmoDragTests.test_drag_move_x \
    test_light_engine.QtGizmoDragTests.test_drag_move_y \
    test_light_engine.QtGizmoDragTests.test_drag_move_z \
    test_light_engine.QtGizmoDragTests.test_drag_rotate_x \
    test_light_engine.QtGizmoDragTests.test_drag_rotate_y \
    test_light_engine.QtGizmoDragTests.test_drag_rotate_z
  run "D2 QtGizmoDrag remaining 13" \
    test_light_engine.QtGizmoDragTests.test_drag_scale_x \
    test_light_engine.QtGizmoDragTests.test_drag_scale_y \
    test_light_engine.QtGizmoDragTests.test_drag_scale_z \
    test_light_engine.QtGizmoDragTests.test_drag_move_x_exact \
    test_light_engine.QtGizmoDragTests.test_drag_scale_x_exact \
    test_light_engine.QtGizmoDragTests.test_snap_move \
    test_light_engine.QtGizmoDragTests.test_snap_rotate \
    test_light_engine.QtGizmoDragTests.test_snap_scale \
    test_light_engine.QtGizmoDragTests.test_inspector_updates_live_during_drag \
    test_light_engine.QtGizmoDragTests.test_handle_wins_over_orbit \
    test_light_engine.QtGizmoDragTests.test_orbit_still_works_on_empty_space \
    test_light_engine.QtGizmoDragTests.test_press_release_on_handle_keeps_selection \
    test_light_engine.QtGizmoDragTests.test_drag_moves_exact_frame_key
  run "C6 QtVideoExport" test_light_engine.QtVideoExportTests
  run "C7 QtEmitter + QtParticleRender" \
    test_light_engine.QtEmitterTests test_light_engine.QtParticleRenderTests
  run "C8 QtInspector" test_light_engine.QtInspectorTests
  run "C9 QtEmitterEditor" test_light_engine.QtEmitterEditorTests
  run "C10 QtWindowFit" test_light_engine.QtWindowFitTests
  run "C11 QtUnsavedWork" test_light_engine.QtUnsavedWorkTests
  run "C12 QtPlainWords" test_light_engine.QtPlainWordsTests
  run "C13 QtActivity" test_light_engine.QtActivityTests
  run "C14 QtVisualIdentity" test_light_engine.QtVisualIdentityTests
  run "C15 QtFrameStats" test_light_engine.QtFrameStatsTests
  run "C16 QtViewportTuner" test_light_engine.QtViewportTunerTests
  run "C17 QtSteppedParticle" test_light_engine.QtSteppedParticleTests
  run "C18 QtMaterialPhysics" test_light_engine.QtMaterialPhysicsTests
  run "C19 QtMaterialPreview" test_light_engine.QtMaterialPreviewTests
  run "C20 QtMaterialLibrary" test_light_engine.QtMaterialLibraryTests
  run "C21 QtMaterialParams" test_light_engine.QtMaterialParamsTests
  run "C22 QtMaterialSimpleAdvanced" test_light_engine.QtMaterialSimpleAdvancedTests
  run "C23 QtMaterialLayout" test_light_engine.QtMaterialLayoutTests
  run "C24 QtMaterialWear" test_light_engine.QtMaterialWearTests
  # C25 QtPieMenu was retired in R2: the wheel replaces the pie
  # menu, and its behaviours live on in C30 where they have a
  # wheel equivalent. The slot stays vacant; later groups are
  # not renumbered.
  run "C26 QtFireGhost" test_light_engine.QtFireGhostRegressionTests
  run "C27 QtFColor" test_light_engine.QtFColorTests
  run "C28 QtDial" test_light_engine.QtDialTests
  run "C29 QtUpdater" test_light_engine.QtUpdaterTests
  run "C30 QtWheel" test_light_engine.QtWheelTests
  run "C31 QtPack" test_light_engine.QtPackTests
  run "C32a QtMeshEdit first 4" \
    test_light_engine.QtMeshEditTests.test_primitive_conversion_identity_and_undo \
    test_light_engine.QtMeshEditTests.test_click_vertex_edge_face_and_shift_multi_select \
    test_light_engine.QtMeshEditTests.test_box_select_clear_shortcuts_exit_reenter \
    test_light_engine.QtMeshEditTests.test_transforms_under_rotated_scaled_object_and_undo
  run "C32b QtMeshEdit remaining 4" \
    test_light_engine.QtMeshEditTests.test_delete_one_undo_step_and_redo \
    test_light_engine.QtMeshEditTests.test_imported_mesh_edit_save_reload_original_unchanged \
    test_light_engine.QtMeshEditTests.test_overlay_draws_selection \
    test_light_engine.QtMeshEditTests.test_corrupt_missing_emitter_and_no_selection_harmless
  run "C33a QtShadingMode first 3" \
    test_light_engine.QtShadingModeTests.test_default_shaded_picker_z_and_no_scene_change \
    test_light_engine.QtShadingModeTests.test_each_mode_renders_and_wireframe_shows_real_edges \
    test_light_engine.QtShadingModeTests.test_solid_ignores_texture_and_matcap_reads_normals
  run "C33b QtShadingMode remaining 3" \
    test_light_engine.QtShadingModeTests.test_edit_overlay_and_picking_in_every_mode \
    test_light_engine.QtShadingModeTests.test_exports_and_still_stay_full_shaded \
    test_light_engine.QtShadingModeTests.test_particles_emitters_hidden_and_empty_meshes
  run "C34a QtMeshConstruction first 4" \
    test_light_engine.QtMeshConstructionTests.test_build_row_edit_only_amount_controls_no_scene_change \
    test_light_engine.QtMeshConstructionTests.test_extrude_inset_buttons_actions_undo_redo \
    test_light_engine.QtMeshConstructionTests.test_invalid_tools_plain_words_no_undo_or_modified \
    test_light_engine.QtMeshConstructionTests.test_merge_subdivide_duplicate_one_undo_each
  run "C34b QtMeshConstruction remaining 4" \
    test_light_engine.QtMeshConstructionTests.test_make_face_closes_hole_save_reload \
    test_light_engine.QtMeshConstructionTests.test_separate_identity_material_transform_undo_redo \
    test_light_engine.QtMeshConstructionTests.test_join_transformed_object_where_it_stands \
    test_light_engine.QtMeshConstructionTests.test_join_refusals_material_emitter_animation
  run "C35a QtMeshPrecision first 4" \
    test_light_engine.QtMeshPrecisionTests.test_precision_menu_fit_defaults_session_choices \
    test_light_engine.QtMeshPrecisionTests.test_loop_cut_and_bevel_actions_undo_redo \
    test_light_engine.QtMeshPrecisionTests.test_knife_two_real_clicks_escape_and_undo \
    test_light_engine.QtMeshPrecisionTests.test_precision_refusals_no_undo_or_modified
  run "C35b QtMeshPrecision remaining 4" \
    test_light_engine.QtMeshPrecisionTests.test_proportional_drag_falloff_one_undo \
    test_light_engine.QtMeshPrecisionTests.test_local_axes_and_pivots_under_rotation \
    test_light_engine.QtMeshPrecisionTests.test_snap_normals_and_shading_actions \
    test_light_engine.QtMeshPrecisionTests.test_prop_workflow_save_reload_export
  run "C36a QtImageMap first 4" \
    test_light_engine.QtImageMapTests.test_all_seven_roles_on_one_object_each_change_pixels \
    test_light_engine.QtImageMapTests.test_cutoff_glow_strength_and_shared_placement \
    test_light_engine.QtImageMapTests.test_no_maps_unchanged_and_missing_checker_named \
    test_light_engine.QtImageMapTests.test_quality_downscales_upload_only_and_jpg_loads
  run "C36b QtImageMap remaining 4" \
    test_light_engine.QtImageMapTests.test_dialog_from_wheel_rows_defaults_no_scene_change \
    test_light_engine.QtImageMapTests.test_pick_factor_fix_clear_and_one_undo_each \
    test_light_engine.QtImageMapTests.test_dialog_spins_live_one_undo_and_zero_scale_refused \
    test_light_engine.QtImageMapTests.test_unsaved_pick_saves_portable_and_reloads_mapped
  run "C37a QtTextureCache first 3" \
    test_light_engine.QtTextureCacheTests.test_mipmaps_anisotropy_memory_disk_hit_and_dedupe \
    test_light_engine.QtTextureCacheTests.test_cache_invalidation_corrupt_rebuild_and_clear \
    test_light_engine.QtTextureCacheTests.test_procedural_wood_brick_relief_moves_with_light
  run "C37b QtTextureCache remaining 3" \
    test_light_engine.QtTextureCacheTests.test_procedural_cache_sizes_overrides_and_identity \
    test_light_engine.QtTextureCacheTests.test_textured_glb_window_import_save_and_reload \
    test_light_engine.QtTextureCacheTests.test_dialog_cache_stats_and_clear_button
  run "C38a QtLightObject first 4" \
    test_light_engine.QtLightObjectTests.test_gui_add_types_controls_undo_and_no_ops \
    test_light_engine.QtLightObjectTests.test_gui_duplicate_delete_animation_and_undo \
    test_light_engine.QtLightObjectTests.test_sun_two_points_and_spot_pixels \
    test_light_engine.QtLightObjectTests.test_every_one_of_many_lights_contributes
  run "C38b QtLightObject remaining 4" \
    test_light_engine.QtLightObjectTests.test_falloff_radius_and_spot_cone_pixels \
    test_light_engine.QtLightObjectTests.test_icons_pick_gizmo_drag_and_clean_render \
    test_light_engine.QtLightObjectTests.test_zero_hidden_measured_cost_and_card_failure \
    test_light_engine.QtLightObjectTests.test_one_shadow_map_designated_then_fallback
  run "C39a QtShadowFilter first 2" \
    test_light_engine.QtShadowFilterTests.test_probe_and_allocated_hardware_texture \
    test_light_engine.QtShadowFilterTests.test_fixed_tavern_edge_ramp_measured
  run "C39b QtShadowFilter remaining 2" \
    test_light_engine.QtShadowFilterTests.test_ladder_shadows_off_and_sandbox_cost \
    test_light_engine.QtShadowFilterTests.test_poisson_path_really_renders_shadow
  run "C40a QtShadowBias first 2" \
    test_light_engine.QtShadowBiasTests.test_sloped_plane_and_roof_cone_have_no_acne \
    test_light_engine.QtShadowBiasTests.test_sphere_terminator_acne_measured_down
  run "C40b QtShadowBias remaining 2" \
    test_light_engine.QtShadowBiasTests.test_leg_contact_no_peter_panning \
    test_light_engine.QtShadowBiasTests.test_poisson_bias_and_ladder_shadows_off
  run "C41a QtShadowSnap first 2" \
    test_light_engine.QtShadowSnapTests.test_snap_math_at_every_ladder_size \
    test_light_engine.QtShadowSnapTests.test_matrix_grid_static_moving_aabb_and_lights
  run "C41b QtShadowSnap remaining 2" \
    test_light_engine.QtShadowSnapTests.test_48_frame_playback_static_crop_does_not_shimmer \
    test_light_engine.QtShadowSnapTests.test_moving_edge_tracks_object_and_shadows_off
  run "C42a QtShadowPickerCache first 2" \
    test_light_engine.QtShadowPickerCacheTests.test_picker_direction_unchecked_hidden_and_l3 \
    test_light_engine.QtShadowPickerCacheTests.test_static_cache_and_every_depth_invalidation
  run "C42b QtShadowPickerCache remaining 2" \
    test_light_engine.QtShadowPickerCacheTests.test_animation_quality_bias_and_old_scene \
    test_light_engine.QtShadowPickerCacheTests.test_gui_1366_picker_checkbox_bias_undo_duplicate_delete
  run "C43a QtAreaLight first 2" \
    test_light_engine.QtAreaLightTests.test_disc_sphere_radius_orientation_and_roughness \
    test_light_engine.QtAreaLightTests.test_many_area_lights_exact_count_and_sandbox_cost
  run "C43b QtAreaLight remaining 2" \
    test_light_engine.QtAreaLightTests.test_c5_picker_cache_and_unshadowed_area \
    test_light_engine.QtAreaLightTests.test_gui_1366_icons_gizmo_animation_undo
  run "C44a QtFilmLook first 2" \
    test_light_engine.QtFilmLookTests.test_looks_exposure_false_color_and_cost \
    test_light_engine.QtFilmLookTests.test_transparent_cutout_emissive_and_particles
  run "C44b QtFilmLook remaining 2" \
    test_light_engine.QtFilmLookTests.test_png_still_frames_opaque_and_video_rgb \
    test_light_engine.QtFilmLookTests.test_gui_1366_controls_undo_typed_and_save_load
  run "C45a QtQualityLabel first 2" \
    test_light_engine.QtQualityLabelTests.test_all_six_rungs_exact_words_no_scene_change \
    test_light_engine.QtQualityLabelTests.test_tuner_step_shows_in_the_same_frame
  run "C45b QtQualityLabel remaining 2" \
    test_light_engine.QtQualityLabelTests.test_pinned_modes_restored_mode_and_export_return \
    test_light_engine.QtQualityLabelTests.test_gui_1366_and_smaller_fit_without_clipping
  run "C46a QtOneTapQuality first 2" \
    test_light_engine.QtOneTapQualityTests.test_each_tap_sets_rung_words_and_no_scene_change \
    test_light_engine.QtOneTapQualityTests.test_pinned_holds_under_load_and_auto_resumes
  run "C46b QtOneTapQuality remaining 2" \
    test_light_engine.QtOneTapQualityTests.test_persistence_wheel_sync_and_export_return \
    test_light_engine.QtOneTapQualityTests.test_gui_1366_and_smaller_fit_without_clipping
  run "C47a QtContactShadow first 2" \
    test_light_engine.QtContactShadowTests.test_patch_geometry_flags_and_falloff \
    test_light_engine.QtContactShadowTests.test_pixels_resting_raised_shadow_light_and_cost
  run "C47b QtContactShadow remaining 2" \
    test_light_engine.QtContactShadowTests.test_tavern_grounding_and_animation_follow \
    test_light_engine.QtContactShadowTests.test_window_undo_modified_and_gui_1366
  run "C48a QtThumbnails first 4" \
    test_light_engine.QtThumbnailTests.test_style_slices_carry_picture_keys \
    test_light_engine.QtThumbnailTests.test_pictures_fill_in_and_are_all_different \
    test_light_engine.QtThumbnailTests.test_pick_three_materials_by_picture \
    test_light_engine.QtThumbnailTests.test_hover_shows_large_preview_and_previews_object
  run "C48b QtThumbnails remaining 3" \
    test_light_engine.QtThumbnailTests.test_layout_pictures_and_pick_by_picture \
    test_light_engine.QtThumbnailTests.test_image_maps_dialog_pictures_and_checker \
    test_light_engine.QtThumbnailTests.test_wheel_open_pump_close_changes_no_scene_data
fi
if [ "$fail" = "0" ]; then
  echo "All groups passed."
fi
exit $fail
