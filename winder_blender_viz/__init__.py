bl_info = {
    "name": "Winding Number Field & Optimization Visualizer",
    "author": "Raphael Braun",
    "version": (1, 1, 0),
    "blender": (5, 2, 0),
    "location": "View3D > Sidebar > Winder Tab",
    "description": "Interactive 3D Winding Fields, Payload Fields, Gradient Descent Optimizations, and Loss Landscapes using CUDA DLPack.",
    "category": "3D View",
}

from pathlib import Path
import sys

addon_dir = str(Path(__file__).parent.resolve())
if addon_dir not in sys.path:
    sys.path.insert(0, addon_dir)

import bpy
import numpy as np

from .handlers import register_handlers, unregister_handlers
from .operators import (
    WM_OT_create_3d_contours,
    WM_OT_create_loss_landscape,
    WM_OT_create_optimization,
    WM_OT_create_winding_field,
    WM_OT_create_query_gradients,
    WM_OT_create_payload_field,
    WM_OT_create_payload_query_gradients,
    WM_OT_create_payload_query_streamlines,
    WM_OT_toggle_payload_colors,
    WM_OT_toggle_freeze_grid,
    WM_OT_dump_forward_bvh,
    WM_OT_dump_backward_bvh,
    WM_OT_create_query_streamlines,
    WM_OT_regenerate_payload_colors,
    WM_OT_create_payload_isosurface,
    WM_OT_create_payload_geometry_gradients,
    WM_OT_create_payload_payload_gradients,
    WM_OT_create_payload_animation,
    WM_OT_stop_payload_animation,
    WM_OT_create_geometry_animation,
    WM_OT_stop_geometry_animation,
    WM_OT_create_epsilon_animation,
    WM_OT_stop_epsilon_animation,
    WM_OT_create_joint_animation,
    WM_OT_stop_joint_animation,
    WM_OT_separate_triangles,
    joint_opt_step,
    payload_opt_step,
    geom_opt_step,
    eps_opt_step,
    _in_anim_step,
    update_all_streamlines,
    update_streamline_radius,
    update_all_query_gradients,
    update_contour_shells,
    update_all_winding_fields,
    update_query_grad_scale,
    update_payload_color_pattern,
    update_payload_isosurface,
)


class WinderProperties(bpy.types.PropertyGroup):
    geometry_mode: bpy.props.EnumProperty(
        name="Mode",
        items=[
            ("PointNormal", "Point Normal", "Triangles treat as point-normal dipoles"),
            ("Triangle", "Triangle", "Exact triangle potential evaluation"),
            ("Mesh", "Mesh", "Vertex/Index explicit mesh topology"),
        ],
        default="PointNormal",
        update=update_all_winding_fields,
    )
    use_fast_engine: bpy.props.BoolProperty(
        name="Use Fast Engine (BVH)",
        default=True,
        description=(
            "Use the BVH-accelerated engine. Uncheck to use brute-force evaluation. "
            "Brute force is only practical for tiny geometry (<1000 elements)."
        ),
        update=update_all_winding_fields,
    )
    query_res: bpy.props.IntProperty(
        name="Grid Resolution",
        default=64,
        min=16,
        max=1024,
        description="Query grid resolution (N^3)",
        update=update_all_winding_fields,
    )
    grid_padding: bpy.props.FloatProperty(
        name="Grid Padding",
        default=0.2,
        min=0.0,
        max=5.0,
        precision=2,
        description="Bounding box expansion factor (e.g. 0.2 = 20% margin on each axis)",
        update=update_all_winding_fields,
    )
    epsilon: bpy.props.FloatProperty(
        name="epsilon",
        default=0.004,
        min=0.0,
        soft_max=1.0,
        max=1000.0,
        precision=4,
        description="Regularization radius in world-space Blender units (0 = sharp).",
        update=update_all_winding_fields,
    )
    is_quiver_creation_active: bpy.props.BoolProperty(
        name="Show Gradient Directions",
        description="Create a quiver visualization for every geometry primitive",
        default=True,
        update=update_all_winding_fields,
    )
    query_grad_stride: bpy.props.IntProperty(
        name="Query Grad Stride",
        default=8,
        min=1,
        max=64,
        description=(
            "Subsample factor for query-gradient arrows. "
            "Stride S picks every S-th grid point per axis. "
            "With default grid res=64 and stride=8, you get 8x8x8=512 arrows."
        ),
        update=update_all_query_gradients,
    )
    query_grad_scale: bpy.props.FloatProperty(
        name="Query Grad Arrow Scale",
        default=0.3,
        min=0.01,
        max=10.0,
        precision=2,
        description="Length multiplier for query-gradient arrows",
        update=update_query_grad_scale,
    )
    streamline_count: bpy.props.IntProperty(
        name="Streamline Seeds",
        default=200,
        min=4,
        max=5000,
        description="Number of surface seeds; each seed traces both directions",
        update=update_all_streamlines,
    )
    streamline_step: bpy.props.FloatProperty(
        name="Streamline Step",
        default=0.01,
        min=0.001,
        max=0.2,
        precision=4,
        description="RK2 step size as a fraction of the scene diagonal",
        update=update_all_streamlines,
    )
    streamline_max_steps: bpy.props.IntProperty(
        name="Streamline Max Steps",
        default=200,
        min=10,
        max=2000,
        description="Hard cap on integration iterations per line",
        update=update_all_streamlines,
    )
    streamline_max_length: bpy.props.FloatProperty(
        name="Streamline Max Length",
        default=2.0,
        min=0.1,
        max=50.0,
        precision=2,
        description="Maximum arc length per line as a fraction of the diagonal",
        update=update_all_streamlines,
    )
    streamline_min_grad: bpy.props.FloatProperty(
        name="Streamline Min |∇W|",
        default=1e-4,
        min=1e-8,
        max=1.0,
        precision=6,
        description="Stop a line when the local gradient magnitude drops below this",
        update=update_all_streamlines,
    )
    streamline_bidirectional: bpy.props.BoolProperty(
        name="Bidirectional",
        default=True,
        description="Trace +∇W and −∇W from each seed",
        update=update_all_streamlines,
    )
    streamline_radius: bpy.props.FloatProperty(
        name="Streamline Radius",
        default=0.002,
        min=1e-4,
        max=0.1,
        precision=4,
        description="Tube radius as a fraction of the scene diagonal",
        update=update_streamline_radius,
    )
    streamline_seed_jitter: bpy.props.FloatProperty(
        name="Seed Jitter",
        default=0.005,
        min=0.0,
        max=0.1,
        precision=4,
        description=(
            "Gaussian jitter applied to each seed, as a fraction of the scene "
            "diagonal. Breaks exact symmetry so neighbouring streamlines "
            "diverge even for symmetric meshes. Set to 0 for perfectly "
            "deterministic seeds."
        ),
        update=update_all_streamlines,
    )
    loss_type: bpy.props.EnumProperty(
        name="Loss Function",
        items=[
            ("L1", "L1 Absolute", "L1 Field difference"),
            ("L2", "L2 Squared", "L2 Squared field difference"),
        ],
        default="L1",
    )
    learning_rate: bpy.props.FloatProperty(
        name="Learning Rate", default=1e-2, precision=4
    )
    contour_count: bpy.props.IntProperty(
        name="Contour Shells",
        default=5,
        min=1,
        max=20,
        update=update_contour_shells,
    )
    is_winding_field: bpy.props.BoolProperty(
        name="Winding Field Mode",
        description="Center color ramp at 0.5 (surface boundary)",
        default=True,
        update=update_contour_shells,
    )
    payload_color_pattern: bpy.props.EnumProperty(
        name="Payload Color Pattern",
        items=[
            (
                "checkerboard",
                "3D Checkerboard",
                "High-contrast spatial pattern (8 saturated colors)",
            ),
            (
                "random_polygon",
                "Random per Polygon",
                "Random saturated color per polygon (no per-triangle averaging)",
            ),
            (
                "xyz_gradient",
                "XYZ Gradient",
                "RGB gradient along world XYZ - useful for linearity checks",
            ),
        ],
        default="checkerboard",
        update=update_payload_color_pattern,
    )
    payload_color_cells: bpy.props.IntProperty(
        name="Pattern Cells/Axis",
        default=12,
        min=2,
        max=64,
        description="Cells per axis for checkerboard mode",
        update=update_payload_color_pattern,
    )

    payload_grad_mode: bpy.props.EnumProperty(
        name="Payload-Grad Mode",
        items=[
            ("signed_channel", "Signed per Channel", "Diverging per R/G/B channel; + = increase, - = decrease"),
            ("magnitude", "Magnitude", "|dL/dv_i| scalar heatmap"),
            ("signed_vector", "Signed RGB", "0.5 + 0.5*clamp(g/s) per component as color"),
        ],
        default="signed_channel",
    )
    payload_grad_channel: bpy.props.EnumProperty(
        name="Channel", items=[("R","R","red"),("G","G","green"),("B","B","blue")], default="R"
    )
    payload_grad_source: bpy.props.EnumProperty(
        name="Grad Source",
        items=[
            ("sensitivity", "Influence (grad=1)", "grad_output=1 -> per-primitive influence a_i (loss-agnostic)"),
            ("match_target", "Match Target (dL/dW)", "grad_output=dL/dW from L1/L2 payload match"),
        ],
        default="sensitivity",
    )
    payload_grad_loss: bpy.props.EnumProperty(name="Loss", items=[("L1","L1","|W-T|"),("L2","L2","1/2(W-T)^2")], default="L2")
    payload_grad_target: bpy.props.EnumProperty(
        name="Target", items=[("constant","Constant Color","uniform target payload"),("object","Object (copy)","second mesh target field")], default="constant"
    )
    payload_grad_target_object: bpy.props.StringProperty(name="Target Object", default="")
    payload_grad_target_color: bpy.props.FloatVectorProperty(name="Target Color", subtype="COLOR", size=3, default=(0.5,0.5,0.5), min=0.0, max=1.0)
    payload_grad_scale: bpy.props.FloatProperty(name="Grad Scale (0=auto)", default=0.0, min=0.0)
    payload_grad_percentile: bpy.props.FloatProperty(name="Auto Percentile", default=99.0, min=1.0, max=100.0, precision=1)
    payload_anim_loss: bpy.props.EnumProperty(name="Anim Loss", items=[("L1","L1","|W-T|"),("L2","L2","1/2(W-T)^2")], default="L2")
    payload_anim_lr: bpy.props.FloatProperty(name="Anim Learning Rate", default=0.05, min=1e-4, max=10.0, precision=4)
    payload_anim_clamp01: bpy.props.BoolProperty(name="Clamp Colors [0,1]", default=True)
    geom_anim_loss: bpy.props.EnumProperty(name="Geom Loss", items=[("L1","L1",""),("L2","L2","")], default="L2")
    geom_anim_lr: bpy.props.FloatProperty(name="Geom Learning Rate", default=0.02, min=1e-5, max=1.0, precision=4)
    eps_anim_loss: bpy.props.EnumProperty(name="Eps Loss", items=[("L1","L1",""),("L2","L2","")], default="L2")
    eps_anim_lr: bpy.props.FloatProperty(name="Eps Learning Rate", default=0.02, min=1e-5, max=1.0, precision=4)
    joint_loss: bpy.props.EnumProperty(name="Joint Loss", items=[("L1","L1",""),("L2","L2","")], default="L2")
    joint_w_shape: bpy.props.FloatProperty(name="w_shape", default=1.0, min=0.0)
    joint_w_eps: bpy.props.FloatProperty(name="w_eps (L3)", default=0.0, min=0.0, description="L3 = w_eps * epsilon_source^2")
    joint_w_payload: bpy.props.FloatProperty(name="w_payload", default=0.0, min=0.0)
    joint_lr_geo: bpy.props.FloatProperty(name="Joint lr_geo", default=0.01, min=1e-5, max=1.0, precision=4)
    joint_lr_eps: bpy.props.FloatProperty(name="Joint lr_eps", default=0.5, min=1e-5, max=10.0, precision=4)
    joint_eps0: bpy.props.FloatProperty(name="eps_source start", default=0.1, min=0.001, max=0.5, precision=3)
    joint_eps_target: bpy.props.FloatProperty(name="eps_target", default=0.004, min=0.0, max=1.0, precision=4)
    joint_optimize_payload: bpy.props.BoolProperty(name="Also Optimize Payload", default=False)

    payload_isosurface_threshold: bpy.props.FloatProperty(
        name="Iso Threshold",
        default=0.5,
        min=0.0,
        max=1.0,
        precision=3,
        description=(
            "Isosurface threshold on the |payload| field. "
            "0.5 sits roughly at the mesh surface for a uniformly-normalized "
            "payload; sweep to expand / contract the surface"
        ),
        update=update_payload_isosurface,
    )

    bwd_bvh_query_mode: bpy.props.EnumProperty(
        name="Bwd Queries",
        items=[
            ("GRID", "Uniform 3D Grid", "Regular 3D grid around object bounding box (uses Grid Resolution)"),
            ("SURFACE_BAND", "Surface Narrow-Band", "Area-weighted samples near the mesh surface (adaptive non-uniform BVH8)"),
            ("UNIFORM_BBOX", "Random in BBox", "Uniformly random query points inside the padded bounding box"),
            ("SPHERE_SHELL", "Spherical Shell", "Query points distributed on a padded bounding sphere around the object"),
            ("SLICE_PLANE", "2D Slice Plane", "Dense 2D query plane cutting through the object center"),
            ("CUSTOM_OBJECT", "Custom Object Verts", "Use the world-space vertices of a chosen Blender object as queries"),
        ],
        default="SURFACE_BAND",
        description="Query point distribution used when dumping the Backward (Query) BVH8",
    )
    bwd_bvh_query_count: bpy.props.IntProperty(
        name="Query Count",
        default=2048,
        min=16,
        max=200000,
        description="Number of query points for non-grid backward BVH8 distributions",
    )
    bwd_bvh_band_width: bpy.props.FloatProperty(
        name="Band Width",
        default=0.08,
        min=0.001,
        max=1.0,
        precision=3,
        description="Normal offset std-dev as a fraction of the object bounding-box diagonal (Surface Narrow-Band)",
    )
    bwd_bvh_slice_axis: bpy.props.EnumProperty(
        name="Slice Axis",
        items=[
            ("X", "X (YZ Plane)", "Slice plane normal to X axis"),
            ("Y", "Y (XZ Plane)", "Slice plane normal to Y axis"),
            ("Z", "Z (XY Plane)", "Slice plane normal to Z axis"),
        ],
        default="Y",
        description="Plane normal for the 2D Slice Plane query distribution",
    )
    bwd_bvh_query_object: bpy.props.PointerProperty(
        name="Query Object",
        type=bpy.types.Object,
        description="Blender mesh/point-cloud object whose world-space vertices serve as backward queries",
    )
    bwd_bvh_spawn_points: bpy.props.BoolProperty(
        name="Spawn Query Points",
        default=True,
        description="Also create a vertex-cloud object showing the query points inside the Backward BVH8",
    )


class VIEW3D_PT_winder_panel(bpy.types.Panel):
    bl_label = "Winding Field & Optimization"
    bl_idname = "VIEW3D_PT_winder_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Winder"

    def draw(self, context):
        layout = self.layout
        props = context.scene.winder_props
        obj = context.active_object

        layout.prop(props, "geometry_mode")
        layout.prop(props, "query_res")

        row = layout.row(align=True)
        row.prop(props, "grid_padding")
        layout.prop(props, "epsilon")

        layout.prop(props, "use_fast_engine")

        if obj and obj.type == "MESH":
            is_frozen = obj.get("winder_is_grid_frozen", False)
            btn_text = "Unfreeze Grid" if is_frozen else "Freeze Grid"
            btn_icon = "LOCKED" if is_frozen else "UNLOCKED"
            row.operator("winder.toggle_freeze_grid", text=btn_text, icon=btn_icon)

        layout.prop(props, "is_quiver_creation_active")

        layout.separator()
        layout.operator("winder.create_winding_field", icon="VOLUME_DATA")

        layout.separator()
        box = layout.box()
        box.label(text="Query Gradients ∇W", icon="ORIENTATION_NORMAL")
        box.prop(props, "query_grad_stride")
        box.prop(props, "query_grad_scale")
        box.operator("winder.create_query_gradients", icon="DRIVER")

        layout.separator()
        box = layout.box()
        box.label(text="Query Field Lines ∇W", icon="CURVE_DATA")
        box.prop(props, "streamline_count")
        box.prop(props, "streamline_seed_jitter")
        row = box.row(align=True)
        row.prop(props, "streamline_step")
        row.prop(props, "streamline_max_steps")
        box.prop(props, "streamline_max_length")
        box.prop(props, "streamline_min_grad")
        box.prop(props, "streamline_bidirectional")
        box.prop(props, "streamline_radius")
        box.operator("winder.create_query_streamlines", icon="IPO_EASE_IN_OUT")

        layout.separator()
        box = layout.box()
        box.label(text="Payload Field (D=3, RGB)", icon="COLOR")
        box.label(
            text="Uses vertex colors. Auto-generates pattern if missing.",
            icon="INFO",
        )
        box.prop(props, "payload_color_pattern")
        if props.payload_color_pattern == "checkerboard":
            box.prop(props, "payload_color_cells")
        row = box.row(align=True)
        row.operator(
            "winder.create_payload_field",
            text="Create Payload Field",
            icon="OUTLINER_DATA_VOLUME",
        )
        row.operator(
            "winder.regenerate_payload_colors",
            text="Regenerate Colors",
            icon="FILE_REFRESH",
        )
        box.operator(
            "winder.toggle_payload_colors",
            text="Show/Hide Vertex Colors on Mesh",
            icon="COLOR",
        )
        box.operator(
            "winder.create_payload_query_streamlines",
            text="Create Payload Field Lines (∇W)",
            icon="CURVE_DATA",
        )
        box.operator(
            "winder.create_payload_query_gradients",
            text="Payload Gradient RGB Volume",
            icon="ORIENTATION_NORMAL",
        )
        sub = box.box()
        sub.label(text="Payload Grad wrt Payload (D=3)", icon="ORIENTATION_NORMAL")
        sub.prop(props, "payload_grad_source")
        if props.payload_grad_source == "match_target":
            sub.prop(props, "payload_grad_loss")
            sub.prop(props, "payload_grad_target")
            if props.payload_grad_target == "constant":
                sub.prop(props, "payload_grad_target_color")
            else:
                sub.prop(props, "payload_grad_target_object")
        sub.prop(props, "payload_grad_mode")
        if props.payload_grad_mode == "signed_channel":
            sub.prop(props, "payload_grad_channel")
        row = sub.row(align=True); row.prop(props, "payload_grad_scale"); row.prop(props, "payload_grad_percentile")
        sub.prop(props, "query_grad_stride")
        sub.operator("winder.create_payload_payload_gradients", text="Payload Grad wrt Payload", icon="ORIENTATION_NORMAL")
        anim = box.box(); anim.label(text="Payload-Copy Animation (D=3)", icon="PLAY")
        anim.prop(props, "payload_anim_loss"); anim.prop(props, "payload_anim_lr"); anim.prop(props, "payload_anim_clamp01")
        row = anim.row(align=True); row.operator("winder.create_payload_animation", text="Start", icon="PLAY"); row.operator("winder.stop_payload_animation", text="Stop", icon="PAUSE")
        ga = box.box(); ga.label(text="Geometry Shape-Fitting (Mesh)", icon="PLAY")
        ga.prop(props, "geom_anim_loss"); ga.prop(props, "geom_anim_lr")
        row = ga.row(align=True); row.operator("winder.create_geometry_animation", text="Start", icon="PLAY"); row.operator("winder.stop_geometry_animation", text="Stop", icon="PAUSE")
        ea = box.box(); ea.label(text="Epsilon Optimization", icon="PLAY")
        ea.prop(props, "eps_anim_loss"); ea.prop(props, "eps_anim_lr")
        row = ea.row(align=True); row.operator("winder.create_epsilon_animation", text="Start", icon="PLAY"); row.operator("winder.stop_epsilon_animation", text="Stop", icon="PAUSE")
        ja = box.box(); ja.label(text="Joint Shape + Epsilon (L=w2*L2+w3*eps^2)", icon="PLAY")
        ja.prop(props, "joint_loss"); row=ja.row(align=True); row.prop(props,"joint_w_shape"); row.prop(props,"joint_w_eps")
        row=ja.row(align=True); row.prop(props,"joint_lr_geo"); row.prop(props,"joint_lr_eps")
        row=ja.row(align=True); row.prop(props,"joint_eps0"); row.prop(props,"joint_eps_target"); ja.prop(props,"joint_optimize_payload")
        row=ja.row(align=True); row.operator("winder.separate_triangles", text="Separate Triangles", icon="MESH_DATA")
        row=ja.row(align=True); row.operator("winder.create_joint_animation", text="Start", icon="PLAY"); row.operator("winder.stop_joint_animation", text="Stop", icon="PAUSE")
        box.label(text="Payload Isosurface", icon="SURFACE_NCURVE")
        box.prop(props, "payload_isosurface_threshold")
        box.operator(
            "winder.create_payload_isosurface",
            text="Create Payload Isosurface",
            icon="MESH_ICOSPHERE",
        )
        box.operator(
            "winder.create_payload_geometry_gradients",
            text="Payload Geometry Gradient Quivers",
            icon="ORIENTATION_NORMAL",
        )

        layout.separator()
        layout.prop(props, "loss_type")
        layout.prop(props, "learning_rate")
        layout.operator("winder.create_optimization", icon="MOD_PHYSICS")

        layout.separator()
        layout.operator("winder.create_loss_landscape", icon="GRAPH")

        layout.separator()
        layout.prop(props, "contour_count")
        layout.prop(props, "is_winding_field")
        layout.operator("winder.create_3d_contours", icon="SURFACE_NCURVE")

        layout.separator()
        box = layout.box()
        box.label(text="BVH8 Tree Debug", icon="NODETREE")
        bvh_row = box.row(align=True)
        bvh_row.operator("winder.dump_forward_bvh", text="Dump Forward", icon="FORWARD")
        bvh_row.operator("winder.dump_backward_bvh", text="Dump Backward", icon="BACK")
        box.prop(props, "bwd_bvh_query_mode")
        if props.bwd_bvh_query_mode not in {"GRID", "CUSTOM_OBJECT"}:
            box.prop(props, "bwd_bvh_query_count")
        if props.bwd_bvh_query_mode == "SURFACE_BAND":
            box.prop(props, "bwd_bvh_band_width")
        elif props.bwd_bvh_query_mode == "SLICE_PLANE":
            box.prop(props, "bwd_bvh_slice_axis")
        elif props.bwd_bvh_query_mode == "CUSTOM_OBJECT":
            box.prop(props, "bwd_bvh_query_object")
        box.prop(props, "bwd_bvh_spawn_points")


@bpy.app.handlers.persistent
def on_frame_change_optimization(scene):
    # payload-copy / geometry / epsilon gradient-descent animations, handler-driven.
    # `_IN_ANIM_STEP` prevents re-entrant recompute (e.g. props changes -> update_all_winding_fields).
    from . import operators as _ops
    if getattr(_ops, "_IN_ANIM_STEP", False):
        return
    for fn, tag in ((payload_opt_step, "payload"), (geom_opt_step, "geometry"), (eps_opt_step, "epsilon"), (joint_opt_step, "joint")):
        try:
            _ops._IN_ANIM_STEP = True
            fn(scene)
        except Exception as e:
            print(f"[Winder] {tag} animation step error: {e}")
        finally:
            _ops._IN_ANIM_STEP = False

    if not scene.get("winder_is_optimizing", False):
        return

    target = scene.get("winder_opt_target")
    source = scene.get("winder_opt_source")
    if not target or not source:
        return

    props = scene.winder_props
    lr = props.learning_rate

    mesh = source.data
    verts = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", verts.ravel())

    source.tag_update()


classes = (
    WinderProperties,
    VIEW3D_PT_winder_panel,
    WM_OT_create_winding_field,
    WM_OT_toggle_freeze_grid,
    WM_OT_create_optimization,
    WM_OT_create_loss_landscape,
    WM_OT_create_3d_contours,
    WM_OT_create_query_gradients,
    WM_OT_create_payload_field,
    WM_OT_create_payload_query_gradients,
    WM_OT_create_payload_query_streamlines,
    WM_OT_toggle_payload_colors,
    WM_OT_create_query_streamlines,
    WM_OT_dump_forward_bvh,
    WM_OT_dump_backward_bvh,
    WM_OT_regenerate_payload_colors,
    WM_OT_create_payload_isosurface,
    WM_OT_create_payload_geometry_gradients,
    WM_OT_create_payload_payload_gradients,
    WM_OT_create_payload_animation,
    WM_OT_stop_payload_animation,
    WM_OT_create_geometry_animation,
    WM_OT_stop_geometry_animation,
    WM_OT_create_epsilon_animation,
    WM_OT_stop_epsilon_animation,
    WM_OT_create_joint_animation,
    WM_OT_stop_joint_animation,
    WM_OT_separate_triangles,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.winder_props = bpy.props.PointerProperty(type=WinderProperties)
    bpy.app.handlers.frame_change_post.append(on_frame_change_optimization)
    register_handlers()


def unregister():
    unregister_handlers()
    bpy.app.handlers.frame_change_post.remove(on_frame_change_optimization)
    del bpy.types.Scene.winder_props
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
