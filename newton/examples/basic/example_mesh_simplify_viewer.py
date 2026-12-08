# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Mesh Simplify Viewer

Interactive playground for the distance-bounded mesh simplification
(``newton.utils.remesh_mesh(method="simplify")``): load a mesh file, choose
``max_distance`` and the bound mode, and compare the original with the
simplified result side by side or overlaid. The measured two-sided distance
(sampled) is shown relative to ``max_distance``.

Success criteria:
- A bumpy torus appears next to its simplified version; the panel shows triangle counts, runtime,
  and a measured distance of at most 1.0 x max_distance.
- Load Mesh... opens a file dialog; the loaded mesh replaces the torus.
- Changing the tolerance or bound and pressing Simplify updates the right-hand mesh.

Runs:
- `python -m newton.examples mesh_simplify_viewer`
- `python -m newton.examples mesh_simplify_viewer --mesh path/to/mesh.stl --max-distance 0.2`
"""

import os
import time

import numpy as np
import warp as wp

import newton
import newton.examples
from newton._src.geometry.mesh_simplify import remesh_simplify
from newton._src.geometry.mesh_simplify.predicates import dist_sq_point_tri

BOUNDS = ["none", "outer", "inner"]


@wp.kernel
def _dist_kernel(
    mesh: wp.uint64,
    v: wp.array[wp.vec3d],
    f: wp.array[wp.vec3i],
    pts: wp.array[wp.vec3d],
    out: wp.array[wp.float64],
):
    # exact distance from each point to the mesh: BVH candidate, then all faces within its distance
    i = wp.tid()
    p = pts[i]
    o = f[wp.mesh_query_point_no_sign(mesh, wp.vec3(p), 1.0e10).face]
    best = dist_sq_point_tri(p, v[o[0]], v[o[1]], v[o[2]])
    r = wp.vec3d(1.0, 1.0, 1.0) * (wp.sqrt(best) * wp.float64(1.001) + wp.float64(1.0e-12))
    q = wp.mesh_query_aabb(mesh, wp.vec3(p - r), wp.vec3(p + r))
    t = int(0)
    while wp.mesh_query_aabb_next(q, t):
        o = f[t]
        best = wp.min(best, dist_sq_point_tri(p, v[o[0]], v[o[1]], v[o[2]]))
    out[i] = wp.sqrt(best)


def _samples(v, f, n, seed=0):
    rng = np.random.default_rng(seed)
    t = v[f]
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    k = rng.choice(len(f), n, p=area / area.sum())
    w = rng.dirichlet(np.ones(3), n)
    return np.vstack([np.einsum("kc,kcd->kd", w, t[k]), v])


def _max_distance(src_v, src_f, dst_v, dst_f, n=50000):
    """Largest distance from samples of the source surface (and its vertices) to the target mesh."""
    with wp.ScopedDevice("cpu"):
        mesh = wp.Mesh(wp.array(dst_v.astype(np.float32), dtype=wp.vec3), wp.array(dst_f.ravel(), dtype=wp.int32))
        pts = _samples(src_v, src_f, n)
        out = wp.zeros(len(pts), dtype=wp.float64)
        wp.launch(
            _dist_kernel,
            len(pts),
            inputs=[
                mesh.id,
                wp.array(dst_v, dtype=wp.vec3d),
                wp.array(dst_f, dtype=wp.vec3i),
                wp.array(pts, dtype=wp.vec3d),
                out,
            ],
        )
        return float(out.numpy().max())


def _bumpy_torus(nu=160, nv=48):
    u, w = np.meshgrid(np.linspace(0, 2 * np.pi, nu, endpoint=False), np.linspace(0, 2 * np.pi, nv, endpoint=False))
    r = 0.3 + 0.04 * np.cos(8 * u) * np.cos(5 * w)
    pos = np.stack([(1.0 + r * np.cos(w)) * np.cos(u), (1.0 + r * np.cos(w)) * np.sin(u), r * np.sin(w)], -1)
    i, j = np.meshgrid(np.arange(nu), np.arange(nv))
    a, b = j * nu + i, j * nu + (i + 1) % nu
    c, d = ((j + 1) % nv) * nu + (i + 1) % nu, ((j + 1) % nv) * nu + i
    faces = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    return pos.reshape(-1, 3), faces


def _load(path):
    import trimesh  # noqa: PLC0415

    m = trimesh.load(path, force="mesh", process=False)
    return np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64)


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.args = args
        self.sim_time = 0.0
        self.rel_distance = args.max_distance  # percent of the bounding box diagonal
        self.bound = 0
        self.side_by_side = True
        self.show_original = True
        self.show_simplified = True
        self.wireframe = True
        self.status = ""
        self.pending = None  # "load:<path>" or "simplify", run on the next frame behind the splash
        self.result = None
        self.dirty = True

        if args.mesh:
            self.name = os.path.basename(args.mesh)
            self.v0, self.f0 = _load(args.mesh)
        else:
            self.name = "bumpy torus"
            self.v0, self.f0 = _bumpy_torus()
        self._center()
        self._simplify()

        if hasattr(viewer, "register_ui_callback"):
            viewer.register_ui_callback(self._ui, "free")

    # model

    def _center(self):
        lo, hi = self.v0.min(0), self.v0.max(0)
        self.v0 = self.v0 - 0.5 * (lo + hi)
        self.extent = hi - lo
        self.diag = float(np.linalg.norm(self.extent))
        if hasattr(self.viewer, "set_camera"):
            self.viewer.set_camera(wp.vec3(0.0, -2.2 * self.diag, 0.6 * self.diag), pitch=-15.0, yaw=90.0)

    def _simplify(self):
        eps = self.rel_distance * 0.01 * self.diag
        t = time.perf_counter()
        v, f = remesh_simplify(self.v0, self.f0, eps, bound=BOUNDS[self.bound])
        dt = time.perf_counter() - t
        v = v.astype(np.float64)
        d01 = _max_distance(self.v0, self.f0, v, f)
        d10 = _max_distance(v, f, self.v0, self.f0)
        self.result = {"v": v, "f": f, "eps": eps, "time": dt, "d": max(d01, d10) / eps}
        self.dirty = True

    # rendering

    def _log(self, name, v, f, offset, color, hidden):
        device = self.viewer.device
        t = (v + offset)[f]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-30)
        self.viewer.log_mesh(
            name,
            wp.array(t.reshape(-1, 3).astype(np.float32), dtype=wp.vec3, device=device),
            wp.array(np.arange(3 * len(f), dtype=np.int32), dtype=wp.int32, device=device),
            normals=wp.array(np.repeat(n, 3, axis=0).astype(np.float32), dtype=wp.vec3, device=device),
            color=color,
            hidden=hidden,
            backface_culling=False,
        )
        e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
        p = (v + offset).astype(np.float32)
        self.viewer.log_lines(
            name + "_wire",
            wp.array(p[e[:, 0]], dtype=wp.vec3, device=device),
            wp.array(p[e[:, 1]], dtype=wp.vec3, device=device),
            (0.05, 0.05, 0.05),
            hidden=hidden or not self.wireframe,
        )

    def _log_all(self):
        shift = np.array([0.6 * self.extent[0] + 0.1 * self.diag, 0.0, 0.0]) if self.side_by_side else np.zeros(3)
        self._log("original", self.v0, self.f0, -shift, (0.85, 0.55, 0.3), not self.show_original)
        r = self.result
        self._log("simplified", r["v"], r["f"], shift, (0.3, 0.6, 0.9), not self.show_simplified)
        self.dirty = False

    # UI

    def _ui(self, imgui):
        ui = self.viewer.ui
        path = ui.consume_file_dialog_result()
        if path:
            self.pending = "load:" + path
        imgui.set_next_window_size(imgui.ImVec2(380, 0))
        if imgui.begin("Mesh Simplification"):
            imgui.text(f"Mesh: {self.name}")
            if imgui.button("Load Mesh..."):
                ui.open_load_file_dialog(title="Select Mesh File")
            imgui.separator()
            _, self.rel_distance = imgui.input_float("max distance [% diag]", self.rel_distance, 0.01, 0.1, "%.4f")
            self.rel_distance = max(self.rel_distance, 1.0e-6)
            imgui.text(f"  = {self.rel_distance * 0.01 * self.diag:.6g} (mesh units), diag {self.diag:.6g}")
            _, self.bound = imgui.combo("bound", self.bound, BOUNDS)
            if imgui.button("Simplify"):
                self.pending = "simplify"
            imgui.separator()
            r = self.result
            imgui.text(f"original:   {len(self.f0):8d} triangles")
            imgui.text(f"simplified: {len(r['f']):8d} triangles ({100.0 * len(r['f']) / len(self.f0):.1f}%)")
            imgui.text(f"time {r['time']:.2f} s, measured distance {r['d']:.4f} x max distance")
            if self.status:
                imgui.text_colored(imgui.ImVec4(1.0, 0.4, 0.4, 1.0), self.status)
            imgui.separator()
            changed = False
            for label, attr in (
                ("side by side", "side_by_side"),
                ("show original", "show_original"),
                ("show simplified", "show_simplified"),
                ("wireframe", "wireframe"),
            ):
                c, val = imgui.checkbox(label, getattr(self, attr))
                if c:
                    setattr(self, attr, val)
                    changed = True
            self.dirty |= changed
        imgui.end()

    def _run_pending(self):
        job, self.pending = self.pending, None
        self.status = ""
        try:
            if job.startswith("load:"):
                path = job[5:]
                self.v0, self.f0 = _load(path)
                self.name = os.path.basename(path)
                self._center()
            self._simplify()
        except Exception as e:
            self.status = f"{type(e).__name__}: {e}"
        if hasattr(self.viewer, "hide_loading_splash"):
            self.viewer.hide_loading_splash()

    # example interface

    def step(self):
        if self.pending is not None:
            if getattr(self, "_splash_shown", False):
                self._splash_shown = False
                self._run_pending()
            elif hasattr(self.viewer, "show_loading_splash"):
                # show the splash for one frame, then block on the work
                self.viewer.show_loading_splash("loading..." if self.pending.startswith("load:") else "simplifying...")
                self._splash_shown = True
            else:
                self._run_pending()

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        if self.dirty:
            self._log_all()
        self.viewer.end_frame()

    def test_final(self):
        assert self.result["d"] <= 1.0001, f"measured distance {self.result['d']:.4f} x max_distance"
        assert len(self.result["f"]) < len(self.f0)

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument("--mesh", type=str, default=None, help="Mesh file to load (any format trimesh reads).")
        parser.add_argument(
            "--max-distance", type=float, default=0.5, help="Tolerance in percent of the bounding box diagonal."
        )
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
