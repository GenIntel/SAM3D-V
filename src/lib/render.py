"""
Offscreen renders of a shape from named viewpoints.

The 3d panels all draw the same way, one geometry seen from a few fixed directions, either a lit
triangle mesh, a cloud of coloured points, or dots of one colour on a flat background, or several
clouds at their own point sizes, from the viewpoints or through a real camera at its intrinsics and
pose, there with lines coloured per segment.

    from lib.render import Renderer
    renderer = Renderer()
    images = renderer.images(verts, triangles, colors, {"corner": [1, 1, 0.5]}, centre, distance)
    images = renderer.images(verts, triangles, colors, views, centre, distance,
                             ghost=(ghost_verts, ghost_triangles, [0.85, 0.85, 0.85, 0.3]))
    images = renderer.points(xyz, colors, {"corner": [1, 1, 0.5]}, centre, distance,
                             basis=frame, lines=(corners, segments))
    images = renderer.scene([(xyz, colors, 2.0), (tracks, track_colors, 6.0)], views, centre,
                            distance, lines=[(points, segments, segment_colors)])
    renderer = Renderer((width, height), supersample=2)
    image = renderer.through([(xyz, colors, 2.0), (tracks, track_colors, 4.0)], intrinsics,
                             world_to_camera, lines=[(points, segments, segment_colors)])
    images = renderer.dots(xyz, color, {"corner": [1, 1, 0.5]}, centre, distance)

The mesh and the points take an optional line set, drawn beside the shape in one colour, and all
three an optional field of view, so a render can be framed the way a real camera framed the scene.

Without a basis the viewpoints are world directions and z is up. With one, they are read in its
rows and its third row is up.
"""

import numpy as np

# pixels per view, field of view and which way is up
PIXELS, FOV, UP = 420, 45.0, [0, 0, 1]

# pixels across one drawn point, one drawn line and one marked dot
POINT_SIZE, LINE_WIDTH, DOT_SIZE = 2.0, 2.0, 8.0

# what a line set is drawn in
LINE_COLOR = [0.85, 0.15, 0.15]

# the shaders the geometries are drawn with
_LIT, _UNLIT, _LINE = "defaultLit", "defaultUnlit", "unlitLine"
_GHOST = "defaultLitTransparency"


# viewpoint name over the direction it looks from
def label(name, view):
    return "{}\n({})".format(name, ", ".join(f"{v:g}" for v in view))


# render camera distance that fits a grid of side cells, room times over
def fit_distance(room, side, fov=FOV):
    return room * (side / 2) / np.tan(np.radians(fov) / 2)


# points joined by segments
def _line_set(points, segments, colors=None):
    import open3d as o3d

    lines = o3d.geometry.LineSet(
        o3d.utility.Vector3dVector(np.asarray(points, np.float64)),
        o3d.utility.Vector2iVector(np.asarray(segments, np.int32)),
    )
    if colors is None:
        colors = np.tile(LINE_COLOR, (len(segments), 1))
    lines.colors = o3d.utility.Vector3dVector(np.asarray(colors, np.float64))
    return lines


# material of one shader
def _material(shader, point_size, color=None, line_width=LINE_WIDTH):
    from open3d.visualization import rendering

    material = rendering.MaterialRecord()
    material.shader = shader
    if color is not None:
        material.base_color = list(color)
    material.point_size = point_size
    material.line_width = line_width
    return material


class Renderer:
    """Draws one geometry from fixed viewpoints, one image each."""

    def __init__(self, size=PIXELS, point_size=POINT_SIZE, supersample=1):
        """``size`` is the side of a square image, or its width and height; ``through`` draws at
        ``supersample`` times that size and shrinks the image back."""
        self.size = size
        self.supersample = int(supersample)
        self.renderer = None
        self.materials = {shader: _material(shader, point_size) for shader in (_LIT, _UNLIT, _LINE)}

    # builds the offscreen renderer
    def _open(self):
        from open3d.visualization import rendering

        pixels = (self.size, self.size) if np.isscalar(self.size) else tuple(self.size)
        self.renderer = rendering.OffscreenRenderer(*(side * self.supersample for side in pixels))
        self.renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])

    # one image per viewpoint, keyed by the label it is drawn under
    def _shots(self, geometries, views, centre, distance, basis, fov):
        if self.renderer is None:
            self._open()
        centre = np.asarray(centre, np.float64)
        up = UP if basis is None else list(np.asarray(basis, np.float64)[2])
        self.renderer.scene.clear_geometry()
        for index, (geometry, material) in enumerate(geometries):
            self.renderer.scene.add_geometry(f"shape{index}", geometry, material)
        out = {}
        for name, view in views.items():
            direction = np.asarray(view, np.float64)
            if basis is not None:
                direction = direction @ np.asarray(basis, np.float64)
            direction /= max(np.linalg.norm(direction), 1e-9)
            eye = centre + direction * distance
            self.renderer.setup_camera(fov, list(centre), list(eye), up)
            out[label(name, view)] = np.asarray(self.renderer.render_to_image())
        return out

    # a lit triangle mesh, always framed on the centre given
    def images(
        self,
        verts,
        triangles,
        colors,
        views,
        centre,
        distance,
        basis=None,
        lines=None,
        fov=FOV,
        ghost=None,
    ):
        """``ghost`` is a transparent mesh behind the shape, as vertices, triangles and RGBA."""
        import open3d as o3d

        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(triangles)
        )
        mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
        mesh.compute_vertex_normals()
        geometries = [(mesh, self.materials[_LIT])]
        if ghost is not None:
            ghost_verts, ghost_triangles, color = ghost
            shell = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(ghost_verts), o3d.utility.Vector3iVector(ghost_triangles)
            )
            shell.paint_uniform_color(color[:3])
            shell.compute_vertex_normals()
            geometries.append((shell, _material(_GHOST, self.materials[_LIT].point_size, color)))
        if lines is not None:
            geometries.append((_line_set(*lines), self.materials[_LINE]))
        return self._shots(geometries, views, centre, distance, basis, fov)

    # dots on flat background
    def dots(self, xyz, color, views, centre, distance, basis=None, fov=FOV):
        import open3d as o3d

        xyz = np.asarray(xyz, np.float64)
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
        cloud.colors = o3d.utility.Vector3dVector(np.tile(color, (len(xyz), 1)))
        if self.renderer is None:
            self._open()
        self.renderer.scene.view.set_post_processing(False)
        material = _material(_UNLIT, DOT_SIZE)
        images = self._shots([(cloud, material)], views, centre, distance, basis, fov)
        self.renderer.scene.view.set_post_processing(True)
        return images

    # coloured points, one per row of xyz, with an optional line set beside them
    def points(self, xyz, colors, views, centre, distance, basis=None, lines=None, fov=FOV):
        import open3d as o3d

        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(xyz, np.float64)))
        cloud.colors = o3d.utility.Vector3dVector(np.asarray(colors, np.float64))
        geometries = [(cloud, self.materials[_UNLIT])]
        if lines is not None:
            geometries.append((_line_set(*lines), self.materials[_LINE]))
        return self._shots(geometries, views, centre, distance, basis, fov)

    # clouds and lines as geometries
    def _clouds(self, clouds, lines, line_width):
        import open3d as o3d

        geometries = []
        for xyz, colors, size in clouds:
            if not len(xyz):
                continue
            cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(xyz, np.float64)))
            cloud.colors = o3d.utility.Vector3dVector(np.asarray(colors, np.float64))
            geometries.append((cloud, _material(_UNLIT, size)))
        for line_set in lines:
            if len(line_set[1]):
                material = _material(_LINE, self.materials[_LINE].point_size, line_width=line_width)
                geometries.append((_line_set(*line_set), material))
        return geometries

    # clouds and lines from viewpoints
    def scene(self, clouds, views, centre, distance, basis=None, lines=(), fov=FOV):
        """``clouds`` are ``(xyz, colors, point_size)``, ``lines`` are ``(points, segments,
        colors)`` with one colour per segment."""
        if self.renderer is None:
            self._open()
        self.renderer.scene.view.set_post_processing(False)
        geometries = self._clouds(clouds, lines, LINE_WIDTH)
        images = self._shots(geometries, views, centre, distance, basis, fov)
        self.renderer.scene.view.set_post_processing(True)
        return images

    # clouds and lines through a camera
    def through(self, clouds, intrinsics, world_to_camera, lines=(), line_width=LINE_WIDTH):
        """``clouds`` are ``(xyz, colors, point_size)``, ``lines`` are ``(points, segments,
        colors)`` with one colour per segment, the camera is OpenCV's, x right and y down."""
        import cv2

        if self.renderer is None:
            self._open()
        self.renderer.scene.clear_geometry()
        for index, (geometry, material) in enumerate(self._clouds(clouds, lines, line_width)):
            self.renderer.scene.add_geometry(f"part{index}", geometry, material)
        width, height = self.size
        scaled = np.asarray(intrinsics, np.float64).copy()
        scaled[:2] *= self.supersample
        self.renderer.setup_camera(
            scaled,
            np.asarray(world_to_camera, np.float64),
            width * self.supersample,
            height * self.supersample,
        )
        self.renderer.scene.view.set_post_processing(False)
        image = np.asarray(self.renderer.render_to_image())
        self.renderer.scene.view.set_post_processing(True)
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
