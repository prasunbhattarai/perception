"""ROS 2 node: runs the Perception SDK (DeformableTracker) on a live RGB-D stream and publishes the object state.

UNTESTED against a live ROS graph (ROS 2 is not installable in the development environment). Written for ROS 2 Jazzy
(rclpy, message_filters, tf2_ros); the APIs used are unchanged in Humble and Kilted/Lyrical. The pure conversions it
relies on (perception/ros2/convert.py) are unit-tested in tests/test_export.py.

Run (after sourcing ROS 2 and installing this repository into the same Python):
    python -m perception.ros2.perception_node --ros-args \
        -p template_obj:=/path/template.obj -p table_frame:=table -p camera_frame:=camera_color_optical_frame \
        -p gripper_frames:="['left_tcp','right_tcp']" -p gripper_state_topics:="['/left/closed','/right/closed']"
or the launch example perception/ros2/launch/perception.launch.py.

Subscribes (synchronised with message_filters.ApproximateTimeSynchronizer):
    ~color      sensor_msgs/Image        rgb8 / bgr8 (rectified)
    ~depth      sensor_msgs/Image        16UC1 millimetres or 32FC1 metres, REGISTERED to the colour image
    ~camera_info sensor_msgs/CameraInfo  of the colour image (k used; distortion must be zero / rectified)
    gripper state topics: std_msgs/Bool (True = closed) or sensor_msgs/JointState (closed when the named joint's
    position is below / above a threshold), one per gripper
TF: table_frame -> camera_frame (the camera's OPTICAL frame: x right, y down, z forward), or a calib JSON
    (parameter calib_json, {"W2C": 4x4}); gripper positions = origin of each gripper_frames entry in table_frame.
Publishes:
    ~state      sensor_msgs/PointCloud2  fields x y z sigma_m cxx cxy cxz cyy cyz czz ambiguity (FLOAT32), vertex_id
                                         (UINT32), flag (UINT8: 0 observed 1 predicted 2 never_seen 3 not_estimated);
                                         frame table_frame; NaN xyz = not estimated (is_dense false)
    ~markers    visualization_msgs/MarkerArray  deformed template mesh (TRIANGLE_LIST) + 95% ellipsoids (SPHERE)
    ~status     std_msgs/String          JSON: counts, hidden share, hidden 1-sd (cm), honesty, alerts, grippers
The template (template_obj, metres, table frame) must be placed where the object lies at the first processed frame.
"""
import json, sys, time
import numpy as np

from . import convert as cv

try:
    import rclpy
    import rclpy.time
    import rclpy.duration
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField, JointState
    from std_msgs.msg import String, Bool, Header
    from visualization_msgs.msg import Marker, MarkerArray
    from geometry_msgs.msg import Point
    import message_filters
    import tf2_ros
    HAVE_ROS = True
except ImportError:                                                       # package must import without ROS
    HAVE_ROS = False
    Node = object


def _require_ros():
    if not HAVE_ROS:
        raise ImportError("perception_node needs ROS 2 (rclpy, message_filters, tf2_ros, sensor_msgs, "
                          "visualization_msgs): source /opt/ros/jazzy/setup.bash")


class PerceptionNode(Node):
    def __init__(self):
        _require_ros()
        super().__init__("perception")
        p = self.declare_parameter
        p("template_obj", ""); p("preset", "tshirt"); p("n_particles", 225); p("whole_object", False)
        p("hidden_model", ""); p("table_frame", "table"); p("camera_frame", "camera_color_optical_frame")
        p("calib_json", ""); p("gripper_frames", [""]); p("gripper_state_topics", [""])
        p("gripper_state_type", "bool"); p("joint_name", ""); p("closed_threshold", 0.01); p("closed_below", True)
        p("sync_slop", 0.03); p("depth_scale_16u", 0.001); p("publish_markers", True)
        g = lambda n: self.get_parameter(n).value                         # noqa: E731
        from perception.testbench.recording import read_obj
        if not g("template_obj"):
            raise ValueError("parameter template_obj (path to the object's template .obj, table frame) is required")
        self.V, self.F = read_obj(g("template_obj"))
        self.table, self.cam = g("table_frame"), g("camera_frame")
        self.grip_frames = [f for f in g("gripper_frames") if f]
        self.grip_closed = [False] * len(self.grip_frames)
        self.W2C = None
        if g("calib_json"):
            self.W2C, _ = cv.load_calib_json(g("calib_json"))
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        for h, topic in enumerate(t for t in g("gripper_state_topics") if t):
            if g("gripper_state_type") == "bool":
                self.create_subscription(Bool, topic, lambda m, h=h: self._set_closed(h, bool(m.data)), 10)
            else:
                self.create_subscription(JointState, topic, lambda m, h=h: self._joint(h, m), 10)
        subs = [message_filters.Subscriber(self, Image, "~/color", qos_profile=qos_profile_sensor_data),
                message_filters.Subscriber(self, Image, "~/depth", qos_profile=qos_profile_sensor_data),
                message_filters.Subscriber(self, CameraInfo, "~/camera_info", qos_profile=qos_profile_sensor_data)]
        self.sync = message_filters.ApproximateTimeSynchronizer(subs, queue_size=2, slop=float(g("sync_slop")))
        self.sync.registerCallback(self._on_frame)
        self.pub_state = self.create_publisher(PointCloud2, "~/state", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "~/markers", 10)
        self.pub_status = self.create_publisher(String, "~/status", 10)
        self.tr = None; self.deformer = None; self.k = -1; self.busy = False
        self.get_logger().info(f"perception node ready: template {len(self.V)} vertices, preset {g('preset')}")

    # --------------------------------------------------------------------------------------------- inputs
    def _set_closed(self, h, closed):
        if h < len(self.grip_closed):
            self.grip_closed[h] = closed

    def _joint(self, h, m):
        name = self.get_parameter("joint_name").value
        if name in m.name:
            pos = m.position[list(m.name).index(name)]
            thr = self.get_parameter("closed_threshold").value
            self._set_closed(h, pos < thr if self.get_parameter("closed_below").value else pos > thr)

    def _lookup(self, target, source, stamp):
        try:
            t = self.tf_buffer.lookup_transform(target, source, stamp, timeout=rclpy.duration.Duration(seconds=0.05))
        except Exception:                                                 # noqa: BLE001 - fall back to the latest
            t = self.tf_buffer.lookup_transform(target, source, rclpy.time.Time())
        tr, q = t.transform.translation, t.transform.rotation
        return cv.transform_to_matrix([tr.x, tr.y, tr.z], [q.x, q.y, q.z, q.w])

    def _grippers(self, stamp):
        G = []
        for h, f in enumerate(self.grip_frames):
            try:
                pos = self._lookup(self.table, f, stamp)[:3, 3]
            except Exception:                                             # noqa: BLE001 - TF not available yet
                pos = None
            G.append((pos, self.grip_closed[h]))
        return G

    # --------------------------------------------------------------------------------------------- main loop
    def _on_frame(self, color, depth, info):
        if self.busy:                                                     # never queue: drop frames while working
            return
        self.busy = True
        try:
            self._process(color, depth, info)
        except Exception as e:                                            # noqa: BLE001 - keep the node alive
            self.get_logger().error(f"frame failed: {e!r}")
        finally:
            self.busy = False

    def _process(self, color, depth, info):
        g = lambda n: self.get_parameter(n).value                         # noqa: E731
        stamp = rclpy.time.Time.from_msg(color.header.stamp)
        rgb = cv.image_to_numpy(color.encoding, color.height, color.width, color.step, color.data)
        d = cv.image_to_numpy(depth.encoding, depth.height, depth.width, depth.step, depth.data,
                              depth_scale_16u=float(g("depth_scale_16u")))
        if self.tr is None:
            from perception.sdk import DeformableTracker
            W2C = self.W2C if self.W2C is not None else self._lookup(self.cam, self.table, stamp)  # table -> camera
            kw = {}
            if g("hidden_model"):
                kw["hidden_model"] = g("hidden_model")
            self.tr = DeformableTracker(self.V, self.F, cv.camera_info_K(info.k), W2C, preset=g("preset"),
                                        n_particles=int(g("n_particles")), whole_object=bool(g("whole_object")),
                                        session="ros2", capacity=10 ** 6, **kw)
            self.deformer = cv.MeshDeformer(self.V, self.tr.pidx)
        grippers = self._grippers(stamp)
        t0 = time.perf_counter()
        out = self.tr.step(rgb, d, grippers)
        ms = (time.perf_counter() - t0) * 1000
        header = Header(stamp=color.header.stamp, frame_id=self.table)
        pc = cv.to_pointcloud2_fields_and_bytes(out, self.tr.pidx)
        msg = PointCloud2(header=header, height=pc["height"], width=pc["width"], is_bigendian=pc["is_bigendian"],
                          point_step=pc["point_step"], row_step=pc["row_step"], is_dense=pc["is_dense"],
                          fields=[PointField(name=f["name"], offset=f["offset"], datatype=f["datatype"],
                                             count=f["count"]) for f in pc["fields"]])
        msg.data = pc["data"]
        self.pub_state.publish(msg)
        if g("publish_markers"):
            self.pub_markers.publish(self._markers(out, header))
        st = json.loads(cv.status_json(out, honesty=self.tr.honesty_report(), grippers=grippers))
        st["ms"] = round(ms, 1)
        self.pub_status.publish(String(data=json.dumps(st)))

    def _markers(self, out, header):
        arr = MarkerArray()
        for d in cv.marker_dicts(out, self.V, self.F, frame_id=self.table, deformer=self.deformer):
            m = Marker(header=header, ns=d["ns"], id=d["id"], type=d["type"], action=d["action"])
            if d["action"] != cv.DELETEALL:
                pp, qq = d["pose"]["position"], d["pose"]["orientation"]
                m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(x) for x in pp)
                m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = \
                    (float(x) for x in qq)
                m.scale.x, m.scale.y, m.scale.z = (float(x) for x in d["scale"])
                m.color.r, m.color.g, m.color.b, m.color.a = (d["color"][c] for c in "rgba")
                m.points = [Point(x=float(a), y=float(b), z=float(c)) for a, b, c in d["points"]]
            arr.markers.append(m)
        return arr


def main(args=None):
    _require_ros()
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main(sys.argv)
