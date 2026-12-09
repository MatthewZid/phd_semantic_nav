import rclpy
from rclpy.node import Node
import tf2_ros
import numpy as np
import threading
import queue
import traceback
from std_msgs.msg import Float32MultiArray
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.logging import LoggingSeverity
import torch
import cv2
from PIL import Image
import os
import sys
from ament_index_python.packages import get_package_share_directory
from phd_msgs.msg import OdasOut
# import soundfile as sf
from phd_msgs.msg import WorldObject, WorldObjectArray, VisualObservation, VisualObservationArray

# audioclip_path = os.path.join(get_package_share_directory('phd_semantic_nav'), 'AudioCLIP') # for production
# audioclip_path = '/home/matthew/dev/ros_ws/src/phd_semantic_nav/AudioCLIP'
audioclip_path = '/ros2_ws/src/phd_semantic_nav/AudioCLIP'
if audioclip_path not in sys.path:
    sys.path.append(audioclip_path)

from model import AudioCLIP
from utils.transforms import ToTensor1D

from sklearn.cluster import HDBSCAN
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity
import librosa
import glob
from collections import defaultdict, deque
from visualization_msgs.msg import Marker, MarkerArray
from itertools import combinations
from scipy.optimize import linear_sum_assignment
from geometry_msgs.msg import Point

from torchvision.transforms import (
    Compose,
    Resize,
    CenterCrop,
    ToTensor,
    Normalize,
    InterpolationMode,
)

torch.set_grad_enabled(False)
# torch.set_num_threads(2)  # Give PyTorch 2 dedicated cores for efficient matrix batching
# torch.set_num_interop_threads(1)

class AudioCLIPSub(Node):
    def __init__(self):
        super().__init__('audioclip')

        audio_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=100
        )

        world_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        observation_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.batch_size = 1
        self.audioclip_q = queue.Queue(maxsize=100)
        # When inference is slower than the clips arrive, process only the
        # newest waiting clip of every separation channel and skip the
        # older ones. Set to False to process every clip.
        self.drop_stale_clips = True
        # Messages taken from the queue that still wait to be processed.
        # Only the inference thread touches this.
        self.pending_messages = deque()

        self.aclp = AudioCLIP(pretrained=f'{audioclip_path}/assets/AudioCLIP-Full-Training.pt')
        self.aclp.eval()
        self.audio_transforms = ToTensor1D()

        # Crops are padded to a square before this transform (see
        # decode_crop_tensor), so CenterCrop does not cut anything off.
        self.image_transforms = Compose([
            Resize(224, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(224),
            lambda image: image.convert("RGB"),
            ToTensor(),
            Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711),
            ),
        ])

        # self.tf_buffer = tf2_ros.Buffer()
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=60.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)

        # self.position_clustering = HDBSCAN(min_cluster_size=2, metric='euclidean')
        # self.semantic_clustering = HDBSCAN(min_cluster_size=2, metric='cosine')

        self.semantic_clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=0.1,
            metric='cosine',
            linkage='average' # or 'complete'
        )

        self.position_clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=1.0,    # in meters, i should tune with real scenario examples
            metric='euclidean',
            linkage='ward'
        )

        # self.LABELS = [
        #     'sound of human speech and talking',
        #     'sound of footsteps on the floor',
        #     'sound of a door opening or closing',
        #     # 'sound of a person walking',
        #     # 'sound of a person screaming in fear',
        #     # 'sound of a person shouting loudly',
        #     'sound of a car engine running',
        #     'sound of an animal like a dog or cat',
        #     'sound of an alarm or siren beeping',
        #     'sound of a crowd of people',
        #     'sound of silence or background noise'
        # ]
        self.LABELS = [
            'human talking',
            # 'footsteps',
            # 'door open or close',
            # 'car',
            # 'cat',
            'alarm clock'
        ]

        # 3DSG
        self.visual_graph_nodes = {}  # 3DSG-like structure
        self.visual_graph_edges = {}
        self.visual_area_nodes = {}
        self.visual_area_edges = {}
        self.object_to_area = {}
        self.next_area_id = 0

        # Audio graph
        self.audio_graph_nodes = {}
        self.audio_node_id = 0
        self.audio_obs_id = 0

        # Audio-visual node association edges
        self.audio_visual_edges = {}

        self.sst_cone_half_angle_deg = 15.0
        # Display only: how far the search cones are drawn in RViz (the
        # cones themselves have no end) and their opacity. The cones of a
        # clip are drawn as one non-overlapping shape, so this is the
        # opacity that is seen.
        self.search_cone_visualization_length_m = 5.0
        self.search_cone_visualization_alpha = 0.25
        self.visualize_cones_flag = True
        # Moving objects may only be extrapolated briefly.
        self.moving_visual_state_maximum_age_s = 5.0
        self.moving_visual_extrapolation_limit_s = 1.0

        # A stationary object can retain its last map position much longer.
        self.stationary_visual_state_maximum_age_s = 30.0

        # Used only to decide whether a visual object is currently stationary.
        self.stationary_speed_threshold_mps = 0.10
        self.stationary_velocity_window = 5
        self.visual_state_future_tolerance_s = 0.1
        # Maximum time between two visual states that may be
        # interpolated.
        self.visual_interpolation_maximum_gap_s = 3.0

        # Additional uncertainty introduced while predicting a moving
        # visual object from an older state.
        self.visual_extrapolation_uncertainty_rate = 0.15
        self.maximum_sst_samples_per_clip = 40

        self.minimum_geometry_test_count = 3
        self.minimum_geometry_match_ratio = 0.3

        # self.maximum_crop_time_difference_s = 1.0
        # self.maximum_crop_time_difference_s = 2.0

        # Additional allowance for camera processing, sparse detections,
        # and message delivery latency. Half the audio-clip duration is
        # added dynamically during crop selection.
        self.visual_crop_latency_allowance_s = 2.0

        # Initial semantic verification parameters (must be tweaked accordingly)
        # Semantic verification compares the visual crop of a candidate with
        # the audio clip itself (AudioCLIP audio-image head).
        #
        # The raw audio-image cosine is not comparable between crops: on real
        # clips a couch crop scored as high as the speaking person, because
        # some crops are simply closer to every audio embedding. The cosine
        # is therefore centred per crop: the mean cosine between that crop
        # and a set of meaningless reference sounds (noise, tones) is
        # subtracted. What remains is how much better the crop matches THIS
        # sound than it matches sound in general.
        #
        # A candidate is eligible when its centred similarity reaches the
        # value below (0.0: better than the meaningless sounds).
        self.minimum_centered_audio_image_similarity = 0.0

        # One 3-second clip against one crop is a noisy measurement: for the
        # true source the centred similarity was measured at about +0.01 to
        # +0.02 on average with a clip-to-clip spread of about 0.02. The
        # decision therefore uses the mean over the recent clips of the same
        # (audio node, visual object) pair.
        self.semantic_evidence_max_clips = 8
        self.semantic_evidence_window_s = 30.0
        self.reference_audio_duration_s = 3.0
        self.reference_audio_features = None

        # The top candidate must beat the runner-up by this fraction of its
        # own joint geometric-semantic score.
        self.minimum_association_score_relative_margin = 0.1

        self.minimum_edge_support_count = 2
        self.minimum_edge_support_ratio = 0.6
        # Replacing an established edge requires stronger evidence
        # than creating the initial edge.
        self.minimum_switch_support_count = 3
        self.minimum_switch_support_ratio = 0.75
        self.odas_source_id_priority_timeout_s = 6.0

        # AudioCLIP's audio head (ESResNeXt) was trained on 44.1 kHz audio
        # expressed in the int16 amplitude range: its first step rescales
        # [-32768, 32767] to [-1, 1]. Clips are resampled and rescaled to
        # that convention before inference.
        self.audioclip_sample_rate = 44100
        self.audioclip_int16_scaling = True

        # A separated ODAS channel without a source is (near) silent. Such a
        # clip must not be classified: the softmax always picks some label.
        # Expressed relative to full scale (1e-4 is -80 dBFS).
        self.minimum_clip_rms = 1e-4

        # A clip whose best label has a raw audio-text cosine similarity
        # below this value is labelled as unknown instead of being forced
        # into one of self.LABELS. Tune it with the logged raw similarities.
        self.minimum_audio_text_similarity = 0.0
        self.unknown_label = 'unknown'

        # Audio observation -> audio node matching
        self.audio_node_match_cost_threshold = 0.3
        # Weight of the stored node embedding when a new clip is merged.
        self.audio_node_embedding_smoothing = 0.6
        # Forgetting factor of the accumulated label evidence of a node.
        self.audio_label_score_decay = 0.8

        self.maximum_consecutive_visual_misses = 3

        # Source separation is not perfect: a loud source leaks into the
        # separated channels of the other sources, and a leaked alarm can
        # outweigh quiet speech in the label of that channel. Before a clip
        # is labelled, the part of its embedding that is explained by a
        # concurrent source is removed, when that source expresses the top
        # label of the clip more strongly (by the ratio below) than the clip
        # itself does. The label then describes what is left.
        self.leakage_dominance_ratio = 1.25
        # Another node counts as concurrent when it was heard up to this
        # long before the clip started.
        self.leakage_concurrency_tolerance_s = 3.0
        # If less than this share of the embedding is left, the clip has no
        # content of its own to label and keeps its original label.
        self.minimum_leakage_residual_norm = 0.3

        # Visual crops are kept by age, not by count, so that a crop from
        # inside a 3-second clip still exists when the clip is processed.
        self.visual_crop_cache_duration_s = 15.0
        self.visual_crop_cache_min_interval_s = 0.1

        self.obs_cache = defaultdict(deque) # cache memory for recent visual observation messages
        self.wo_lock = threading.Lock()
        self.obs_lock = threading.Lock()

        text = [[label] for label in self.LABELS]
        with torch.no_grad():
            ((_, _, self.text_features), _), _ = self.aclp(text=text)
        self.text_features = self.text_features / torch.linalg.norm(self.text_features, dim=-1, keepdim=True)
        self.scale_audio_text = torch.clamp(self.aclp.logit_scale_at.exp(), min=1.0, max=100.0)
        self.reference_audio_features = self.build_reference_audio_features()
        self.text_features_np = self.text_features.detach().cpu().numpy().astype(np.float64)
        self.scale_audio_text_value = float(self.scale_audio_text)

        # test audio
        # self.test_audio = list()
        # for path_to_audio in glob.glob('/ros2_ws/src/phd_semantic_nav/AudioCLIP/demo/audio/*.wav'):
        #     track, _ = librosa.load(path_to_audio, sr=44100, dtype=np.float32)
        #     self.test_audio.append(track)
        
        # self.test_audio = torch.stack([self.audio_transforms(track.reshape(1, -1)) for track in self.test_audio])
        # ((self.test_audio_features, _, _), _), _ = self.aclp(audio=self.test_audio)
        # self.test_audio_features = self.test_audio_features / torch.linalg.norm(self.test_audio_features, dim=-1, keepdim=True)
        # test audio end

        self.sss_pub = self.create_publisher(MarkerArray, '/audio_graph/audioclip_cls', audio_qos)
        self.audio_graph_viz_pub = self.create_publisher(MarkerArray, "/audio_graph/node_markers", 10)

        self.sss_sub = self.create_subscription(OdasOut, '/audioclip_sss', self.sss_callback, audio_qos)
        self.sss_sub  # prevent unused variable warning

        self.world_objects_sub = self.create_subscription(WorldObjectArray, '/world_objects', self.wo_callback, world_qos)
        self.world_objects_sub  # prevent unused variable warning

        self.obs_sub = self.create_subscription(VisualObservationArray, '/object_observations', self.vo_callback, observation_qos)
        self.obs_sub  # prevent unused variable warning

        self.visual_graph_edge_viz_pub = self.create_publisher(Marker, '/camera_pipeline/edge_markers', 10)

        self.thread = threading.Thread(target=self.inference_thread, daemon=True)
        self.thread.start()

    def wo_callback(self, msg):
        timestamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        with self.wo_lock:
            for world_object in msg.objects:
                object_id = int(world_object.world_object_id)
                if object_id not in self.visual_graph_nodes.keys():
                    self.visual_graph_nodes[object_id] = {
                        'world_object_id': object_id,
                        'first_seen': world_object.first_seen,
                        'state_history': deque(maxlen=100)
                    }

                self.visual_graph_nodes[object_id]['timestamp_ns'] = timestamp_ns
                self.visual_graph_nodes[object_id]['label'] = str(world_object.label)
                self.visual_graph_nodes[object_id]['label_confidence'] = world_object.label_confidence
                self.visual_graph_nodes[object_id]['position_map'] = np.array([world_object.position.x, world_object.position.y, world_object.position.z])
                self.visual_graph_nodes[object_id]['velocity_map'] = np.array([world_object.velocity.x, world_object.velocity.y, world_object.velocity.z])
                self.visual_graph_nodes[object_id]['radius_m'] = world_object.radius_m
                self.visual_graph_nodes[object_id]['position_uncertainty_m'] = world_object.position_uncertainty_m
                self.visual_graph_nodes[object_id]['last_seen'] = world_object.last_seen
                self.visual_graph_nodes[object_id]['active'] = world_object.active
                self.visual_graph_nodes[object_id]['observation_count'] = world_object.observation_count
                self.visual_graph_nodes[object_id]['vision_track_ids'] = sorted(int(t_id) for t_id in world_object.vision_track_ids)

                last_seen_ns = world_object.last_seen.sec * 1_000_000_000 + world_object.last_seen.nanosec
                if not self.visual_graph_nodes[object_id]['state_history'] or self.visual_graph_nodes[object_id]['state_history'][-1]['timestamp_ns'] != last_seen_ns:
                    state = {
                        'timestamp_ns': last_seen_ns,
                        'position_map': np.array([world_object.position.x, world_object.position.y, world_object.position.z], dtype=np.float64),
                        'velocity_map': np.array([world_object.velocity.x, world_object.velocity.y, world_object.velocity.z], dtype=np.float64),
                        'radius_m': float(world_object.radius_m),
                        'position_uncertainty_m': float(world_object.position_uncertainty_m),
                        'active': bool(world_object.active),
                    }

                    self.visual_graph_nodes[object_id]['state_history'].append(state)

            # /world_objects is a complete snapshot. An object that is no
            # longer part of it must not stay active with its last state.
            received_object_ids = {int(world_object.world_object_id) for world_object in msg.objects}
            for object_id, node in self.visual_graph_nodes.items():
                if object_id not in received_object_ids:
                    node['active'] = False

            active_objects = {object_id: node for object_id, node in self.visual_graph_nodes.items() if node.get("active", False)}

            # create edges
            current_near_edges = set()

            # All pairwise distances and proximity thresholds at once; only
            # the pairs that are actually near each other are visited below.
            active_ids = list(active_objects.keys())
            near_pairs = []

            if len(active_ids) >= 2:
                active_positions = np.array([active_objects[object_id]["position_map"] for object_id in active_ids], dtype=np.float64).reshape(-1, 3)
                active_margins = np.array(
                    [float(active_objects[object_id]["radius_m"]) + float(active_objects[object_id]["position_uncertainty_m"]) for object_id in active_ids],
                    dtype=np.float64
                )

                pair_distances = np.linalg.norm(active_positions[:, None, :] - active_positions[None, :, :], axis=-1)
                pair_thresholds = 1.0 + active_margins[:, None] + active_margins[None, :]
                first_indices, second_indices = np.nonzero(np.triu(pair_distances <= pair_thresholds, k=1))
                near_pairs = [
                    (active_ids[first_index], active_ids[second_index], float(pair_distances[first_index, second_index]))
                    for first_index, second_index in zip(first_indices.tolist(), second_indices.tolist())
                ]

            for id_a, id_b, distance_m in near_pairs:
                edge_key = (min(id_a, id_b), max(id_a, id_b), 'nearest')
                current_near_edges.add(edge_key)

                if edge_key not in self.visual_graph_edges:
                    self.visual_graph_edges[edge_key] = {
                        "source_id": edge_key[0],
                        "target_id": edge_key[1],
                        "type": "nearest",
                        "distance_m": distance_m,
                        "first_seen_ns": timestamp_ns,
                        "last_seen_ns": timestamp_ns,
                        "observation_count": 1,
                        "active": True
                    }
                else:
                    edge = self.visual_graph_edges[edge_key]
                    edge["distance_m"] = distance_m
                    edge["last_seen_ns"] = timestamp_ns
                    edge["observation_count"] += 1
                    edge["active"] = True

            # Deactivate nearest edges that are no longer present.
            for edge_key, edge in self.visual_graph_edges.items():
                if edge["type"] != "nearest":
                    continue

                if edge_key not in current_near_edges:
                    edge["active"] = False

            # create area edges
            del active_objects
            active_object_ids = {object_id for object_id, node in self.visual_graph_nodes.items() if node.get("active", False)}

            # Every active object starts as an isolated graph node.
            adjacency = {object_id: set() for object_id in active_object_ids}

            # Add currently active nearest relationships.
            for edge in self.visual_graph_edges.values():
                if edge.get("type") != "nearest": continue
                if not edge.get("active", False): continue

                source_id = edge["source_id"]
                target_id = edge["target_id"]

                if source_id not in active_object_ids or target_id not in active_object_ids:
                    continue

                adjacency[source_id].add(target_id)
                adjacency[target_id].add(source_id)

            # Find connected components.
            components = []
            unvisited = set(active_object_ids)

            while unvisited:
                start_id = unvisited.pop()
                component = {start_id}
                stack = [start_id]

                while stack:
                    current_id = stack.pop()

                    for neighbour_id in adjacency[current_id]:
                        if neighbour_id not in unvisited:
                            continue

                        unvisited.remove(neighbour_id)
                        component.add(neighbour_id)
                        stack.append(neighbour_id)

                components.append(component)

            # Larger components are matched first. This helps preserve
            # stable area IDs when an area splits.
            components.sort(key=len, reverse=True)
            previous_areas = {area_id: set(area["member_ids"]) for area_id, area in self.visual_area_nodes.items() if area.get("active", False)}

            # Match new components to old areas according to how many
            # object IDs they have in common.
            match_candidates = []

            for component_index, component in enumerate(components):
                for area_id, old_members in previous_areas.items():
                    overlap = len(component.intersection(old_members))

                    if overlap > 0:
                        match_candidates.append((overlap, component_index, area_id))

            match_candidates.sort(reverse=True)

            component_to_area = {}
            used_area_ids = set()

            for overlap, component_index, area_id in match_candidates:
                if component_index in component_to_area:
                    continue

                if area_id in used_area_ids:
                    continue

                component_to_area[component_index] = area_id
                used_area_ids.add(area_id)

            # Deactivate old areas. Matched areas are reactivated below.
            for area in self.visual_area_nodes.values():
                area["active"] = False

            self.object_to_area.clear()

            for area_edge in self.visual_area_edges.values():
                area_edge["active"] = False

            for component_index, member_ids in enumerate(components):
                if component_index in component_to_area:
                    area_id = component_to_area[component_index]
                else:
                    area_id = self.next_area_id
                    self.next_area_id += 1

                positions = np.array([self.visual_graph_nodes[object_id]["position_map"] for object_id in member_ids], dtype=np.float64)
                centroid_map = np.mean(positions, axis=0)

                if area_id not in self.visual_area_nodes:
                    self.visual_area_nodes[area_id] = {
                        "area_id": area_id,
                        "member_ids": set(),
                        "centroid_map": centroid_map,
                        "first_seen_ns": timestamp_ns,
                        "last_updated_ns": timestamp_ns,
                        "active": True,
                    }

                area = self.visual_area_nodes[area_id]

                area["member_ids"] = set(member_ids)
                area["centroid_map"] = centroid_map
                area["last_updated_ns"] = timestamp_ns
                area["active"] = True

                for object_id in member_ids:
                    self.object_to_area[object_id] = area_id
                    self.visual_graph_nodes[object_id]["area_id"] = area_id

                    area_edge_key = (area_id, object_id, "area")

                    if area_edge_key not in self.visual_area_edges:
                        self.visual_area_edges[area_edge_key] = {
                            "area_id": area_id,
                            "object_id": object_id,
                            "type": "area",
                            "first_seen_ns": timestamp_ns,
                            "last_updated_ns": timestamp_ns,
                            "active": True,
                        }
                    else:
                        area_edge = self.visual_area_edges[area_edge_key]
                        area_edge["last_updated_ns"] = timestamp_ns
                        area_edge["active"] = True

            # visualize nearest object edges
            marker = Marker()

            marker.header.stamp = msg.header.stamp
            marker.header.frame_id = msg.header.frame_id

            marker.ns = "visual_graph_edges"
            marker.id = 0
            marker.type = Marker.LINE_LIST
            marker.action = Marker.ADD

            # Width of each line in metres.
            marker.scale.x = 0.025

            # Light cyan edge colour.
            marker.color.r = 0.2
            marker.color.g = 0.8
            marker.color.b = 1.0
            marker.color.a = 0.9

            marker.pose.orientation.w = 1.0

            for edge in self.visual_graph_edges.values():
                if edge["type"] != "nearest":
                    continue

                if not edge["active"]:
                    continue

                source_id = edge["source_id"]
                target_id = edge["target_id"]

                source_node = self.visual_graph_nodes.get(source_id)
                target_node = self.visual_graph_nodes.get(target_id)

                if source_node is None or target_node is None: continue
                if not source_node.get("active", False): continue
                if not target_node.get("active", False): continue

                source_position = source_node["position_map"]
                target_position = target_node["position_map"]

                source_point = Point()
                source_point.x = float(source_position[0])
                source_point.y = float(source_position[1])
                source_point.z = float(source_position[2])

                target_point = Point()
                target_point.x = float(target_position[0])
                target_point.y = float(target_position[1])
                target_point.z = float(target_position[2])

                marker.points.append(source_point)
                marker.points.append(target_point)

            if not marker.points:
                # Remove the previously displayed edge marker when no active edges remain
                marker.action = Marker.DELETE

            # visualize area nodes
            area_node_marker = Marker()

            area_node_marker.header = msg.header
            area_node_marker.ns = "visual_area_nodes"
            area_node_marker.id = 0
            area_node_marker.type = Marker.SPHERE_LIST
            area_node_marker.action = Marker.ADD
            area_node_marker.pose.orientation.w = 1.0

            area_node_marker.scale.x = 0.35
            area_node_marker.scale.y = 0.35
            area_node_marker.scale.z = 0.35

            area_node_marker.color.r = 1.0
            area_node_marker.color.g = 0.2
            area_node_marker.color.b = 0.2
            area_node_marker.color.a = 1.0

            for area in self.visual_area_nodes.values():
                if not area["active"]:
                    continue

                position = area["centroid_map"]

                point = Point()
                point.x = float(position[0])
                point.y = float(position[1])
                point.z = float(position[2] + 1.5)

                area_node_marker.points.append(point)

            if not area_node_marker.points:
                area_node_marker.action = Marker.DELETE

            # visualize area egdes
            area_edge_marker = Marker()

            area_edge_marker.header = msg.header
            area_edge_marker.ns = "visual_area_edges"
            area_edge_marker.id = 0
            area_edge_marker.type = Marker.LINE_LIST
            area_edge_marker.action = Marker.ADD
            area_edge_marker.pose.orientation.w = 1.0

            area_edge_marker.scale.x = 0.04

            # Orange area-membership edges.
            area_edge_marker.color.r = 1.0
            area_edge_marker.color.g = 0.5
            area_edge_marker.color.b = 0.1
            area_edge_marker.color.a = 0.9

            for area_edge in self.visual_area_edges.values():
                if not area_edge["active"]:
                    continue

                area = self.visual_area_nodes.get(area_edge["area_id"])
                object_node = self.visual_graph_nodes.get(area_edge["object_id"])

                if area is None or object_node is None: continue
                if not area["active"]: continue
                if not object_node.get("active", False): continue

                area_position = area["centroid_map"]
                object_position = object_node["position_map"]

                area_point = Point()
                area_point.x = float(area_position[0])
                area_point.y = float(area_position[1])
                area_point.z = float(area_position[2] + 1.5)

                object_point = Point()
                object_point.x = float(object_position[0])
                object_point.y = float(object_position[1])
                object_point.z = float(object_position[2])

                area_edge_marker.points.append(area_point)
                area_edge_marker.points.append(object_point)

            if not area_edge_marker.points:
                area_edge_marker.action = Marker.DELETE

        self.visual_graph_edge_viz_pub.publish(marker)
        self.visual_graph_edge_viz_pub.publish(area_edge_marker)
        self.visual_graph_edge_viz_pub.publish(area_node_marker)

    def vo_callback(self, msg):
        timestamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        minimum_interval_ns = int(self.visual_crop_cache_min_interval_s * 1e9)
        cutoff_ns = timestamp_ns - int(self.visual_crop_cache_duration_s * 1e9)

        with self.obs_lock:
            for obs in msg.observations:
                # An observation without an encoded crop cannot be used for
                # the audio-image comparison.
                if len(obs.crop.data) == 0:
                    continue

                object_id = int(obs.world_object_id)
                object_cache = self.obs_cache[object_id]

                if object_cache and 0 <= timestamp_ns - int(object_cache[-1]['timestamp_ns']) < minimum_interval_ns:
                    continue

                object_cache.append({
                    'timestamp_ns': timestamp_ns,
                    'has_track_id': obs.has_track_id,
                    'track_id': int(obs.track_id),
                    'label': obs.label,
                    'class_id': obs.class_id,
                    'confidence': obs.confidence,
                    'bbox_xyxy': list(obs.bbox_xyxy),
                    'image_width': obs.image_width,
                    'image_height': obs.image_height,
                    'crop': obs.crop
                })

            # Drop crops that are too old to match any pending audio clip.
            for object_id in list(self.obs_cache.keys()):
                object_cache = self.obs_cache[object_id]

                while object_cache and int(object_cache[0]['timestamp_ns']) < cutoff_ns:
                    object_cache.popleft()

                if not object_cache:
                    del self.obs_cache[object_id]

    def sss_callback(self, msg):
        audio_observations = []

        for odas_sss_msg in msg.sources:
            audio = np.nan_to_num(np.asarray(odas_sss_msg.data, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            sample_rate = int(odas_sss_msg.sample_rate)
            odas_source_id = int(odas_sss_msg.id)

            if audio.size == 0 or sample_rate <= 0:
                continue

            # Silence is checked per separated source. A silent channel next
            # to an active one must not become an audio node.
            peak = float(np.max(np.abs(audio)))
            full_scale = 1.0 if peak <= 1.0 else 32768.0
            rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) / full_scale

            if rms < self.minimum_clip_rms:
                self.get_logger().info(f"\033[91mDiscarding silent clip: ODAS={odas_source_id}, channel={int(odas_sss_msg.channel_idx)}, rms={rms:.2e}\033[0m")
                continue

            # Keep only the tracked directions that belong to this source.
            # The filter is skipped when the SST entries carry no usable IDs.
            sst_entries = list(odas_sss_msg.sst)
            own_sst_entries = [sst for sst in sst_entries if int(sst.id) == odas_source_id]
            if own_sst_entries:
                sst_entries = own_sst_entries

            # Normalize all directions of the clip at once.
            source_directions = []

            if sst_entries:
                raw_directions = np.array([(sst.x, sst.y, sst.z) for sst in sst_entries], dtype=np.float64).reshape(-1, 3)
                direction_norms = np.linalg.norm(raw_directions, axis=1)
                valid_directions = np.isfinite(direction_norms) & (direction_norms >= 1e-9)
                unit_directions = raw_directions / np.where(valid_directions, direction_norms, 1.0)[:, None]

                source_directions = [
                    {
                        'timestamp_ns': int(sst.stamp.sec) * 1_000_000_000 + int(sst.stamp.nanosec),
                        'direction_mic': unit_direction,
                        'activity': float(sst.activity)
                    }
                    for sst, unit_direction, is_valid in zip(sst_entries, unit_directions, valid_directions)
                    if is_valid
                ]

            source_directions.sort(key=lambda direction_state: direction_state['timestamp_ns'])

            audio_observations.append({
                'audio_obs_id': self.audio_obs_id,
                'odas_source_id': odas_source_id,
                'channel_idx': int(odas_sss_msg.channel_idx),
                'start_ns': int(odas_sss_msg.start.sec) * 1_000_000_000 + int(odas_sss_msg.start.nanosec),
                'end_ns': int(odas_sss_msg.end.sec) * 1_000_000_000 + int(odas_sss_msg.end.nanosec),
                'sample_rate': sample_rate,
                'duration_sec': float(audio.size) / float(sample_rate),
                'audio': audio,
                'odas_directions': source_directions,
                'audioclip_embeddings': None,
                'label': '',
                'label_confidence': None,
                'label_scores': {}
            })

            self.audio_obs_id += 1

        if not audio_observations:
            return

        # Never block the executor: when inference falls behind, the oldest
        # pending batch is dropped (its TF and crop data expire anyway).
        while True:
            try:
                self.audioclip_q.put_nowait((msg.header, audio_observations))
                break
            except queue.Full:
                try:
                    self.audioclip_q.get_nowait()
                    self.audioclip_q.task_done()
                    self.get_logger().warning("Inference is falling behind: dropped the oldest audio batch")
                except queue.Empty:
                    pass

    def classify_audio_embedding(self, embedding, presence_embedding=None):
        """Zero-shot label of an audio embedding over self.LABELS.

        embedding decides which label ranks first. Whether that label is
        present at all ('unknown' otherwise) is judged on presence_embedding
        when it is given. An embedding from which other sources were
        removed has all of its cosines pushed down, so its absolute values
        no longer tell whether the clip contains the label; the embedding
        of the clip as it was recorded does.
        """
        embedding = np.asarray(embedding, dtype=np.float64)
        embedding = embedding / max(float(np.linalg.norm(embedding)), 1e-12)

        cosines = self.text_features_np @ embedding
        logits = self.scale_audio_text_value * cosines
        probabilities = np.exp(logits - np.max(logits))
        probabilities = probabilities / np.sum(probabilities)
        best_label_index = int(np.argmax(probabilities))

        presence_cosines = cosines

        if presence_embedding is not None:
            presence_embedding = np.asarray(presence_embedding, dtype=np.float64)
            presence_embedding = presence_embedding / max(float(np.linalg.norm(presence_embedding)), 1e-12)
            presence_cosines = self.text_features_np @ presence_embedding

        if float(presence_cosines[best_label_index]) < self.minimum_audio_text_similarity:
            # None of the labels describes this embedding.
            return self.unknown_label, 1.0, {self.unknown_label: 1.0}, cosines

        label_scores = {str(self.LABELS[label_index]): float(probabilities[label_index]) for label_index in range(len(self.LABELS))}

        return str(self.LABELS[best_label_index]), float(probabilities[best_label_index]), label_scores, cosines

    def remove_concurrent_source_leakage(self, observation, own_node_id):
        """Remove what concurrent, stronger sources explain of a clip embedding.

        Returns the remaining unit embedding and the IDs of the audio nodes
        whose content was removed, or (None, []) when nothing was removed.
        """
        embedding = np.asarray(observation['audioclip_embeddings'], dtype=np.float64)
        embedding_norm = float(np.linalg.norm(embedding))

        if embedding_norm < 1e-9:
            return None, []

        embedding = embedding / embedding_norm
        own_cosines = self.text_features_np @ embedding
        top_label_index = int(np.argmax(own_cosines))
        own_strength = float(own_cosines[top_label_index])

        if own_strength <= 0.0:
            return None, []

        earliest_last_seen_ns = int(observation['start_ns']) - int(self.leakage_concurrency_tolerance_s * 1e9)
        dominant_sources = []

        for node_id, node in self.audio_graph_nodes.items():
            if own_node_id is not None and int(node_id) == int(own_node_id):
                continue

            # The other source must be audible during this clip.
            if int(node['last_seen_ns']) < earliest_last_seen_ns or int(node['first_seen_ns']) > int(observation['end_ns']):
                continue

            other_embedding = np.asarray(node['audioclip_embeddings'], dtype=np.float64)
            other_norm = float(np.linalg.norm(other_embedding))

            if other_norm < 1e-9:
                continue

            other_embedding = other_embedding / other_norm
            other_strength = float(self.text_features_np[top_label_index] @ other_embedding)

            # Only a source that carries the clip's top label clearly more
            # strongly can be where that label leaked from. Two sources of
            # the same kind (two people talking) are left untouched.
            if other_strength >= self.leakage_dominance_ratio * own_strength:
                dominant_sources.append((other_strength, int(node_id), other_embedding))

        if not dominant_sources:
            return None, []

        dominant_sources.sort(key=lambda source: -source[0])
        residual = embedding.copy()

        for _, _, other_embedding in dominant_sources:
            residual = residual - float(residual @ other_embedding) * other_embedding

        residual_norm = float(np.linalg.norm(residual))

        if residual_norm < self.minimum_leakage_residual_norm:
            return None, []

        return residual / residual_norm, [node_id for _, node_id, _ in dominant_sources]

    def prepare_audio_for_model(self, audio, sample_rate):
        audio = np.asarray(audio, dtype=np.float32)

        if int(sample_rate) != self.audioclip_sample_rate:
            audio = librosa.resample(audio, orig_sr=int(sample_rate), target_sr=self.audioclip_sample_rate)

        if self.audioclip_int16_scaling:
            peak = float(np.max(np.abs(audio))) if audio.size else 0.0

            # Normalized float audio ([-1, 1]) is brought to the int16 range.
            if 0.0 < peak <= 1.0:
                audio = audio * 32768.0

        return np.ascontiguousarray(audio, dtype=np.float32)

    def assign_observations_to_nodes(self, observations):
        """Match all observations of one batch to audio nodes at once.

        A node can receive one observation per batch. Solving the batch
        jointly avoids the order dependence of a greedy assignment, where
        an early observation could take the node of a later one and force
        the creation of a duplicate node.
        """
        assignments = [
            {
                'node_id': None,
                'mode': 'new_audio_source',
                'cost': None,
                'candidate_costs': {},
                'rejected': [],
                'stale': False
            }
            for _ in observations
        ]

        node_ids = list(self.audio_graph_nodes.keys())

        if not observations or not node_ids:
            return assignments

        unassigned_cost = 1e3
        # A node that recently carried the same ODAS source ID is preferred
        # over a node that merely used the same separation channel.
        channel_penalty = 1.0
        source_id_priority_timeout_ns = int(self.odas_source_id_priority_timeout_s * 1e9)

        cost_matrix = np.full((len(observations), len(node_ids) + len(observations)), unassigned_cost, dtype=np.float64)
        feasible_pairs = {}

        for observation_index, observation in enumerate(observations):
            observation_source_id = int(observation['odas_source_id'])
            observation_channel = int(observation['channel_idx'])
            observation_end_ns = int(observation['end_ns'])

            for node_index, node_id in enumerate(node_ids):
                node = self.audio_graph_nodes[node_id]
                source_last_seen_ns = node.get('odas_source_last_seen_ns', {}).get(observation_source_id)

                # Reject an old ID that ODAS may have reassigned.
                source_match = source_last_seen_ns is not None and 0 <= observation_end_ns - int(source_last_seen_ns) <= source_id_priority_timeout_ns
                channel_match = int(node['latest_channel_idx']) == observation_channel

                if not (source_match or channel_match or source_last_seen_ns is not None):
                    continue

                cost, rejection = self._evaluate_node(node, observation)

                if cost is None:
                    assignments[observation_index]['rejected'].append(node_id)

                    # The node already holds this or a newer clip of the same
                    # ODAS source: the observation is a duplicate.
                    if rejection == 'stale' and source_last_seen_ns is not None:
                        assignments[observation_index]['stale'] = True

                    continue

                if not (source_match or channel_match):
                    continue

                assignments[observation_index]['candidate_costs'][node_id] = round(cost, 3)

                if cost >= self.audio_node_match_cost_threshold:
                    continue

                cost_matrix[observation_index, node_index] = cost + (0.0 if source_match else channel_penalty)
                feasible_pairs[(observation_index, node_index)] = ('odas_source_id' if source_match else 'channel_continuity', cost)

        row_indices, column_indices = linear_sum_assignment(cost_matrix)

        for observation_index, node_index in zip(row_indices, column_indices):
            pair = feasible_pairs.get((int(observation_index), int(node_index)))

            if pair is None or assignments[observation_index]['stale']:
                continue

            assignments[observation_index]['node_id'] = node_ids[node_index]
            assignments[observation_index]['mode'] = pair[0]
            assignments[observation_index]['cost'] = pair[1]

        return assignments

    def _evaluate_node(self, node, observation):
        # calculate time difference between observation and node
        observation_start_ns = int(observation["start_ns"])
        observation_end_ns = int(observation["end_ns"])

        past_observations = node.get("past_observations", [])

        if past_observations:
            previous_observation = past_observations[-1]
            previous_start_ns = int(previous_observation["start_ns"])
        else:
            previous_start_ns = int(node["first_seen_ns"])

        # Determine chronological progress using start-to-start time.
        # This permits consecutive sliding clips to overlap.
        start_advance_s = (observation_start_ns - previous_start_ns) / 1e9

        # Reject duplicate or out-of-order observations. Do not reject a
        # newer clip merely because it overlaps the previous 3-second clip.
        if start_advance_s <= 0.0:
            self.get_logger().info(
                f"Reject node {node['audio_node_id']}: "
                f"non_forward_start={start_advance_s:.3f}s"
            )
            return None, 'stale'

        # The actual silence/gap is measured from the previous clip's end.
        # Overlapping clips therefore have zero gap.
        elapsed_time = max(0.0, (observation_start_ns - int(node["last_seen_ns"])) / 1e9)

        if elapsed_time > 10.0:
            self.get_logger().info(
                f"Reject node {node['audio_node_id']}: "
                f"gap={elapsed_time:.3f}s"
            )
            return None, 'gap'

        time_cost = min(elapsed_time / 10.0, 1.0)

        # calculate cosine similarity between node and observation to identify graph existence
        observation_norm = float(np.linalg.norm(observation['audioclip_embeddings']))
        node_norm = float(np.linalg.norm(node["audioclip_embeddings"]))

        if observation_norm < 1e-9 or node_norm < 1e-9:
            return None, 'invalid'

        embedding_similarity = float(np.dot(observation['audioclip_embeddings'], node["audioclip_embeddings"]) / (observation_norm * node_norm))
        embedding_similarity = float(np.clip(embedding_similarity, -1.0, 1.0))  # cosine similarity inside [-1.0, 1.0]

        embedding_cost = (1.0 - embedding_similarity) / 2.0 # embedding cost inside [0.0, 1.0]

        # label match
        # At this point the observation carries its label before leakage
        # removal, so it is also compared with the node's last such label.
        labels_match = observation["label"] in (node["label"], node.get("latest_raw_label"))
        label_cost = 0.0 if labels_match else 1.0

        # weighted total cost
        cost = 0.7 * embedding_cost + 0.2 * time_cost + 0.1 * label_cost

        return max(0.0, float(cost)), None

    def create_new_node(self, observation):
        # The observation itself is appended by the caller once its visual
        # association has been evaluated.
        accumulated_observations = deque(maxlen=5)

        self.audio_graph_nodes[self.audio_node_id] = {
            'audio_node_id': self.audio_node_id,
            'audio_obs_id': observation['audio_obs_id'],
            'odas_source_ids': {observation['odas_source_id']},
            'odas_source_last_seen_ns': {
                int(observation['odas_source_id']): int(observation['end_ns'])
            },
            'latest_odas_source_id': observation['odas_source_id'],
            'latest_channel_idx': observation['channel_idx'],
            'first_seen_ns': observation['start_ns'],
            'last_seen_ns': observation['end_ns'],
            'sample_rate': observation['sample_rate'],
            'duration_sec': observation['duration_sec'],
            'odas_directions': observation['odas_directions'].copy(),
            'audio': observation['audio'].copy(),
            'audioclip_embeddings': observation['audioclip_embeddings'].copy(),
            'label': str(observation['label']),
            'label_confidence': observation['label_confidence'],
            'label_scores': {str(label): float(score) for label, score in observation['label_scores'].items()},
            'observation_count': 1,
            'latest_raw_label': str(observation.get('raw_label', observation['label'])),
            'latest_visual_grounding_status': 'unobserved',
            'consecutive_visual_misses': 0,
            'active': True,
            'past_observations': accumulated_observations,
            'latest_visual_candidates': [],
            'associated_world_object_id': None,
            'visual_grounding_status': 'unobserved',
            'candidate_history': deque(maxlen=10),
            # world_object_id -> recent (clip end time, centred similarity)
            'visual_similarity_history': {}
        }

        self.audio_node_id += 1

    def mark_audio_node_activity(self, current_audio_time_ns):
        INACTIVITY_TIMEOUT = 6.0
        DELETION_TIMEOUT = 15.0

        inactive_timeout_ns = int(INACTIVITY_TIMEOUT * 1e9)
        deletion_timeout_ns = int(DELETION_TIMEOUT * 1e9)
        nodes_to_delete = []

        for audio_node_id, node in self.audio_graph_nodes.items():
            time_since_last_seen_ns = max(0, int(current_audio_time_ns) - int(node["last_seen_ns"]))
            node["active"] = time_since_last_seen_ns <= inactive_timeout_ns

            # if time_since_last_seen_ns > deletion_timeout_ns:
            #     nodes_to_delete.append(audio_node_id)

        for audio_node_id in nodes_to_delete:
            del self.audio_graph_nodes[audio_node_id]
    
    def select_visual_state(self, state_history, timestamp_ns):
        if not state_history: return None

        previous_states = [state for state in state_history if int(state['timestamp_ns']) <= int(timestamp_ns)]
        future_states = [state for state in state_history if int(state['timestamp_ns']) > int(timestamp_ns)]

        previous_state = max(previous_states, key=lambda state: int(state['timestamp_ns'])) if previous_states else None
        future_state = min(future_states, key=lambda state: int(state['timestamp_ns'])) if future_states else None

        if previous_state is not None and future_state is not None:
            previous_ns = int(previous_state['timestamp_ns'])
            future_ns = int(future_state['timestamp_ns'])

            visual_gap_s = (future_ns - previous_ns) / 1e9

            if future_ns > previous_ns and visual_gap_s <= self.visual_interpolation_maximum_gap_s:
                alpha = float(timestamp_ns - previous_ns) / float(future_ns - previous_ns)
                alpha = float(np.clip(alpha, 0.0, 1.0))

                previous_position = np.asarray(previous_state['position_map'], dtype=np.float64)
                future_position = np.asarray(future_state['position_map'], dtype=np.float64)

                previous_velocity = np.asarray(previous_state['velocity_map'], dtype=np.float64)
                future_velocity = np.asarray(future_state['velocity_map'], dtype=np.float64)

                return {
                    'timestamp_ns': int(timestamp_ns),
                    'position_map': (1.0 - alpha) * previous_position + alpha * future_position,
                    'velocity_map': (1.0 - alpha) * previous_velocity + alpha * future_velocity,
                    'radius_m': max(float(previous_state['radius_m']), float(future_state['radius_m'])),
                    'position_uncertainty_m': max((previous_state['position_uncertainty_m']), float(future_state['position_uncertainty_m'])),
                    'active': previous_state['active'] or future_state['active'],
                }

        # If there is no usable future state, use the last measured
        # state. Stationary objects retain their map position, while
        # moving objects are extrapolated only for a short period.
        if previous_state is not None:
            age_s = (int(timestamp_ns) - int(previous_state["timestamp_ns"])) / 1e9

            recent_states = sorted(previous_states, key=lambda state: int(state["timestamp_ns"]))[-self.stationary_velocity_window:]
            recent_speeds = [float(np.linalg.norm(np.asarray(state["velocity_map"], dtype=np.float64))) for state in recent_states]

            median_speed_mps = float(np.median(recent_speeds)) if recent_speeds else float("inf")

            is_stationary = len(recent_speeds) >= 2 and median_speed_mps <= self.stationary_speed_threshold_mps

            previous_position = np.asarray(previous_state["position_map"], dtype=np.float64)
            previous_velocity = np.asarray(previous_state["velocity_map"], dtype=np.float64)

            if is_stationary and 0.0 <= age_s <= self.stationary_visual_state_maximum_age_s:
                return {
                    "timestamp_ns": int(timestamp_ns),
                    # Keep the last measured map position. Do not drift a
                    # stationary object using noisy estimated velocity.
                    "position_map": previous_position.copy(),
                    "velocity_map": np.zeros(3, dtype=np.float64),
                    "radius_m": float(previous_state["radius_m"]),
                    "position_uncertainty_m": float(previous_state["position_uncertainty_m"]) + self.visual_extrapolation_uncertainty_rate * min(age_s, 5.0),
                    "active": bool(previous_state["active"]),
                }

            if not is_stationary and 0.0 <= age_s <= self.moving_visual_state_maximum_age_s:
                # Avoid projecting a moving person several seconds into the
                # future using one noisy velocity estimate.
                extrapolation_s = min(age_s, self.moving_visual_extrapolation_limit_s)

                return {
                    "timestamp_ns": int(timestamp_ns),
                    "position_map": previous_position + previous_velocity * extrapolation_s,
                    "velocity_map": previous_velocity.copy(),
                    "radius_m": float(previous_state["radius_m"]),
                    "position_uncertainty_m": float(previous_state["position_uncertainty_m"]) + self.visual_extrapolation_uncertainty_rate * age_s,
                    "active": bool(previous_state["active"]),
                }

        # Future state time offset if future state exists
        if future_state is not None:
            future_difference_s = (int(future_state['timestamp_ns']) - int(timestamp_ns)) / 1e9

            if 0.0 <= future_difference_s <= self.visual_state_future_tolerance_s:
                return {
                    'timestamp_ns': int(future_state['timestamp_ns']),
                    'position_map': np.asarray(future_state['position_map'], dtype=np.float64).copy(),
                    'velocity_map': np.asarray(future_state['velocity_map'], dtype=np.float64).copy(),
                    'radius_m': float(future_state['radius_m']),
                    'position_uncertainty_m': float(future_state['position_uncertainty_m']),
                    'active': bool(future_state['active']),
                }

        return None

    def select_visual_states(self, timestamps_ns, positions, velocities, radii, uncertainties, actives, state_counts, query_ns):
        """select_visual_state for all objects and all query times at once.

        The state histories of O objects are given as arrays padded to S
        states and sorted by time (timestamps_ns is padded with the largest
        int64). query_ns holds K times. Every returned array has the shape
        (O, K): 'valid' tells whether select_visual_state would return a
        state there, and 'position', 'radius', 'uncertainty' and 'active'
        hold that state.
        """
        object_count, state_capacity = timestamps_ns.shape
        query_ns = np.asarray(query_ns, dtype=np.int64)
        rows = np.arange(object_count)[:, None]

        # Number of states at or before each query time; the state after
        # them is the first future state.
        previous_count = np.sum(timestamps_ns[:, None, :] <= query_ns[None, :, None], axis=2)
        has_previous = previous_count > 0
        has_future = previous_count < state_counts[:, None]
        previous_index = np.clip(previous_count - 1, 0, state_capacity - 1)
        future_index = np.clip(previous_count, 0, state_capacity - 1)

        previous_ns = timestamps_ns[rows, previous_index]
        future_ns = timestamps_ns[rows, future_index]
        previous_position = positions[rows, previous_index]
        future_position = positions[rows, future_index]
        previous_velocity = velocities[rows, previous_index]
        previous_radius = radii[rows, previous_index]
        future_radius = radii[rows, future_index]
        previous_uncertainty = uncertainties[rows, previous_index]
        future_uncertainty = uncertainties[rows, future_index]
        previous_active = actives[rows, previous_index]
        future_active = actives[rows, future_index]

        # 1. Interpolate between the surrounding states.
        visual_gap_s = (future_ns - previous_ns) / 1e9
        interpolate = has_previous & has_future & (future_ns > previous_ns) & (visual_gap_s <= self.visual_interpolation_maximum_gap_s)
        alpha = np.clip((query_ns[None, :] - previous_ns) / np.where(interpolate, future_ns - previous_ns, 1), 0.0, 1.0)

        # 2. Otherwise use the last measured state. An object is stationary
        # when the median speed of its last few states is low.
        window = int(self.stationary_velocity_window)
        recent_index = previous_index[:, :, None] - np.arange(window)[None, None, :]
        recent_valid = (recent_index >= 0) & has_previous[:, :, None]
        speeds = np.linalg.norm(velocities, axis=2)
        recent_speeds = np.sort(np.where(recent_valid, speeds[rows[:, :, None], np.clip(recent_index, 0, state_capacity - 1)], np.inf), axis=2)
        recent_count = recent_valid.sum(axis=2)
        lower_middle = np.clip((recent_count - 1) // 2, 0, window - 1)
        upper_middle = np.clip(recent_count // 2, 0, window - 1)
        median_speed = 0.5 * (
            np.take_along_axis(recent_speeds, lower_middle[:, :, None], axis=2)[:, :, 0]
            + np.take_along_axis(recent_speeds, upper_middle[:, :, None], axis=2)[:, :, 0]
        )
        is_stationary = (recent_count >= 2) & (median_speed <= self.stationary_speed_threshold_mps)

        age_s = (query_ns[None, :] - previous_ns) / 1e9
        use_previous = has_previous & ~interpolate
        hold = use_previous & is_stationary & (age_s >= 0.0) & (age_s <= self.stationary_visual_state_maximum_age_s)
        extrapolate = use_previous & ~is_stationary & (age_s >= 0.0) & (age_s <= self.moving_visual_state_maximum_age_s)

        # 3. Otherwise accept a state that lies just after the query time.
        future_difference_s = (future_ns - query_ns[None, :]) / 1e9
        use_future = has_future & ~interpolate & ~hold & ~extrapolate & (future_difference_s >= 0.0) & (future_difference_s <= self.visual_state_future_tolerance_s)

        extrapolation_s = np.minimum(age_s, self.moving_visual_extrapolation_limit_s)

        position = np.where(
            interpolate[:, :, None],
            (1.0 - alpha)[:, :, None] * previous_position + alpha[:, :, None] * future_position,
            np.where(
                extrapolate[:, :, None],
                previous_position + previous_velocity * extrapolation_s[:, :, None],
                np.where(use_future[:, :, None], future_position, previous_position)
            )
        )
        radius = np.where(interpolate, np.maximum(previous_radius, future_radius), np.where(use_future, future_radius, previous_radius))
        uncertainty = np.where(
            interpolate,
            np.maximum(previous_uncertainty, future_uncertainty),
            np.where(
                hold,
                previous_uncertainty + self.visual_extrapolation_uncertainty_rate * np.minimum(age_s, 5.0),
                np.where(extrapolate, previous_uncertainty + self.visual_extrapolation_uncertainty_rate * age_s, future_uncertainty)
            )
        )
        active = np.where(interpolate, previous_active | future_active, np.where(use_future, future_active, previous_active))

        return {
            'valid': interpolate | hold | extrapolate | use_future,
            'position': position,
            'radius': radius,
            'uncertainty': uncertainty,
            'active': active,
        }

    def find_geometric_candidates(self, directions):
        """Visual objects that lie inside the sound direction cone of a clip.

        Returns (candidates, statistics, closest object for diagnostics,
        whether the geometry was evaluated at all).
        """
        geometry_stats = {
            'direction_count': len(directions),
            'sampled_direction_count': 0,
            'invalid_directions': 0,
            'tf_failures': 0,
            'missing_visual_states': 0,
            'tested_object_states': 0,
            'behind_direction': 0,
            'outside_cone': 0,
            'inside_cone': 0,
            'insufficient_support': 0
        }

        visual_candidates = []
        closest_object_debug = None

        if not directions:
            return visual_candidates, geometry_stats, closest_object_debug, False

        # State dictionaries are never modified after they are stored, so a
        # shallow copy of each history is enough while holding the lock.
        with self.wo_lock:
            object_ids = [int(object_id) for object_id in self.visual_graph_nodes.keys()]
            histories = [list(node['state_history']) for node in self.visual_graph_nodes.values()]

        if not object_ids:
            return visual_candidates, geometry_stats, closest_object_debug, False

        if len(directions) > self.maximum_sst_samples_per_clip:
            sampled_indices = np.linspace(0, len(directions) - 1, self.maximum_sst_samples_per_clip, dtype=np.int64)
            directions = [directions[int(index)] for index in sampled_indices]

        geometry_stats['sampled_direction_count'] = len(directions)

        # Histories as time-sorted arrays, padded to the longest one.
        object_count = len(object_ids)
        state_capacity = max(1, max(len(history) for history in histories))
        timestamps_ns = np.full((object_count, state_capacity), np.iinfo(np.int64).max, dtype=np.int64)
        positions = np.zeros((object_count, state_capacity, 3), dtype=np.float64)
        velocities = np.zeros((object_count, state_capacity, 3), dtype=np.float64)
        radii = np.zeros((object_count, state_capacity), dtype=np.float64)
        uncertainties = np.zeros((object_count, state_capacity), dtype=np.float64)
        actives = np.zeros((object_count, state_capacity), dtype=bool)
        state_counts = np.array([len(history) for history in histories], dtype=np.int64)

        for object_index, history in enumerate(histories):
            state_count = len(history)

            if state_count == 0:
                continue

            history_ns = np.array([int(state['timestamp_ns']) for state in history], dtype=np.int64)
            order = np.argsort(history_ns, kind='stable')

            timestamps_ns[object_index, :state_count] = history_ns[order]
            positions[object_index, :state_count] = np.array([state['position_map'] for state in history], dtype=np.float64).reshape(-1, 3)[order]
            velocities[object_index, :state_count] = np.array([state['velocity_map'] for state in history], dtype=np.float64).reshape(-1, 3)[order]
            radii[object_index, :state_count] = np.array([float(state['radius_m']) for state in history], dtype=np.float64)[order]
            uncertainties[object_index, :state_count] = np.array([float(state['position_uncertainty_m']) for state in history], dtype=np.float64)[order]
            actives[object_index, :state_count] = np.array([bool(state['active']) for state in history], dtype=bool)[order]

        # Sound directions in the map frame. The transform lookup is the
        # only step that has to be done one direction at a time.
        direction_times_ns = np.array([int(direction_state['timestamp_ns']) for direction_state in directions], dtype=np.int64)
        directions_mic = np.array([direction_state['direction_mic'] for direction_state in directions], dtype=np.float64).reshape(-1, 3)
        direction_activities = np.array([float(direction_state.get('activity', 0.0)) for direction_state in directions], dtype=np.float64)

        direction_norms = np.linalg.norm(directions_mic, axis=1)
        direction_usable = direction_norms >= 1e-9
        geometry_stats['invalid_directions'] += int(np.count_nonzero(~direction_usable))
        directions_mic = directions_mic / np.where(direction_usable, direction_norms, 1.0)[:, None]

        mic_positions_map = np.zeros((len(directions), 3), dtype=np.float64)
        rotation_matrices = np.zeros((len(directions), 3, 3), dtype=np.float64)
        has_transform = np.zeros(len(directions), dtype=bool)

        for direction_index in np.nonzero(direction_usable)[0].tolist():
            try:
                mic_to_map = self.tf_buffer.lookup_transform(
                    "walp/map",
                    "box_mic",
                    Time(nanoseconds=int(direction_times_ns[direction_index])),
                    timeout=Duration(seconds=0.1),
                )
            except tf2_ros.TransformException:
                geometry_stats['tf_failures'] += 1
                continue

            translation = mic_to_map.transform.translation
            mic_positions_map[direction_index] = (translation.x, translation.y, translation.z)
            rotation_matrices[direction_index] = self.quaternion_to_rotation_matrix(mic_to_map.transform.rotation)
            has_transform[direction_index] = True

        directions_map = np.einsum('kij,kj->ki', rotation_matrices, directions_mic)
        direction_map_norms = np.linalg.norm(directions_map, axis=1)
        geometry_stats['invalid_directions'] += int(np.count_nonzero(has_transform & (direction_map_norms < 1e-9)))

        usable = has_transform & (direction_map_norms >= 1e-9)
        query_ns = direction_times_ns[usable]
        mic_positions_map = mic_positions_map[usable]
        directions_map = directions_map[usable] / direction_map_norms[usable][:, None]

        # The apex and axis of every search cone, kept for visualization.
        geometry_stats['cone_origins_map'] = mic_positions_map
        geometry_stats['cone_directions_map'] = directions_map
        direction_activities = direction_activities[usable]

        tested_counts = np.zeros(object_count, dtype=np.int64)
        match_counts = np.zeros(object_count, dtype=np.int64)

        if query_ns.size > 0:
            # Every object against every direction: arrays of shape (O, K).
            states = self.select_visual_states(timestamps_ns, positions, velocities, radii, uncertainties, actives, state_counts, query_ns)

            geometry_stats['missing_visual_states'] += int(np.count_nonzero(~states['valid']))

            tested = states['valid'] & states['active']
            geometry_stats['tested_object_states'] += int(np.count_nonzero(tested))
            tested_counts = tested.sum(axis=1)

            cone_tangent = float(np.tan(np.deg2rad(self.sst_cone_half_angle_deg)))
            mic_to_object = states['position'] - mic_positions_map[None, :, :]
            object_distance = np.linalg.norm(mic_to_object, axis=2)
            comparable = tested & (object_distance >= 1e-9)

            forward_distance = np.sum(mic_to_object * directions_map[None, :, :], axis=2)
            angle_deg = np.degrees(np.arccos(np.clip(forward_distance / np.where(object_distance >= 1e-9, object_distance, 1.0), -1.0, 1.0)))
            closest_point_map = mic_positions_map[None, :, :] + forward_distance[:, :, None] * directions_map[None, :, :]
            perpendicular_distance = np.linalg.norm(states['position'] - closest_point_map, axis=2)
            cone_radius = forward_distance * cone_tangent
            object_margin = states['radius'] + states['uncertainty']

            if np.any(comparable):
                # Smallest angle; ties resolved in direction order, then object order.
                masked_angles = np.where(comparable, angle_deg, np.inf).T
                closest_direction, closest_object = np.unravel_index(int(np.argmin(masked_angles)), masked_angles.shape)

                closest_object_debug = {
                    'world_object_id': int(object_ids[closest_object]),
                    'direction_timestamp_ns': int(query_ns[closest_direction]),
                    'angle_deg': float(angle_deg[closest_object, closest_direction]),
                    'object_distance_m': float(object_distance[closest_object, closest_direction]),
                    'forward_distance_m': float(forward_distance[closest_object, closest_direction]),
                    'perpendicular_distance_m': float(perpendicular_distance[closest_object, closest_direction]),
                    'allowed_distance_m': float(max(0.0, cone_radius[closest_object, closest_direction]) + object_margin[closest_object, closest_direction]),
                }

            # reject opposite vectors, then the cone check
            behind = comparable & (forward_distance <= 0.0)
            ahead = comparable & (forward_distance > 0.0)
            allowed_distance = cone_radius + object_margin
            outside = ahead & (perpendicular_distance > allowed_distance)
            inside = ahead & ~outside

            geometry_stats['behind_direction'] += int(np.count_nonzero(behind))
            geometry_stats['outside_cone'] += int(np.count_nonzero(outside))
            geometry_stats['inside_cone'] += int(np.count_nonzero(inside))

            match_counts = inside.sum(axis=1)
            angle_sums = np.where(inside, angle_deg, 0.0).sum(axis=1)
            perpendicular_sums = np.where(inside, perpendicular_distance, 0.0).sum(axis=1)
            forward_sums = np.where(inside, forward_distance, 0.0).sum(axis=1)
            activity_sums = np.where(inside, direction_activities[None, :], 0.0).sum(axis=1)
            normalized_distance = np.where(inside, perpendicular_distance / np.maximum(allowed_distance, 1e-9), np.inf)
            best_direction = np.argmin(normalized_distance, axis=1)

        for object_index, object_id in enumerate(object_ids):
            tested_count = int(tested_counts[object_index])
            match_count = int(match_counts[object_index])

            if tested_count < self.minimum_geometry_test_count:
                geometry_stats['insufficient_support'] += 1
                continue

            match_ratio = float(match_count) / float(tested_count)

            if match_count == 0 or match_ratio < self.minimum_geometry_match_ratio:
                geometry_stats['insufficient_support'] += 1
                continue

            visual_candidates.append({
                'world_object_id': object_id,
                'tested_count': tested_count,
                'match_count': match_count,
                'match_ratio': match_ratio,
                'mean_angle_deg': float(angle_sums[object_index] / match_count),
                'mean_perpendicular_distance_m': float(perpendicular_sums[object_index] / match_count),
                'mean_forward_distance_m': float(forward_sums[object_index] / match_count),
                'mean_sst_activity': float(activity_sums[object_index] / match_count),
                'best_match_timestamp_ns': int(query_ns[best_direction[object_index]])
            })

        visual_candidates.sort(key=lambda candidate: (-candidate['match_ratio'], candidate['mean_angle_deg'], candidate['mean_perpendicular_distance_m']))

        return visual_candidates, geometry_stats, closest_object_debug, True

    def score_visual_candidates(self, audio_observation, audio_feature, audio_node_id, visual_candidates):
        """Compare the crop of every geometric candidate with the audio clip.

        Returns the candidates that have a usable crop, with their
        similarities and scores, eligible ones first.
        """
        if not visual_candidates:
            return []

        audio_obs_id = audio_observation['audio_obs_id']
        audio_start_ns = int(audio_observation["start_ns"])
        audio_end_ns = int(audio_observation["end_ns"])
        maximum_crop_time_difference_s = 0.5 * float(audio_observation["duration_sec"]) + self.visual_crop_latency_allowance_s

        with self.obs_lock:
            cached_per_candidate = [list(self.obs_cache.get(int(candidate["world_object_id"]), [])) for candidate in visual_candidates]

        # Select the visual observation nearest to the geometric direction
        # match. A crop captured anywhere inside this audio clip is
        # temporally valid.
        selected = []

        for candidate, cached_observations in zip(visual_candidates, cached_per_candidate):
            if not cached_observations:
                self.get_logger().info(f"Crop timing obs={audio_obs_id}: object={candidate['world_object_id']}, no cached visual observations")
                continue

            geometry_timestamp_ns = int(candidate["best_match_timestamp_ns"])
            crop_times_ns = np.array([int(observation["timestamp_ns"]) for observation in cached_observations], dtype=np.int64)
            nearest_index = int(np.argmin(np.abs(crop_times_ns - geometry_timestamp_ns)))
            crop_timestamp_ns = int(crop_times_ns[nearest_index])

            time_difference_s = abs(crop_timestamp_ns - geometry_timestamp_ns) / 1e9
            crop_inside_audio_interval = audio_start_ns <= crop_timestamp_ns <= audio_end_ns
            crop_accepted = crop_inside_audio_interval or time_difference_s <= maximum_crop_time_difference_s

            self.get_logger().info(
                f"Crop timing obs={audio_obs_id}: "
                f"object={candidate['world_object_id']}, "
                f"difference={time_difference_s:.3f}s, "
                f"inside_clip={crop_inside_audio_interval}, "
                f"limit={maximum_crop_time_difference_s:.3f}s, "
                f"accepted={crop_accepted}"
            )

            if crop_accepted:
                selected.append((candidate, cached_observations[nearest_index]))

        # The image embedding of a crop does not depend on the audio clip,
        # so it is computed once and kept with the cached observation. Only
        # crops that were not embedded before go through the image head.
        pending_observations = []
        pending_tensors = []

        for _, visual_observation in selected:
            if 'image_feature' in visual_observation:
                continue

            image_tensor = self.decode_crop_tensor(visual_observation)

            if image_tensor is None:
                visual_observation['image_feature'] = None
                continue

            pending_observations.append(visual_observation)
            pending_tensors.append(image_tensor)

        if pending_tensors:
            image_batch = torch.stack(pending_tensors, dim=0).to(self.aclp.device)
            with torch.no_grad():
                ((_, new_image_features, _), _), _ = self.aclp(image=image_batch)

            new_image_features = new_image_features / torch.linalg.norm(new_image_features, dim=-1, keepdim=True).clamp_min(1e-9)
            new_image_features = new_image_features.detach().cpu()

            # Per-crop baseline: how similar the crop is to sounds that
            # carry no meaning.
            if self.reference_audio_features is not None:
                new_baselines = (new_image_features @ self.reference_audio_features.detach().cpu().T).mean(dim=1).numpy()
            else:
                new_baselines = np.zeros(len(pending_observations), dtype=np.float32)

            for visual_observation, image_feature, baseline_similarity in zip(pending_observations, new_image_features, new_baselines):
                visual_observation['baseline_similarity'] = float(baseline_similarity)
                visual_observation['image_feature'] = image_feature

        scored = [(candidate, visual_observation) for candidate, visual_observation in selected if visual_observation.get('image_feature') is not None]

        if not scored:
            return []

        audioclip_candidates = [
            dict(
                candidate,
                visual_observation_timestamp_ns=int(visual_observation['timestamp_ns']),
                visual_label=str(visual_observation['label']),
                visual_confidence=float(visual_observation['confidence'])
            )
            for candidate, visual_observation in scored
        ]

        # Compare every candidate crop with the audio clip itself.
        image_features = torch.stack([visual_observation['image_feature'] for _, visual_observation in scored], dim=0)
        normalized_audio_feature = audio_feature.detach().cpu()
        normalized_audio_feature = normalized_audio_feature / torch.linalg.norm(normalized_audio_feature).clamp_min(1e-9)

        raw_similarities = (image_features @ normalized_audio_feature).numpy().astype(np.float64)
        baseline_similarities = np.array([visual_observation['baseline_similarity'] for _, visual_observation in scored], dtype=np.float64)
        centered_similarities = raw_similarities - baseline_similarities

        clip_end_ns = int(audio_observation['end_ns'])
        evidence_window_ns = int(self.semantic_evidence_window_s * 1e9)
        similarity_history = self.audio_graph_nodes[audio_node_id].setdefault('visual_similarity_history', {})

        for candidate, audio_image_similarity, baseline_similarity, centered_similarity in zip(
            audioclip_candidates, raw_similarities.tolist(), baseline_similarities.tolist(), centered_similarities.tolist()
        ):
            # Mean over the recent clips of this audio node and this visual
            # object, including the current one.
            object_history = similarity_history.setdefault(int(candidate['world_object_id']), deque(maxlen=self.semantic_evidence_max_clips))
            object_history.append((clip_end_ns, centered_similarity))
            recent_similarities = [value for timestamp_ns, value in object_history if 0 <= clip_end_ns - int(timestamp_ns) <= evidence_window_ns]
            smoothed_similarity = float(np.mean(recent_similarities))

            candidate['audio_image_similarity'] = audio_image_similarity
            candidate['baseline_similarity'] = baseline_similarity
            candidate['centered_similarity'] = centered_similarity
            candidate['smoothed_similarity'] = smoothed_similarity
            candidate['evidence_count'] = len(recent_similarities)
            candidate['semantically_eligible'] = bool(smoothed_similarity >= self.minimum_centered_audio_image_similarity)

            # An association needs both semantic and spatial support
            candidate['association_score'] = max(smoothed_similarity, 0.0) * float(candidate['match_ratio'])

        # Forget the evidence of objects that were not compared with this
        # node for longer than the window.
        for stored_object_id in [
            object_id for object_id, object_history in similarity_history.items()
            if clip_end_ns - int(object_history[-1][0]) > evidence_window_ns
        ]:
            del similarity_history[stored_object_id]

        # Eligible candidates first, then by joint score.
        audioclip_candidates.sort(key=lambda candidate: (not candidate['semantically_eligible'], -candidate['association_score'], candidate['mean_angle_deg']))

        return audioclip_candidates

    def build_reference_audio_features(self):
        """Embeddings of meaningless sounds, used to centre audio-image cosines."""
        sample_count = int(self.reference_audio_duration_s * self.audioclip_sample_rate)
        time_s = np.arange(sample_count, dtype=np.float64) / float(self.audioclip_sample_rate)
        generator = np.random.default_rng(0)

        white_noise = generator.standard_normal(sample_count)
        spectrum = np.fft.rfft(white_noise)
        frequencies = np.fft.rfftfreq(sample_count, d=1.0 / float(self.audioclip_sample_rate))
        frequencies[0] = frequencies[1]

        signals = [
            white_noise,
            np.fft.irfft(spectrum / np.sqrt(frequencies), n=sample_count),  # pink noise
            np.fft.irfft(spectrum / frequencies, n=sample_count),           # brown noise
            np.sin(2.0 * np.pi * 440.0 * time_s),                             # pure tone
            np.sin(2.0 * np.pi * (100.0 + 0.5 * (8000.0 - 100.0) / self.reference_audio_duration_s * time_s) * time_s),  # sweep
        ]

        try:
            clips = []
            for signal in signals:
                signal = signal - np.mean(signal)
                signal = 0.1 * signal / max(float(np.sqrt(np.mean(signal ** 2))), 1e-12)
                clips.append(self.prepare_audio_for_model(np.clip(signal, -1.0, 1.0).astype(np.float32), self.audioclip_sample_rate))

            audio = self.audio_transforms(np.stack(clips, axis=0)).unsqueeze(dim=1)

            with torch.no_grad():
                ((features, _, _), _), _ = self.aclp(audio=audio)

            return (features / torch.linalg.norm(features, dim=-1, keepdim=True).clamp_min(1e-9)).detach()
        except Exception as error:
            self.get_logger().error(f"Reference sounds unavailable, audio-image similarities are not centred: {error}")
            return None

    def decode_crop_tensor(self, visual_observation):
        compressed_data = np.frombuffer(bytes(visual_observation['crop'].data), dtype=np.uint8)

        # cv2.imdecode raises on an empty buffer.
        if compressed_data.size == 0:
            return None

        crop_bgr = cv2.imdecode(compressed_data, cv2.IMREAD_COLOR)

        if crop_bgr is None or crop_bgr.size == 0:
            return None

        crop_pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))

        # Pad to a square with the CLIP mean colour. Resizing the short side
        # and centre-cropping would keep only the middle of an elongated
        # crop, e.g. the torso of a standing person without the head.
        side = max(crop_pil.size)
        square = Image.new('RGB', (side, side), (124, 116, 104))
        square.paste(crop_pil, ((side - crop_pil.size[0]) // 2, (side - crop_pil.size[1]) // 2))

        return self.image_transforms(square)

    def build_search_cone_marker(self, node, stamp):
        """Red 2D area covered by the search cones of an audio node, or None.

        Every sampled sound direction of the node's latest clip has its own
        cone (the same apex, axis and half angle as in the geometric test).
        Their combined area is drawn flat in the horizontal plane at the
        height of the microphone. Display only.
        """
        origins = node.get('search_cone_origins_map')
        directions = node.get('search_cone_directions_map')

        if origins is None or directions is None or len(origins) == 0:
            return None

        # Project the cone axes onto the horizontal plane. An axis that
        # points almost straight up or down has no direction there.
        horizontal = np.asarray(directions, dtype=np.float64)[:, :2]
        horizontal_norms = np.linalg.norm(horizontal, axis=1)
        drawable = horizontal_norms >= 1e-3

        if not np.any(drawable):
            return None

        # The cones of one clip overlap almost completely, and overlapping
        # transparent triangles add up to an opaque colour. They are drawn
        # instead as one shape that covers all of them: a sector from the
        # mean apex spanning every sampled bearing widened by the half
        # angle, made of triangles that do not overlap.
        apex = np.mean(np.asarray(origins, dtype=np.float64)[drawable], axis=0)
        axes = horizontal[drawable] / horizontal_norms[drawable][:, None]

        bearings = np.arctan2(axes[:, 1], axes[:, 0])
        mean_axis = np.mean(axes, axis=0)
        reference_bearing = float(np.arctan2(mean_axis[1], mean_axis[0])) if np.linalg.norm(mean_axis) >= 1e-6 else float(bearings[0])
        relative_bearings = np.angle(np.exp(1j * (bearings - reference_bearing)))

        half_angle = float(np.deg2rad(self.sst_cone_half_angle_deg))
        start_bearing = reference_bearing + float(np.min(relative_bearings)) - half_angle
        end_bearing = reference_bearing + float(np.max(relative_bearings)) + half_angle
        end_bearing = min(end_bearing, start_bearing + 2.0 * np.pi)

        # The sector reaches as far as the corners of a single drawn cone;
        # its far edge is an arc in steps of at most 2 degrees.
        length = float(self.search_cone_visualization_length_m) / np.cos(half_angle)
        step_count = max(1, int(np.ceil((end_bearing - start_bearing) / np.deg2rad(2.0))))
        edge_bearings = np.linspace(start_bearing, end_bearing, step_count + 1)
        edge_points = apex[:2] + length * np.stack([np.cos(edge_bearings), np.sin(edge_bearings)], axis=1)

        marker = Marker()
        marker.header.stamp = stamp
        marker.header.frame_id = "walp/map"
        marker.ns = "audio_search_cones"
        marker.id = int(node["audio_node_id"])
        marker.type = Marker.TRIANGLE_LIST
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = 1.0
        marker.scale.y = 1.0
        marker.scale.z = 1.0
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = float(self.search_cone_visualization_alpha)

        # A fan of triangles from the apex, each drawn once.
        apex_point = Point(x=float(apex[0]), y=float(apex[1]), z=float(apex[2]))
        edge = [Point(x=float(x), y=float(y), z=float(apex[2])) for x, y in edge_points.tolist()]

        for first_point, second_point in zip(edge[:-1], edge[1:]):
            marker.points.extend([apex_point, first_point, second_point])

        return marker

    def drop_stale_messages(self):
        """Skip waiting clips that a newer waiting clip already replaces.

        A waiting message is outdated when, for every separation channel it
        contains, a message further back in the line holds a newer clip of
        that channel. The newest clip of every channel is always kept, so
        no sound source is lost; only the backlog is skipped.
        """
        if not self.drop_stale_clips or len(self.pending_messages) < 2:
            return

        newer_channels = set()
        kept_messages = []
        dropped_observation_ids = []

        # From the newest message to the oldest.
        for message in reversed(self.pending_messages):
            message_channels = {int(observation['channel_idx']) for observation in message[1]}

            if message_channels <= newer_channels:
                dropped_observation_ids.extend(int(observation['audio_obs_id']) for observation in message[1])
                # The message was taken from the queue and is not processed.
                self.audioclip_q.task_done()
                continue

            newer_channels |= message_channels
            kept_messages.append(message)

        if dropped_observation_ids:
            self.pending_messages = deque(reversed(kept_messages))
            self.get_logger().warning(
                f"Processing is behind: skipped {len(dropped_observation_ids)} outdated audio observation(s) "
                f"{sorted(dropped_observation_ids)}, {len(self.pending_messages)} message(s) left to process"
            )

    def inference_thread(self):
        while rclpy.ok():
            # Wait for a message only when nothing is left from earlier.
            if not self.pending_messages:
                try:
                    self.pending_messages.append(self.audioclip_q.get(timeout=1.0))
                except queue.Empty:
                    continue

            # Take everything that arrived while the previous clip was being
            # processed, then skip the clips that are already outdated.
            while True:
                try:
                    self.pending_messages.append(self.audioclip_q.get_nowait())
                except queue.Empty:
                    break

            self.drop_stale_messages()
            sss_header, audio_observations = self.pending_messages.popleft()

            try:
                self.get_logger().info(f'Starting inference...')
                # Bring every clip to the input convention of AudioCLIP and
                # zero-pad to a common length so that they can be batched.
                model_clips = [self.prepare_audio_for_model(observation['audio'], observation['sample_rate']) for observation in audio_observations]
                data = np.zeros((len(model_clips), max(clip.size for clip in model_clips)), dtype=np.float32)
                for clip_index, clip in enumerate(model_clips):
                    data[clip_index, :clip.size] = clip

                audio = self.audio_transforms(data)
                # audio = torch.stack(minibatch)
                # audio = audio.squeeze(dim=0)
                audio = audio.unsqueeze(dim=1)
                self.get_logger().info(f'Size: {audio.size()}')
                # compare with test audio
                # if audio.size(0) == 1:
                #     test_similarity = cosine_similarity(self.test_audio.numpy()[0,:,:44100], audio.numpy()[0])
                #     self.get_logger().info(f"\033[91mTest similarity input: {test_similarity}\033[0m")
                with torch.no_grad():
                    ((audio_features, _, _), _), _ = self.aclp(audio=audio)
                audio_features = audio_features / torch.linalg.norm(audio_features, dim=-1, keepdim=True)
                logits_audio_text = self.scale_audio_text * audio_features @ self.text_features.T

                # compare with test audio embeddings
                # if audio_features.size(0) == 1:
                #     test_similarity = cosine_similarity(self.test_audio_features.numpy(), audio_features.numpy())
                #     self.get_logger().info(f"\033[91mTest similarity embeddings: {test_similarity}\033[0m")

                # self.get_logger().info(f"Audio embeddings shape: {audio_features.size()}")
                # self.get_logger().info(f"\033[95mEmbedding vals: {audio_features.numpy()[:,:5]}\033[0m")
                # self.get_logger().info(f"\033[95mEmbedding std: {audio_features.numpy().std():.6f}\033[0m")
                # self.get_logger().info(f"\033[95mEmbedding min: {audio_features.numpy().min():.6f}, max: {audio_features.numpy().max():.6f}\033[0m")

                # Zero-shot classification
                raw_cosine = audio_features @ self.text_features.T
                self.get_logger().info(f"Raw cosine similarities: {raw_cosine}")
                confidence = logits_audio_text.softmax(dim=1)
                source_counter = 0
                assigned_node_ids = []
                label_count = len(self.LABELS)
                classification_texts = []

                # First pass: embedding and label of every observation.
                for audio_idx in range(audio_features.size(0)):
                    # get top most similar results (k is bounded by the number
                    # of labels, not by the number of sources in the batch)
                    conf_values, ids = confidence[audio_idx].topk(label_count)

                    # format output strings
                    query = f'{audio_idx} ->\t'
                    results = ', '.join([f'{self.LABELS[int(i)]:>5s} ({float(v):06.2%})' for v, i in zip(conf_values, ids)])
                    classification_texts.append(query + results)

                    best_label_index = int(ids[0])
                    best_raw_similarity = float(raw_cosine[audio_idx, best_label_index])

                    # update audio info
                    audio_observations[audio_idx]['audioclip_embeddings'] = audio_features[audio_idx].detach().cpu().numpy().astype(np.float32)

                    if best_raw_similarity < self.minimum_audio_text_similarity:
                        # None of the labels describes this clip.
                        audio_observations[audio_idx]['label'] = self.unknown_label
                        audio_observations[audio_idx]['label_confidence'] = 1.0
                        audio_observations[audio_idx]['label_scores'] = {self.unknown_label: 1.0}
                    else:
                        audio_observations[audio_idx]['label'] = str(self.LABELS[best_label_index])
                        audio_observations[audio_idx]['label_confidence'] = float(conf_values[0])
                        audio_observations[audio_idx]['label_scores'] = {
                            str(self.LABELS[label_index]): float(confidence[audio_idx, label_index])
                            for label_index in range(label_count)
                        }

                # Match the whole batch to the existing audio nodes at once.
                assignments = self.assign_observations_to_nodes(audio_observations)

                # Second pass: create or update audio graph nodes and associate
                # them with visual nodes.
                for audio_idx in range(audio_features.size(0)):
                    assignment = assignments[audio_idx]
                    association_mode = assignment['mode']
                    best_node_id = assignment['node_id']

                    if assignment['stale']:
                        self.get_logger().warning(
                            f"Skipping duplicate or out-of-order audio observation: "
                            f"obs={audio_observations[audio_idx]['audio_obs_id']}, "
                            f"ODAS={audio_observations[audio_idx]['odas_source_id']}, "
                            f"rejected={assignment['rejected']}"
                        )
                        continue

                    # Label what is left of the clip after removing the content
                    # of concurrent, stronger sources (separation leakage).
                    audio_observations[audio_idx]['raw_label'] = str(audio_observations[audio_idx]['label'])
                    residual_embedding, leakage_node_ids = self.remove_concurrent_source_leakage(audio_observations[audio_idx], best_node_id)

                    if residual_embedding is not None:
                        residual_label, residual_confidence, residual_scores, residual_cosines = self.classify_audio_embedding(
                            residual_embedding,
                            presence_embedding=audio_observations[audio_idx]['audioclip_embeddings']
                        )

                        self.get_logger().info(
                            f"Leakage obs={audio_observations[audio_idx]['audio_obs_id']}: "
                            f"removed content of audio nodes {leakage_node_ids}, "
                            f"label {audio_observations[audio_idx]['raw_label']} -> {residual_label}, "
                            f"remaining cosines={np.round(residual_cosines, 4).tolist()}"
                        )

                        audio_observations[audio_idx]['label'] = residual_label
                        audio_observations[audio_idx]['label_confidence'] = residual_confidence
                        audio_observations[audio_idx]['label_scores'] = residual_scores

                    audio_node_id = -1
                    if best_node_id is None:
                        # create new node
                        audio_node_id = int(self.audio_node_id)
                        self.create_new_node(audio_observations[audio_idx])

                        self.get_logger().warning(
                            f"Creating new audio node {audio_node_id}: "
                            f"obs={audio_observations[audio_idx]['audio_obs_id']}, "
                            f"label={audio_observations[audio_idx]['label']}, "
                            f"ODAS={audio_observations[audio_idx]['odas_source_id']}, "
                            f"channel={audio_observations[audio_idx]['channel_idx']}, "
                            f"candidate_costs={assignment['candidate_costs']}, "
                            f"rejected={assignment['rejected']}"
                        )
                    else:
                        # update existing node
                        audio_node_id = int(best_node_id)
                        node = self.audio_graph_nodes[audio_node_id]

                        # Accumulate the label evidence with a forgetting
                        # factor so that an early misclassification, or a
                        # change of the sound, does not fix the label forever.
                        for stored_label in list(node['label_scores'].keys()):
                            node['label_scores'][stored_label] *= self.audio_label_score_decay

                        for observed_label, observed_score in audio_observations[audio_idx]['label_scores'].items():
                            node['label_scores'][observed_label] = node['label_scores'].get(observed_label, 0.0) + float(observed_score)

                        node['label'] = max(node['label_scores'], key=node['label_scores'].get)

                        total_label_score = sum(node['label_scores'].values())

                        node['label_confidence'] = node['label_scores'][node['label']] / max(total_label_score, 1e-9)
                        node['audio_obs_id'] = int(audio_observations[audio_idx]['audio_obs_id'])
                        node['observation_count'] = int(node.get('observation_count', 1)) + 1

                        current_source_id = int(audio_observations[audio_idx]["odas_source_id"])
                        current_observation_end_ns = int(audio_observations[audio_idx]["end_ns"])

                        node["odas_source_ids"].add(current_source_id)
                        node["odas_source_last_seen_ns"][current_source_id] = current_observation_end_ns
                        node["latest_odas_source_id"] = current_source_id

                        source_id_cutoff_ns = current_observation_end_ns - int(self.odas_source_id_priority_timeout_s * 1e9)

                        for stored_source_id, last_seen_ns in list(node["odas_source_last_seen_ns"].items()):
                            if int(last_seen_ns) < source_id_cutoff_ns:
                                del node["odas_source_last_seen_ns"][stored_source_id]

                        node['latest_channel_idx'] = audio_observations[audio_idx]['channel_idx']
                        node['last_seen_ns'] = audio_observations[audio_idx]['end_ns']
                        node['sample_rate'] = audio_observations[audio_idx]['sample_rate']
                        node['duration_sec'] = audio_observations[audio_idx]['duration_sec']
                        node['odas_directions'] = audio_observations[audio_idx]['odas_directions'].copy()
                        node['audio'] = audio_observations[audio_idx]['audio'].copy()

                        # Smooth the node embedding instead of replacing it, so
                        # that one atypical clip does not change the identity
                        # that later clips are compared against.
                        smoothing = float(self.audio_node_embedding_smoothing)
                        blended_embedding = smoothing * np.asarray(node['audioclip_embeddings'], dtype=np.float32) \
                            + (1.0 - smoothing) * audio_observations[audio_idx]['audioclip_embeddings']
                        blended_norm = float(np.linalg.norm(blended_embedding))

                        if blended_norm > 1e-9:
                            node['audioclip_embeddings'] = (blended_embedding / blended_norm).astype(np.float32)
                        else:
                            node['audioclip_embeddings'] = audio_observations[audio_idx]['audioclip_embeddings'].copy()

                        node['active'] = True
                        node['latest_raw_label'] = str(audio_observations[audio_idx]['raw_label'])

                    audio_observations[audio_idx]['audio_node_id'] = int(audio_node_id)
                    assigned_node_ids.append(audio_node_id)

                    # TODO: associate audio nodes to visual nodes
                    # Get geometrically feasible visual candidates that fall inside the sound direction cone
                    visual_candidates, geometry_stats, closest_object_debug, geometry_evaluated = self.find_geometric_candidates(
                        audio_observations[audio_idx].get('odas_directions', [])
                    )

                    if geometry_evaluated:
                        if self.get_logger().is_enabled_for(LoggingSeverity.INFO):
                            self.get_logger().info(
                                f"Geometry obs="
                                f"{audio_observations[audio_idx]['audio_obs_id']}: "
                                f"directions="
                                f"{geometry_stats['direction_count']}, "
                                f"sampled="
                                f"{geometry_stats['sampled_direction_count']}, "
                                f"tf_failures="
                                f"{geometry_stats['tf_failures']}, "
                                f"missing_states="
                                f"{geometry_stats['missing_visual_states']}, "
                                f"tested_states="
                                f"{geometry_stats['tested_object_states']}, "
                                f"behind="
                                f"{geometry_stats['behind_direction']}, "
                                f"outside_cone="
                                f"{geometry_stats['outside_cone']}, "
                                f"inside_cone="
                                f"{geometry_stats['inside_cone']}, "
                                f"insufficient_support="
                                f"{geometry_stats['insufficient_support']}, "
                                f"returned={len(visual_candidates)}"
                            )

                    if closest_object_debug is None:
                        self.get_logger().info(
                            f"Closest geometry obs="
                            f"{audio_observations[audio_idx]['audio_obs_id']}: "
                            f"no comparable visual object state"
                        )
                    else:
                        debug = closest_object_debug

                        self.get_logger().info(
                            f"Closest geometry obs="
                            f"{audio_observations[audio_idx]['audio_obs_id']}: "
                            f"object={debug['world_object_id']}, "
                            f"angle={debug['angle_deg']:.1f} deg, "
                            f"distance={debug['object_distance_m']:.2f} m, "
                            f"forward={debug['forward_distance_m']:.2f} m, "
                            f"perpendicular="
                            f"{debug['perpendicular_distance_m']:.2f} m, "
                            f"allowed={debug['allowed_distance_m']:.2f} m"
                        )

                    # Narrow down the candidate list by comparing all modalities together with AudioCLIP
                    audioclip_candidates = self.score_visual_candidates(audio_observations[audio_idx], audio_features[audio_idx], audio_node_id, visual_candidates)

                    audio_observations[audio_idx]['geometric_visual_candidates'] = visual_candidates
                    audio_observations[audio_idx]['semantic_visual_candidates'] = audioclip_candidates

                    # Update associated visual-to audio edges
                    audio_node = self.audio_graph_nodes[audio_node_id]
                    audio_node['latest_visual_candidates'] = audioclip_candidates
                    audio_node['search_cone_origins_map'] = geometry_stats.get('cone_origins_map')
                    audio_node['search_cone_directions_map'] = geometry_stats.get('cone_directions_map')

                    accepted_id = None
                    accepted_similarity = None
                    accepted = False

                    eligible_candidates = [candidate for candidate in audioclip_candidates if candidate['semantically_eligible']]

                    if not visual_candidates:
                        status = 'no_geometric_candidate'
                    elif not audioclip_candidates:
                        status = 'no_visual_crop'
                    elif not eligible_candidates:
                        # Objects lie in the sound direction, but none of them
                        # looks like a source of this sound.
                        status = 'semantic_mismatch'
                    else:
                        top_candidate = eligible_candidates[0]
                        top_association_score = float(top_candidate['association_score'])

                        if len(eligible_candidates) > 1:
                            second_association_score = float(eligible_candidates[1]['association_score'])
                            association_margin = top_association_score - second_association_score
                        else:
                            association_margin = float('inf')

                        top_candidate['association_margin'] = association_margin
                        required_margin = self.minimum_association_score_relative_margin * top_association_score

                        if top_association_score > 0.0 and association_margin >= required_margin:
                            accepted_id = int(top_candidate['world_object_id'])
                            accepted_similarity = float(top_candidate['smoothed_similarity'])
                            accepted = True
                            status = 'semantic_candidate'
                        else:
                            status = 'ambiguous'

                    history_entry = {
                        'audio_obs_id': int(audio_observations[audio_idx]['audio_obs_id']),
                        'start_ns': int(audio_observations[audio_idx]['start_ns']),
                        'end_ns': int(audio_observations[audio_idx]['end_ns']),
                        'accepted_world_object_id': accepted_id,
                        'accepted': accepted,
                        'latest_status': status,
                        'candidates': [
                            {
                                'world_object_id': int(candidate['world_object_id']),
                                'match_ratio': float(candidate['match_ratio']),
                                'visual_label': str(candidate['visual_label']),
                                'audio_image_similarity': float(candidate['audio_image_similarity']),
                                'centered_similarity': float(candidate['centered_similarity']),
                                'semantically_eligible': bool(candidate['semantically_eligible']),
                                'association_score': float(candidate['association_score'])
                            }
                            for candidate in audioclip_candidates
                        ]
                    }

                    audio_node['candidate_history'].append(history_entry)
                    audio_node['latest_visual_grounding_status'] = status

                    existing_association = audio_node.get('associated_world_object_id')
                    supports_existing = accepted and existing_association is not None and int(existing_association) == int(accepted_id)

                    if existing_association is None:
                        audio_node['consecutive_visual_misses'] = 0
                        audio_node['visual_grounding_status'] = status
                    elif supports_existing:
                        audio_node['consecutive_visual_misses'] = 0
                        audio_node['visual_grounding_status'] = 'associated'
                    else:
                        # The associated object was not supported by this clip.
                        # A single deviating clip neither removes the edge nor
                        # changes the persistent status; repeated ones do.
                        audio_node['consecutive_visual_misses'] += 1

                        if audio_node['consecutive_visual_misses'] >= self.maximum_consecutive_visual_misses:
                            audio_node['visual_grounding_status'] = 'lost_visual'

                    if accepted:
                        recent_history = list(audio_node['candidate_history'])
                        accepted_history = [entry for entry in recent_history if entry["accepted"]]
                        accepted_support_count = sum(1 for entry in accepted_history if entry['accepted_world_object_id'] == int(accepted_id))
                        if accepted_history:
                            accepted_support_ratio = float(accepted_support_count) / float(len(accepted_history))
                        else:
                            accepted_support_ratio = 0.0
                        edge_key = (int(audio_node_id), int(accepted_id), 'audio_visual')

                        # The edge collects evidence from its first acceptance,
                        # but it only becomes active once it is confirmed.
                        if edge_key not in self.audio_visual_edges:
                            self.audio_visual_edges[edge_key] = {
                                'audio_node_id': int(audio_node_id),
                                'world_object_id': int(accepted_id),
                                'type': 'audio_visual',
                                'first_seen_ns': int(audio_observations[audio_idx]['start_ns']),
                                'last_seen_ns': int(audio_observations[audio_idx]['end_ns']),
                                'support_count': 0,
                                'support_ratio': 0.0,
                                'latest_centered_similarity': accepted_similarity,
                                'recent_evidence': deque(maxlen=10),
                                'active': False,
                                'confirmed': False
                            }

                        edge = self.audio_visual_edges[edge_key]

                        edge['last_seen_ns'] = int(audio_observations[audio_idx]['end_ns'])
                        edge['support_count'] += 1
                        edge['support_ratio'] = accepted_support_ratio
                        edge['latest_centered_similarity'] = accepted_similarity
                        edge['recent_evidence'].append({
                            'audio_obs_id': int(audio_observations[audio_idx]['audio_obs_id']),
                            'timestamp_ns': int(audio_observations[audio_idx]['end_ns']),
                            'centered_similarity': float(accepted_similarity),
                            'match_ratio': float(top_candidate['match_ratio'])
                        })

                        if existing_association is None or supports_existing:
                            required_support_count = self.minimum_edge_support_count
                            required_support_ratio = self.minimum_edge_support_ratio
                        else:
                            required_support_count = self.minimum_switch_support_count
                            required_support_ratio = self.minimum_switch_support_ratio

                        confirmed = accepted_support_count >= required_support_count and accepted_support_ratio >= required_support_ratio

                        if confirmed:
                            edge['confirmed'] = True

                            audio_node['visual_grounding_status'] = 'associated'
                            audio_node['associated_world_object_id'] = accepted_id
                            audio_node['consecutive_visual_misses'] = 0

                    # An audio node has at most one active edge: the confirmed
                    # edge to its currently associated visual object.
                    associated_world_object_id = audio_node.get('associated_world_object_id')
                    visually_grounded = audio_node['visual_grounding_status'] == 'associated' and associated_world_object_id is not None

                    for node_edge in self.audio_visual_edges.values():
                        if int(node_edge['audio_node_id']) != int(audio_node_id):
                            continue

                        node_edge['active'] = bool(
                            visually_grounded
                            and node_edge.get('confirmed', False)
                            and int(node_edge['world_object_id']) == int(associated_world_object_id)
                        )

                    self.audio_graph_nodes[audio_node_id]['past_observations'].append(audio_observations[audio_idx].copy())

                    # (object id, visual class, raw audio-image cosine, per-crop
                    #  baseline, centred cosine, eligible, match ratio, joint score)
                    candidate_summaries = [
                        (
                            candidate['world_object_id'],
                            candidate['visual_label'],
                            'raw=%.3f' % candidate['audio_image_similarity'],
                            'baseline=%.3f' % candidate['baseline_similarity'],
                            'centered=%.3f' % candidate['centered_similarity'],
                            'smoothed=%.3f(n=%d)' % (candidate['smoothed_similarity'], candidate['evidence_count']),
                            'eligible=%s' % candidate['semantically_eligible'],
                            'ratio=%.2f' % candidate['match_ratio'],
                            'score=%.4f' % candidate['association_score'],
                        )
                        for candidate in audioclip_candidates
                    ]
                    audio_node = self.audio_graph_nodes[audio_node_id]

                    self.get_logger().info(
                        f"Audio observation "
                        f"{audio_observations[audio_idx]['audio_obs_id']}: "
                        f"audio_node={audio_node_id}, "
                        f"audio_assignment={association_mode}, "
                        f"ODAS="
                        f"{audio_observations[audio_idx]['odas_source_id']}, "
                        f"channel="
                        f"{audio_observations[audio_idx]['channel_idx']}, "
                        f"observation_label="
                        f"{audio_observations[audio_idx]['label']}, "
                        f"persistent_label="
                        f"{audio_node['label']}, "
                        f"geometric_candidates="
                        f"{len(visual_candidates)}, "
                        f"semantic_candidates="
                        f"{candidate_summaries}, "
                        f"latest_status="
                        f"{audio_node['latest_visual_grounding_status']}, "
                        f"persistent_status="
                        f"{audio_node['visual_grounding_status']}, "
                        f"associated_object="
                        f"{audio_node['associated_world_object_id']}, "
                        f"visual_misses="
                        f"{audio_node['consecutive_visual_misses']}"
                    )
                    
                    # visualize classification results (temporarily before creating and visualizing audio graph nodes)
                    # text_marker = Marker()
                    # text_marker.header = sss_header
                    # text_marker.ns = "audioclip_class_text"
                    # text_marker.id = audio_idx
                    # text_marker.type = Marker.TEXT_VIEW_FACING
                    # text_marker.action = Marker.ADD

                    # text_marker.pose.position.x = float(offset_text)
                    # text_marker.pose.position.y = float(offset_text)
                    # text_marker.pose.position.z = float(offset_text)
                    # text_marker.pose.orientation.w = 1.0
                    # offset_text -= 0.1

                    # text_marker.scale.z = 0.11

                    # text_marker.color.r = 0.318
                    # text_marker.color.g = 0.749
                    # text_marker.color.b = 0.212
                    # text_marker.color.a = 1.0
                    # text_marker.text = f'{query + results}'
                    # marker_array.markers.append(text_marker)

                    # sf.write(f'/ros2_ws/src/phd_semantic_nav/phd_semantic_nav/audio_out_samples/out_{nanosec}_{source_counter}.wav', audio[audio_idx, 0].numpy(), 44100)
                    # avg_activity = 0.0
                    # for element in sstlist[0][0][source_counter:source_counter + sstlist[0][2][audio_idx]]:
                    #     avg_activity += element.activity
                    # avg_activity /= len(sstlist[0][0][source_counter:source_counter + sstlist[0][2][audio_idx]])
                    # self.get_logger().info(f"Average activity: {avg_activity}")
                    # self.get_logger().info(f"Sstlist len: {len(sstlist[0][0])}")
                    # self.get_logger().info(f"Sstlist i: {sstlist[0][1]}")
                    # self.get_logger().info(f"Sstlist stride: {sstlist[0][2]}")

                    # The scores above are those of the clip as recorded. Say so
                    # when the label was taken after leakage removal instead.
                    classification_text = classification_texts[audio_idx]
                    if audio_observations[audio_idx]['label'] != audio_observations[audio_idx]['raw_label']:
                        classification_text += f"  [as recorded; label after leakage removal: {audio_observations[audio_idx]['label']}]"

                    self.get_logger().info(f"\033[95m{classification_text}\033[0m")
                    source_counter += 1
                    # source_counter += sstlist[0][2][audio_idx]
                
                # check if sound sources are still active
                if audio_observations:
                    current_audio_time_ns = max(int(observation["end_ns"]) for observation in audio_observations)
                    self.mark_audio_node_activity(current_audio_time_ns)

                # visualize audio graph nodes (for now, only for a fixed position in map along the sst direction)
                self.get_logger().info(f"Audio nodes: {len(list(self.audio_graph_nodes.values()))}")
                audio_graph_marker_array = MarkerArray()

                # clear the previous audio graph visualization
                delete_marker = Marker()
                delete_marker.header.stamp = sss_header.stamp
                delete_marker.header.frame_id = "walp/map"
                delete_marker.action = Marker.DELETEALL
                audio_graph_marker_array.markers.append(delete_marker)

                audio_display_positions = {}

                for node in self.audio_graph_nodes.values():
                    if not node.get("active", False): continue

                    directions = node.get('odas_directions', [])
                    if not directions: continue

                    # use midpoint of the direction list
                    direction_state = directions[len(directions) // 2]

                    timestamp_ns = int(direction_state["timestamp_ns"])
                    direction_mic = np.asarray(direction_state["direction_mic"], dtype=np.float64).copy()
                    direction_norm = float(np.linalg.norm(direction_mic))

                    if direction_norm < 1e-9: continue
                    direction_mic /= direction_norm

                    try:
                        mic_to_map = self.tf_buffer.lookup_transform(
                            "walp/map",
                            "box_mic",
                            Time(nanoseconds=timestamp_ns),
                            timeout=Duration(seconds=0.1)
                        )
                    except tf2_ros.TransformException as error:
                        self.get_logger().warning(f"Cannot visualize audio node {node['audio_node_id']}: {error}")
                        continue

                    translation = mic_to_map.transform.translation
                    mic_position_map = np.array([translation.x, translation.y, translation.z], dtype=np.float64)
                    rotation_matrix = self.quaternion_to_rotation_matrix(mic_to_map.transform.rotation)

                    # rotate to map frame
                    direction_map = rotation_matrix @ direction_mic
                    map_direction_norm = float(np.linalg.norm(direction_map))

                    if map_direction_norm < 1e-9: continue

                    direction_map /= map_direction_norm

                    # fixed marker position since audio not yet matched with a visual object
                    display_position_map = mic_position_map + direction_map
                    audio_node_id = int(node["audio_node_id"])

                    audio_display_positions[audio_node_id] = np.array([
                            float(display_position_map[0]),
                            float(display_position_map[1]),
                            # float(display_position_map[2] + 1.5),
                            float(display_position_map[2]),
                        ],
                        dtype=np.float64
                    )

                    # audio node marker
                    node_marker = Marker()
                    node_marker.header.stamp = sss_header.stamp
                    node_marker.header.frame_id = "walp/map"
                    node_marker.ns = "audio_graph_nodes"
                    node_marker.id = audio_node_id
                    node_marker.type = Marker.SPHERE
                    node_marker.action = Marker.ADD

                    node_marker.pose.position.x = float(display_position_map[0])
                    node_marker.pose.position.y = float(display_position_map[1])
                    # node_marker.pose.position.z = float(display_position_map[2] + 1.5)
                    node_marker.pose.position.z = float(display_position_map[2])
                    node_marker.pose.orientation.w = 1.0

                    node_marker.scale.x = 0.30
                    node_marker.scale.y = 0.30
                    node_marker.scale.z = 0.30

                    node_marker.color.r = 0.95
                    node_marker.color.g = 0.20
                    node_marker.color.b = 0.75
                    node_marker.color.a = 1.0

                    audio_graph_marker_array.markers.append(node_marker)

                    # audio node text
                    text_marker = Marker()
                    text_marker.header.stamp = sss_header.stamp
                    text_marker.header.frame_id = "walp/map"
                    text_marker.ns = "audio_graph_node_text"
                    text_marker.id = audio_node_id
                    text_marker.type = Marker.TEXT_VIEW_FACING
                    text_marker.action = Marker.ADD

                    text_marker.pose.position.x = float(display_position_map[0])
                    text_marker.pose.position.y = float(display_position_map[1])
                    # text_marker.pose.position.z = float(display_position_map[2] + 1.5 + 0.3)
                    text_marker.pose.position.z = float(display_position_map[2] + 0.3)
                    text_marker.pose.orientation.w = 1.0

                    text_marker.scale.z = 0.16
                    text_marker.scale.x = 0.16

                    text_marker.color.r = 0.318
                    text_marker.color.g = 0.749
                    text_marker.color.b = 0.212
                    text_marker.color.a = 1.0

                    source_ids_text = ",".join(str(source_id) for source_id in sorted(node["odas_source_ids"]))

                    text_marker.text = (
                        f"{node['label']}\n"
                        f"{float(node['label_confidence']):.2f}\n"
                        # f"ODAS IDs={source_ids_text}"
                    )

                    audio_graph_marker_array.markers.append(text_marker)

                # Visualize the search cones of the latest clip of every
                # active audio node, flattened onto the horizontal plane.
                if self.visualize_cones_flag:
                    for node in self.audio_graph_nodes.values():
                        if not node.get("active", False): continue

                        cone_marker = self.build_search_cone_marker(node, sss_header.stamp)

                        if cone_marker is not None:
                            audio_graph_marker_array.markers.append(cone_marker)

                # Visualize audio-to-visual node association edges
                audio_visual_edge_marker = Marker()

                audio_visual_edge_marker.header.stamp = sss_header.stamp
                audio_visual_edge_marker.header.frame_id = "walp/map"
                audio_visual_edge_marker.ns = "audio_visual_edges"
                audio_visual_edge_marker.id = 0
                audio_visual_edge_marker.type = Marker.LINE_LIST
                audio_visual_edge_marker.action = Marker.ADD
                audio_visual_edge_marker.pose.orientation.w = 1.0

                audio_visual_edge_marker.scale.x = 0.04
                audio_visual_edge_marker.color.r = 1.0
                audio_visual_edge_marker.color.g = 0.85
                audio_visual_edge_marker.color.b = 0.10
                audio_visual_edge_marker.color.a = 1.0

                with self.wo_lock:
                    visual_node_snapshot = {
                        int(world_object_id): {
                            'position_map': np.asarray(visual_node['position_map'], dtype=np.float64).copy(),
                            'active': bool(visual_node.get('active', False))
                        }
                        for world_object_id, visual_node in self.visual_graph_nodes.items()
                    }

                for edge in self.audio_visual_edges.values():
                    if edge.get('type') != 'audio_visual': continue
                    if not edge.get('confirmed', False): continue
                    if not edge.get('active', False): continue

                    edge_audio_node_id = int(edge['audio_node_id'])
                    edge_world_object_id = int(edge['world_object_id'])

                    audio_node = self.audio_graph_nodes.get(edge_audio_node_id)
                    visual_node = visual_node_snapshot.get(edge_world_object_id)

                    if audio_node is None or visual_node is None: continue
                    if not audio_node.get('active', False): continue
                    if audio_node.get('visual_grounding_status') != 'associated':
                        continue

                    if audio_node.get('associated_world_object_id') != edge_world_object_id:
                        continue

                    if not visual_node['active']:
                        continue

                    audio_position = audio_display_positions.get(edge_audio_node_id)

                    if audio_position is None: continue

                    visual_position = visual_node['position_map']

                    audio_point = Point()
                    audio_point.x = float(audio_position[0])
                    audio_point.y = float(audio_position[1])
                    audio_point.z = float(audio_position[2])

                    visual_point = Point()
                    visual_point.x = float(visual_position[0])
                    visual_point.y = float(visual_position[1])
                    visual_point.z = float(visual_position[2])

                    audio_visual_edge_marker.points.append(audio_point)
                    audio_visual_edge_marker.points.append(visual_point)

                if audio_visual_edge_marker.points:
                    audio_graph_marker_array.markers.append(audio_visual_edge_marker)

                self.audio_graph_viz_pub.publish(audio_graph_marker_array)
                # self.sss_pub.publish(marker_array)

                # if audio_features.size(0) > 1:
                #     distances = cosine_similarity(audio_features.numpy())
                #     self.get_logger().info(f"\033[95mDistances: {distances}\033[0m")
                    # Clustering
                    # semantic_clusters = self.semantic_clustering.fit_predict(audio_features.numpy())
                    # if not np.all(semantic_clusters == -1):
                    #     self.get_logger().info(f"\033[92mSemantic clusters: {semantic_clusters}\033[0m")
                    # else:
                    #     self.get_logger().info(f"\033[91mSemantic clusters: {semantic_clusters}\033[0m")
            except Exception as e:
                self.get_logger().error(f"Inference error: {str(e)}\n{traceback.format_exc()}")
            finally:
                self.audioclip_q.task_done()

    @staticmethod
    def quaternion_to_rotation_matrix(quaternion):
        x = float(quaternion.x)
        y = float(quaternion.y)
        z = float(quaternion.z)
        w = float(quaternion.w)

        norm = np.sqrt(x * x + y * y + z * z + w * w)

        if norm < 1e-12:
            raise ValueError("Transform contains an invalid zero quaternion")

        x /= norm
        y /= norm
        z /= norm
        w /= norm

        return np.array(
            [
                [
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y - z * w),
                    2.0 * (x * z + y * w),
                ],
                [
                    2.0 * (x * y + z * w),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z - x * w),
                ],
                [
                    2.0 * (x * z - y * w),
                    2.0 * (y * z + x * w),
                    1.0 - 2.0 * (x * x + y * y),
                ],
            ],
            dtype=np.float64,
        )

def main(args=None):
    rclpy.init(args=args)

    subscriber = AudioCLIPSub()

    try:
        rclpy.spin(subscriber)
    except KeyboardInterrupt:
        if rclpy.ok():
            subscriber.get_logger().info('Shutting down...')
    finally:
        if rclpy.ok():
            subscriber.destroy_node()
            rclpy.shutdown()

if __name__ == '__main__':
    main()