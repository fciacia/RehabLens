// pose_frame.dart
// One camera frame reduced to the 12 shared joints, in the canonical frame
// used by preprocessing (right-handed, y up). Mirrors rehab.preprocess.to_canonical
// for source "mlkit": (x, y, z) in ML Kit image units -> (x, -y, -z).

import 'dart:typed_data';

import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';

/// BlazePose / ML Kit indices of the extra points used by the form rules
/// (ml/rehab/extra_joints.py EXTRA: head = nose, left / right foot index = toes).
const extraMlkitIndex = [0, 31, 32];

/// Names of the extra points, in [extraMlkitIndex] order (log columns).
const extraPointNames = ['head', 'l_toe', 'r_toe'];

class RawPoseFrame {
  const RawPoseFrame(
      {required this.tMs, required this.xyz, required this.conf, this.extra, this.extraConf});

  /// Builds a frame from ML Kit landmarks. [mlkitIndex] is the spec's
  /// BlazePose index for each shared joint. A missing landmark gets confidence 0.
  /// [zScale] is the spec's z_scale (depth is on a larger scale than x, y).
  factory RawPoseFrame.fromMlKit(
    Map<PoseLandmarkType, PoseLandmark> landmarks,
    int tMs,
    List<int> mlkitIndex, {
    double zScale = 1.0,
  }) {
    final xyz = Float64List(mlkitIndex.length * 3);
    final conf = Float64List(mlkitIndex.length);
    for (var j = 0; j < mlkitIndex.length; j++) {
      final lm = landmarks[PoseLandmarkType.values[mlkitIndex[j]]];
      if (lm == null) continue;
      xyz[j * 3] = lm.x;
      xyz[j * 3 + 1] = -lm.y;
      xyz[j * 3 + 2] = -lm.z * zScale;
      conf[j] = lm.likelihood;
    }
    final extra = Float64List(extraMlkitIndex.length * 3);
    final extraConf = Float64List(extraMlkitIndex.length);
    for (var e = 0; e < extraMlkitIndex.length; e++) {
      final lm = landmarks[PoseLandmarkType.values[extraMlkitIndex[e]]];
      if (lm == null) continue;
      extra[e * 3] = lm.x;
      extra[e * 3 + 1] = -lm.y;
      extra[e * 3 + 2] = -lm.z * zScale;
      extraConf[e] = lm.likelihood;
    }
    return RawPoseFrame(tMs: tMs, xyz: xyz, conf: conf, extra: extra, extraConf: extraConf);
  }

  /// Timestamp in milliseconds (camera time when available).
  final int tMs;

  /// 12 joints x (x, y, z), joint-major, canonical frame.
  final Float64List xyz;

  /// Per-joint confidence in [0, 1] (ML Kit inFrameLikelihood).
  final Float64List conf;

  /// Extra points ([extraMlkitIndex]: head, left toe, right toe) x (x, y, z), same
  /// frame as [xyz], for the form rules only; null when not available.
  final Float64List? extra;
  final Float64List? extraConf;
}
