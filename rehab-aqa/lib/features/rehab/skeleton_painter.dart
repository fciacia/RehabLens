// skeleton_painter.dart
// Live skeleton over the camera preview, and the replay skeleton of a saved rep.

import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';

const _bones = <(PoseLandmarkType, PoseLandmarkType)>[
  (PoseLandmarkType.leftShoulder, PoseLandmarkType.rightShoulder),
  (PoseLandmarkType.leftShoulder, PoseLandmarkType.leftElbow),
  (PoseLandmarkType.leftElbow, PoseLandmarkType.leftWrist),
  (PoseLandmarkType.rightShoulder, PoseLandmarkType.rightElbow),
  (PoseLandmarkType.rightElbow, PoseLandmarkType.rightWrist),
  (PoseLandmarkType.leftShoulder, PoseLandmarkType.leftHip),
  (PoseLandmarkType.rightShoulder, PoseLandmarkType.rightHip),
  (PoseLandmarkType.leftHip, PoseLandmarkType.rightHip),
  (PoseLandmarkType.leftHip, PoseLandmarkType.leftKnee),
  (PoseLandmarkType.leftKnee, PoseLandmarkType.leftAnkle),
  (PoseLandmarkType.rightHip, PoseLandmarkType.rightKnee),
  (PoseLandmarkType.rightKnee, PoseLandmarkType.rightAnkle),
];

/// Landmarks to highlight for a cue feature (cue_engine.dart), as in proposal Fig. 7a.
Set<PoseLandmarkType> cueLandmarks(String? feature) => switch (feature) {
      'knee_min' || 'knee_max' || 'knee_range' || 'hip_below_knee' => const {
          PoseLandmarkType.leftKnee,
          PoseLandmarkType.rightKnee,
        },
      'hip_min' || 'pelvis_tilt' => const {PoseLandmarkType.leftHip, PoseLandmarkType.rightHip},
      'trunk_max' || 'trunk_flex' || 'side_tilt' => const {
          PoseLandmarkType.leftShoulder,
          PoseLandmarkType.rightShoulder,
          PoseLandmarkType.leftHip,
          PoseLandmarkType.rightHip,
        },
      'shoulder_max' => const {PoseLandmarkType.leftShoulder, PoseLandmarkType.rightShoulder},
      'elbow_min' => const {PoseLandmarkType.leftElbow, PoseLandmarkType.rightElbow},
      'hands_height' => const {PoseLandmarkType.leftWrist, PoseLandmarkType.rightWrist},
      'weight_shift' || 'heel_lift' || 'front_foot_sideways' => const {
          PoseLandmarkType.leftAnkle,
          PoseLandmarkType.rightAnkle,
        },
      'head_side' || 'head_fwd' => const {PoseLandmarkType.nose},
      _ => const {},
    };

/// Live landmarks (image pixels) drawn with the same cover-fill mapping as the preview.
class LiveSkeletonPainter extends CustomPainter {
  LiveSkeletonPainter(this.landmarks, this.imageSize, {this.minLikelihood = 0.5, this.color = Colors.cyanAccent, this.highlight = const {}});

  final Map<PoseLandmarkType, PoseLandmark> landmarks;
  final Size imageSize;
  final double minLikelihood;
  final Color color;

  /// Joints named by the last cue, drawn in red.
  final Set<PoseLandmarkType> highlight;

  Offset _project(PoseLandmark lm, Size canvas) {
    if (imageSize == Size.zero) return Offset(lm.x, lm.y);
    final scale = math.max(canvas.width / imageSize.width, canvas.height / imageSize.height);
    final ox = (imageSize.width * scale - canvas.width) / 2;
    final oy = (imageSize.height * scale - canvas.height) / 2;
    return Offset(lm.x * scale - ox, lm.y * scale - oy);
  }

  @override
  void paint(Canvas canvas, Size size) {
    final bone = Paint()
      ..color = color
      ..strokeWidth = 4
      ..strokeCap = StrokeCap.round;
    final dim = Paint()
      ..color = color.withValues(alpha: 0.25)
      ..strokeWidth = 3
      ..strokeCap = StrokeCap.round;
    final red = Paint()
      ..color = Colors.redAccent
      ..strokeWidth = 6
      ..strokeCap = StrokeCap.round;
    for (final (a, b) in _bones) {
      final la = landmarks[a], lb = landmarks[b];
      if (la == null || lb == null) continue;
      final ok = la.likelihood >= minLikelihood && lb.likelihood >= minLikelihood;
      final hot = ok && highlight.contains(a) && highlight.contains(b);
      canvas.drawLine(_project(la, size), _project(lb, size), hot ? red : (ok ? bone : dim));
    }
    final dot = Paint()..color = Colors.white;
    for (final lm in landmarks.values) {
      if (lm.likelihood < minLikelihood) continue;
      canvas.drawCircle(_project(lm, size), 3.5, dot);
    }
    final hotDot = Paint()..color = Colors.redAccent;
    for (final t in highlight) {
      final lm = landmarks[t];
      if (lm == null || lm.likelihood < minLikelihood) continue;
      canvas.drawCircle(_project(lm, size), 9, hotDot);
    }
  }

  @override
  bool shouldRepaint(LiveSkeletonPainter old) => 
      old.landmarks != landmarks || old.imageSize != imageSize || old.highlight != highlight;
}

// Shared-joint order: 0/1 shoulders, 2/3 elbows, 4/5 wrists, 6/7 hips, 8/9 knees, 10/11 ankles.
const _sharedBones = <(int, int)>[
  (0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7), (6, 7), (6, 8), (8, 10), (7, 9), (9, 11),
];

/// One frame of a saved rep (normalised joints, 12 x dims, y up), fitted to the canvas.
/// [view]: 'front' draws x / y, 'side' draws z / y (when 3D).
class ReplaySkeletonPainter extends CustomPainter {
  ReplaySkeletonPainter(this.frames, this.frame, {this.dims = 3, this.view = 'side', this.color = Colors.teal});

  final List<List<double>> frames;
  final int frame;
  final int dims;
  final String view;
  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    if (frames.isEmpty) return;
    final hAxis = view == 'side' && dims == 3 ? 2 : 0;
    // Fixed scale over the whole rep, so the body does not jump between frames.
    var minH = double.infinity, maxH = -double.infinity, minV = double.infinity, maxV = -double.infinity;
    for (final f in frames) {
      for (var j = 0; j < 12; j++) {
        minH = math.min(minH, f[j * dims + hAxis]);
        maxH = math.max(maxH, f[j * dims + hAxis]);
        minV = math.min(minV, f[j * dims + 1]);
        maxV = math.max(maxV, f[j * dims + 1]);
      }
    }
    final span = math.max(maxH - minH, maxV - minV);
    if (span <= 0) return;
    final scale = 0.85 * math.min(size.width, size.height) / span;
    final cx = size.width / 2, cy = size.height / 2;
    final mh = (minH + maxH) / 2, mv = (minV + maxV) / 2;
    final f = frames[frame.clamp(0, frames.length - 1)];
    Offset pt(int j) => Offset(cx + (f[j * dims + hAxis] - mh) * scale, cy - (f[j * dims + 1] - mv) * scale);
    final p = Paint()
      ..color = color
      ..strokeWidth = 5
      ..strokeCap = StrokeCap.round;
    for (final (a, b) in _sharedBones) {
      canvas.drawLine(pt(a), pt(b), p);
    }
    final dot = Paint()..color = color.withValues(alpha: 0.9);
    for (var j = 0; j < 12; j++) {
      canvas.drawCircle(pt(j), 5, dot);
    }
    // Head marker above the shoulders.
    final sh = (pt(0) + pt(1)) / 2, hip = (pt(6) + pt(7)) / 2;
    final up = sh - hip;
    final head = sh + up * 0.35;
    canvas.drawCircle(head, math.max(8, up.distance * 0.15), Paint()..color = color.withValues(alpha: 0.6));
  }

  @override
  bool shouldRepaint(ReplaySkeletonPainter old) => old.frame != frame || old.frames != frames || old.view != view;
}
