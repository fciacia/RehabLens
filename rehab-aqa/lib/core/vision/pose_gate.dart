// pose_gate.dart
// Is this ML Kit pose a person? ML Kit always fits a skeleton to *something*: in the
// phone test of 4 Dec 2026 (15:11:28) it put one on an object for 14 s, and the app
// counted squats from it. On those frames the skeleton was tiny (body scale 5-40 px on
// a 480p image vs ~90+ px for the user), jumped about (mid-hip moved 0.4 body lengths
// per frame vs 0.01-0.06) and arrived at ~10 fps. A real person is big, steady and
// tracked at the camera rate.
//
// The gate locks on after [lockFrames] consecutive frames that are big enough, close
// in time and agree in place and size; while locked it follows the body as long as
// each frame stays near the last one and about the same size. Anything else unlocks
// it. A frame is shown and used only while locked. Twin: ml/rehab/pose_gate.py.
//
// Body scale = max(torso, shoulder width, mean shin length): bending into a squat
// shortens the torso in the image (90 -> 23 px at the bottom of a deep squat) but not
// the shoulders or shins, so the scale stays steady through a rep.

import 'dart:math' as math;

/// 2D image points the gate needs (pixels).
class GatePoints {
  const GatePoints({
    required this.lShoulder,
    required this.rShoulder,
    required this.lHip,
    required this.rHip,
    required this.lKnee,
    required this.rKnee,
    required this.lAnkle,
    required this.rAnkle,
  });
  final math.Point<double> lShoulder, rShoulder, lHip, rHip, lKnee, rKnee, lAnkle, rAnkle;

  math.Point<double> get midHip => _mid(lHip, rHip);
  math.Point<double> get midShoulder => _mid(lShoulder, rShoulder);

  double get scale => math.max(
        math.max(midHip.distanceTo(midShoulder), lShoulder.distanceTo(rShoulder)),
        (lKnee.distanceTo(lAnkle) + rKnee.distanceTo(rAnkle)) / 2,
      );

  static math.Point<double> _mid(math.Point<double> a, math.Point<double> b) =>
      math.Point((a.x + b.x) / 2, (a.y + b.y) / 2);
}

class PoseGate {
  PoseGate({
    this.minScaleFrac = 0.06,
    this.lockFrames = 5,
    this.lockMaxDtMs = 150,
    this.lockJump = 0.25,
    this.lockSizeChange = 0.3,
    this.holdMs = 500,
    this.trackJump = 0.5,
    this.trackMinSize = 0.5,
    this.trackMaxSize = 2.0,
  });

  /// Smallest body scale to lock on, as a fraction of the image's long side.
  final double minScaleFrac;
  final int lockFrames;
  final int lockMaxDtMs;
  /// Lock-on: largest mid-hip move between frames, in body scales.
  final double lockJump;
  /// Lock-on: largest relative change of body scale between frames.
  final double lockSizeChange;
  /// Locked: largest gap since the last accepted frame.
  final int holdMs;
  /// Locked: largest mid-hip move from the last accepted frame, in reference scales.
  final double trackJump;
  /// Locked: body scale must stay within these multiples of the reference.
  final double trackMinSize, trackMaxSize;

  final _run = <({int t, math.Point<double> hip, double s})>[];
  bool _locked = false;
  double _ref = 0;
  int _lastT = 0;
  math.Point<double> _lastHip = const math.Point(0, 0);

  bool get locked => _locked;

  void reset() {
    _run.clear();
    _locked = false;
  }

  /// Whether the pose at [tMs] is the tracked person. [imageLongSide] in pixels.
  bool accept(int tMs, GatePoints p, double imageLongSide) {
    final hip = p.midHip, s = p.scale;
    if (_locked) {
      if (tMs - _lastT <= holdMs &&
          hip.distanceTo(_lastHip) <= trackJump * _ref &&
          s >= trackMinSize * _ref &&
          s <= trackMaxSize * _ref) {
        _lastT = tMs;
        _lastHip = hip;
        _ref = 0.9 * _ref + 0.1 * s;
        return true;
      }
      _locked = false;
      _run.clear();
    }
    final big = s >= minScaleFrac * imageLongSide;
    if (!big) {
      _run.clear();
      return false;
    }
    if (_run.isNotEmpty) {
      final prev = _run.last;
      final ok = tMs - prev.t <= lockMaxDtMs &&
          hip.distanceTo(prev.hip) <= lockJump * s &&
          (s - prev.s).abs() <= lockSizeChange * prev.s;
      if (!ok) _run.clear();
    }
    _run.add((t: tMs, hip: hip, s: s));
    if (_run.length < lockFrames) return false;
    final sizes = _run.map((r) => r.s).toList()..sort();
    _ref = sizes[sizes.length ~/ 2];
    _locked = true;
    _lastT = tMs;
    _lastHip = hip;
    _run.clear();
    return true;
  }
}
