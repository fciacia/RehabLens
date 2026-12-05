import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:ryo/core/vision/pose_gate.dart';

/// A front-on body: mid-hip at (cx, cy), [torso] px from hip to shoulders (shrinks
/// when bending into a squat), shoulders [sw] px wide, shins [shin] px long.
GatePoints body(double cx, double cy, {double torso = 90, double sw = 70, double shin = 80}) {
  math.Point<double> p(double x, double y) => math.Point(cx + x, cy + y);
  return GatePoints(
    lShoulder: p(-sw / 2, -torso), rShoulder: p(sw / 2, -torso),
    lHip: p(-15, 0), rHip: p(15, 0),
    lKnee: p(-15, 60), rKnee: p(15, 60),
    lAnkle: p(-15, 60 + shin), rAnkle: p(15, 60 + shin),
  );
}

void main() {
  test('a person locks on after 5 frames and stays accepted through a deep squat', () {
    final g = PoseGate();
    final ok = <bool>[];
    for (var i = 0; i < 90; i++) {
      // 30 fps; frames 30-60 a squat: torso foreshortens 90 -> 23 px, hips drop 60 px
      final d = i >= 30 && i < 60 ? math.sin((i - 30) / 30 * math.pi) : 0.0;
      ok.add(g.accept(i * 33, body(240, 300 + 60 * d, torso: 90 - 67 * d), 640));
    }
    expect(ok.take(4), everyElement(isFalse));
    expect(ok.skip(4), everyElement(isTrue));
  });

  test('a skeleton on an object (small, jumping, ~10 fps) is never accepted', () {
    final g = PoseGate();
    final r = math.Random(1);
    for (var i = 0; i < 140; i++) {
      final s = 5 + r.nextDouble() * 35;
      final pts = body(200 + r.nextDouble() * 80, 300 + r.nextDouble() * 80, torso: s, sw: s * 0.8, shin: s * 0.9);
      expect(g.accept(i * 100, pts, 640), isFalse, reason: 'frame $i');
    }
  });

  test('a jump far from the tracked body unlocks the gate', () {
    final g = PoseGate();
    for (var i = 0; i < 10; i++) {
      g.accept(i * 33, body(240, 300), 640);
    }
    expect(g.locked, isTrue);
    expect(g.accept(330, body(500, 300), 640), isFalse);
    expect(g.locked, isFalse);
  });
}
