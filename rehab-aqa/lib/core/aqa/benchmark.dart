// benchmark.dart
// E3a latency on the phone: time the per-rep work after pose detection
// (window -> preprocessing -> model) on a synthetic repetition, many times per
// exercise. Pose detection itself is per frame and runs while the person moves;
// its rate is visible in the frame log (aqa_log.dart).

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ryo/core/aqa/aqa_classifier.dart';
import 'package:ryo/core/aqa/pose_frame.dart';
import 'package:ryo/core/aqa/preprocess.dart';
import 'package:ryo/core/aqa/preprocess_spec.dart';

class LatencyResult {
  const LatencyResult(this.exercise, this.variant, this.medianMs, this.p95Ms, this.n);

  final String exercise;
  final String variant;
  final double medianMs;
  final double p95Ms;
  final int n;
}

/// A synthetic squat-like rep: 3 s at 30 fps, side view, knees and hips bending.
List<RawPoseFrame> syntheticRep({int frames = 105}) {
  final out = <RawPoseFrame>[];
  for (var i = 0; i < frames; i++) {
    final ph = math.max(0.0, math.sin(math.pi * (i - 15) / (frames - 15)));
    final bend = 70 * ph * math.pi / 180;
    final xyz = Float64List(36);
    void set(int j, double x, double y, double z) {
      xyz[j * 3] = x;
      xyz[j * 3 + 1] = y;
      xyz[j * 3 + 2] = z;
    }

    for (final s in [0, 1]) {
      final dx = s == 0 ? 20.0 : -20.0;
      final hipY = 900 - 300 * ph;
      set(6 + s, dx, hipY, 0);
      set(8 + s, dx, hipY - 450 * math.cos(bend), 450 * math.sin(bend));
      set(10 + s, dx, 0, 0);
      set(0 + s, dx * 2, hipY + 550, -200 * ph);
      set(2 + s, dx * 2.5, hipY + 300, -150 * ph);
      set(4 + s, dx * 2.5, hipY + 60, -100 * ph);
    }
    out.add(RawPoseFrame(tMs: i * 33, xyz: xyz, conf: Float64List.fromList(List.filled(12, 0.99))));
  }
  return out;
}

Future<List<LatencyResult>> runLatencyBenchmark(PreprocessSpec spec, {bool useInt8 = true, int n = 100}) async {
  final frames = syntheticRep();
  final joints = [for (final f in frames) f.xyz];
  final conf = [for (final f in frames) f.conf.toList()];
  final tMs = [for (final f in frames) f.tMs.toDouble()];
  final clf = AqaClassifier(spec, useInt8: useInt8);
  final out = <LatencyResult>[];
  for (final ex in spec.exercises.keys) {
    await clf.load(ex);
    final times = <double>[];
    var variant = '';
    for (var i = 0; i < n + 5; i++) {
      final sw = Stopwatch()..start();
      final pre = preprocessRep(joints, spec, conf: conf, tMs: tMs, startMs: 15 * 33.0,
          quality: spec.exercises[ex]?.quality);
      if (pre.rejected) break;
      final v = clf.classify(ex, pre);
      sw.stop();
      variant = v.variant;
      if (i >= 5) times.add(sw.elapsedMicroseconds / 1000); // first 5 = warm-up
    }
    if (times.isEmpty) continue;
    times.sort();
    double q(double p) => times[((times.length - 1) * p).round()];
    out.add(LatencyResult(ex, variant, q(0.5), q(0.95), times.length));
  }
  clf.close();
  return out;
}
