// aqa_session.dart
// Per-exercise pipeline for live use (plan Phase 5 data flow):
//   RawPoseFrame -> PoseBuffer + RepSegmenter -> window -> preprocessRep -> AqaClassifier
//   -> spec rules (a failed rule makes the rep incorrect)
// Emits one RepResult per detected repetition: a verdict, or a reject reason
// when the landmarks were too poor (the app then asks the user to move the phone).

import 'dart:async';
import 'dart:math' as math;

import 'package:ryo/core/aqa/aqa_classifier.dart';
import 'package:ryo/core/aqa/cue_engine.dart';
import 'package:ryo/core/aqa/pose_buffer.dart';
import 'package:ryo/core/aqa/pose_frame.dart';
import 'package:ryo/core/aqa/preprocess.dart';
import 'package:ryo/core/aqa/preprocess_spec.dart';
import 'package:ryo/core/aqa/rep_segmenter.dart';
import 'package:ryo/core/aqa/rules.dart';

class RepResult {
  const RepResult({
    required this.window,
    required this.pre,
    required this.verdict,
    required this.preprocessUs,
  });

  final RepWindow window;
  final PreprocessResult pre;

  /// Null when the repetition was rejected.
  final AqaVerdict? verdict;
  final int preprocessUs;

  bool get rejected => pre.rejected;
  int get totalUs => preprocessUs + (verdict?.inferenceUs ?? 0);
}

/// How the mid-hip moves during a window, in torso lengths (twin of
/// rehab.segmenter.body_motion): `drop`, the median hip height before [moveStartMs]
/// minus its lowest point after (y is up); `sideways`, the range of the hip's x over the
/// whole window. Both are divided by the median hip-to-shoulder height before. Null
/// without enough confident frames.
({double drop, double sideways})? bodyMotion(PoseWindow win, double moveStartMs, double minConf) {
  final before = <(double, double)>[], after = <double>[], xs = <double>[];
  for (var i = 0; i < win.tMs.length; i++) {
    final c = win.conf[i];
    if (c[0] < minConf || c[1] < minConf || c[6] < minConf || c[7] < minConf) continue;
    final j = win.joints[i];
    final hip = 0.5 * (j[6 * 3 + 1] + j[7 * 3 + 1]);
    final sh = 0.5 * (j[0 * 3 + 1] + j[1 * 3 + 1]);
    xs.add(0.5 * (j[6 * 3] + j[7 * 3]));
    if (win.tMs[i] < moveStartMs) {
      before.add((hip, (sh - hip).abs()));
    } else {
      after.add(hip);
    }
  }
  if (before.length < 3 || after.isEmpty) return null;
  double median(List<double> v) => (v..sort())[v.length ~/ 2];
  final torso = median([for (final b in before) b.$2]);
  if (torso <= 0) return null;
  final lowest = after.reduce((a, b) => a < b ? a : b);
  final xMin = xs.reduce((a, b) => a < b ? a : b), xMax = xs.reduce((a, b) => a > b ? a : b);
  return (drop: (median([for (final b in before) b.$1]) - lowest) / torso, sideways: (xMax - xMin) / torso);
}

/// Median frame-to-frame move of the mid-hip over a window, in torso lengths (twin of
/// rehab.segmenter.pose_jump). A real person moves a few hundredths per frame; a pose
/// that ML Kit finds on and off on an object jumps around. Null without enough frames.
double? poseJump(PoseWindow win, double minConf) {
  final hips = <(double, double)>[], torsos = <double>[], jumps = <double>[];
  for (var i = 0; i < win.tMs.length; i++) {
    final c = win.conf[i];
    if (c[0] < minConf || c[1] < minConf || c[6] < minConf || c[7] < minConf) continue;
    final j = win.joints[i];
    final hx = 0.5 * (j[18] + j[21]), hy = 0.5 * (j[19] + j[22]);
    final sx = 0.5 * (j[0] + j[3]), sy = 0.5 * (j[1] + j[4]);
    final torso = math.sqrt((sx - hx) * (sx - hx) + (sy - hy) * (sy - hy));
    if (hips.isNotEmpty) {
      final (px, py) = hips.last;
      jumps.add(math.sqrt((hx - px) * (hx - px) + (hy - py) * (hy - py)));
    }
    hips.add((hx, hy));
    torsos.add(torso);
  }
  if (jumps.length < 5) return null;
  jumps.sort();
  torsos.sort();
  final torso = torsos[torsos.length ~/ 2];
  return torso <= 0 ? null : jumps[jumps.length ~/ 2] / torso;
}

class AqaSession {
  AqaSession(
      {required this.spec, required this.classifier, required this.exercise})
      : segmenter = RepSegmenter(spec.exercises[exercise]!.segmenter);

  final PreprocessSpec spec;
  final AqaClassifier classifier;
  final String exercise;
  final RepSegmenter segmenter;
  final buffer = PoseBuffer();
  final _results = StreamController<RepResult>.broadcast();

  Stream<RepResult> get results => _results.stream;
  int get repCount => segmenter.count;
  double? get liveSignal => segmenter.lastSignal;

  Future<void> start() => classifier.load(exercise);

  /// Feed every camera frame (already reduced to the 12 shared joints).
  RepResult? addFrame(RawPoseFrame f) {
    buffer.add(f);
    final sig = segmenterSignal(segmenter.spec.signal, f.xyz, f.conf,
        minConf: spec.confThreshold);
    final w = segmenter.update(f.tMs, sig);
    if (w == null) return null;
    final r = _process(w);
    if (r != null) _results.add(r);
    return r;
  }

  RepResult? _process(RepWindow w) {
    final win = buffer.window(w.startMs, w.endMs, padFrames: spec.prePadFrames);
    if (win == null) return null;
    final maxJump = spec.maxPoseJump;
    if (maxJump != null) {
      final jump = poseJump(win, spec.confThreshold);
      if (jump != null && jump > maxJump) {
        segmenter.discardLast(); // not a person: a pose found on and off on an object
        return null;
      }
    }
    final seg = segmenter.spec;
    if (w.shallow && (seg.shallowMinHipDrop != null || seg.shallowMaxSideways != null)) {
      // A shallow dip is a rep only if the body went down (not landmark jitter while
      // standing) and did not travel sideways (not a step while walking into place).
      final m = bodyMotion(win, (w.startMs + segmenter.leadMs).toDouble(), spec.confThreshold);
      if (m == null ||
          (seg.shallowMinHipDrop != null && m.drop < seg.shallowMinHipDrop!) ||
          (seg.shallowMaxSideways != null && m.sideways > seg.shallowMaxSideways!)) {
        segmenter.discardLast();
        return null;
      }
    }
    final sw = Stopwatch()..start();
    final pre = preprocessRep(
      win.joints,
      spec,
      conf: win.conf,
      tMs: win.tMs,
      startMs: win.startMs,
      quality: spec.exercises[exercise]?.quality,
      extra: win.extra,
      extraConf: win.extraConf,
    );
    sw.stop();
    final v = pre.rejected ? null : classifier.classify(exercise, pre);
    final rules = spec.exercises[exercise]?.rules ?? const [];
    final verdict = v == null || rules.isEmpty ? v : v.withRules(ruleFailures(cueValues(pre.peakAngles), rules, shallow: w.shallow));
    return RepResult(
        window: w,
        pre: pre,
        verdict: verdict,
        preprocessUs: sw.elapsedMicroseconds);
  }

  void reset() {
    segmenter.reset();
    buffer.clear();
  }

  Future<void> dispose() => _results.close();
}
