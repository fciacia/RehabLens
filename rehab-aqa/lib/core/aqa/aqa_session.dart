// aqa_session.dart
// Per-exercise pipeline for live use (plan Phase 5 data flow):
//   RawPoseFrame -> PoseBuffer + RepSegmenter -> window -> preprocessRep -> AqaClassifier
//   -> spec rules (a failed rule makes the rep incorrect)
// Emits one RepResult per detected repetition: a verdict, or a reject reason
// when the landmarks were too poor (the app then asks the user to move the phone).

import 'dart:async';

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
    final sw = Stopwatch()..start();
    final pre = preprocessRep(
      win.joints,
      spec,
      conf: win.conf,
      tMs: win.tMs,
      startMs: win.startMs,
      quality: spec.exercises[exercise]?.quality,
    );
    sw.stop();
    final v = pre.rejected ? null : classifier.classify(exercise, pre);
    final rules = spec.exercises[exercise]?.rules ?? const [];
    final verdict = v == null || rules.isEmpty ? v : v.withRules(ruleFailures(cueValues(pre.peakAngles), rules));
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
