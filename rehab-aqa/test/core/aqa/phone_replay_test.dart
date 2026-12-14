// Replays recorded phone sessions (aqa frame logs) through the app's own Dart
// pipeline: AqaSession = rep segmenter -> preprocessing -> model -> spec rules, and
// scores them against the hand labels in ml/results/phone/labels.json (twin of
// ml/scripts/45_replay_phone.py).
//
// TensorFlow Lite is not available to `flutter test` on a Mac, so the trees are run here
// even where the app ships the TCN (since 14 Dec 2026: squat and lunge). Counting and the
// rules are checked here; the TCN's verdicts are scored by 45_replay_phone.py.
//
// The logs hold a person's recorded body landmarks, so they are not in the repo:
//   REHAB_PHONE_LOGS=<folder with *_deep_squat_signal.csv> flutter test test/core/aqa/phone_replay_test.dart
// Skipped when the variable is not set.

import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:ryo/core/aqa/aqa_classifier.dart';
import 'package:ryo/core/aqa/aqa_session.dart';
import 'package:ryo/core/aqa/pose_frame.dart';
import 'package:ryo/core/aqa/preprocess_spec.dart';
import 'package:ryo/core/vision/pose_gate.dart';

const _leadMs = 350;
const _phoneLongSide = 640.0; // 480p camera (camera_service.dart)

/// Frames the live app would have used (VisionEngine passes on only poses PoseGate
/// accepts; logs from before the gate hold all of them), and the first logged time.
(List<RawPoseFrame>, int) _gated(List<RawPoseFrame> frames, PreprocessSpec spec) {
  int j(String n) => spec.joints.indexOf(n);
  math.Point<double> pt(RawPoseFrame f, String n) => math.Point(f.xyz[j(n) * 3], f.xyz[j(n) * 3 + 1]);
  final gate = PoseGate();
  final names = ['l_shoulder', 'r_shoulder', 'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle'];
  final out = [
    for (final f in frames)
      if (names.every((n) => f.conf[j(n)] > 0) &&
          gate.accept(
              f.tMs,
              GatePoints(
                  lShoulder: pt(f, 'l_shoulder'), rShoulder: pt(f, 'r_shoulder'),
                  lHip: pt(f, 'l_hip'), rHip: pt(f, 'r_hip'),
                  lKnee: pt(f, 'l_knee'), rKnee: pt(f, 'r_knee'),
                  lAnkle: pt(f, 'l_ankle'), rAnkle: pt(f, 'r_ankle')),
              _phoneLongSide))
        f
  ];
  return (out, frames.first.tMs);
}

List<RawPoseFrame> _loadLog(File f, PreprocessSpec spec) {
  final lines = f.readAsLinesSync();
  final head = lines.first.split(',');
  int col(String n) => head.indexOf(n);
  final out = <RawPoseFrame>[];
  for (final line in lines.skip(1)) {
    final c = line.split(',');
    final xyz = Float64List(spec.joints.length * 3);
    final conf = Float64List(spec.joints.length);
    for (var j = 0; j < spec.joints.length; j++) {
      final n = spec.joints[j];
      if (c[col('${n}_x')].isEmpty) continue;
      xyz[j * 3] = double.parse(c[col('${n}_x')]);
      xyz[j * 3 + 1] = double.parse(c[col('${n}_y')]);
      xyz[j * 3 + 2] = double.parse(c[col('${n}_z')]) * spec.zScale; // logged z is divided by z_scale
      conf[j] = double.parse(c[col('${n}_c')]);
    }
    // Head and toes, in logs written since 5 Dec 2026 (aqa_log.dart).
    Float64List? extra, extraConf;
    if (col('head_x') >= 0 && c.length > col('r_toe_c') && c[col('head_x')].isNotEmpty) {
      extra = Float64List(extraPointNames.length * 3);
      extraConf = Float64List(extraPointNames.length);
      for (var e = 0; e < extraPointNames.length; e++) {
        final n = extraPointNames[e];
        extra[e * 3] = double.parse(c[col('${n}_x')]);
        extra[e * 3 + 1] = double.parse(c[col('${n}_y')]);
        extra[e * 3 + 2] = double.parse(c[col('${n}_z')]) * spec.zScale;
        extraConf[e] = double.parse(c[col('${n}_c')]);
      }
    }
    out.add(RawPoseFrame(tMs: int.parse(c[col('t_ms')]), xyz: xyz, conf: conf, extra: extra, extraConf: extraConf));
  }
  return out;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final logs = Platform.environment['REHAB_PHONE_LOGS'];

  test('phone squat test: Dart pipeline verdicts vs labels', () async {
    final spec = PreprocessSpec.fromJson(
        jsonDecode(File('assets/models/preprocess_spec.json').readAsStringSync()) as Map<String, dynamic>);
    final labels = jsonDecode(File('ml/results/phone/labels.json').readAsStringSync()) as Map<String, dynamic>;
    final squat = spec.exercises['deep_squat']!;
    final rulesOnly = squat.rulesDecide && !squat.modelVerdict;
    var ruleMiss = 0, ruleFalse = 0;
    var tp = 0, tn = 0, fp = 0, fn = 0, events = 0, nBad = 0, extra = 0, phantom = 0;
    for (final e in labels.entries) {
      final ev = [for (final x in e.value as List) ((x[0] as num).toDouble(), x[1] as String)];
      events += ev.length;
      nBad += ev.where((x) => x.$2 == 'bad').length;
      final (frames, t0) = _gated(_loadLog(File('$logs/${e.key}_deep_squat_signal.csv'), spec), spec);
      final session = AqaSession(spec: spec, classifier: AqaClassifier(spec, forceDeploy: 'trees'), exercise: 'deep_squat');
      await session.start();
      final used = <int>{};
      for (final f in frames) {
        final r = session.addFrame(f);
        if (r == null) continue;
        final s = (r.window.startMs - t0) / 1000, end = (r.window.endMs - t0) / 1000;
        var k = -1;
        for (var i = 0; i < ev.length; i++) {
          if (!used.contains(i) && s + _leadMs / 1000 - 0.2 <= ev[i].$1 && ev[i].$1 <= end) {
            k = i;
            break;
          }
        }
        final v = r.verdict;
        // ignore: avoid_print
        print('${e.key} ${s.toStringAsFixed(1)}s ${r.window.shallow ? 'shallow' : 'full'} '
            '${k < 0 ? 'unlabelled' : ev[k].$2} '
            '${r.rejected ? 'rejected (${r.pre.rejectReason})' : 'p=${v!.pIncorrect.toStringAsFixed(3)} '
                'rules=${v.rulesFailed} -> ${v.incorrect ? 'INCORRECT' : 'correct'}'}');
        if (k < 0) {
          extra++;
          if (v != null) phantom++; // a verdict on something that was not a rep
          continue;
        }
        used.add(k);
        if (v == null) continue;
        final bad = ev[k].$2 == 'bad';
        if (bad && v.rulesFailed.isEmpty) ruleMiss++;
        if (!bad && v.rulesFailed.isNotEmpty) ruleFalse++;
        if (bad && v.incorrect) {
          tp++;
        } else if (bad) {
          fn++;
        } else if (v.incorrect) {
          fp++;
        } else {
          tn++;
        }
      }
    }
    final acc = (tp + tn) / events;
    // ignore: avoid_print
    print('${rulesOnly ? '' : 'TREES, not the shipped verdict: '}events $events (bad $nBad) tp $tp tn $tn fp $fp fn $fn extra $extra phantom $phantom '
        'end-to-end accuracy ${(acc * 100).toStringAsFixed(1)}% '
        'sens ${(tp / nBad).toStringAsFixed(2)} spec ${(tn / (events - nBad)).toStringAsFixed(2)}');
    // Nothing that is not a rep may get a verdict (session 13:37:56: the person stood
    // still; knee-angle jitter must not count), and the depth rule, which picks the cue,
    // must separate the judged reps. The reps never judged are bobs smaller than
    // shallow_deg and reps rejected while stepping into view.
    expect(phantom, 0);
    expect(ruleMiss, 0);
    expect(ruleFalse, 0);
    expect((tp + tn + fp + fn) / events, greaterThanOrEqualTo(0.80));
    // Until 14 Dec 2026 every verdict also had to be right. That holds only where the rules
    // decide; where the model decides, the score is reported, not asserted.
    if (rulesOnly) {
      expect(fp, 0);
      expect(fn, 0);
    }
  }, skip: logs == null ? 'set REHAB_PHONE_LOGS to the folder with the phone logs' : false);

  // Any one session of any exercise, unlabelled: prints each rep's verdict with the
  // current spec (to compare with what the phone showed).
  //   REHAB_PHONE_SESSION=<..._<exercise>_signal.csv> flutter test test/core/aqa/phone_replay_test.dart
  final one = Platform.environment['REHAB_PHONE_SESSION'];
  test('phone session replay (prints verdicts)', () async {
    final spec = PreprocessSpec.fromJson(
        jsonDecode(File('assets/models/preprocess_spec.json').readAsStringSync()) as Map<String, dynamic>);
    final exercise = spec.exercises.keys.firstWhere((k) => one!.endsWith('_${k}_signal.csv'));
    final (frames, t0) = _gated(_loadLog(File(one!), spec), spec);
    final session = AqaSession(spec: spec, classifier: AqaClassifier(spec, forceDeploy: 'trees'), exercise: exercise);
    await session.start();
    var n = 0;
    for (final f in frames) {
      final r = session.addFrame(f);
      if (r == null) continue;
      n++;
      final v = r.verdict;
      // ignore: avoid_print
      print('$exercise rep $n ${((r.window.startMs - t0) / 1000).toStringAsFixed(1)}s '
          '${r.rejected ? 'rejected (${r.pre.rejectReason})' : 'p=${v!.pIncorrect.toStringAsFixed(2)} '
              'rules=${v.rulesFailed} -> ${v.incorrect ? 'INCORRECT' : 'correct'}'}');
    }
  }, skip: one == null ? 'set REHAB_PHONE_SESSION to one phone session signal csv' : false);
}
