// Replays recorded phone sessions (aqa frame logs) through the app's own Dart
// pipeline: AqaSession = rep segmenter -> preprocessing -> shipped trees -> spec
// rules, and scores the verdicts against the hand labels in
// ml/results/phone/labels.json (twin of ml/scripts/45_replay_phone.py).
//
// The logs hold a person's recorded body landmarks, so they are not in the repo:
//   REHAB_PHONE_LOGS=<folder with *_deep_squat_signal.csv> flutter test test/core/aqa/phone_replay_test.dart
// Skipped when the variable is not set.

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:ryo/core/aqa/aqa_classifier.dart';
import 'package:ryo/core/aqa/aqa_session.dart';
import 'package:ryo/core/aqa/pose_frame.dart';
import 'package:ryo/core/aqa/preprocess_spec.dart';

const _leadMs = 350;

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
    out.add(RawPoseFrame(tMs: int.parse(c[col('t_ms')]), xyz: xyz, conf: conf));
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
    var tp = 0, tn = 0, fp = 0, fn = 0, events = 0, nBad = 0, extra = 0;
    for (final e in labels.entries) {
      final ev = [for (final x in e.value as List) ((x[0] as num).toDouble(), x[1] as String)];
      events += ev.length;
      nBad += ev.where((x) => x.$2 == 'bad').length;
      final frames = _loadLog(File('$logs/${e.key}_deep_squat_signal.csv'), spec);
      final t0 = frames.first.tMs;
      final session = AqaSession(spec: spec, classifier: AqaClassifier(spec), exercise: 'deep_squat');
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
          continue;
        }
        used.add(k);
        if (v == null) continue;
        final bad = ev[k].$2 == 'bad';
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
    print('events $events (bad $nBad) tp $tp tn $tn fp $fp fn $fn extra $extra '
        'end-to-end accuracy ${(acc * 100).toStringAsFixed(1)}% '
        'sens ${(tp / nBad).toStringAsFixed(2)} spec ${(tn / (events - nBad)).toStringAsFixed(2)}');
    expect(fp, 0);
    expect(fn, 0);
    expect(acc, greaterThanOrEqualTo(0.85));
  }, skip: logs == null ? 'set REHAB_PHONE_LOGS to the folder with the phone logs' : false);
}
