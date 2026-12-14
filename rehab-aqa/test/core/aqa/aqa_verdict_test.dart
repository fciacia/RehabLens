import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:ryo/core/aqa/aqa_classifier.dart';
import 'package:ryo/core/aqa/preprocess.dart';
import 'package:ryo/core/aqa/preprocess_spec.dart';

void main() {
  test('rules-only exercises ignore the model P', () {
    const v = AqaVerdict(pIncorrect: 0.9, threshold: 0.5, mirrored: false, inferenceUs: 0, variant: 'x', modelVerdict: false);
    expect(v.incorrect, isFalse);
    expect(v.withRules(['hands_height']).incorrect, isTrue);
    expect(v.withRules(const []).modelVerdict, isFalse);
    const m = AqaVerdict(pIncorrect: 0.9, threshold: 0.5, mirrored: false, inferenceUs: 0, variant: 'x');
    expect(m.incorrect, isTrue);
  });

  test('where the model decides, a failed rule does not change the verdict', () {
    const ok = AqaVerdict(pIncorrect: 0.2, threshold: 0.5, mirrored: false, inferenceUs: 0, variant: 'x', rulesDecide: false);
    final v = ok.withRules(['hip_below_knee']);
    expect(v.incorrect, isFalse);
    expect(v.rulesFailed, ['hip_below_knee']); // still logged
    const bad = AqaVerdict(pIncorrect: 0.7, threshold: 0.5, mirrored: false, inferenceUs: 0, variant: 'x', rulesDecide: false);
    expect(bad.withRules(const []).incorrect, isTrue);
  });

  test('shipped spec: the rules alone decide squat, the model alone the other three', () {
    final spec = PreprocessSpec.fromJson(
        jsonDecode(File('assets/models/preprocess_spec.json').readAsStringSync()) as Map<String, dynamic>);
    for (final e in ['deep_squat', 'inline_lunge', 'sit_to_stand', 'shoulder_abduction']) {
      expect(spec.exercises[e]!.modelVerdict, e != 'deep_squat', reason: e);
      expect(spec.exercises[e]!.rulesDecide, e == 'deep_squat', reason: e);
    }
  });

  test('percentile matches numpy (linear interpolation)', () {
    // np.percentile([3, 1, 4, 1, 5, 9, 2, 6], [10, 50, 0, 100]) = 1.0, 3.5, 1, 9
    final v = <double>[3, 1, 4, 1, 5, 9, 2, 6];
    expect(percentile(v, 10), closeTo(1.0, 1e-12));
    expect(percentile(v, 50), closeTo(3.5, 1e-12));
    expect(percentile(v, 0), 1.0);
    expect(percentile(v, 100), 9.0);
    expect(percentile(<double>[0, 1], 10), closeTo(0.1, 1e-12));
  });
}
