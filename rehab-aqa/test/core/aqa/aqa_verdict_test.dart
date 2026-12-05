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

  test('shipped spec: sit to stand is judged by rules alone', () {
    final spec = PreprocessSpec.fromJson(
        jsonDecode(File('assets/models/preprocess_spec.json').readAsStringSync()) as Map<String, dynamic>);
    expect(spec.exercises['sit_to_stand']!.modelVerdict, isFalse);
    for (final e in ['deep_squat', 'inline_lunge', 'shoulder_abduction']) {
      expect(spec.exercises[e]!.modelVerdict, isTrue, reason: e);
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
