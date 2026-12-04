import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:ryo/core/aqa/benchmark.dart';
import 'package:ryo/core/aqa/preprocess.dart';
import 'package:ryo/core/aqa/preprocess_spec.dart';
import 'package:ryo/core/aqa/tree_model.dart';

void main() {
  test('the synthetic benchmark rep is accepted and scored by every shipped tree model', () {
    final spec = PreprocessSpec.fromJson(
        jsonDecode(File('assets/models/preprocess_spec.json').readAsStringSync()) as Map<String, dynamic>);
    final frames = syntheticRep();
    for (final ex in spec.exercises.keys) {
      final pre = preprocessRep(
        [for (final f in frames) f.xyz],
        spec,
        conf: [for (final f in frames) f.conf.toList()],
        tMs: [for (final f in frames) f.tMs.toDouble()],
        startMs: 15 * 33.0,
        quality: spec.exercises[ex]?.quality,
      );
      expect(pre.rejected, isFalse, reason: ex);
      final trees = spec.exercises[ex]!.trees!;
      final model = TreeEnsemble.fromJson(jsonDecode(File(trees.file).readAsStringSync()) as Map<String, dynamic>);
      final p = model.predict(pre.rawFeatures!);
      expect(p, inInclusiveRange(0, 1), reason: ex);
    }
  });
}
