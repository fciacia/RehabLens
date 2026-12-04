// Parity of the model-input steps (canonical side, delta, z-score) with Python.
// Fixtures: test/fixtures/model_input/<exercise>.json from ml/scripts/30_export.py.

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:ryo/core/aqa/model_input.dart';
import 'package:ryo/core/aqa/preprocess_spec.dart';

void main() {
  final spec = PreprocessSpec.fromJson(
    jsonDecode(File('assets/models/preprocess_spec.json').readAsStringSync())
        as Map<String, dynamic>,
  );

  for (final ex in [
    'deep_squat',
    'inline_lunge',
    'sit_to_stand',
    'shoulder_abduction'
  ]) {
    test('model input matches Python: $ex', () {
      final model = spec.exercises[ex]!.model!;
      final fx = jsonDecode(
              File('test/fixtures/model_input/$ex.json').readAsStringSync())
          as Map<String, dynamic>;
      for (final c in fx['cases'] as List) {
        final raw = [
          for (final r in c['raw'] as List)
            Float64List.fromList(
                [for (final v in r as List) (v as num).toDouble()]),
        ];
        final (got, mirrored) = buildModelInput(raw, ex, model);
        expect(mirrored, c['mirrored'], reason: c['rep_id'] as String);
        final want = [
          for (final r in c['expected_input'] as List)
            for (final v in r as List) (v as num).toDouble()
        ];
        expect(got.length, want.length);
        var maxErr = 0.0;
        for (var i = 0; i < want.length; i++) {
          final e = (got[i] - want[i]).abs();
          if (e > maxErr) maxErr = e;
        }
        expect(maxErr, lessThan(1e-3),
            reason: '${c['rep_id']}: max abs error $maxErr');
      }
    });
  }

  test('mirroring twice is the identity', () {
    final raw = [
      for (var t = 0; t < 5; t++)
        Float64List.fromList(
            [for (var c = 0; c < 45; c++) (t * 45 + c) * 0.01]),
    ];
    final back = mirrorRep(mirrorRep(raw));
    for (var t = 0; t < 5; t++) {
      for (var c = 0; c < 45; c++) {
        expect(back[t][c], closeTo(raw[t][c], 1e-12));
      }
    }
  });
}
