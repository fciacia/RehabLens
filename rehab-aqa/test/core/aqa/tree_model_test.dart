import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:ryo/core/aqa/tree_model.dart';

// Fixtures and models come from ml/scripts/34_export_trees.py.
void main() {
  final dir = Directory('test/fixtures/trees');
  final files = dir.existsSync() ? dir.listSync().whereType<File>().toList() : <File>[];

  test('statsFeats matches numpy on a small example', () {
    final x = [
      for (var t = 0; t < 11; t++) [t.toDouble(), (t * t).toDouble()],
    ];
    final f = statsFeats(x);
    expect(f.length, 2 * 20);
    expect(f[0], 0); // min ch0
    expect(f[2], 10); // max ch0
    expect(f[1 * 2 + 1], 100); // max ch1
    expect(f[7 * 2 + 0], 1.0); // p10 ch0 (linear)
    expect(f[8 * 2 + 1], 25.0); // median ch1
  });

  for (final file in files) {
    test('tree model parity: ${file.uri.pathSegments.last}', () {
      final fix = jsonDecode(file.readAsStringSync()) as Map<String, dynamic>;
      final ex = fix['exercise'] as String;
      final model = TreeEnsemble.fromJson(
          jsonDecode(File('assets/models/trees_$ex.json').readAsStringSync()) as Map<String, dynamic>);
      final raws = [
        for (final r in fix['raw'] as List) [for (final row in r as List) [for (final v in row as List) (v as num).toDouble()]],
      ];
      final f0 = repFeatures(raws.first, model.features);
      final want = [for (final v in fix['features0'] as List) (v as num).toDouble()];
      for (var i = 0; i < want.length; i++) {
        expect(f0[i], closeTo(want[i], 1e-6 * (1 + want[i].abs())), reason: 'feature $i');
      }
      final ps = [for (final v in fix['p'] as List) (v as num).toDouble()];
      for (var i = 0; i < raws.length; i++) {
        expect(model.predict(raws[i]), closeTo(ps[i], 1e-4), reason: 'rep $i');
      }
    });
  }
}
