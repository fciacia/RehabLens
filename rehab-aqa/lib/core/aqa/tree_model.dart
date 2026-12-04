// tree_model.dart
// Size-capped tree ensemble evaluated in Dart (the README's deployable fallback to
// the TCN): per-rep summary features (twin of ml/rehab/rep_features.py) and a
// forest exported by ml/scripts/34_export_trees.py as JSON.

import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;

/// Linear-interpolated percentile (numpy's default) of a sorted list.
double _pct(List<double> sorted, double q) {
  final pos = q / 100 * (sorted.length - 1);
  final lo = pos.floor(), hi = pos.ceil();
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/// rehab.rep_features.stats_feats for one rep: x [T][C] -> [C * 20].
/// Block order: for a in (x, velocity): min, max, ptp, mean, std, argmax/(T-1),
/// argmin/(T-1), p10, p50, p90; each block holds all C channels.
Float64List statsFeats(List<List<double>> x) {
  final t = x.length, c = x.first.length;
  final out = Float64List(c * 20);
  for (var src = 0; src < 2; src++) {
    final n = src == 0 ? t : t - 1;
    for (var ch = 0; ch < c; ch++) {
      final a = List<double>.generate(n, (i) => src == 0 ? x[i][ch] : x[i + 1][ch] - x[i][ch]);
      var mn = a[0], mx = a[0], imn = 0, imx = 0, sum = 0.0;
      for (var i = 0; i < n; i++) {
        final v = a[i];
        if (v < mn) {
          mn = v;
          imn = i;
        }
        if (v > mx) {
          mx = v;
          imx = i;
        }
        sum += v;
      }
      final mean = sum / n;
      var ss = 0.0;
      for (final v in a) {
        ss += (v - mean) * (v - mean);
      }
      final sorted = [...a]..sort();
      final vals = [
        mn, mx, mx - mn, mean, math.sqrt(ss / n), imx / (t - 1), imn / (t - 1),
        _pct(sorted, 10), _pct(sorted, 50), _pct(sorted, 90),
      ];
      for (var k = 0; k < 10; k++) {
        out[(src * 10 + k) * c + ch] = vals[k];
      }
    }
  }
  return out;
}

/// rehab.rep_features.delta_feats: stats of x minus the mean of its first [n0] frames.
Float64List deltaFeats(List<List<double>> x, {int n0 = 5}) {
  final c = x.first.length;
  final base = List<double>.filled(c, 0);
  for (var i = 0; i < n0; i++) {
    for (var ch = 0; ch < c; ch++) {
      base[ch] += x[i][ch] / n0;
    }
  }
  return statsFeats([
    for (final row in x) [for (var ch = 0; ch < c; ch++) row[ch] - base[ch]],
  ]);
}

Float64List repFeatures(List<List<double>> x, String name) => switch (name) {
      'stats' => statsFeats(x),
      'delta' => deltaFeats(x),
      'stats+delta' => Float64List.fromList([...statsFeats(x), ...deltaFeats(x)]),
      _ => throw ArgumentError('unknown feature set $name'),
    };

class _Tree {
  _Tree(this.feature, this.threshold, this.left, this.right, this.p);

  final Int32List feature; // -2 at leaves (sklearn TREE_UNDEFINED)
  final Float64List threshold;
  final Int32List left;
  final Int32List right;
  final Float64List p; // P(class 1) at each node

  double predict(Float32List f) {
    var n = 0;
    while (left[n] != -1) {
      n = f[feature[n]] <= threshold[n] ? left[n] : right[n];
    }
    return p[n];
  }
}

/// Forest = mean of the trees' leaf probabilities (sklearn predict_proba for RF / ET).
class TreeEnsemble {
  TreeEnsemble._(this.features, this.nFeatures, this.channels, this._trees);

  factory TreeEnsemble.fromJson(Map<String, dynamic> j) {
    Int32List ints(Object? v) => Int32List.fromList([for (final x in v! as List) (x as num).toInt()]);
    Float64List dbls(Object? v) => Float64List.fromList([for (final x in v! as List) (x as num).toDouble()]);
    return TreeEnsemble._(
      j['features'] as String,
      (j['n_features'] as num).toInt(),
      (j['channels'] as num).toInt(),
      [
        for (final t in j['trees'] as List)
          _Tree(ints(t['feature']), dbls(t['threshold']), ints(t['left']), ints(t['right']), dbls(t['p'])),
      ],
    );
  }

  static Future<TreeEnsemble> loadAsset(String path) async =>
      TreeEnsemble.fromJson(jsonDecode(await rootBundle.loadString(path)) as Map<String, dynamic>);

  final String features;
  final int nFeatures;

  /// Input channels used (the first [channels] of the raw features).
  final int channels;
  final List<_Tree> _trees;

  int get nodes => _trees.fold(0, (s, t) => s + t.left.length);

  /// P(incorrect) for one rep's raw features [T][C] (already on the canonical side).
  double predict(List<List<double>> raw) {
    final x = [for (final r in raw) r.sublist(0, channels)];
    // sklearn compares features as float32; round the same way.
    final f = Float32List.fromList(repFeatures(x, features));
    if (f.length != nFeatures) throw StateError('features ${f.length} != $nFeatures');
    var s = 0.0;
    for (final t in _trees) {
      s += t.predict(f);
    }
    return s / _trees.length;
  }
}
