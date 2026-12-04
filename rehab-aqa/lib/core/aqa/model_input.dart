// model_input.dart
// Raw rep features [100][45] -> model input [100 * channels] float32.
// Dart twin of rehab.canonical (canonical working side) and rehab.train.add_delta,
// followed by the model's own z-score. Checked against Python by
// test/core/aqa/model_input_test.dart (fixtures from ml/scripts/30_export.py).

import 'dart:typed_data';

import 'package:ryo/core/aqa/preprocess_spec.dart';

/// Left/right partner of each shared joint (rehab.joint_maps.MIRROR_PERM).
const mirrorJointPerm = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10];

/// Left/right partner of each of the 9 angle channels (rehab.kinematics.ANGLE_MIRROR_PERM).
const mirrorAnglePerm = [1, 0, 3, 2, 5, 4, 7, 6, 8];

const _nJoints = 12;
const _lShoulderAngle = 2, _rShoulderAngle = 3;
const _lAnkle = 10, _rAnkle = 11;

/// Mirror one rep: swap L/R joints and angles, negate x (body frame).
List<Float64List> mirrorRep(List<Float64List> raw, {int dims = 3}) {
  final nPos = _nJoints * dims;
  return [
    for (final row in raw)
      () {
        final out = Float64List(row.length);
        for (var j = 0; j < _nJoints; j++) {
          final src = mirrorJointPerm[j];
          for (var k = 0; k < dims; k++) {
            final v = row[src * dims + k];
            out[j * dims + k] = k == 0 ? -v : v;
          }
        }
        for (var a = 0; a < mirrorAnglePerm.length; a++) {
          out[nPos + a] = row[nPos + mirrorAnglePerm[a]];
        }
        return out;
      }(),
  ];
}

/// True when the rep is on the non-canonical side (rehab.canonical.needs_mirror).
bool needsMirror(List<Float64List> raw, String exercise, {int dims = 3}) {
  final nPos = _nJoints * dims;
  if (exercise == 'inline_lunge' && dims == 3) {
    var l = 0.0, r = 0.0;
    for (final row in raw) {
      l += row[_lAnkle * dims + 2];
      r += row[_rAnkle * dims + 2];
    }
    return l > r; // left ankle further forward -> mirror so the right leg leads
  }
  if (exercise == 'shoulder_abduction') {
    double ptp(int c) {
      var lo = double.infinity, hi = double.negativeInfinity;
      for (final row in raw) {
        if (row[c] < lo) lo = row[c];
        if (row[c] > hi) hi = row[c];
      }
      return hi - lo;
    }

    return ptp(nPos + _lShoulderAngle) > ptp(nPos + _rShoulderAngle);
  }
  return false;
}

/// Full model input for one rep, flattened row-major [T][channels].
/// Also returns whether the rep was mirrored (the cue engine needs the real side).
(Float32List, bool) buildModelInput(
  List<Float64List> raw,
  String exercise,
  ModelSpec model, {
  int dims = 3,
}) {
  var x = raw;
  var mirrored = false;
  if (model.canonicalSide && needsMirror(raw, exercise, dims: dims)) {
    x = mirrorRep(raw, dims: dims);
    mirrored = true;
  }
  final c0 = x.first.length;
  final start = Float64List(c0);
  if (model.deltaFrames > 0) {
    final n = model.deltaFrames;
    for (var t = 0; t < n; t++) {
      for (var c = 0; c < c0; c++) {
        start[c] += x[t][c] / n;
      }
    }
  }
  final nC = model.deltaFrames > 0 ? 2 * c0 : c0;
  if (nC != model.channels) {
    throw StateError('model expects ${model.channels} channels, got $nC');
  }
  final out = Float32List(x.length * nC);
  var k = 0;
  for (final row in x) {
    for (var c = 0; c < nC; c++) {
      final v = c < c0 ? row[c] : row[c - c0] - start[c - c0];
      out[k++] = (v - model.zMean[c]) / model.zStd[c];
    }
  }
  return (out, mirrored);
}
