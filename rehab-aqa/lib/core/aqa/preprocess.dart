// preprocess.dart
// Dart port of ml/rehab/preprocess.py (proposal Fig. 4). Keep the two in step:
// every function here has a Python twin of the same name, and
// test/core/aqa/parity_test.dart checks both agree to 1e-4.
//
// Frames are List<Float64List>: one row per frame, 12 * dims channels
// (joint-major: x0, y0, z0, x1, ...) in the canonical frame (right-handed, y up).

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ryo/core/aqa/preprocess_spec.dart';

/// Shoulder angle above which the arm counts as raised (elbow_min; rehab/cues.py RAISED_SHOULDER_DEG).
const raisedShoulderDeg = 120.0;

/// [q]th percentile with linear interpolation between order statistics (numpy's default).
double percentile(List<double> v, double q) {
  final s = [...v]..sort();
  final x = q / 100 * (s.length - 1);
  final i = x.floor();
  return i + 1 < s.length ? s[i] + (s[i + 1] - s[i]) * (x - i) : s[i];
}

const rejectTooManyMissing = 'too_many_missing';
const rejectGapTooLong = 'gap_too_long';
const rejectTooShort = 'too_short';
const rejectDegenerate = 'degenerate_pose';

/// Minimum frames after resampling to 30 Hz.
const minFrames = 8;

/// (a, b, c) shared-joint indices for the 8 three-point angles, in spec order:
/// l/r elbow, l/r shoulder, l/r hip, l/r knee. Trunk lean is the 9th angle.
const threePointAngles = <List<int>>[
  [0, 2, 4],
  [1, 3, 5],
  [2, 0, 6],
  [3, 1, 7],
  [0, 6, 8],
  [1, 7, 9],
  [6, 8, 10],
  [7, 9, 11],
];

class PreprocessResult {
  const PreprocessResult({
    required this.tensor,
    required this.rejectReason,
    required this.missingFrac,
    this.rawFeatures,
    this.peakAngles = const {},
    this.extraFeatures,
    this.extraValid,
  });

  /// [outFrames][channels], z-scored. Null when rejected.
  final List<Float64List>? tensor;
  final String? rejectReason;
  final double missingFrac;

  /// Features before z-scoring (positions + angles); used for cues and replay.
  final List<Float64List>? rawFeatures;

  /// Angle name -> (min, max) over the 100-frame repetition, degrees.
  final Map<String, (double, double)> peakAngles;

  /// Extra points (head, left toe, right toe) in the rep's body frame,
  /// [outFrames][3 * dims], and whether each was visible enough; null without them.
  final List<Float64List>? extraFeatures;
  final List<bool>? extraValid;

  bool get rejected => rejectReason != null;

  /// Flat float32 copy for the TFLite interpreter.
  Float32List toFloat32() {
    final t = tensor!;
    final out = Float32List(t.length * t.first.length);
    var k = 0;
    for (final row in t) {
      for (final v in row) {
        out[k++] = v;
      }
    }
    return out;
  }
}

// ---------------------------------------------------------------------------- quality

/// Which frames are missing. Without [quality] a frame is missing if any joint has
/// confidence < [threshold]; with it (ExerciseSpec.quality), a frame is missing unless
/// every group has an alternative whose joints are all >= [threshold].
/// Mirrors rehab.preprocess.missing_mask.
List<bool> missingMask(
  List<List<double>>? conf,
  int nFrames,
  double threshold, {
  List<List<List<int>>>? quality,
}) {
  if (conf == null) return List<bool>.filled(nFrames, false);
  if (quality == null) {
    return [for (final row in conf) row.any((c) => c < threshold)];
  }
  bool usable(List<double> row) => quality.every(
        (group) => group.any((alt) => alt.every((j) => row[j] >= threshold)),
      );
  return [for (final row in conf) !usable(row)];
}

/// Half-open [start, end) runs of true.
List<(int, int)> _runs(List<bool> mask) {
  final runs = <(int, int)>[];
  int? start;
  for (var i = 0; i < mask.length; i++) {
    if (mask[i] && start == null) {
      start = i;
    } else if (!mask[i] && start != null) {
      runs.add((start, i));
      start = null;
    }
  }
  if (start != null) runs.add((start, mask.length));
  return runs;
}

/// Fill short gaps. Returns (filled, rejectReason, missingFrac).
(List<Float64List>, String?, double) fillGaps(
  List<Float64List> x,
  List<bool> missing,
  int maxGap,
  double maxMissingFrac,
) {
  final n = missing.length;
  final nMissing = missing.where((m) => m).length;
  final frac = n == 0 ? 1.0 : nMissing / n;
  if (n == 0 || nMissing == n) return (x, rejectTooManyMissing, frac);
  if (frac > maxMissingFrac) return (x, rejectTooManyMissing, frac);
  final out = [for (final r in x) Float64List.fromList(r)];
  for (final (a, b) in _runs(missing)) {
    if (b - a > maxGap) return (x, rejectGapTooLong, frac);
    if (a == 0) {
      for (var i = a; i < b; i++) {
        out[i] = Float64List.fromList(out[b]);
      }
    } else if (b == n) {
      for (var i = a; i < b; i++) {
        out[i] = Float64List.fromList(out[a - 1]);
      }
    } else {
      final left = out[a - 1], right = out[b];
      for (var i = a; i < b; i++) {
        final w = (i - (a - 1)) / (b - (a - 1));
        final row = Float64List(left.length);
        for (var c = 0; c < left.length; c++) {
          row[c] = left[c] + w * (right[c] - left[c]);
        }
        out[i] = row;
      }
    }
  }
  return (out, null, frac);
}

// ---------------------------------------------------------------------------- time

/// Linear resampling onto a uniform grid starting at tMs[0] (numpy.interp semantics).
(List<double>, List<Float64List>) resampleTime(
  List<double> tMs,
  List<Float64List> x,
  double hz,
) {
  final step = 1000.0 / hz;
  final n = ((tMs.last - tMs.first) / step + 1e-9).floor() + 1;
  final grid = [for (var i = 0; i < n; i++) tMs.first + step * i];
  final out = <Float64List>[];
  var k = 0;
  for (final g in grid) {
    while (k < tMs.length - 2 && tMs[k + 1] < g) {
      k++;
    }
    final row = Float64List(x.first.length);
    if (g <= tMs.first) {
      row.setAll(0, x.first);
    } else if (g >= tMs.last) {
      row.setAll(0, x.last);
    } else {
      final t0 = tMs[k], t1 = tMs[k + 1];
      final w = t1 == t0 ? 0.0 : (g - t0) / (t1 - t0);
      for (var c = 0; c < row.length; c++) {
        row[c] = x[k][c] + w * (x[k + 1][c] - x[k][c]);
      }
    }
    out.add(row);
  }
  return (grid, out);
}

/// Linear resampling of [T][C] to nOut frames over the same span.
List<Float64List> resampleFrames(List<Float64List> x, int nOut) {
  final nIn = x.length;
  if (nIn == 1) {
    return [for (var i = 0; i < nOut; i++) Float64List.fromList(x[0])];
  }
  final out = <Float64List>[];
  for (var i = 0; i < nOut; i++) {
    final src = nOut == 1 ? 0.0 : i * (nIn - 1.0) / (nOut - 1);
    final i0 = math.min(math.max(src.floor(), 0), nIn - 2);
    final w = src - i0;
    final a = x[i0], b = x[i0 + 1];
    final row = Float64List(a.length);
    for (var c = 0; c < a.length; c++) {
      row[c] = a[c] * (1.0 - w) + b[c] * w;
    }
    out.add(row);
  }
  return out;
}

// ---------------------------------------------------------------------------- filter

/// Causal SOS filter, direct form II transposed (scipy.signal.sosfilt), with
/// the state initialised to steady state at the first sample (zi * x[0]).
List<Float64List> sosfiltCausal(
  List<Float64List> x,
  List<List<double>> sos,
  List<List<double>> zi,
) {
  final nT = x.length, nC = x.first.length, nS = sos.length;
  final y = [for (var t = 0; t < nT; t++) Float64List(nC)];
  final z0 = Float64List(nS), z1 = Float64List(nS);
  for (var c = 0; c < nC; c++) {
    final x0 = x[0][c];
    for (var s = 0; s < nS; s++) {
      z0[s] = zi[s][0] * x0;
      z1[s] = zi[s][1] * x0;
    }
    for (var t = 0; t < nT; t++) {
      var v = x[t][c];
      for (var s = 0; s < nS; s++) {
        final q = sos[s];
        final out = q[0] * v + z0[s];
        z0[s] = q[1] * v - q[4] * out + z1[s];
        z1[s] = q[2] * v - q[5] * out;
        v = out;
      }
      y[t][c] = v;
    }
  }
  return y;
}

// ---------------------------------------------------------------------------- geometry

double _deg(double rad) => rad * 180.0 / math.pi;

List<double> _joint(Float64List f, int j, int d) =>
    [for (var k = 0; k < d; k++) f[j * d + k]];

List<double> _mid(Float64List f, int a, int b, int d) =>
    [for (var k = 0; k < d; k++) 0.5 * (f[a * d + k] + f[b * d + k])];

double _norm(List<double> v) => math.sqrt(v.fold(0.0, (s, e) => s + e * e));

List<double> _unit(List<double> v) {
  final n = _norm(v);
  return n > 1e-12 ? [for (final e in v) e / n] : [for (final _ in v) 0.0];
}

double _dot(List<double> a, List<double> b) {
  var s = 0.0;
  for (var i = 0; i < a.length; i++) {
    s += a[i] * b[i];
  }
  return s;
}

List<double> _cross(List<double> a, List<double> b) => [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];

/// Angle (deg) between u and v, atan2(|u x v|, u . v). Works for 2D and 3D.
double _angleBetween(List<double> u, List<double> v) {
  final cross =
      u.length == 3 ? _norm(_cross(u, v)) : (u[0] * v[1] - u[1] * v[0]).abs();
  return _deg(math.atan2(cross, _dot(u, v)));
}

/// Angle between the trunk (mid-hip -> mid-shoulder) and +y, per frame.
List<double> trunkLeanDeg(List<Float64List> frames, int d) {
  final up = List<double>.filled(d, 0.0)..[1] = 1.0;
  return [
    for (final f in frames)
      _angleBetween(
        [for (var k = 0; k < d; k++) _mid(f, 0, 1, d)[k] - _mid(f, 6, 7, d)[k]],
        up,
      ),
  ];
}

/// Rows = body axes, from the mean of the first refFrames frames. Null if degenerate.
List<List<double>>? bodyRotation(
    List<Float64List> frames, int d, int refFrames) {
  final n = math.max(1, math.min(refFrames, frames.length));
  final ref = Float64List(frames.first.length);
  for (var t = 0; t < n; t++) {
    for (var c = 0; c < ref.length; c++) {
      ref[c] += frames[t][c];
    }
  }
  for (var c = 0; c < ref.length; c++) {
    ref[c] /= n;
  }
  final mh = _mid(ref, 6, 7, d), ms = _mid(ref, 0, 1, d);
  final y = _unit([for (var k = 0; k < d; k++) ms[k] - mh[k]]);
  if (y.every((e) => e == 0.0)) return null;
  if (d == 2) {
    return [
      [y[1], -y[0]],
      [y[0], y[1]],
    ];
  }
  final lh = _joint(ref, 6, d), rh = _joint(ref, 7, d);
  final hip = [for (var k = 0; k < 3; k++) lh[k] - rh[k]];
  final hy = _dot(hip, y);
  final x = _unit([for (var k = 0; k < 3; k++) hip[k] - hy * y[k]]);
  if (x.every((e) => e == 0.0)) return null;
  return [x, y, _cross(x, y)];
}

double _median(List<double> v) {
  final s = [...v]..sort();
  final m = s.length ~/ 2;
  return s.length.isOdd ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

/// Eq. 1: p_hat = R (p - p_pelvis) / s, with R and s fixed per repetition.
List<Float64List>? normalise(List<Float64List> frames, int d, int refFrames) {
  final torso = <double>[];
  for (final f in frames) {
    final mh = _mid(f, 6, 7, d), ms = _mid(f, 0, 1, d);
    torso.add(_norm([for (var k = 0; k < d; k++) ms[k] - mh[k]]));
  }
  final s = _median(torso);
  final r = bodyRotation(frames, d, refFrames);
  if (r == null || s < 1e-9) return null;
  final nJ = frames.first.length ~/ d;
  return [
    for (final f in frames)
      () {
        final mh = _mid(f, 6, 7, d);
        final out = Float64List(f.length);
        for (var j = 0; j < nJ; j++) {
          for (var a = 0; a < d; a++) {
            var v = 0.0;
            for (var m = 0; m < d; m++) {
              v += r[a][m] * (f[j * d + m] - mh[m]);
            }
            out[j * d + a] = v / s;
          }
        }
        return out;
      }(),
  ];
}

/// [T] frames -> [T][8] three-point angles in degrees.
List<List<double>> threePointAnglesDeg(List<Float64List> frames, int d) => [
      for (final f in frames)
        [
          for (final abc in threePointAngles)
            _angleBetween(
              [
                for (var k = 0; k < d; k++)
                  f[abc[0] * d + k] - f[abc[1] * d + k]
              ],
              [
                for (var k = 0; k < d; k++)
                  f[abc[2] * d + k] - f[abc[1] * d + k]
              ],
            ),
        ],
    ];

// ---------------------------------------------------------------------------- main entry

/// Inserts missing frames (confidence 0, previous pose) where consecutive frames are
/// more than 1.5 frame periods apart, so time without a pose counts as missing frames
/// (the camera path only delivers frames in which ML Kit found a pose; a "person"
/// detected on and off on an object must not be bridged). Twin of
/// rehab.preprocess.expand_time_gaps.
(List<Float64List>, List<List<double>>?, List<double>) expandTimeGaps(
    List<Float64List> joints, List<List<double>>? conf, List<double> tMs, double hz) {
  final period = 1000.0 / hz;
  var gaps = false;
  for (var i = 1; i < tMs.length; i++) {
    if (tMs[i] - tMs[i - 1] > 1.5 * period) gaps = true;
  }
  if (!gaps) return (joints, conf, tMs);
  final nJ = joints.first.length ~/ 3;
  List<double> c(int i) => conf?[i] ?? List.filled(nJ, 1.0);
  final jj = <Float64List>[joints[0]], tt = <double>[tMs[0]];
  final cc = <List<double>>[c(0)];
  for (var i = 1; i < tMs.length; i++) {
    final dt = tMs[i] - tMs[i - 1];
    if (dt > 1.5 * period) {
      final k = (dt / period).round() - 1;
      for (var m = 1; m <= k; m++) {
        jj.add(joints[i - 1]);
        cc.add(List.filled(nJ, 0.0));
        tt.add(tMs[i - 1] + dt * m / (k + 1));
      }
    }
    jj.add(joints[i]);
    cc.add(c(i));
    tt.add(tMs[i]);
  }
  return (jj, cc, tt);
}

/// One repetition window -> model input. Mirrors rehab.preprocess.preprocess_rep.
///
/// [joints]: [T][12 * 3] canonical-frame positions (joint-major xyz).
/// [conf]: [T][12] confidence, or null. [tMs]: timestamps, or null if already
/// uniform at targetHz. [startMs]: frames before it are filter warm-up.
PreprocessResult preprocessRep(
  List<Float64List> joints,
  PreprocessSpec spec, {
  List<List<double>>? conf,
  List<double>? tMs,
  double? startMs,
  int? dims,
  bool zscore = true,
  List<List<List<int>>>? quality,
  List<Float64List>? extra,
  List<List<double>>? extraConf,
}) {
  final d = dims ?? spec.dims;
  final nShared = spec.nJoints;
  // Extra points ride along as joints nShared.. through gap filling, filter and body
  // frame, with confidence 1 for the missing-frame mask; they are not model input.
  // Twin: rehab.preprocess.preprocess_rep(extra=).
  var nE = 0;
  List<bool>? extraValid;
  if (extra != null && extra.length == joints.length && extra.isNotEmpty) {
    nE = extra.first.length ~/ 3;
    final ec = extraConf ?? [for (final _ in extra) List.filled(nE, 1.0)];
    extraValid = [
      for (var k = 0; k < nE; k++)
        ec.where((r) => r[k] < spec.confThreshold).length / ec.length <= spec.maxMissingFrac,
    ];
    joints = [for (var i = 0; i < joints.length; i++) Float64List.fromList([...joints[i].take(nShared * 3), ...extra[i]])];
    if (conf != null) conf = [for (final r in conf) [...r, ...List.filled(nE, 1.0)]];
  }
  final nJ = nShared + nE;
  if (tMs != null) (joints, conf, tMs) = expandTimeGaps(joints, conf, tMs, spec.targetHz);
  final n = joints.length;
  // Keep only the first d coordinates of each joint.
  final x = [
    for (final f in joints)
      Float64List.fromList([
        for (var j = 0; j < nJ; j++)
          for (var k = 0; k < d; k++) f[j * 3 + k],
      ]),
  ];

  final miss = missingMask(conf, n, spec.confThreshold, quality: quality);
  final (filled, reason, frac) =
      fillGaps(x, miss, spec.maxGapFrames, spec.maxMissingFrac);
  if (reason != null) {
    return PreprocessResult(
        tensor: null, rejectReason: reason, missingFrac: frac);
  }

  List<double> grid;
  List<Float64List> frames;
  if (tMs != null) {
    (grid, frames) = resampleTime(tMs, filled, spec.targetHz);
  } else {
    grid = [for (var i = 0; i < n; i++) i * (1000.0 / spec.targetHz)];
    frames = filled;
  }

  frames = sosfiltCausal(frames, spec.sos, spec.zi);

  if (startMs != null) {
    frames = [
      for (var i = 0; i < frames.length; i++)
        if (grid[i] >= startMs - 1e-6) frames[i],
    ];
  }
  if (frames.length < minFrames) {
    return PreprocessResult(
        tensor: null, rejectReason: rejectTooShort, missingFrac: frac);
  }

  final lean = trunkLeanDeg(frames, d);
  final jnAll = normalise(frames, d, spec.rotationRefFrames);
  if (jnAll == null) {
    return PreprocessResult(
        tensor: null, rejectReason: rejectDegenerate, missingFrac: frac);
  }
  final jn = nE == 0 ? jnAll : [for (final f in jnAll) Float64List.sublistView(f, 0, nShared * d)];
  final ex100 = nE == 0
      ? null
      : resampleFrames([for (final f in jnAll) Float64List.sublistView(f, nShared * d)], spec.outFrames);
  final ang = threePointAnglesDeg(jn, d);

  final feats = [
    for (var t = 0; t < jn.length; t++)
      Float64List.fromList([...jn[t], ...ang[t], lean[t]]),
  ];
  final raw = resampleFrames(feats, spec.outFrames);
  final nC = raw.first.length;

  final peaks = <String, (double, double)>{};
  for (var k = 0; k < spec.angleNames.length; k++) {
    final c = nC - spec.angleNames.length + k;
    var lo = double.infinity, hi = double.negativeInfinity;
    for (final row in raw) {
      lo = math.min(lo, row[c]);
      hi = math.max(hi, row[c]);
    }
    peaks[spec.angleNames[k]] = (lo, hi);
  }
  // Elbow straightness while the arm is raised (shoulder >= raisedShoulderDeg): on the
  // phone the elbow reads bent for a moment as the arm swings up or down, though it is
  // straight at the top (phone test 5 Dec 2026). No raised frame: the whole rep.
  for (final s in ['l', 'r']) {
    final sh = nC - spec.angleNames.length + spec.angleNames.indexOf('${s}_shoulder');
    final el = nC - spec.angleNames.length + spec.angleNames.indexOf('${s}_elbow');
    var lo = double.infinity;
    for (final row in raw) {
      if (row[sh] >= raisedShoulderDeg) lo = math.min(lo, row[el]);
    }
    peaks['${s}_elbow_raised'] = lo.isFinite ? (lo, lo) : (peaks['${s}_elbow']!.$1, peaks['${s}_elbow']!.$1);
  }
  // UI-PRMD criteria measured on the normalised positions (rules in the spec).
  peaks.addAll(positionPeaks(raw, spec.joints, dims: d));
  if (ex100 != null) {
    for (final e in extraPointFeatures(raw, ex100, spec.joints, dims: d, valid: extraValid!).entries) {
      peaks[e.key] = (e.value, e.value);
    }
  }

  var out = raw;
  final mean = spec.zMean, std = spec.zStd;
  if (zscore && mean != null && std != null && mean.length == nC) {
    out = [
      for (final row in raw)
        Float64List.fromList(
            [for (var c = 0; c < nC; c++) (row[c] - mean[c]) / std[c]]),
    ];
  }
  return PreprocessResult(
    tensor: out,
    rejectReason: null,
    missingFrac: frac,
    rawFeatures: raw,
    peakAngles: peaks,
    extraFeatures: ex100,
    extraValid: extraValid,
  );
}

/// UI-PRMD (Vakanski et al. 2018, Table 1) criteria from the normalised positions
/// (first [dims] * joints columns of each [raw] row; pelvis origin, torso = 1, x = hip
/// line, y = standing trunk, z = facing; z = 0 in 2D), as (min, max) over the rep. Empty if a
/// shared joint is missing from [joints]. Twin: ml/rehab/cues.py position_features.
/// * hip_below_knee: mid-knee y - mid-hip y (> 0 = hips below the knees).
/// * side_tilt: |sideways lean| of the trunk in the x-y plane, degrees.
/// * pelvis_tilt: |hip-line elevation - its mean over the first 5 frames|, degrees.
/// * hands_height: the lower wrist's y (torso lengths above the pelvis); its 10th
///   percentile over the rep.
/// * weight_shift: |mid-hip x - mid-ankle x|, torso lengths.
/// * trunk_flex: angle of the trunk from the standing trunk (+y), degrees.
Map<String, (double, double)> positionPeaks(List<Float64List> raw, List<String> joints, {int dims = 3}) {
  const names = ['l_shoulder', 'r_shoulder', 'l_wrist', 'r_wrist', 'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle'];
  final ix = {for (final n in names) n: joints.indexOf(n)};
  if (ix.values.any((i) => i < 0) || raw.isEmpty) return const {};
  double c(Float64List row, String j, int d) => d < dims ? row[ix[j]! * dims + d] : 0;
  double mid(Float64List row, String a, String b, int d) => (c(row, a, d) + c(row, b, d)) / 2;
  const deg = 180 / math.pi;
  double obliq(Float64List row) {
    final dx = c(row, 'l_hip', 0) - c(row, 'r_hip', 0);
    final dy = c(row, 'l_hip', 1) - c(row, 'r_hip', 1);
    final dz = c(row, 'l_hip', 2) - c(row, 'r_hip', 2);
    return math.atan2(dy, math.sqrt(dx * dx + dz * dz)) * deg;
  }

  final nRef = math.min(5, raw.length);
  var ref = 0.0;
  for (var t = 0; t < nRef; t++) {
    ref += obliq(raw[t]);
  }
  ref /= nRef;
  final series = <String, List<double>>{
    'hip_below_knee': [],
    'side_tilt': [],
    'pelvis_tilt': [],
    'hands_height': [],
    'weight_shift': [],
    'trunk_flex': [],
  };
  for (final row in raw) {
    series['hip_below_knee']!.add(mid(row, 'l_knee', 'r_knee', 1) - mid(row, 'l_hip', 'r_hip', 1));
    final tx = mid(row, 'l_shoulder', 'r_shoulder', 0) - mid(row, 'l_hip', 'r_hip', 0);
    final ty = mid(row, 'l_shoulder', 'r_shoulder', 1) - mid(row, 'l_hip', 'r_hip', 1);
    series['side_tilt']!.add((math.atan2(tx, ty) * deg).abs());
    series['pelvis_tilt']!.add((obliq(row) - ref).abs());
    series['hands_height']!.add(math.min(c(row, 'l_wrist', 1), c(row, 'r_wrist', 1)));
    series['weight_shift']!.add((mid(row, 'l_hip', 'r_hip', 0) - mid(row, 'l_ankle', 'r_ankle', 0)).abs());
    final tz = mid(row, 'l_shoulder', 'r_shoulder', 2) - mid(row, 'l_hip', 'r_hip', 2);
    final tn = math.sqrt(tx * tx + ty * ty + tz * tz);
    series['trunk_flex']!.add(math.acos((ty / math.max(tn, 1e-12)).clamp(-1.0, 1.0)) * deg);
  }
  return {
    for (final e in series.entries)
      e.key: (
        // hands_height: 10th percentile, not the minimum: on the phone crossed wrists dip
        // for a moment (phone test 6 Dec 2026; rehab/cues.py).
        e.key == 'hands_height' ? percentile(e.value, 10) : e.value.reduce(math.min),
        e.value.reduce(math.max),
      ),
  };
}

/// UI-PRMD criteria that need the head and toes, from the normalised positions [raw]
/// and the extra points [extra] ([outFrames][3 * dims]: head, left toe, right toe) in
/// the same body frame. A feature is left out when a point it needs is not [valid].
/// Changes are measured from the mean of the first 5 frames.
/// Twin: ml/rehab/cues.py extra_point_features.
/// * heel_lift: max rise of the ankles above the toes, torso lengths.
/// * front_foot_sideways: max sideways (x) move of the front toe (further forward in z).
/// * head_side / head_fwd: max sideways / forward tilt of the head about the
///   mid-shoulder, degrees.
Map<String, double> extraPointFeatures(List<Float64List> raw, List<Float64List> extra, List<String> joints,
    {int dims = 3, List<bool> valid = const [true, true, true]}) {
  final ix = {for (final n in ['l_shoulder', 'r_shoulder', 'l_ankle', 'r_ankle']) n: joints.indexOf(n)};
  if (ix.values.any((i) => i < 0) || raw.isEmpty || raw.length != extra.length) return const {};
  double c(Float64List row, String j, int d) => d < dims ? row[ix[j]! * dims + d] : 0;
  double e(Float64List row, int p, int d) => d < dims ? row[p * dims + d] : 0;
  const deg = 180 / math.pi;
  final n = raw.length, nRef = math.min(5, n);
  double maxDev(List<double> v) {
    var ref = 0.0;
    for (var t = 0; t < nRef; t++) {
      ref += v[t];
    }
    ref /= nRef;
    return v.map((x) => (x - ref).abs()).reduce(math.max);
  }

  final out = <String, double>{};
  if (valid.length > 2 && valid[1] && valid[2]) {
    final hl = [
      for (var t = 0; t < n; t++)
        ((c(raw[t], 'l_ankle', 1) - e(extra[t], 1, 1)) + (c(raw[t], 'r_ankle', 1) - e(extra[t], 2, 1))) / 2,
    ];
    var ref = 0.0;
    for (var t = 0; t < nRef; t++) {
      ref += hl[t];
    }
    ref /= nRef;
    out['heel_lift'] = hl.map((x) => x - ref).reduce(math.max);
    var lz = 0.0, rz = 0.0;
    for (var t = 0; t < n; t++) {
      lz += e(extra[t], 1, 2);
      rz += e(extra[t], 2, 2);
    }
    final front = lz > rz ? 1 : 2;
    out['front_foot_sideways'] = maxDev([for (var t = 0; t < n; t++) e(extra[t], front, 0)]);
  }
  if (valid.isNotEmpty && valid[0]) {
    final side = <double>[], fwd = <double>[];
    for (var t = 0; t < n; t++) {
      final vx = e(extra[t], 0, 0) - (c(raw[t], 'l_shoulder', 0) + c(raw[t], 'r_shoulder', 0)) / 2;
      final vy = e(extra[t], 0, 1) - (c(raw[t], 'l_shoulder', 1) + c(raw[t], 'r_shoulder', 1)) / 2;
      final vz = e(extra[t], 0, 2) - (c(raw[t], 'l_shoulder', 2) + c(raw[t], 'r_shoulder', 2)) / 2;
      side.add(math.atan2(vx, vy) * deg);
      fwd.add(math.atan2(vz, vy) * deg);
    }
    out['head_side'] = maxDev(side);
    out['head_fwd'] = maxDev(fwd);
  }
  return out;
}
