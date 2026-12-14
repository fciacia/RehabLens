// framing.dart
// Live hints about how the person is framed (phone test, 5 Dec 2026): which body parts
// the exercise needs are out of view (abduction with the hips at the bottom edge of the
// picture was never judged), and whether the person faces the way the camera placement
// asks (squats turned ~45 deg towards the phone lost their depth).

import 'dart:math' as math;

import 'package:ryo/core/aqa/pose_frame.dart';

/// Body parts by shared-joint index (rehab.joint_maps.SHARED_JOINTS order).
const bodyParts = <String, List<int>>{
  'shoulders': [0, 1],
  'arms': [2, 3, 4, 5],
  'hips': [6, 7],
  'knees': [8, 9],
  'feet': [10, 11],
};

/// The body parts an exercise needs ([quality]: the spec's groups of alternative joint
/// sets) that are out of view in one frame's [conf]. A group that has a fully visible
/// alternative is fine; otherwise a part is reported when every joint of it that the
/// group uses is below [threshold]. Empty when the frame is usable.
List<String> missingParts(List<double> conf, List<List<List<int>>>? quality, double threshold) {
  final groups = quality ?? [
    [List<int>.generate(conf.length, (i) => i)],
  ];
  final out = <String>[];
  for (final g in groups) {
    if (g.any((alt) => alt.every((j) => conf[j] >= threshold))) continue;
    final used = {for (final alt in g) ...alt};
    for (final e in bodyParts.entries) {
      final js = e.value.where(used.contains).toList();
      if (js.isNotEmpty && js.every((j) => conf[j] < threshold) && !out.contains(e.key)) out.add(e.key);
    }
    // Hidden joints spread over both sides (e.g. left ankle and right knee): name the
    // parts with any hidden joint.
    if (out.isEmpty) {
      for (final e in bodyParts.entries) {
        if (e.value.any((j) => used.contains(j) && conf[j] < threshold) && !out.contains(e.key)) out.add(e.key);
      }
    }
  }
  return out;
}

/// Shoulder width over torso length in the image (x, y): about 0.1-0.25 seen from the
/// side, 0.6-0.9 from the front (phone tests). Null when the shoulders or hips are not
/// seen.
double? facingRatio(RawPoseFrame f, double threshold) {
  if ([0, 1, 6, 7].any((j) => f.conf[j] < threshold)) return null;
  double c(int j, int k) => f.xyz[j * 3 + k];
  final w = (c(0, 0) - c(1, 0)).abs();
  final tx = (c(0, 0) + c(1, 0)) / 2 - (c(6, 0) + c(7, 0)) / 2;
  final ty = (c(0, 1) + c(1, 1)) / 2 - (c(6, 1) + c(7, 1)) / 2;
  final torso = math.sqrt(tx * tx + ty * ty);
  return torso < 1e-6 ? null : w / torso;
}

/// Exercises filmed from the side (exercise_info.dart placement); abduction is filmed
/// from the front.
const sideViewExercises = {'deep_squat', 'inline_lunge', 'sit_to_stand'};

/// Facing ratio above which a side-view exercise counts as turned towards the phone
/// (side-on 0.1-0.25; the 5 Dec squats turned ~45 deg were 0.57), and below which a
/// front-view exercise counts as turned sideways.
const sideMaxRatio = 0.45;
const frontMinRatio = 0.35;

/// True when the person faces the wrong way for [exercise], judged on the median
/// [ratios] of the last second.
bool wrongFacing(String exercise, List<double> ratios) {
  if (ratios.length < 5) return false;
  final s = [...ratios]..sort();
  final m = s[s.length ~/ 2];
  return sideViewExercises.contains(exercise) ? m > sideMaxRatio : m < frontMinRatio;
}

/// The hint text for the parts out of view, English or Malay.
String missingPartsText(List<String> parts, String lang) {
  const ms = {'shoulders': 'bahu', 'arms': 'lengan', 'hips': 'pinggul', 'knees': 'lutut', 'feet': 'kaki'};
  const en = {'shoulders': 'shoulders', 'arms': 'arms', 'hips': 'hips', 'knees': 'knees', 'feet': 'feet'};
  String join(List<String> w, String and) =>
      w.length <= 1 ? w.join() : '${w.sublist(0, w.length - 1).join(', ')} $and ${w.last}';
  if (lang == 'ms') {
    return 'Telefon tidak nampak ${join([for (final p in parts) ms[p]!], 'dan')} anda. '
        'Undur ke belakang atau alihkan telefon.';
  }
  return 'The phone can\'t see your ${join([for (final p in parts) en[p]!], 'and')}. '
      'Step back or move the phone.';
}

/// Trunk lean from vertical in one live frame, degrees (hips -> shoulders, as the
/// pipeline's trunk_lean). Uses whichever side is seen; null when neither is.
double? liveTrunkLean(RawPoseFrame f, double threshold) {
  final sides = [
    for (final s in [0, 1])
      if (f.conf[s] >= threshold && f.conf[6 + s] >= threshold) s,
  ];
  if (sides.isEmpty) return null;
  double d(int k) => sides.fold(0.0, (a, s) => a + f.xyz[s * 3 + k] - f.xyz[(6 + s) * 3 + k]) / sides.length;
  final x = d(0), y = d(1), z = d(2);
  final n = math.sqrt(x * x + y * y + z * z);
  return n < 1e-6 ? null : math.acos((y / n).clamp(-1.0, 1.0)) * 180 / math.pi;
}
