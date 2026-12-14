// cue_engine.dart
// One corrective cue per incorrect repetition (proposal Fig. 7a, item 3.4).
// Mirrors ml/rehab/cues.py: each cue feature is one number from the rep's peak
// angles; the spec's cue_ref holds its mean and SD over correct reps
// (ml/scripts/32_cue_ref.py). The cue names the feature furthest outside the
// correct range, in the direction that has a message (English or Malay).

import 'dart:math' as math;

import 'package:ryo/core/aqa/preprocess_spec.dart';

class Cue {
  const Cue({required this.feature, required this.z, required this.value, required this.en, required this.ms});

  /// Cue feature (knee_min, trunk_max, ...); 'general' when no feature stands out.
  final String feature;

  /// (value - correct mean) / correct SD.
  final double z;
  final double value;
  final String en;
  final String ms;

  String text(String language) => language == 'ms' ? ms : en;
}

/// Cue feature values from the rep's peak angles (name -> (min, max)).
Map<String, double> cueValues(Map<String, (double, double)> peaks) {
  double lo(String n) => peaks[n]?.$1 ?? double.nan;
  double hi(String n) => peaks[n]?.$2 ?? double.nan;
  double range(String n) => hi(n) - lo(n);
  final moving = range('l_shoulder') >= range('r_shoulder') ? 'l' : 'r';
  return {
    'knee_min': math.min(lo('l_knee'), lo('r_knee')),
    'knee_max': math.min(hi('l_knee'), hi('r_knee')),
    'knee_range': math.max(range('l_knee'), range('r_knee')),
    'hip_min': math.min(lo('l_hip'), lo('r_hip')),
    'trunk_max': hi('trunk_lean'),
    'shoulder_max': math.max(hi('l_shoulder'), hi('r_shoulder')),
    // Elbow while the arm is raised (preprocess.dart); the whole rep if not logged.
    'elbow_min': peaks.containsKey('${moving}_elbow_raised') ? lo('${moving}_elbow_raised') : lo('${moving}_elbow'),
    // UI-PRMD criteria from the positions (preprocess.dart positionPeaks).
    // Deepest point of the hips relative to the knees (torso lengths; > 0 = past parallel).
    'hip_below_knee': hi('hip_below_knee'),
    'side_tilt': hi('side_tilt'),
    'pelvis_tilt': hi('pelvis_tilt'),
    'hands_height': lo('hands_height'),
    'weight_shift': hi('weight_shift'),
    'trunk_flex': hi('trunk_flex'),
    // Head and toes (preprocess.dart extraPointFeatures); NaN when not seen.
    'heel_lift': hi('heel_lift'),
    'front_foot_sideways': hi('front_foot_sideways'),
    'head_side': hi('head_side'),
    'head_fwd': hi('head_fwd'),
  };
}

/// Messages per exercise, feature and direction (+1: value above the correct
/// range, -1: below). Directions without a message are never cued.
const _messages = <String, Map<String, Map<int, (String, String)>>>{
  'deep_squat': {
    'knee_min': {
      1: ('Squat deeper: bend your knees more', 'Turun lebih dalam: bengkokkan lutut lagi'),
      -1: ('Don\'t squat quite so deep', 'Jangan turun terlalu dalam'),
    },
    'knee_range': {-1: ('Squat deeper: bend your knees more', 'Turun lebih dalam: bengkokkan lutut lagi')},
    'hip_below_knee': {-1: ('Squat deeper: hips below your knees', 'Turun lebih dalam: pinggul di bawah lutut')},
    'heel_lift': {1: ('Keep your heels on the floor', 'Pastikan tumit kekal di lantai')},
    'trunk_flex': {1: ('Keep your chest up: don\'t bend forward so much', 'Tegakkan dada: jangan terlalu membongkok')},
    'hip_min': {1: ('Push your hips back and down', 'Tolak pinggul ke belakang dan ke bawah')},
    'trunk_max': {1: ('Keep your chest up', 'Tegakkan dada anda')},
  },
  'inline_lunge': {
    'knee_min': {1: ('Lower your back knee further', 'Rendahkan lutut belakang lagi')},
    'trunk_max': {1: ('Keep your body upright', 'Pastikan badan anda tegak')},
    'side_tilt': {1: ('Don\'t lean to the side', 'Jangan condong ke sisi')},
    'front_foot_sideways': {1: ('Step straight forward, feet in line', 'Langkah lurus ke hadapan, kaki sebaris')},
  },
  'sit_to_stand': {
    'knee_max': {-1: ('Stand up fully', 'Berdiri tegak sepenuhnya')},
    'trunk_max': {1: ('Lean forward less', 'Kurangkan condong ke hadapan')},
    'pelvis_tilt': {1: ('Keep your hips level', 'Pastikan pinggul anda sama rata')},
    'hands_height': {
      -1: ('Cross your arms on your chest; don\'t push off with your hands',
          'Silangkan tangan di dada; jangan tolak dengan tangan'),
    },
    'weight_shift': {1: ('Keep your weight on both legs', 'Agihkan berat badan pada kedua-dua kaki')},
  },
  'shoulder_abduction': {
    'shoulder_max': {
      -1: ('Raise your arm higher', 'Angkat lengan lebih tinggi'),
      1: ('Don\'t lift your arm so high', 'Jangan angkat lengan terlalu tinggi'),
    },
    'elbow_min': {-1: ('Keep your elbow straight', 'Luruskan siku anda')},
    'trunk_max': {1: ('Keep your body upright', 'Pastikan badan anda tegak')},
    'side_tilt': {1: ('Don\'t lean your body sideways', 'Jangan condongkan badan ke sisi')},
    'head_side': {1: ('Keep your head straight', 'Pastikan kepala anda lurus')},
    'head_fwd': {1: ('Keep your head straight', 'Pastikan kepala anda lurus')},
  },
};

/// Whether [exercise] has a cue for [feature] in direction [dir] (+1 above, -1 below).
bool hasCueMessage(String exercise, String feature, int dir) => _messages[exercise]?[feature]?[dir] != null;

const _general = ('Slow down and control the movement', 'Perlahan dan kawal pergerakan anda');

/// Range-of-motion feature shown on the progress screen, per exercise.
const romFeature = <String, String>{
  'deep_squat': 'knee_min',
  'inline_lunge': 'knee_min',
  'sit_to_stand': 'knee_max',
  'shoulder_abduction': 'shoulder_max',
};

class CueEngine {
  const CueEngine(this.spec, {this.minAbsZ = 1.0});

  final PreprocessSpec spec;

  /// A feature must be at least this many SDs outside the correct mean to be cued.
  final double minAbsZ;

  /// The cue for one repetition, or null when there is nothing to say.
  /// Only incorrect reps get a cue; a correct rep returns null.
  ///
  /// When the model decides (spec rules_decide false) the cue names the feature furthest
  /// outside the correct range, as the proposal words it, and a failed rule
  /// ([rulesFailed]) is used only when no feature stands out. The rules follow UI-PRMD's
  /// standard and the camera models REHAB24-6's, so rule-first would tell a person whose
  /// squat was flagged as too deep to go deeper. When the rules decide, they come first.
  Cue? cueFor(String exercise, Map<String, (double, double)> peaks,
      {required bool incorrect, List<String> rulesFailed = const []}) {
    if (!incorrect) return null;
    final vals = cueValues(peaks);
    final rulesFirst = spec.exercises[exercise]?.rulesDecide ?? true;
    final cue = rulesFirst
        ? _ruleCue(exercise, vals, rulesFailed) ?? _rangeCue(exercise, vals)
        : _rangeCue(exercise, vals) ?? _ruleCue(exercise, vals, rulesFailed);
    return cue ?? Cue(feature: 'general', z: 0, value: double.nan, en: _general.$1, ms: _general.$2);
  }

  /// The first failed rule with a message, cued in the direction it failed.
  Cue? _ruleCue(String exercise, Map<String, double> vals, List<String> rulesFailed) {
    final ex = spec.exercises[exercise];
    for (final f in rulesFailed) {
      final v = vals[f];
      // Direction: the first value rule on this feature that fails; a shallow rep
      // (an `if_shallow` rule) means the +1 direction (e.g. squat deeper).
      final rs = ex?.rules.where((r) => r.feature == f).toList() ?? const <RuleSpec>[];
      var dir = 0;
      if (v != null) {
        for (final r in rs) {
          dir = r.check(v);
          if (dir != 0) break;
        }
      }
      if (dir == 0 && rs.any((r) => r.ifShallow)) dir = 1;
      final m = _messages[exercise]?[f]?[dir];
      if (m == null || v == null) continue;
      final r = ex?.cueRef[f];
      final z = r == null || r.length < 2 || r[1] <= 0 ? 0.0 : (v - r[0]) / r[1];
      return Cue(feature: f, z: z, value: v, en: m.$1, ms: m.$2);
    }
    return null;
  }

  /// The feature furthest outside the range of correct reps, at least [minAbsZ] SDs out.
  Cue? _rangeCue(String exercise, Map<String, double> vals) {
    final ref = spec.exercises[exercise]?.cueRef ?? const {};
    Cue? best;
    for (final e in (_messages[exercise] ?? const <String, Map<int, (String, String)>>{}).entries) {
      final r = ref[e.key];
      final v = vals[e.key];
      if (r == null || r.length < 2 || v == null || v.isNaN || r[1] <= 0) continue;
      final z = (v - r[0]) / r[1];
      final m = e.value[z >= 0 ? 1 : -1];
      if (m == null || z.abs() < minAbsZ) continue;
      if (best == null || z.abs() > best.z.abs()) {
        best = Cue(feature: e.key, z: z, value: v, en: m.$1, ms: m.$2);
      }
    }
    return best;
  }
}
