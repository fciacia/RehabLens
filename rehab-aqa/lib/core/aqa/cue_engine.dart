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
    'elbow_min': lo('${moving}_elbow'),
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
    'hip_min': {1: ('Push your hips back and down', 'Tolak pinggul ke belakang dan ke bawah')},
    'trunk_max': {1: ('Keep your chest up', 'Tegakkan dada anda')},
  },
  'inline_lunge': {
    'knee_min': {1: ('Lower your back knee further', 'Rendahkan lutut belakang lagi')},
    'trunk_max': {1: ('Keep your body upright', 'Pastikan badan anda tegak')},
  },
  'sit_to_stand': {
    'knee_max': {-1: ('Stand up fully', 'Berdiri tegak sepenuhnya')},
    'trunk_max': {1: ('Lean forward less', 'Kurangkan condong ke hadapan')},
  },
  'shoulder_abduction': {
    'shoulder_max': {
      -1: ('Raise your arm higher', 'Angkat lengan lebih tinggi'),
      1: ('Don\'t lift your arm so high', 'Jangan angkat lengan terlalu tinggi'),
    },
    'elbow_min': {-1: ('Keep your elbow straight', 'Luruskan siku anda')},
    'trunk_max': {1: ('Don\'t lean your body sideways', 'Jangan condongkan badan ke sisi')},
  },
};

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
  /// A failed rule ([rulesFailed]) takes precedence: its feature is cued in the
  /// direction the rule failed.
  Cue? cueFor(String exercise, Map<String, (double, double)> peaks,
      {required bool incorrect, List<String> rulesFailed = const []}) {
    if (!incorrect) return null;
    final ex = spec.exercises[exercise];
    final ref = ex?.cueRef ?? const {};
    final msgs = _messages[exercise] ?? const {};
    final vals = cueValues(peaks);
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
      final m = msgs[f]?[dir];
      if (m == null) continue;
      final r = ref[f];
      final z = r == null || r.length < 2 || r[1] <= 0 ? 0.0 : (v! - r[0]) / r[1];
      return Cue(feature: f, z: z, value: v!, en: m.$1, ms: m.$2);
    }
    Cue? best;
    for (final e in msgs.entries) {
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
    return best ?? Cue(feature: 'general', z: 0, value: double.nan, en: _general.$1, ms: _general.$2);
  }
}
