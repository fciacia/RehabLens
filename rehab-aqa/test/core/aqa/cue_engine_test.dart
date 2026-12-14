import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:ryo/core/aqa/cue_engine.dart';
import 'package:ryo/core/aqa/monitoring.dart';
import 'package:ryo/core/aqa/preprocess.dart';
import 'package:ryo/core/aqa/preprocess_spec.dart';
import 'package:ryo/core/aqa/rules.dart';
import 'package:ryo/data/local_store.dart';

PreprocessSpec _spec({bool rulesDecide = true}) => PreprocessSpec.fromJson({
      'version': 1,
      'joints': List.generate(12, (i) => 'j$i'),
      'mlkit_index': List.generate(12, (i) => i),
      'conf_threshold': 0.5,
      'max_gap_frames': 5,
      'max_missing_frac': 0.2,
      'target_hz': 30,
      'pre_pad_frames': 15,
      'butter': {'sos': <Object>[], 'zi': <Object>[]},
      'rotation_ref_frames': 10,
      'out_frames': 100,
      'dims': 3,
      'angles': <Object>[],
      'exercises': {
        'deep_squat': {
          'threshold': 0.5,
          'rules_decide': rulesDecide,
          'segmenter': {
            'signal': 'mean_knee', 'inverted': false, 'start': 'up', 'enter_deg': 155, 'bottom_deg': 140,
            'exit_deg': 160, 'min_rep_ms': 800, 'max_rep_ms': 10000,
          },
          'cue_ref': {'knee_min': [79.0, 13.0], 'hip_min': [74.0, 16.0], 'trunk_max': [33.0, 10.0]},
          'rules': [
            {'feature': 'knee_min', 'max': 130},
            {'feature': 'knee_min', 'if_shallow': true},
          ],
        },
      },
    });

Map<String, (double, double)> _peaks({double knee = 80, double hip = 74, double trunk = 33}) => {
      'l_knee': (knee, 175), 'r_knee': (knee + 2, 175), 'l_hip': (hip, 170), 'r_hip': (hip + 1, 170),
      'trunk_lean': (2, trunk), 'l_shoulder': (10, 30), 'r_shoulder': (10, 30), 'l_elbow': (150, 170),
      'r_elbow': (150, 170),
    };

void main() {
  final cues = CueEngine(_spec());

  test('a shallow squat is told to go deeper', () {
    final c = cues.cueFor('deep_squat', _peaks(knee: 125), incorrect: true)!;
    expect(c.feature, 'knee_min');
    expect(c.z, greaterThan(3));
    expect(c.en, contains('deeper'));
    expect(c.text('ms'), contains('dalam'));
  });

  test('the feature furthest from the correct range wins', () {
    final c = cues.cueFor('deep_squat', _peaks(knee: 95, trunk: 70), incorrect: true)!;
    expect(c.feature, 'trunk_max'); // z 3.7 vs knee 1.2
  });

  test('correct reps get no cue; incorrect reps inside the range get the general cue', () {
    expect(cues.cueFor('deep_squat', _peaks(knee: 125), incorrect: false), isNull);
    expect(cues.cueFor('deep_squat', _peaks(), incorrect: true)!.feature, 'general');
  });

  group('rules', () {
    final rules = _spec().exercises['deep_squat']!.rules;

    test('a squat that stays above 130 deg at the knee fails the depth rule', () {
      expect(ruleFailures(cueValues(_peaks(knee: 140)), rules), ['knee_min']);
      expect(ruleFailures(cueValues(_peaks(knee: 95)), rules), isEmpty);
      expect(ruleFailures({'knee_min': double.nan}, rules), isEmpty);
    });

    test('a failed rule is cued first, even when another feature is further out', () {
      final c = cues.cueFor('deep_squat', _peaks(knee: 140, trunk: 90), incorrect: true, rulesFailed: ['knee_min'])!;
      expect(c.feature, 'knee_min');
      expect(c.en, contains('deeper'));
    });

    test('a shallow rep fails the squat rules even under 130 deg, and is cued "deeper"', () {
      // Phone test 2 (4 Dec 2026): shallow squats bottomed at 122-130 deg.
      expect(ruleFailures(cueValues(_peaks(knee: 125)), rules), isEmpty);
      expect(ruleFailures(cueValues(_peaks(knee: 125)), rules, shallow: true), ['knee_min']);
      expect(ruleFailures(cueValues(_peaks(knee: 140)), rules, shallow: true), ['knee_min']); // once
      final c = cues.cueFor('deep_squat', _peaks(knee: 125), incorrect: true, rulesFailed: ['knee_min'])!;
      expect(c.feature, 'knee_min');
      expect(c.en, contains('deeper'));
    });
  });

  test('where the model decides, the angle furthest from the correct range is cued before a failed rule', () {
    final c = CueEngine(_spec(rulesDecide: false));
    // z: trunk (90 - 33) / 10 = 5.7, knee (140 - 79) / 13 = 4.7
    expect(c.cueFor('deep_squat', _peaks(knee: 140, trunk: 90), incorrect: true, rulesFailed: ['knee_min'])!.feature, 'trunk_max');
    // Nothing stands out: the failed rule is the fallback, not the general cue.
    expect(c.cueFor('deep_squat', _peaks(), incorrect: true, rulesFailed: ['knee_min'])!.feature, isNot('trunk_max'));
    // A correct rep is never cued, whatever the rules say.
    expect(c.cueFor('deep_squat', _peaks(knee: 140), incorrect: false, rulesFailed: ['knee_min']), isNull);
  });

  test('cue values match ml/rehab/cues.py definitions', () {
    final v = cueValues(_peaks(knee: 90, hip: 70, trunk: 40));
    expect(v['knee_min'], 90);
    expect(v['hip_min'], 70);
    expect(v['trunk_max'], 40);
    expect(v['knee_max'], 175);
  });

  test('a squat that does not go past parallel fails the depth rule and is told to go deeper', () {
    // hip_below_knee: (min, max) of mid-knee y minus mid-hip y, torso lengths (> 0 = past parallel).
    final half = {..._peaks(knee: 90), 'hip_below_knee': (-0.9, -0.42)};
    final deep = {..._peaks(knee: 30), 'hip_below_knee': (-0.9, 0.2)};
    final rule = [RuleSpec.fromJson({'feature': 'hip_below_knee', 'min': 0.0})];
    expect(ruleFailures(cueValues(half), rule), ['hip_below_knee']);
    expect(ruleFailures(cueValues(deep), rule), isEmpty);
  });

  test('position features match their definitions (twin: ml/tests/test_rules.py)', () {
    final p = positionPeaks(_syntheticRep(), _sharedJoints);
    const deg = 180 / math.pi;
    expect(p['side_tilt']!.$2, closeTo(math.atan2(0.1, 0.99) * deg, 1e-6));
    expect(p['pelvis_tilt']!.$2, closeTo(math.atan2(0.02, 0.2) * deg, 1e-6));
    expect(p['hands_height']!.$1, closeTo(1.1, 1e-9)); // 10th percentile: the one-frame dip to 0.3 is ignored
    expect(p['weight_shift']!.$2, closeTo(0.3, 1e-9));
    expect(p['hip_below_knee']!.$2, closeTo(-1.0, 1e-9));
    expect(p['trunk_flex']!.$2, closeTo(math.atan2(0.1, 0.99) * deg, 1e-6));
  });

  test('head and toe features match their definitions (twin: ml/tests/test_rules.py)', () {
    final f = extraPointFeatures(_syntheticRep(), _syntheticExtra(), _sharedJoints);
    const deg = 180 / math.pi;
    expect(f['head_side'], closeTo(math.atan2(0.1, 0.4) * deg, 1e-6));
    expect(f['head_fwd'], closeTo(math.atan2(0.1, 0.4) * deg, 1e-6));
    expect(f['heel_lift'], closeTo(0.1, 1e-9));
    expect(f['front_foot_sideways'], closeTo(0.4, 1e-9));
    final g = extraPointFeatures(_syntheticRep(), _syntheticExtra(), _sharedJoints, valid: [false, true, true]);
    expect(g.containsKey('head_side'), isFalse);
    expect(g.containsKey('heel_lift'), isTrue);
  });

  test('every UI-PRMD rule in the app spec names a cue feature that has a message', () {
    final spec = jsonDecode(File('assets/models/preprocess_spec.json').readAsStringSync()) as Map<String, dynamic>;
    final vals = cueValues({
      ..._peaks(),
      ...positionPeaks(_syntheticRep(), _sharedJoints),
      for (final e in extraPointFeatures(_syntheticRep(), _syntheticExtra(), _sharedJoints).entries) e.key: (e.value, e.value),
    });
    for (final e in (spec['exercises'] as Map<String, dynamic>).entries) {
      for (final r in (e.value['rules'] as List? ?? const [])) {
        final f = (r as Map<String, dynamic>)['feature'] as String;
        expect(vals.containsKey(f), isTrue, reason: '${e.key}: $f');
        final rule = RuleSpec.fromJson(r);
        expect(hasCueMessage(e.key, f, rule.max != null ? 1 : -1), isTrue, reason: '${e.key}: $f has no message');
      }
    }
  });

  test('monitoring stats', () {
    RepRow rep(int i, {bool rejected = false, double p = 0.2, bool flagged = false}) => RepRow(
          sessionId: 1, index: i, startMs: 0, endMs: 1, rejected: rejected, rejectReason: rejected ? 'gap_too_long' : null,
          pIncorrect: rejected ? null : p, incorrect: rejected ? null : p >= 0.5, preprocessUs: 3000,
          inferenceUs: 1000, flaggedWrong: flagged,
        );
    final s = MonitoringStats.fromReps([rep(1), rep(2, p: 0.9, flagged: true), rep(3, rejected: true), rep(4, p: 0.55)]);
    expect(s.reps, 4);
    expect(s.rejectRate, 0.25);
    expect(s.incorrectRate, closeTo(2 / 3, 1e-9));
    expect(s.flaggedWrong, 1);
    expect(s.pHistogram[2], 1);
    expect(s.pHistogram[9], 1);
    expect(s.latencyMedianMs, 4.0);
    expect(s.rejectReasons, {'gap_too_long': 1});
  });
}

const _sharedJoints = [
  'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow', 'l_wrist', 'r_wrist',
  'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle',
];

/// Same rep as ml/tests/test_rules.py _synthetic_rep.
List<Float64List> _syntheticRep() => [
      for (var t = 0; t < 100; t++)
        Float64List.fromList([
          0.2 + (t == 50 ? 0.1 : 0), 1, 0, -0.2 + (t == 50 ? 0.1 : 0), 1, 0, // shoulders
          0, 0, 0, 0, 0, 0, // elbows
          0.2, t == 50 ? 0.3 : 1.1, 0.2, -0.2, 1.1, 0.2, // wrists
          0.1, t == 50 ? 0.02 : 0, 0, -0.1, 0, 0, // hips
          0.1, -1, 0, -0.1, -1, 0, // knees
          0.1 - (t == 50 ? 0.3 : 0), -2, 0, -0.1 - (t == 50 ? 0.3 : 0), -2, 0, // ankles
          ...List.filled(9, 90.0), // angles
        ]),
    ];

/// Same head and toes as ml/tests/test_rules.py _synthetic_extra.
List<Float64List> _syntheticExtra() => [
      for (var t = 0; t < 100; t++)
        Float64List.fromList([
          t == 50 ? 0.2 : 0, 1.4, t == 50 ? 0.1 : 0, // head
          0.1, t == 50 ? -2.15 : -2.05, 0.2, // left toe
          -0.1 + (t == 50 ? 0.4 : 0), t == 50 ? -2.15 : -2.05, 0.2, // right toe
        ]),
    ];
