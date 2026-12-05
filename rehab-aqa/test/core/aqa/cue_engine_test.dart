import 'package:flutter_test/flutter_test.dart';
import 'package:ryo/core/aqa/cue_engine.dart';
import 'package:ryo/core/aqa/monitoring.dart';
import 'package:ryo/core/aqa/preprocess_spec.dart';
import 'package:ryo/core/aqa/rules.dart';
import 'package:ryo/data/local_store.dart';

PreprocessSpec _spec() => PreprocessSpec.fromJson({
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

  test('cue values match ml/rehab/cues.py definitions', () {
    final v = cueValues(_peaks(knee: 90, hip: 70, trunk: 40));
    expect(v['knee_min'], 90);
    expect(v['hip_min'], 70);
    expect(v['trunk_max'], 40);
    expect(v['knee_max'], 175);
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
