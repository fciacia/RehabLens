// preprocess_spec.dart
// Loads assets/models/preprocess_spec.json, written by ml/scripts/02_build_spec.py.
// The same file drives the Python pipeline, so offline and on-phone preprocessing match.

import 'dart:convert';

import 'package:flutter/services.dart' show rootBundle;

/// Segmentation settings for one exercise (used by the rep segmenter).
class SegmenterSpec {
  const SegmenterSpec({
    required this.signal,
    required this.inverted,
    required this.startDown,
    required this.enterDeg,
    required this.bottomDeg,
    required this.exitDeg,
    required this.minRepMs,
    required this.maxRepMs,
    this.restDeg,
    this.shallowDeg,
    this.shallowMinMs = 200,
    this.shallowGapMs = 600,
    this.shallowMinHipDrop,
    this.shallowMaxSideways,
  });

  factory SegmenterSpec.fromJson(Map<String, dynamic> j) => SegmenterSpec(
        signal: j['signal'] as String,
        inverted: j['inverted'] as bool,
        startDown: (j['start'] as String) == 'down',
        enterDeg: (j['enter_deg'] as num).toDouble(),
        bottomDeg: (j['bottom_deg'] as num).toDouble(),
        exitDeg: (j['exit_deg'] as num).toDouble(),
        minRepMs: (j['min_rep_ms'] as num).toInt(),
        maxRepMs: (j['max_rep_ms'] as num).toInt(),
        restDeg: (j['rest_deg'] as num?)?.toDouble(),
        shallowDeg: (j['shallow_deg'] as num?)?.toDouble(),
        shallowMinMs: (j['shallow_min_ms'] as num?)?.toInt() ?? 200,
        shallowGapMs: (j['shallow_gap_ms'] as num?)?.toInt() ?? 600,
        shallowMinHipDrop: (j['shallow_min_hip_drop'] as num?)?.toDouble(),
        shallowMaxSideways: (j['shallow_max_sideways'] as num?)?.toDouble(),
      );

  /// mean_knee | front_knee | max_shoulder | ...
  final String signal;

  /// True when the driving angle rises during the movement (e.g. abduction).
  final bool inverted;

  /// True when the person starts in the "bottom" phase (sit-to-stand).
  final bool startDown;
  final double enterDeg;
  final double bottomDeg;
  final double exitDeg;
  final int minRepMs;
  final int maxRepMs;

  /// Nominal resting angle the thresholds were set for; null = fixed thresholds.
  /// With it, the segmenter lowers the thresholds by the same margins when the
  /// person's own resting angle reads lower.
  final double? restDeg;

  /// A dip of at least this many degrees below the resting level that comes back up
  /// without reaching the bottom is a (too-shallow) rep; null = ignored (not a rep).
  final double? shallowDeg;

  /// Shortest shallow dip, and the quiet time after a full rep before one can start.
  final int shallowMinMs;
  final int shallowGapMs;

  /// A shallow dip only counts when the mid-hip also goes down by at least this many
  /// torso lengths (aqa_session.dart bodyMotion). Standing still, landmark jitter can
  /// bend the knee signal by 10-20 deg while the hips do not move (phone test, 4 Dec 2026).
  final double? shallowMinHipDrop;

  /// ... and the mid-hip moves sideways by at most this many torso lengths: a step while
  /// walking into place also bends the knees (phone test 3, 4 Dec 2026: real shallow
  /// squats 0.02-0.13, walking 0.34-1.60).
  final double? shallowMaxSideways;
}

/// A bound on one cue feature (cue_engine.dart cueValues); failing it makes the rep
/// incorrect whatever the model says (ml/rehab/rules.py). With [ifShallow] the rule
/// instead fails when the rep segmenter marked the rep shallow (it never reached the
/// exercise's bottom threshold); [feature] is then the cue, in the +1 direction
/// (e.g. knee_min too high = squat deeper).
class RuleSpec {
  const RuleSpec({required this.feature, this.min, this.max, this.ifShallow = false});

  factory RuleSpec.fromJson(Map<String, dynamic> j) => RuleSpec(
        feature: j['feature'] as String,
        min: (j['min'] as num?)?.toDouble(),
        max: (j['max'] as num?)?.toDouble(),
        ifShallow: j['if_shallow'] == true,
      );

  final String feature;
  final double? min;
  final double? max;
  final bool ifShallow;

  /// +1 when the value is above [max], -1 when below [min], 0 when it passes
  /// (always 0 for an [ifShallow] rule, which does not look at the value).
  int check(double v) {
    if (v.isNaN || ifShallow) return 0;
    if (max != null && v > max!) return 1;
    if (min != null && v < min!) return -1;
    return 0;
  }
}

/// The phone model for one exercise and the input steps it expects
/// (written by ml/scripts/30_export.py; mirrors rehab.canonical and rehab.train.add_delta).
class ModelSpec {
  const ModelSpec({
    required this.variant,
    required this.fileInt8,
    required this.fileFp32,
    required this.canonicalSide,
    required this.deltaFrames,
    required this.channels,
    required this.zMean,
    required this.zStd,
  });

  factory ModelSpec.fromJson(Map<String, dynamic> j) {
    final z = j['zscore'] as Map<String, dynamic>;
    return ModelSpec(
      variant: j['variant'] as String,
      fileInt8: j['file_int8'] as String,
      fileFp32: j['file_fp32'] as String,
      canonicalSide: j['canonical_side'] as bool,
      deltaFrames: (j['delta_frames'] as num).toInt(),
      channels: (j['channels'] as num).toInt(),
      zMean: [for (final v in z['mean'] as List) (v as num).toDouble()],
      zStd: [for (final v in z['std'] as List) (v as num).toDouble()],
    );
  }

  final String variant;
  final String fileInt8;
  final String fileFp32;

  /// Mirror reps to the canonical working side before the model.
  final bool canonicalSide;

  /// > 0: append (x - mean of the first deltaFrames frames) as extra channels.
  final int deltaFrames;

  /// Model input channels after the delta step.
  final int channels;
  final List<double> zMean;
  final List<double> zStd;
}

/// Tree-ensemble model for one exercise (ml/scripts/34_export_trees.py).
class TreeSpec {
  const TreeSpec({required this.variant, required this.file, required this.canonicalSide});

  factory TreeSpec.fromJson(Map<String, dynamic> j) => TreeSpec(
        variant: j['variant'] as String,
        file: j['file'] as String,
        canonicalSide: (j['canonical_side'] as bool?) ?? true,
      );

  final String variant;
  final String file;
  final bool canonicalSide;
}

/// Per-exercise model settings.
class ExerciseSpec {
  const ExerciseSpec({
    required this.threshold,
    required this.cueRef,
    required this.segmenter,
    this.model,
    this.quality,
    this.trees,
    this.deploy = 'tcn',
    this.rules = const [],
    this.modelVerdict = true,
    this.rulesDecide = true,
  });

  factory ExerciseSpec.fromJson(Map<String, dynamic> j) => ExerciseSpec(
        threshold: (j['threshold'] as num).toDouble(),
        cueRef: {
          for (final e in ((j['cue_ref'] as Map?) ?? const {}).entries)
            e.key as String: [
              for (final v in e.value as List) (v as num).toDouble(),
            ],
        },
        segmenter:
            SegmenterSpec.fromJson(j['segmenter'] as Map<String, dynamic>),
        model: j['model'] == null
            ? null
            : ModelSpec.fromJson(j['model'] as Map<String, dynamic>),
        trees: j['trees'] == null ? null : TreeSpec.fromJson(j['trees'] as Map<String, dynamic>),
        deploy: (j['deploy'] as String?) ?? 'tcn',
        modelVerdict: (j['model_verdict'] as bool?) ?? true,
        rulesDecide: (j['rules_decide'] as bool?) ?? true,
        rules: [
          for (final r in (j['rules'] as List?) ?? const []) RuleSpec.fromJson(r as Map<String, dynamic>),
        ],
        quality: j['quality'] == null
            ? null
            : [
                for (final g in j['quality'] as List)
                  [
                    for (final alt in g as List)
                      [for (final i in alt as List) (i as num).toInt()],
                  ],
              ],
      );

  /// Decision threshold on P(incorrect), chosen offline to favour sensitivity.
  final double threshold;

  /// Cue reference: feature -> [mean, sd] over correct training reps.
  final Map<String, List<double>> cueRef;
  final SegmenterSpec segmenter;

  /// Null until a model has been exported for this exercise.
  final ModelSpec? model;

  /// Size-capped tree model (JSON, evaluated in Dart), when exported.
  final TreeSpec? trees;

  /// Bounds on cue features. A failed rule makes the rep incorrect only when
  /// [rulesDecide]; otherwise it is logged and can only supply the cue.
  final List<RuleSpec> rules;

  /// Which model the app runs: 'tcn' (TFLite) or 'trees'.
  final String deploy;

  /// False: the model's P is logged but only the rules decide the verdict (used for sit
  /// to stand from 5 to 14 Dec 2026, while its model was trained on clean Kinect data).
  final bool modelVerdict;

  /// False: the model alone decides the verdict (proposal V-F); failed rules do not.
  final bool rulesDecide;

  /// Quality gating: groups of alternative joint-index sets. A frame is usable when
  /// every group has one alternative whose joints are all visible. Null = all 12 joints.
  final List<List<List<int>>>? quality;
}

class PreprocessSpec {
  PreprocessSpec({
    required this.version,
    required this.joints,
    required this.mlkitIndex,
    required this.confThreshold,
    this.zScale = 1.0,
    required this.maxGapFrames,
    required this.maxMissingFrac,
    required this.targetHz,
    required this.prePadFrames,
    this.maxPoseJump,
    required this.sos,
    required this.zi,
    required this.rotationRefFrames,
    required this.outFrames,
    required this.dims,
    required this.angleNames,
    required this.zMean,
    required this.zStd,
    required this.exercises,
  });

  factory PreprocessSpec.fromJson(Map<String, dynamic> j) {
    List<double>? doubles(Object? v) =>
        v == null ? null : [for (final x in v as List) (x as num).toDouble()];
    final butter = j['butter'] as Map<String, dynamic>;
    final z = (j['zscore'] as Map<String, dynamic>?) ?? const {};
    return PreprocessSpec(
      version: (j['version'] as num).toInt(),
      joints: [for (final s in j['joints'] as List) s as String],
      mlkitIndex: [
        for (final i in j['mlkit_index'] as List) (i as num).toInt()
      ],
      confThreshold: (j['conf_threshold'] as num).toDouble(),
      zScale: (j['z_scale'] as num?)?.toDouble() ?? 1.0,
      maxGapFrames: (j['max_gap_frames'] as num).toInt(),
      maxMissingFrac: (j['max_missing_frac'] as num).toDouble(),
      targetHz: (j['target_hz'] as num).toDouble(),
      prePadFrames: (j['pre_pad_frames'] as num).toInt(),
      maxPoseJump: (j['max_pose_jump'] as num?)?.toDouble(),
      sos: [for (final r in butter['sos'] as List) doubles(r)!],
      zi: [for (final r in butter['zi'] as List) doubles(r)!],
      rotationRefFrames: (j['rotation_ref_frames'] as num).toInt(),
      outFrames: (j['out_frames'] as num).toInt(),
      dims: (j['dims'] as num).toInt(),
      angleNames: [
        for (final a in j['angles'] as List) (a as Map)['name'] as String
      ],
      zMean: doubles(z['mean']),
      zStd: doubles(z['std']),
      exercises: {
        for (final e in ((j['exercises'] as Map?) ?? const {}).entries)
          e.key as String:
              ExerciseSpec.fromJson(e.value as Map<String, dynamic>),
      },
    );
  }

  static Future<PreprocessSpec> loadAsset([
    String path = 'assets/models/preprocess_spec.json',
  ]) async =>
      PreprocessSpec.fromJson(
        jsonDecode(await rootBundle.loadString(path)) as Map<String, dynamic>,
      );

  final int version;
  final List<String> joints;

  /// BlazePose / ML Kit landmark index of each shared joint.
  final List<int> mlkitIndex;
  final double confThreshold;

  /// Multiplies the camera landmarks' depth (ML Kit z is on a much larger scale than x, y).
  final double zScale;
  final int maxGapFrames;
  final double maxMissingFrac;
  final double targetHz;
  final int prePadFrames;

  /// A window whose skeleton jumps more than this (median mid-hip move between frames,
  /// in torso lengths; aqa_session.dart poseJump) is not a person and not counted.
  /// Phone test 4 (4 Dec 2026): a pose found on an object jumped 0.41 per frame, a
  /// person 0.01-0.06. Null = no check.
  final double? maxPoseJump;

  /// Butterworth second-order sections: [b0, b1, b2, a0, a1, a2] per section.
  final List<List<double>> sos;

  /// Steady-state filter state per section (scipy sosfilt_zi), scaled by x[0].
  final List<List<double>> zi;
  final int rotationRefFrames;
  final int outFrames;
  final int dims;
  final List<String> angleNames;
  final List<double>? zMean;
  final List<double>? zStd;
  final Map<String, ExerciseSpec> exercises;

  int get nJoints => joints.length;
}
