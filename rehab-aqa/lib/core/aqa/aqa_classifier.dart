// aqa_classifier.dart
// Runs the exercise's shipped model (spec `deploy`: trees from JSON, or the TFLite TCN) on
// one preprocessed repetition. TCN input [1, 100, channels] float32 (z-scored inside
// buildModelInput), output [1, 1] = P(incorrect). The int8 model keeps float32
// input/output, so no quantisation code is needed here.
//
// The TCNs have 28-43k parameters, so inference takes about a millisecond; it runs on
// the calling isolate and the time is recorded for E3.

import 'dart:typed_data';

import 'package:ryo/core/aqa/model_input.dart';
import 'package:ryo/core/aqa/preprocess.dart';
import 'package:ryo/core/aqa/preprocess_spec.dart';
import 'package:ryo/core/aqa/tree_model.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

class AqaVerdict {
  const AqaVerdict({
    required this.pIncorrect,
    required this.threshold,
    required this.mirrored,
    required this.inferenceUs,
    required this.variant,
    this.rulesFailed = const [],
    this.modelVerdict = true,
    this.rulesDecide = true,
  });

  final double pIncorrect;
  final double threshold;

  /// The rep was mirrored to the canonical side before the model.
  final bool mirrored;
  final int inferenceUs;
  final String variant;

  /// Cue features whose spec rule failed (rules.dart). Any one makes the rep incorrect
  /// when [rulesDecide]; otherwise they are only logged and can supply the cue.
  final List<String> rulesFailed;

  /// False when the exercise is judged by its rules alone (spec model_verdict); the
  /// model's P is still computed and logged.
  final bool modelVerdict;

  /// False when the model alone decides (spec rules_decide).
  final bool rulesDecide;

  bool get modelIncorrect => modelVerdict && pIncorrect >= threshold;
  bool get incorrect => modelIncorrect || (rulesDecide && rulesFailed.isNotEmpty);

  AqaVerdict withRules(List<String> failed) => AqaVerdict(
        pIncorrect: pIncorrect,
        threshold: threshold,
        mirrored: mirrored,
        inferenceUs: inferenceUs,
        variant: variant,
        rulesFailed: failed,
        modelVerdict: modelVerdict,
        rulesDecide: rulesDecide,
      );
}

class AqaClassifier {
  AqaClassifier(this.spec, {this.useInt8 = true, this.threads = 2, this.forceDeploy});

  final PreprocessSpec spec;
  final bool useInt8;
  final int threads;

  /// 'trees' or 'tcn' overrides the spec's deploy field (latency benchmark and tests only).
  final String? forceDeploy;
  final _interpreters = <String, Interpreter>{};
  final _trees = <String, TreeEnsemble>{};

  bool isLoaded(String exercise) => _interpreters.containsKey(exercise) || _trees.containsKey(exercise);

  bool _useTrees(String exercise) {
    final e = spec.exercises[exercise];
    return e != null && e.trees != null && ((forceDeploy ?? e.deploy) == 'trees' || e.model == null);
  }

  /// Loads the exercise's model and runs a few warm-up calls.
  Future<void> load(String exercise) async {
    if (isLoaded(exercise)) return;
    if (_useTrees(exercise)) {
      _trees[exercise] = await TreeEnsemble.loadAsset(spec.exercises[exercise]!.trees!.file);
      return;
    }
    final m = _model(exercise);
    final options = InterpreterOptions()..threads = threads;
    final interp = await Interpreter.fromAsset(
        useInt8 ? m.fileInt8 : m.fileFp32,
        options: options);
    interp.allocateTensors();
    _interpreters[exercise] = interp;
    final dummy = Float32List(spec.outFrames * m.channels);
    for (var i = 0; i < 3; i++) {
      _run(interp, dummy);
    }
  }

  ModelSpec _model(String exercise) {
    final m = spec.exercises[exercise]?.model;
    if (m == null) throw StateError('no model exported for $exercise');
    return m;
  }

  double _run(Interpreter interp, Float32List input) {
    interp.runInference(
        [input.buffer.asUint8List(input.offsetInBytes, input.lengthInBytes)]);
    final out = interp.getOutputTensor(0).data;
    return Float32List.sublistView(Uint8List.fromList(out))[0];
  }

  /// Classifies one accepted repetition. [pre] must not be rejected.
  AqaVerdict classify(String exercise, PreprocessResult pre) {
    final forest = _trees[exercise];
    if (forest != null) {
      final ts = spec.exercises[exercise]!.trees!;
      final mirrored = ts.canonicalSide && needsMirror(pre.rawFeatures!, exercise, dims: spec.dims);
      final raw = mirrored ? mirrorRep(pre.rawFeatures!, dims: spec.dims) : pre.rawFeatures!;
      final sw = Stopwatch()..start();
      final p = forest.predict(raw);
      sw.stop();
      return AqaVerdict(
        pIncorrect: p,
        threshold: spec.exercises[exercise]!.threshold,
        mirrored: mirrored,
        inferenceUs: sw.elapsedMicroseconds,
        variant: ts.variant,
        modelVerdict: spec.exercises[exercise]!.modelVerdict,
        rulesDecide: spec.exercises[exercise]!.rulesDecide,
      );
    }
    final interp = _interpreters[exercise];
    if (interp == null) throw StateError('call load("$exercise") first');
    final m = _model(exercise);
    final (input, mirrored) = buildModelInput(pre.rawFeatures!, exercise, m);
    final sw = Stopwatch()..start();
    final p = _run(interp, input);
    sw.stop();
    return AqaVerdict(
      pIncorrect: p,
      threshold: spec.exercises[exercise]!.threshold,
      mirrored: mirrored,
      inferenceUs: sw.elapsedMicroseconds,
      variant: m.variant,
      modelVerdict: spec.exercises[exercise]!.modelVerdict,
      rulesDecide: spec.exercises[exercise]!.rulesDecide,
    );
  }

  void close() {
    for (final i in _interpreters.values) {
      i.close();
    }
    _interpreters.clear();
    _trees.clear();
  }
}
