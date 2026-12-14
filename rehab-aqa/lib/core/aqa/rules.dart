// rules.dart
// Per-exercise rules (spec exercises.<ex>.rules; twin of ml/rehab/rules.py): bounds
// on cue features (cue_engine.dart cueValues). Where the
// spec's rules_decide is true a failed rule makes the rep incorrect whatever the model
// says; otherwise the model decides and the rule can only supply the cue. Rules cover errors the training data does not label the way
// a physiotherapist would: REHAB24-6's incorrect squats are deeper than its correct
// ones, so its model cannot flag a too-shallow squat (phone test, 4 Dec 2026).

import 'package:ryo/core/aqa/preprocess_spec.dart';

/// Features whose rule fails, in rule order, each once. [shallow]: the rep segmenter
/// marked the rep shallow (RepWindow.shallow), which fails the `if_shallow` rules.
List<String> ruleFailures(Map<String, double> values, List<RuleSpec> rules, {bool shallow = false}) {
  final out = <String>[];
  for (final r in rules) {
    final v = values[r.feature];
    final fails = r.ifShallow ? shallow : (v != null && r.check(v) != 0);
    if (fails && !out.contains(r.feature)) out.add(r.feature);
  }
  return out;
}
