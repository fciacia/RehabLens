// rules.dart
// Per-exercise rules (spec exercises.<ex>.rules; twin of ml/rehab/rules.py): bounds
// on cue features (cue_engine.dart cueValues). A failed rule makes the rep incorrect
// whatever the model says. Rules cover errors the training data does not label the way
// a physiotherapist would: REHAB24-6's incorrect squats are deeper than its correct
// ones, so its model cannot flag a too-shallow squat (phone test, 4 Dec 2026).

import 'package:ryo/core/aqa/preprocess_spec.dart';

/// Features whose rule fails, in rule order.
List<String> ruleFailures(Map<String, double> values, List<RuleSpec> rules) => [
      for (final r in rules)
        if (values[r.feature] case final v? when r.check(v) != 0) r.feature,
    ];
