// monitoring.dart
// On-device model monitoring (item 3.5), shown in Settings > Developer:
// reject rate, the P(incorrect) histogram, the share of verdicts the user marked
// as wrong, and per-rep latency (median / p95, for E3a). Computed from LocalStore.

import 'package:ryo/data/local_store.dart';

class MonitoringStats {
  const MonitoringStats({
    required this.reps,
    required this.rejected,
    required this.scored,
    required this.incorrect,
    required this.flaggedWrong,
    required this.pHistogram,
    required this.latencyMedianMs,
    required this.latencyP95Ms,
    required this.inferenceMedianMs,
    required this.rejectReasons,
  });

  final int reps;
  final int rejected;
  final int scored;
  final int incorrect;
  final int flaggedWrong;

  /// Counts of P(incorrect) in 10 bins of width 0.1.
  final List<int> pHistogram;
  final double? latencyMedianMs;
  final double? latencyP95Ms;
  final double? inferenceMedianMs;
  final Map<String, int> rejectReasons;

  double? get rejectRate => reps > 0 ? rejected / reps : null;
  double? get incorrectRate => scored > 0 ? incorrect / scored : null;
  double? get flaggedWrongRate => scored > 0 ? flaggedWrong / scored : null;

  static double? _quantile(List<double> v, double q) {
    if (v.isEmpty) return null;
    final s = [...v]..sort();
    final pos = q * (s.length - 1);
    final lo = pos.floor(), hi = pos.ceil();
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  }

  factory MonitoringStats.fromReps(List<RepRow> reps) {
    final hist = List<int>.filled(10, 0);
    final total = <double>[], inf = <double>[];
    final reasons = <String, int>{};
    var rejected = 0, scored = 0, incorrect = 0, flagged = 0;
    for (final r in reps) {
      if (r.rejected) {
        rejected++;
        final k = r.rejectReason ?? 'unknown';
        reasons[k] = (reasons[k] ?? 0) + 1;
        continue;
      }
      scored++;
      if (r.incorrect ?? false) incorrect++;
      if (r.flaggedWrong) flagged++;
      final p = r.pIncorrect;
      if (p != null) hist[(p * 10).floor().clamp(0, 9)]++;
      total.add((r.preprocessUs + r.inferenceUs) / 1000);
      inf.add(r.inferenceUs / 1000);
    }
    return MonitoringStats(
      reps: reps.length,
      rejected: rejected,
      scored: scored,
      incorrect: incorrect,
      flaggedWrong: flagged,
      pHistogram: hist,
      latencyMedianMs: _quantile(total, 0.5),
      latencyP95Ms: _quantile(total, 0.95),
      inferenceMedianMs: _quantile(inf, 0.5),
      rejectReasons: reasons,
    );
  }
}
