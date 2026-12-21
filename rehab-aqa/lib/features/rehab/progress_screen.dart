// progress_screen.dart
// Progress / range-of-motion dashboard (proposal Fig. 7c): per exercise, the
// session-by-session range of motion and the share of correct reps.

import 'dart:math' as math;

import 'package:fl_chart/fl_chart.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:ryo/data/local_store.dart';
import 'package:ryo/features/rehab/exercise_info.dart';
import 'package:ryo/features/rehab/rehab_settings.dart';

class SessionPoint {
  const SessionPoint(this.session, this.rom, this.correctRate);

  final SessionRow session;

  /// Mean ROM over the session's scored reps (degrees), or null.
  final double? rom;
  final double? correctRate;
}

final progressExerciseProvider = StateProvider<String>((ref) => 'deep_squat');

final progressProvider = FutureProvider.autoDispose.family<List<SessionPoint>, String>((ref, exercise) async {
  ref.watch(storeVersionProvider);
  final store = await ref.watch(localStoreProvider.future);
  return sessionTrend(store, exercise);
});

/// This exercise's sessions with at least one rep, oldest first, with their mean range of
/// motion and correct rate (the dashboard and the therapist report use the same numbers).
Future<List<SessionPoint>> sessionTrend(LocalStore store, String exercise) async {
  final sessions = (await store.sessions(exercise: exercise, limit: 60)).reversed.toList();
  final reps = await store.allReps(limit: 20000);
  final romBySession = <int, List<double>>{};
  for (final r in reps) {
    if (!r.rejected && r.rom != null) (romBySession[r.sessionId] ??= []).add(r.rom!);
  }
  return [
    for (final s in sessions)
      if (s.nReps > 0)
        SessionPoint(
          s,
          romBySession[s.id] == null ? null : romBySession[s.id]!.reduce((a, b) => a + b) / romBySession[s.id]!.length,
          s.correctRate,
        ),
  ];
}

/// Axis limits on whole multiples of a round step (10, 20 or 50) that contain [lo]..[hi].
({double min, double max, double step}) niceAxis(double lo, double hi) {
  final span = hi - lo;
  final step = span <= 50 ? 10.0 : (span <= 100 ? 20.0 : 50.0);
  final min = (lo / step).floorToDouble() * step;
  final max = (hi / step).ceilToDouble() * step;
  return (min: min, max: max > min ? max : min + step, step: step);
}

class ProgressScreen extends ConsumerWidget {
  const ProgressScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final lang = ref.watch(rehabSettingsProvider).language;
    final ex = ref.watch(progressExerciseProvider);
    final info = exerciseInfo(ex);
    final data = ref.watch(progressProvider(ex));
    final t = Theme.of(context).textTheme;
    return Scaffold(
      appBar: AppBar(title: Text(lang == 'ms' ? 'Kemajuan' : 'Progress')),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Wrap(spacing: 8, runSpacing: 8, children: [
            for (final e in exercises)
              ChoiceChip(
                label: Text(e.name(lang)),
                selected: e.id == ex,
                onSelected: (_) => ref.read(progressExerciseProvider.notifier).state = e.id,
              ),
          ]),
          const SizedBox(height: 16),
          data.when(
            loading: () => const Center(child: CircularProgressIndicator()),
            error: (e, _) => Text('$e'),
            data: (pts) {
              if (pts.isEmpty) {
                return Text(lang == 'ms'
                    ? 'Belum ada sesi untuk senaman ini.'
                    : 'No sessions for this exercise yet.');
              }
              final rom = [
                for (var i = 0; i < pts.length; i++)
                  if (pts[i].rom != null) FlSpot(i + 1.0, pts[i].rom!),
              ];
              final rate = [
                for (var i = 0; i < pts.length; i++)
                  if (pts[i].correctRate != null) FlSpot(i + 1.0, pts[i].correctRate! * 100),
              ];
              return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text('${info.romLabel(lang)} (°)', style: t.titleMedium),
                Text(
                  info.romHigherIsBetter
                      ? (lang == 'ms' ? 'Lebih tinggi = lebih banyak pergerakan' : 'Higher = more movement')
                      : (lang == 'ms' ? 'Lebih rendah = lebih dalam' : 'Lower = deeper'),
                  style: t.bodySmall,
                ),
                const SizedBox(height: 8),
                SizedBox(height: 200, child: _chart(context, rom, Colors.teal)),
                const SizedBox(height: 24),
                Text(lang == 'ms' ? 'Ulangan betul (%)' : 'Correct reps (%)', style: t.titleMedium),
                const SizedBox(height: 8),
                SizedBox(height: 200, child: _chart(context, rate, Colors.green, minY: 0, maxY: 100)),
                const SizedBox(height: 8),
                Text(
                  lang == 'ms' ? 'Paksi mendatar: nombor sesi' : 'Horizontal axis: session number',
                  style: t.bodySmall,
                ),
              ]);
            },
          ),
        ],
      ),
    );
  }

  Widget _chart(BuildContext context, List<FlSpot> spots, Color color, {double? minY, double? maxY}) {
    if (spots.isEmpty) return const Center(child: Text('–'));
    // Round limits on whole steps: fl_chart also labels the raw minimum and maximum, which
    // would be drawn over the nearest round label.
    final ys = [for (final s in spots) s.y];
    final y = niceAxis(minY ?? ys.reduce(math.min), maxY ?? ys.reduce(math.max));
    // At most about 8 session numbers, so long histories stay readable.
    final xStep = math.max(1, (spots.last.x / 8).ceil());
    return LineChart(LineChartData(
      minY: y.min,
      maxY: y.max,
      gridData: FlGridData(drawVerticalLine: false, horizontalInterval: y.step),
      borderData: FlBorderData(show: false),
      titlesData: FlTitlesData(
        topTitles: const AxisTitles(sideTitles: SideTitles(showTitles: false)),
        rightTitles: const AxisTitles(sideTitles: SideTitles(showTitles: false)),
        bottomTitles: AxisTitles(
          sideTitles: SideTitles(
            showTitles: true,
            interval: xStep.toDouble(),
            reservedSize: 24,
            minIncluded: xStep == 1,
            maxIncluded: xStep == 1,
          ),
        ),
        leftTitles: AxisTitles(sideTitles: SideTitles(showTitles: true, interval: y.step, reservedSize: 40)),
      ),
      lineBarsData: [
        LineChartBarData(spots: spots, color: color, barWidth: 3, dotData: const FlDotData(show: true)),
      ],
    ));
  }
}
