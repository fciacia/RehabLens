// settings_screen.dart
// Settings: language, spoken cues, model variant; developer section with on-device
// monitoring (reject rate, P(incorrect) histogram, "verdict is wrong" rate, latency),
// JSON export of all sessions to the Files app, and deleting all data.

import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:path_provider/path_provider.dart';
import 'package:ryo/core/aqa/benchmark.dart';
import 'package:ryo/core/aqa/clip_runner.dart';
import 'package:ryo/core/aqa/monitoring.dart';
import 'package:ryo/features/rehab/rehab_settings.dart';

final monitoringProvider = FutureProvider.autoDispose<MonitoringStats>((ref) async {
  ref.watch(storeVersionProvider);
  final store = await ref.watch(localStoreProvider.future);
  return MonitoringStats.fromReps(await store.allReps());
});

class RehabSettingsScreen extends ConsumerWidget {
  const RehabSettingsScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final s = ref.watch(rehabSettingsProvider);
    final n = ref.read(rehabSettingsProvider.notifier);
    final ms = s.language == 'ms';
    final spec = ref.watch(specProvider).valueOrNull;
    return Scaffold(
      appBar: AppBar(title: Text(ms ? 'Tetapan' : 'Settings')),
      body: ListView(
        children: [
          ListTile(
            title: Text(ms ? 'Bahasa' : 'Language'),
            trailing: SegmentedButton<String>(
              segments: const [ButtonSegment(value: 'en', label: Text('EN')), ButtonSegment(value: 'ms', label: Text('BM'))],
              selected: {s.language},
              onSelectionChanged: (v) => n.setLanguage(v.first),
            ),
          ),
          SwitchListTile(
            title: Text(ms ? 'Bacakan petunjuk' : 'Speak cues'),
            subtitle: Text(ms ? 'Petunjuk dibaca selepas ulangan yang perlu dibaiki' : 'Read the cue aloud after a rep that needs work'),
            value: s.voiceCues,
            onChanged: n.setVoiceCues,
          ),
          SwitchListTile(
            title: Text(ms ? 'Mod pembangun' : 'Developer mode'),
            subtitle: Text(ms ? 'Tunjuk P(salah) dan masa pemprosesan' : 'Show P(incorrect) and timings'),
            value: s.developer,
            onChanged: n.setDeveloper,
          ),
          if (s.developer) ...[
            SwitchListTile(
              title: const Text('int8 model'),
              subtitle: const Text('Off = float32 model (E3a comparison). Applies to the next session.'),
              value: s.useInt8,
              onChanged: n.setUseInt8,
            ),
            SwitchListTile(
              title: const Text('Save landmark log'),
              subtitle: const Text('Raw body points of each session (no video), in Documents/aqa on this phone. '
                  'Turn on for phone tests.'),
              value: s.frameLog,
              onChanged: n.setFrameLog,
            ),
            const Divider(),
            const ListTile(title: Text('Monitoring', style: TextStyle(fontWeight: FontWeight.bold))),
            const _Monitoring(),
            ListTile(
              leading: const Icon(Icons.timer_outlined),
              title: const Text('Run latency benchmark (E3a)'),
              subtitle: const Text('Preprocessing + model per rep: trees, TCN int8 and TCN float32, 100 runs each'),
              onTap: spec == null ? null : () => _benchmark(context, ref),
            ),
            ListTile(
              leading: const Icon(Icons.video_library_outlined),
              title: const Text('Run clip test (E3, ML Kit check)'),
              subtitle: const Text('Recorded frames in Documents/clips through ML Kit and the full pipeline'),
              onTap: spec == null ? null : () => _clips(context, ref),
            ),
            ListTile(
              leading: const Icon(Icons.file_download_outlined),
              title: const Text('Export all sessions (JSON)'),
              subtitle: const Text('Saved in Files › On My iPhone › RehabLens › exports'),
              onTap: () => _export(context, ref, withSkeleton: false),
            ),
            ListTile(
              leading: const Icon(Icons.file_download_outlined),
              title: const Text('Export with skeletons'),
              onTap: () => _export(context, ref, withSkeleton: true),
            ),
            if (spec != null)
              ListTile(
                title: const Text('Model'),
                subtitle: Text([
                  for (final e in spec.exercises.entries)
                    '${e.key}: ${e.value.deploy == 'trees' ? e.value.trees?.variant : e.value.model?.variant}',
                  'z_scale ${spec.zScale}',
                ].join('\n')),
              ),
          ],
          const Divider(),
          ListTile(
            leading: Icon(Icons.delete_outline, color: Colors.red.shade700),
            title: Text(ms ? 'Padam semua data' : 'Delete all data'),
            onTap: () => _deleteAll(context, ref, ms),
          ),
          const AboutListTile(
            applicationName: 'RehabLens',
            aboutBoxChildren: [
              Text('On-device exercise quality assessment. A support tool, not a medical device: '
                  'follow your physiotherapist\'s advice.'),
            ],
          ),
        ],
      ),
    );
  }

  Future<void> _export(BuildContext context, WidgetRef ref, {required bool withSkeleton}) async {
    final store = await ref.read(localStoreProvider.future);
    final json = await store.exportJson(withSkeleton: withSkeleton);
    final docs = await getApplicationDocumentsDirectory();
    final dir = Directory('${docs.path}/exports')..createSync(recursive: true);
    final stamp = DateTime.now().toIso8601String().replaceAll(':', '-').split('.').first;
    final f = File('${dir.path}/rehablens_$stamp.json');
    await f.writeAsString(const JsonEncoder.withIndent(' ').convert(json));
    if (context.mounted) {
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Saved exports/${f.uri.pathSegments.last}')));
    }
  }

  Future<void> _benchmark(BuildContext context, WidgetRef ref) async {
    final spec = await ref.read(specProvider.future);
    final res = await runLatencyBenchmark(spec);
    final docs = await getApplicationDocumentsDirectory();
    final dir = Directory('${docs.path}/exports')..createSync(recursive: true);
    final stamp = DateTime.now().toIso8601String().replaceAll(':', '-').split('.').first;
    await File('${dir.path}/latency_$stamp.json').writeAsString(jsonEncode([
      for (final r in res)
        {'exercise': r.exercise, 'model': r.model, 'variant': r.variant, 'median_ms': r.medianMs, 'p95_ms': r.p95Ms, 'n': r.n},
    ]));
    if (!context.mounted) return;
    await showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Per-rep latency'),
        content: Text([
          for (final r in res)
            '${r.exercise} · ${r.model}: median ${r.medianMs.toStringAsFixed(2)} ms, p95 ${r.p95Ms.toStringAsFixed(2)} ms',
          '',
          'Saved to exports/latency_$stamp.json',
        ].join('\n')),
        actions: [TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('OK'))],
      ),
    );
  }

  Future<void> _clips(BuildContext context, WidgetRef ref) async {
    final spec = await ref.read(specProvider.future);
    if (!context.mounted) return;
    final status = ValueNotifier<String>('Starting…');
    showDialog<void>(
      context: context,
      barrierDismissible: false,
      builder: (ctx) => AlertDialog(
        title: const Text('Clip test'),
        content: ValueListenableBuilder<String>(valueListenable: status, builder: (_, v, __) => Text(v)),
      ),
    );
    var text = '';
    try {
      final res = await runClips(spec, progress: (c, i, n) => status.value = '$c\nframe $i of $n');
      text = res.isEmpty
          ? 'No clips in Documents/clips.'
          : [
              for (final r in res)
                '${r.clip}: ${r.reps} reps, pose in ${r.posed}/${r.frames} frames, ${r.seconds.toStringAsFixed(0)} s',
              '',
              'Saved to clips_out/',
            ].join('\n');
    } catch (e) {
      text = 'Failed: $e';
    }
    if (!context.mounted) return;
    Navigator.of(context).pop();
    await showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Clip test'),
        content: SingleChildScrollView(child: Text(text)),
        actions: [TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('OK'))],
      ),
    );
  }

  Future<void> _deleteAll(BuildContext context, WidgetRef ref, bool ms) async {
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(ms ? 'Padam semua sesi?' : 'Delete all sessions?'),
        content: Text(ms ? 'Tindakan ini tidak boleh dibatalkan.' : 'This cannot be undone.'),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: Text(ms ? 'Batal' : 'Cancel')),
          FilledButton(onPressed: () => Navigator.pop(ctx, true), child: Text(ms ? 'Padam' : 'Delete')),
        ],
      ),
    );
    if (ok != true) return;
    final store = await ref.read(localStoreProvider.future);
    await store.deleteAll();
    ref.read(storeVersionProvider.notifier).state++;
  }
}

class _Monitoring extends ConsumerWidget {
  const _Monitoring();

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final m = ref.watch(monitoringProvider);
    String pct(double? v) => v == null ? '–' : '${(v * 100).toStringAsFixed(1)}%';
    String ms(double? v) => v == null ? '–' : '${v.toStringAsFixed(1)} ms';
    return m.when(
      loading: () => const Padding(padding: EdgeInsets.all(16), child: LinearProgressIndicator()),
      error: (e, _) => Text('$e'),
      data: (s) => Padding(
        padding: const EdgeInsets.symmetric(horizontal: 16),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text('Reps ${s.reps} · rejected ${pct(s.rejectRate)} · incorrect ${pct(s.incorrectRate)}'),
          Text('Marked wrong by user: ${s.flaggedWrong} (${pct(s.flaggedWrongRate)})'),
          Text('Latency per rep: median ${ms(s.latencyMedianMs)}, p95 ${ms(s.latencyP95Ms)} '
              '(model ${ms(s.inferenceMedianMs)})'),
          if (s.rejectReasons.isNotEmpty)
            Text('Reject reasons: ${s.rejectReasons.entries.map((e) => '${e.key} ${e.value}').join(', ')}'),
          const SizedBox(height: 8),
          const Text('P(incorrect) histogram'),
          SizedBox(
            height: 60,
            child: Row(crossAxisAlignment: CrossAxisAlignment.end, children: [
              for (var i = 0; i < 10; i++)
                Expanded(
                  child: Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 1),
                    child: FractionallySizedBox(
                      heightFactor: () {
                        final mx = s.pHistogram.reduce((a, b) => a > b ? a : b);
                        return mx == 0 ? 0.02 : (s.pHistogram[i] / mx).clamp(0.02, 1.0);
                      }(),
                      child: Container(color: i >= 5 ? Colors.red.shade300 : Colors.green.shade300),
                    ),
                  ),
                ),
            ]),
          ),
          const Row(mainAxisAlignment: MainAxisAlignment.spaceBetween, children: [Text('0'), Text('0.5'), Text('1')]),
          const SizedBox(height: 8),
        ]),
      ),
    );
  }
}
