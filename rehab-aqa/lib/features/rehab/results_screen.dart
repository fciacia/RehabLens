// results_screen.dart
// Per-session results (proposal Fig. 7b): summary, one row per repetition with its
// verdict, cue and range of motion, a skeleton replay, and "this verdict is wrong"
// feedback (monitoring).

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:printing/printing.dart';
import 'package:ryo/data/local_store.dart';
import 'package:ryo/features/rehab/exercise_info.dart';
import 'package:ryo/features/rehab/progress_screen.dart';
import 'package:ryo/features/rehab/rehab_settings.dart';
import 'package:ryo/features/rehab/report_pdf.dart';
import 'package:ryo/features/rehab/skeleton_painter.dart';

final _sessionDetailProvider = FutureProvider.autoDispose.family<(SessionRow?, List<RepRow>), int>((ref, id) async {
  ref.watch(storeVersionProvider);
  final store = await ref.watch(localStoreProvider.future);
  return (await store.session(id), await store.reps(id));
});

class ResultsScreen extends ConsumerWidget {
  const ResultsScreen({super.key, required this.sessionId});

  final int sessionId;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final lang = ref.watch(rehabSettingsProvider).language;
    final dev = ref.watch(rehabSettingsProvider).developer;
    final data = ref.watch(_sessionDetailProvider(sessionId));
    return Scaffold(
      appBar: AppBar(title: Text(lang == 'ms' ? 'Keputusan sesi' : 'Session results')),
      body: data.when(
        loading: () => const Center(child: CircularProgressIndicator()),
        error: (e, _) => Center(child: Text('$e')),
        data: (d) {
          final (session, reps) = d;
          if (session == null) return const Center(child: Text('Session not found'));
          final info = exerciseInfo(session.exercise);
          final scored = reps.where((r) => !r.rejected).toList();
          final correct = scored.where((r) => !(r.incorrect ?? false)).length;
          final roms = scored.map((r) => r.rom).whereType<double>().toList();
          final best = roms.isEmpty
              ? null
              : (info.romHigherIsBetter ? roms.reduce((a, b) => a > b ? a : b) : roms.reduce((a, b) => a < b ? a : b));
          final started = DateTime.fromMillisecondsSinceEpoch(session.startedMs);
          return ListView(
            padding: const EdgeInsets.all(16),
            children: [
              Text(info.name(lang), style: Theme.of(context).textTheme.headlineSmall),
              Text(_fmtDate(started), style: Theme.of(context).textTheme.bodyMedium),
              const SizedBox(height: 12),
              Wrap(spacing: 10, runSpacing: 10, children: [
                _Stat(label: lang == 'ms' ? 'Ulangan' : 'Reps', value: '${reps.length}'),
                _Stat(
                  label: lang == 'ms' ? 'Betul' : 'Correct',
                  value: scored.isEmpty ? '–' : '$correct / ${scored.length}',
                  color: Colors.green.shade700,
                ),
                if (reps.length > scored.length)
                  _Stat(
                    label: lang == 'ms' ? 'Tidak jelas' : 'Not visible',
                    value: '${reps.length - scored.length}',
                    color: Colors.orange.shade800,
                  ),
                if (best != null) _Stat(label: info.romLabel(lang), value: '${best.toStringAsFixed(0)}°'),
              ]),
              if (reps.isNotEmpty) ...[
                const SizedBox(height: 12),
                OutlinedButton.icon(
                  onPressed: () => _shareReport(context, ref, session, reps, lang),
                  icon: const Icon(Icons.picture_as_pdf_outlined),
                  label: Text(lang == 'ms' ? 'Kongsi laporan dengan ahli terapi' : 'Share report with therapist'),
                ),
              ],
              const SizedBox(height: 16),
              if (reps.isEmpty)
                Text(lang == 'ms'
                    ? 'Tiada ulangan dikesan. Pastikan seluruh badan kelihatan dan berhenti seketika antara ulangan.'
                    : 'No repetitions were detected. Make sure your whole body is in view and pause between reps.'),
              for (final r in reps) _RepTile(rep: r, lang: lang, dev: dev, info: info),
            ],
          );
        },
      ),
    );
  }
}

/// Builds the PDF on the phone and opens the iOS share sheet; nothing is sent unless the
/// user picks where to send it.
Future<void> _shareReport(
    BuildContext context, WidgetRef ref, SessionRow session, List<RepRow> reps, String lang) async {
  try {
    final trend = await ref.read(progressProvider(session.exercise).future);
    final bytes = await buildSessionReport(
      session: session,
      reps: reps,
      trend: [for (final p in trend) if (p.session.startedMs <= session.startedMs) p],
      lang: lang,
    );
    await Printing.sharePdf(bytes: bytes, filename: 'rehablens_${session.exercise}_${session.id}.pdf');
  } catch (e) {
    if (!context.mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text(lang == 'ms' ? 'Laporan tidak dapat dibuat: $e' : 'Could not create the report: $e')));
  }
}

String _fmtDate(DateTime d) =>
    '${d.year}-${d.month.toString().padLeft(2, '0')}-${d.day.toString().padLeft(2, '0')} '
    '${d.hour.toString().padLeft(2, '0')}:${d.minute.toString().padLeft(2, '0')}';

class _Stat extends StatelessWidget {
  const _Stat({required this.label, required this.value, this.color});

  final String label;
  final String value;
  final Color? color;

  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
        decoration: BoxDecoration(
          color: (color ?? Theme.of(context).colorScheme.primary).withValues(alpha: 0.12),
          borderRadius: BorderRadius.circular(12),
        ),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text(value, style: Theme.of(context).textTheme.titleLarge?.copyWith(color: color)),
          Text(label, style: Theme.of(context).textTheme.bodySmall),
        ]),
      );
}

class _RepTile extends ConsumerWidget {
  const _RepTile({required this.rep, required this.lang, required this.dev, required this.info});

  final RepRow rep;
  final String lang;
  final bool dev;
  final ExerciseInfo info;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final (color, icon, title) = rep.rejected
        ? (Colors.orange.shade800, Icons.videocam_off_outlined, lang == 'ms' ? 'Tidak jelas' : 'Not visible')
        : (rep.incorrect ?? false)
            ? (Colors.red.shade700, Icons.error_outline, lang == 'ms' ? 'Perlu dibaiki' : 'Needs work')
            : (Colors.green.shade700, Icons.check_circle_outline, lang == 'ms' ? 'Betul' : 'Correct');
    final sub = [
      if (rep.cue(lang) != null) rep.cue(lang)!,
      if (rep.rom != null) '${info.romLabel(lang)}: ${rep.rom!.toStringAsFixed(0)}°',
      if (dev && rep.pIncorrect != null)
        'P(incorrect) ${(rep.pIncorrect! * 100).toStringAsFixed(0)}% · '
            '${((rep.preprocessUs + rep.inferenceUs) / 1000).toStringAsFixed(1)} ms',
      if (rep.flaggedWrong) lang == 'ms' ? 'Anda tandakan keputusan ini salah' : 'You marked this verdict as wrong',
    ].join('\n');
    return Card(
      child: ListTile(
        leading: Icon(icon, color: color, size: 32),
        title: Text('${lang == 'ms' ? 'Ulangan' : 'Rep'} ${rep.index}: $title'),
        subtitle: sub.isEmpty ? null : Text(sub),
        isThreeLine: sub.contains('\n'),
        trailing: rep.skeleton == null ? null : const Icon(Icons.play_circle_outline),
        onTap: rep.skeleton == null && rep.rejected
            ? null
            : () => showModalBottomSheet<void>(
                  context: context,
                  isScrollControlled: true,
                  builder: (_) => _ReplaySheet(rep: rep, lang: lang),
                ),
      ),
    );
  }
}

class _ReplaySheet extends ConsumerStatefulWidget {
  const _ReplaySheet({required this.rep, required this.lang});

  final RepRow rep;
  final String lang;

  @override
  ConsumerState<_ReplaySheet> createState() => _ReplaySheetState();
}

class _ReplaySheetState extends ConsumerState<_ReplaySheet> {
  Timer? _timer;
  int _frame = 0;
  String _view = 'side';
  late bool _flagged = widget.rep.flaggedWrong;

  @override
  void initState() {
    super.initState();
    final n = widget.rep.skeleton?.length ?? 0;
    if (n > 0) {
      // 50 stored frames over ~2.5 s, looping.
      _timer = Timer.periodic(const Duration(milliseconds: 50), (_) => setState(() => _frame = (_frame + 1) % n));
    }
  }

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }

  Future<void> _toggleFlag() async {
    final id = widget.rep.id;
    if (id == null) return;
    final store = await ref.read(localStoreProvider.future);
    await store.setFlaggedWrong(id, !_flagged);
    setState(() => _flagged = !_flagged);
    ref.read(storeVersionProvider.notifier).state++;
  }

  @override
  Widget build(BuildContext context) {
    final rep = widget.rep, lang = widget.lang;
    final sk = rep.skeleton;
    final dims = sk == null || sk.isEmpty ? 3 : sk.first.length ~/ 12;
    return SafeArea(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(mainAxisSize: MainAxisSize.min, children: [
          Text('${lang == 'ms' ? 'Ulangan' : 'Rep'} ${rep.index}', style: Theme.of(context).textTheme.titleLarge),
          if (rep.cue(lang) != null) Padding(padding: const EdgeInsets.only(top: 6), child: Text(rep.cue(lang)!)),
          const SizedBox(height: 8),
          if (sk != null && sk.isNotEmpty) ...[
            SizedBox(
              height: 320,
              child: CustomPaint(
                size: Size.infinite,
                painter: ReplaySkeletonPainter(sk, _frame, dims: dims, view: _view),
              ),
            ),
            if (dims == 3)
              SegmentedButton<String>(
                segments: [
                  ButtonSegment(value: 'side', label: Text(lang == 'ms' ? 'Sisi' : 'Side')),
                  ButtonSegment(value: 'front', label: Text(lang == 'ms' ? 'Depan' : 'Front')),
                ],
                selected: {_view},
                onSelectionChanged: (v) => setState(() => _view = v.first),
              ),
          ] else
            Text(lang == 'ms' ? 'Tiada rakaman rangka untuk ulangan ini.' : 'No skeleton saved for this rep.'),
          const SizedBox(height: 12),
          if (!rep.rejected)
            OutlinedButton.icon(
              onPressed: _toggleFlag,
              icon: Icon(_flagged ? Icons.flag : Icons.outlined_flag),
              label: Text(_flagged
                  ? (lang == 'ms' ? 'Ditanda salah (ketik untuk batal)' : 'Marked wrong (tap to undo)')
                  : (lang == 'ms' ? 'Keputusan ini salah' : 'This verdict is wrong')),
            ),
        ]),
      ),
    );
  }
}
