// home_screen.dart
// Home: pick one of the four exercises (with its camera placement), and see recent
// sessions. Everything runs and stays on the phone.

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:ryo/data/local_store.dart';
import 'package:ryo/features/rehab/exercise_info.dart';
import 'package:ryo/features/rehab/exercise_screen.dart';
import 'package:ryo/features/rehab/rehab_settings.dart';
import 'package:ryo/features/rehab/results_screen.dart';

final recentSessionsProvider = FutureProvider.autoDispose<List<SessionRow>>((ref) async {
  ref.watch(storeVersionProvider);
  final store = await ref.watch(localStoreProvider.future);
  return store.sessions(limit: 20);
});

class RehabHomeScreen extends ConsumerWidget {
  const RehabHomeScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final lang = ref.watch(rehabSettingsProvider).language;
    final recent = ref.watch(recentSessionsProvider);
    final t = Theme.of(context).textTheme;
    return Scaffold(
      appBar: AppBar(title: const Text('RehabLens')),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Text(lang == 'ms' ? 'Pilih senaman' : 'Choose an exercise', style: t.titleLarge),
          const SizedBox(height: 8),
          for (final e in exercises)
            Card(
              child: ListTile(
                contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
                leading: Icon(e.icon, size: 36),
                title: Text(e.name(lang), style: t.titleMedium),
                subtitle: Text(e.placement(lang)),
                trailing: const Icon(Icons.play_arrow_rounded, size: 32),
                onTap: () => _start(context, e, lang),
              ),
            ),
          const SizedBox(height: 20),
          Text(lang == 'ms' ? 'Sesi terkini' : 'Recent sessions', style: t.titleLarge),
          const SizedBox(height: 8),
          recent.when(
            loading: () => const Center(child: CircularProgressIndicator()),
            error: (e, _) => Text('$e'),
            data: (list) => list.isEmpty
                ? Text(lang == 'ms' ? 'Belum ada sesi.' : 'No sessions yet.')
                : Column(children: [for (final s in list) _SessionTile(s: s, lang: lang)]),
          ),
          const SizedBox(height: 16),
          Text(
            lang == 'ms'
                ? 'Semua pemprosesan dibuat pada telefon ini. Video tidak disimpan atau dihantar.'
                : 'All processing happens on this phone. No video is saved or sent anywhere.',
            style: t.bodySmall,
          ),
        ],
      ),
    );
  }

  Future<void> _start(BuildContext context, ExerciseInfo e, String lang) async {
    final go = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(e.name(lang)),
        content: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text(lang == 'ms' ? 'Kedudukan telefon' : 'Phone placement', style: const TextStyle(fontWeight: FontWeight.bold)),
          Text(e.placement(lang)),
          const SizedBox(height: 10),
          Text(lang == 'ms' ? 'Cara' : 'How', style: const TextStyle(fontWeight: FontWeight.bold)),
          Text(e.how(lang)),
        ]),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: Text(lang == 'ms' ? 'Batal' : 'Cancel')),
          FilledButton(onPressed: () => Navigator.pop(ctx, true), child: Text(lang == 'ms' ? 'Mula' : 'Start')),
        ],
      ),
    );
    if (go == true && context.mounted) {
      await Navigator.push(context, MaterialPageRoute<void>(builder: (_) => ExerciseScreen(exercise: e.id)));
    }
  }
}

class _SessionTile extends StatelessWidget {
  const _SessionTile({required this.s, required this.lang});

  final SessionRow s;
  final String lang;

  @override
  Widget build(BuildContext context) {
    final d = DateTime.fromMillisecondsSinceEpoch(s.startedMs);
    final rate = s.correctRate;
    return Card(
      child: ListTile(
        leading: Icon(exerciseInfo(s.exercise).icon),
        title: Text(exerciseInfo(s.exercise).name(lang)),
        subtitle: Text('${d.day}/${d.month} ${d.hour.toString().padLeft(2, '0')}:${d.minute.toString().padLeft(2, '0')}'
            '  ·  ${s.nReps} ${lang == 'ms' ? 'ulangan' : 'reps'}'
            '${rate == null ? '' : '  ·  ${(rate * 100).toStringAsFixed(0)}% ${lang == 'ms' ? 'betul' : 'correct'}'}'),
        trailing: const Icon(Icons.chevron_right),
        onTap: () => Navigator.push(
          context,
          MaterialPageRoute<void>(builder: (_) => ResultsScreen(sessionId: s.id)),
        ),
      ),
    );
  }
}
