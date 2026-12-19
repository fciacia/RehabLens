// autorun.dart
// Developer runs started from a computer, so the on-phone measurements (E3) can be repeated
// without tapping through Settings. On iOS, Dart cannot read environment variables
// (Platform.environment is always empty there), so the run is asked for with a launch argument,
// which iOS keeps in the standard user defaults for that one launch only:
//   xcrun devicectl device process launch --device <udid> --terminate-existing \
//     com.feliciasia.rehablens -- -ryo_autorun latency+report
// Elsewhere the environment variable RYO_AUTORUN=latency,report does the same. Copy
// Documents/exports back with `xcrun devicectl device copy from`.
//   latency  the latency benchmark of Settings > Developer (trees, int8 TCN and float TCN for
//            every exercise), run twice; exports/latency_<time>_run<i>.json
//   report   the therapist PDF of the most recent session with reps; exports/report_<time>.pdf
// exports/autorun_<time>.json is written when the run starts and again when it ends, with what
// was written and any error. While it runs, a banner asks the person holding the phone to keep
// the app open. Without the argument or variable the app behaves exactly as before. Nothing
// leaves the phone.

import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:path_provider/path_provider.dart';
import 'package:ryo/core/aqa/benchmark.dart';
import 'package:ryo/core/aqa/preprocess_spec.dart';
import 'package:ryo/data/local_store.dart';
import 'package:ryo/features/rehab/progress_screen.dart';
import 'package:ryo/features/rehab/report_pdf.dart';
import 'package:shared_preferences/shared_preferences.dart';

/// Task names in [v], separated by commas, plus signs or spaces.
List<String> parseAutorun(String? v) =>
    [for (final t in (v ?? '').split(RegExp(r'[,+\s]'))) if (t.trim().isNotEmpty) t.trim()];

/// Tasks named in RYO_AUTORUN, or none.
List<String> autorunTasks([Map<String, String>? env]) =>
    parseAutorun((env ?? Platform.environment)['RYO_AUTORUN']);

/// Where the tasks of this launch came from, for the summary file.
String _source = 'none';

/// Tasks asked for at this launch: RYO_AUTORUN, else the launch argument `-ryo_autorun`
/// (iOS puts it in the volatile argument domain of the standard user defaults, which
/// SharedPreferencesAsync reads without a prefix). Never throws.
Future<List<String>> requestedAutorun() async {
  final env = autorunTasks();
  if (env.isNotEmpty) {
    _source = 'environment';
    return env;
  }
  try {
    final arg = parseAutorun(await SharedPreferencesAsync().getString('ryo_autorun'));
    if (arg.isNotEmpty) _source = 'launch argument';
    return arg;
  } catch (_) {
    return const [];
  }
}

/// Text of the banner shown while a developer run is going on; null when none is.
final autorunStatus = ValueNotifier<String?>(null);

String _stamp() => DateTime.now().toIso8601String().replaceAll(':', '-').split('.').first;

/// Runs the requested tasks once, after the app has started. Errors are written to the
/// summary file, never thrown, so a failed developer run cannot stop the app.
Future<void> runAutorun(List<String> tasks) async {
  if (tasks.isEmpty) return;
  final docs = await getApplicationDocumentsDirectory();
  final dir = Directory('${docs.path}/exports')..createSync(recursive: true);
  final stamp = _stamp();
  final summary = <String, Object?>{'tasks': tasks, 'source': _source, 'status': 'running',
    'started': DateTime.now().toIso8601String()};
  final summaryFile = File('${dir.path}/autorun_$stamp.json');
  await summaryFile.writeAsString(const JsonEncoder.withIndent(' ').convert(summary));
  autorunStatus.value = 'Measuring speed on this phone for the project report. '
      'Please keep RehabLens open (about 30 s).';
  // Let start-up finish (first frames, asset loading), as when the button is tapped later.
  await Future<void>.delayed(const Duration(seconds: 3));
  for (final task in tasks) {
    try {
      switch (task) {
        case 'latency':
          final spec = await PreprocessSpec.loadAsset();
          final runs = <List<Map<String, Object?>>>[];
          for (var run = 0; run < 2; run++) {
            final res = await runLatencyBenchmark(spec);
            final rows = [
              for (final r in res)
                {'exercise': r.exercise, 'model': r.model, 'variant': r.variant, 'median_ms': r.medianMs,
                  'p95_ms': r.p95Ms, 'n': r.n},
            ];
            final f = File('${dir.path}/latency_${stamp}_run$run.json');
            await f.writeAsString(jsonEncode(rows));
            runs.add(rows);
          }
          summary['latency'] = runs;
        case 'report':
          final store = await LocalStore.open();
          final sessions = (await store.sessions(limit: 200)).where((s) => s.nReps > 0).toList();
          if (sessions.isEmpty) {
            summary['report'] = 'no saved session with reps';
            break;
          }
          final s = sessions.first; // most recent
          final reps = await store.reps(s.id);
          final trend = await sessionTrend(store, s.exercise);
          final bytes = await buildSessionReport(session: s, reps: reps, trend: trend, lang: 'en');
          final f = File('${dir.path}/report_$stamp.pdf');
          await f.writeAsBytes(bytes);
          summary['report'] = {'file': f.uri.pathSegments.last, 'bytes': bytes.length, 'session': s.id,
            'exercise': s.exercise, 'reps': reps.length, 'trend_sessions': trend.length};
        default:
          summary[task] = 'unknown task';
      }
    } catch (e, st) {
      summary['${task}_error'] = '$e\n$st';
    }
  }
  summary['status'] = 'finished';
  summary['finished'] = DateTime.now().toIso8601String();
  await summaryFile.writeAsString(const JsonEncoder.withIndent(' ').convert(summary));
  autorunStatus.value = 'Done. Thank you, you can use the app normally.';
  await Future<void>.delayed(const Duration(seconds: 4));
  autorunStatus.value = null;
}
