// aqa_log.dart
// On-phone log of every repetition (JSON lines) and, per frame, the segmenter's
// driving angle plus the 12 raw ML Kit joints (CSV), in the app's Documents folder.
// The raw joints let a session be replayed offline (segmenter tuning, ML Kit z scale). Pull them to the Mac with:
//   xcrun devicectl device copy from --device <udid> --domain-type appDataContainer \
//     --domain-identifier com.feliciasia.rehablens --source Documents/aqa --destination <dir>
// Used to debug the live pipeline, tune the segmenter on real traces, and for E3.

import 'dart:convert';
import 'dart:io';

import 'package:path_provider/path_provider.dart';
import 'package:ryo/core/aqa/aqa_session.dart';
import 'package:ryo/core/aqa/pose_frame.dart';

class AqaLog {
  AqaLog._(this._reps, this._trace, this._zScale);

  final IOSink _reps;
  final IOSink _trace;
  final double _zScale;

  // Lines wait here and reach the sinks only inside flush(): writing to an IOSink
  // while its flush is pending throws, and frames arrive during flushes.
  final _repBuf = StringBuffer();
  final _traceBuf = StringBuffer();
  Future<void>? _flushing;

  /// [zScale] is the spec's z_scale; the logged z is divided by it, so the file holds
  /// ML Kit's own depth.
  /// [folder] (under Documents) and [name] (default: a time stamp) name the files
  /// `<name>_<exercise>_{reps.jsonl,signal.csv}`; the clip test uses its own.
  static Future<AqaLog> open(String exercise,
      {List<String> joints = const [], double zScale = 1.0, String folder = 'aqa', String? name}) async {
    final docs = await getApplicationDocumentsDirectory();
    final dir = Directory('${docs.path}/$folder')..createSync(recursive: true);
    final stamp = name ??
        DateTime.now().toIso8601String().replaceAll(':', '-').split('.').first;
    // Both sinks are closed in close().
    // ignore: close_sinks
    final reps =
        File('${dir.path}/${stamp}_${exercise}_reps.jsonl').openWrite();
    // ignore: close_sinks
    final trace = File('${dir.path}/${stamp}_${exercise}_signal.csv')
        .openWrite()
      ..writeln([
        't_ms',
        'signal_deg',
        'state',
        for (final j in joints) ...['${j}_x', '${j}_y', '${j}_z', '${j}_c'],
        // Extra points for the form rules (pose_frame.dart extraMlkitIndex).
        for (final j in extraPointNames) ...['${j}_x', '${j}_y', '${j}_z', '${j}_c'],
      ].join(','));
    return AqaLog._(reps, trace, zScale);
  }

  void frame(int tMs, double? signal, String state, [RawPoseFrame? raw]) {
    final b = StringBuffer('$tMs,${signal?.toStringAsFixed(2) ?? ''},$state');
    if (raw != null) {
      for (var j = 0; j < raw.conf.length; j++) {
        final z = _zScale == 0 ? 0.0 : raw.xyz[j * 3 + 2] / _zScale;
        b.write(',${raw.xyz[j * 3].toStringAsFixed(1)},${raw.xyz[j * 3 + 1].toStringAsFixed(1)}'
            ',${z.toStringAsFixed(1)},${raw.conf[j].toStringAsFixed(3)}');
      }
      final ex = raw.extra, ec = raw.extraConf;
      for (var e = 0; e < extraPointNames.length; e++) {
        if (ex == null || ec == null) {
          b.write(',,,,');
          continue;
        }
        final z = _zScale == 0 ? 0.0 : ex[e * 3 + 2] / _zScale;
        b.write(',${ex[e * 3].toStringAsFixed(1)},${ex[e * 3 + 1].toStringAsFixed(1)}'
            ',${z.toStringAsFixed(1)},${ec[e].toStringAsFixed(3)}');
      }
    }
    _traceBuf.writeln(b);
  }

  void rep(String exercise, RepResult r) {
    final v = r.verdict;
    _repBuf.writeln(jsonEncode({
      'exercise': exercise,
      'index': r.window.index,
      'start_ms': r.window.startMs,
      'end_ms': r.window.endMs,
      'rejected': r.rejected,
      'reject_reason': r.pre.rejectReason,
      'missing_frac': r.pre.missingFrac,
      'p_incorrect': v?.pIncorrect,
      'threshold': v?.threshold,
      'incorrect': v?.incorrect,
      'mirrored': v?.mirrored,
      'variant': v?.variant,
      'shallow': r.window.shallow,
      'rules_failed': v?.rulesFailed,
      'preprocess_us': r.preprocessUs,
      'inference_us': v?.inferenceUs,
      'peaks': {
        for (final e in r.pre.peakAngles.entries)
          e.key: [e.value.$1, e.value.$2]
      },
      'raw_features': r.pre.rawFeatures
          ?.map((row) =>
              [for (final x in row) double.parse(x.toStringAsFixed(4))])
          .toList(),
    }));
  }

  /// Write buffered lines to disk (every second and after every rep, so a killed app
  /// loses little). Calls made while a flush is running are skipped; the next one
  /// picks the lines up.
  Future<void> flush() {
    final running = _flushing;
    if (running != null) return running;
    return _flushing = _drain().whenComplete(() => _flushing = null);
  }

  Future<void> _drain() async {
    if (_repBuf.isNotEmpty) {
      _reps.write(_repBuf.toString());
      _repBuf.clear();
    }
    if (_traceBuf.isNotEmpty) {
      _trace.write(_traceBuf.toString());
      _traceBuf.clear();
    }
    await _reps.flush();
    await _trace.flush();
  }

  Future<void> close() async {
    await _flushing;
    await _drain();
    await _reps.close();
    await _trace.close();
  }
}
