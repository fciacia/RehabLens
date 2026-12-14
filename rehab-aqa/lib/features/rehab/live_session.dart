// live_session.dart
// One live exercise session: camera pose frames -> rep segmenter -> preprocessing
// -> TFLite verdict -> cue -> (spoken cue) -> saved in LocalStore and the file log.
// Replaces the M1 AqaController; the screen is exercise_screen.dart.

import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'package:ryo/core/aqa/aqa_classifier.dart';
import 'package:ryo/core/aqa/aqa_log.dart';
import 'package:ryo/core/aqa/aqa_session.dart';
import 'package:ryo/core/aqa/cue_engine.dart';
import 'package:ryo/core/aqa/framing.dart';
import 'package:ryo/core/aqa/pose_frame.dart';
import 'package:ryo/core/aqa/preprocess.dart';
import 'package:ryo/core/aqa/preprocess_spec.dart';
import 'package:ryo/core/vision/vision_engine.dart';
import 'package:ryo/data/local_store.dart';
import 'package:ryo/features/rehab/rehab_settings.dart';

class LiveUiState {
  const LiveUiState({
    this.ready = false,
    this.error,
    this.sessionId,
    this.repCount = 0,
    this.nIncorrect = 0,
    this.nRejected = 0,
    this.last,
    this.lastCue,
    this.liveAngle,
    this.liveTrunk,
    this.bodyHidden = false,
    this.hiddenParts = const [],
    this.wrongFacing = false,
  });

  final bool ready;
  final String? error;
  final int? sessionId;
  final int repCount;
  final int nIncorrect;
  final int nRejected;
  final RepResult? last;
  final Cue? lastCue;
  final double? liveAngle;

  /// Trunk lean from vertical now, degrees (framing.dart liveTrunkLean).
  final double? liveTrunk;
  final bool bodyHidden;

  /// Body parts out of view while [bodyHidden] (framing.dart bodyParts keys).
  final List<String> hiddenParts;

  /// The person faces the wrong way for the camera placement (framing.dart).
  final bool wrongFacing;

  static const _keep = Object();

  LiveUiState copyWith({
    bool? ready,
    String? error,
    int? sessionId,
    int? repCount,
    int? nIncorrect,
    int? nRejected,
    RepResult? last,
    Object? lastCue = _keep,
    Object? liveAngle = _keep,
    Object? liveTrunk = _keep,
    bool? bodyHidden,
    List<String>? hiddenParts,
    bool? wrongFacing,
  }) =>
      LiveUiState(
        ready: ready ?? this.ready,
        error: error ?? this.error,
        sessionId: sessionId ?? this.sessionId,
        repCount: repCount ?? this.repCount,
        nIncorrect: nIncorrect ?? this.nIncorrect,
        nRejected: nRejected ?? this.nRejected,
        last: last ?? this.last,
        lastCue: identical(lastCue, _keep) ? this.lastCue : lastCue as Cue?,
        liveAngle: identical(liveAngle, _keep) ? this.liveAngle : liveAngle as double?,
        liveTrunk: identical(liveTrunk, _keep) ? this.liveTrunk : liveTrunk as double?,
        bodyHidden: bodyHidden ?? this.bodyHidden,
        hiddenParts: hiddenParts ?? this.hiddenParts,
        wrongFacing: wrongFacing ?? this.wrongFacing,
      );
}

/// Normalised joints of a rep for replay: every 2nd frame, 12 x dims, 3 decimals.
List<List<double>>? skeletonOf(PreprocessResult pre, int dims) {
  final raw = pre.rawFeatures;
  if (raw == null) return null;
  final n = 12 * dims;
  return [
    for (var i = 0; i < raw.length; i += 2)
      [for (var c = 0; c < n; c++) (raw[i][c] * 1000).roundToDouble() / 1000],
  ];
}

class LiveSessionController extends StateNotifier<LiveUiState> {
  LiveSessionController(this.spec, this.store, this.exercise, this.settings) : super(const LiveUiState()) {
    final spec = this.spec, store = this.store;
    if (spec == null || store == null) return;
    _classifier = AqaClassifier(spec, useInt8: settings.useInt8);
    _session = AqaSession(spec: spec, classifier: _classifier!, exercise: exercise);
    _cues = CueEngine(spec);
    if (settings.frameLog) {
      AqaLog.open(exercise, joints: spec.joints, zScale: spec.zScale).then((l) => _log = l);
    }
    _init(store);
  }

  final PreprocessSpec? spec;
  final LocalStore? store;
  final String exercise;
  final RehabSettings settings;

  AqaClassifier? _classifier;
  AqaSession? _session;
  CueEngine? _cues;
  AqaLog? _log;
  FlutterTts? _tts;
  int _lastUiMs = 0, _lastFlushMs = 0;
  int? _hiddenSinceMs;
  final _facing = <(int, double)>[];
  bool _ended = false;

  Future<void> _init(LocalStore store) async {
    try {
      await _session!.start();
      final id = await store.startSession(exercise, DateTime.now().millisecondsSinceEpoch);
      if (settings.voiceCues) {
        _tts = FlutterTts();
        await _tts!.setLanguage(settings.language == 'ms' ? 'ms-MY' : 'en-US');
        await _tts!.setSpeechRate(0.5);
      }
      if (mounted) state = state.copyWith(ready: true, sessionId: id);
    } catch (e) {
      if (mounted) state = state.copyWith(error: '$e');
    }
  }

  void addFrame(VisionFrame f) {
    final spec = this.spec, session = _session;
    if (spec == null || session == null || !state.ready || _ended || f.isPersistedFrame) return;
    final t = f.timestamp.millisecondsSinceEpoch;
    final raw = RawPoseFrame.fromMlKit(f.landmarks, t, spec.mlkitIndex, zScale: spec.zScale);
    // Are the joints this exercise needs in view? (No pose at all counts as hidden.)
    final parts = missingParts(raw.conf.toList(), spec.exercises[exercise]?.quality, spec.confThreshold);
    final visible = parts.isEmpty;
    _hiddenSinceMs = visible ? null : (_hiddenSinceMs ?? t);
    final hidden = _hiddenSinceMs != null && t - _hiddenSinceMs! > 1000;
    if (hidden != state.bodyHidden || (hidden && !listEquals(parts, state.hiddenParts))) {
      state = state.copyWith(bodyHidden: hidden, hiddenParts: hidden ? parts : const []);
    }
    // Facing the way the camera placement asks? Median over the last second.
    final ratio = facingRatio(raw, spec.confThreshold);
    if (ratio != null) _facing.add((t, ratio));
    _facing.removeWhere((e) => t - e.$1 > 1000);
    final wrong = wrongFacing(exercise, [for (final e in _facing) e.$2]);
    if (wrong != state.wrongFacing) state = state.copyWith(wrongFacing: wrong);

    final r = session.addFrame(raw);
    _log?.frame(t, session.liveSignal, session.segmenter.state.name, raw);
    if (r != null) _onRep(r);
    if (r != null || t - _lastFlushMs > 1000) {
      _lastFlushMs = t;
      unawaited(_log?.flush());
    }
    if (r == null && t - _lastUiMs > 200) {
      _lastUiMs = t; // refresh the live angle ~5x per second
      state = state.copyWith(liveAngle: session.liveSignal, liveTrunk: liveTrunkLean(raw, spec.confThreshold));
    }
  }

  void _onRep(RepResult r) {
    final v = r.verdict;
    final cue = v == null
        ? null
        : _cues!.cueFor(exercise, r.pre.peakAngles, incorrect: v.incorrect, rulesFailed: v.rulesFailed);
    final vals = r.pre.peakAngles.isEmpty ? const <String, double>{} : cueValues(r.pre.peakAngles);
    _log?.rep(exercise, r);
    state = state.copyWith(
      repCount: _session!.repCount,
      nIncorrect: state.nIncorrect + ((v?.incorrect ?? false) ? 1 : 0),
      nRejected: state.nRejected + (r.rejected ? 1 : 0),
      last: r,
      lastCue: cue,
      liveAngle: _session!.liveSignal,
    );
    if (cue != null && _tts != null) unawaited(_tts!.speak(cue.text(settings.language)));
    debugPrint('[AQA] rep ${r.window.index} '
        '${r.rejected ? 'rejected: ${r.pre.rejectReason}' : 'p=${v!.pIncorrect.toStringAsFixed(3)}'} '
        'cue=${cue?.feature} pre=${r.preprocessUs}us inf=${v?.inferenceUs ?? 0}us');
    final id = state.sessionId;
    if (id == null) return;
    unawaited(store!.addRep(RepRow(
      sessionId: id,
      index: r.window.index,
      startMs: r.window.startMs,
      endMs: r.window.endMs,
      rejected: r.rejected,
      rejectReason: r.pre.rejectReason,
      pIncorrect: v?.pIncorrect,
      threshold: v?.threshold,
      incorrect: v?.incorrect,
      cueFeature: cue?.feature,
      cueEn: cue?.en,
      cueMs: cue?.ms,
      rom: vals[romFeature[exercise]],
      peaks: r.pre.peakAngles,
      skeleton: skeletonOf(r.pre, spec!.dims),
      preprocessUs: r.preprocessUs,
      inferenceUs: v?.inferenceUs ?? 0,
    )));
  }

  /// Ends the session and saves it; returns its id (null if nothing was started).
  Future<int?> end() async {
    if (_ended) return state.sessionId;
    _ended = true;
    final id = state.sessionId;
    if (id != null) await store!.endSession(id, DateTime.now().millisecondsSinceEpoch);
    await _log?.flush();
    return id;
  }

  @override
  void dispose() {
    if (!_ended) unawaited(end());
    unawaited(_log?.close());
    unawaited(_tts?.stop());
    final session = _session;
    if (session != null) unawaited(session.dispose());
    _classifier?.close();
    super.dispose();
  }
}

final liveSessionProvider =
    StateNotifierProvider.autoDispose.family<LiveSessionController, LiveUiState, String>((ref, exercise) {
  final spec = ref.watch(specProvider).valueOrNull;
  final store = ref.watch(localStoreProvider).valueOrNull;
  // Read, not watch: changing a setting mid-session must not restart the session.
  final settings = ref.read(rehabSettingsProvider);
  return LiveSessionController(spec, store, exercise, settings);
});
