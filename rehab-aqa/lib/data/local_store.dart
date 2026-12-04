// local_store.dart
// On-device storage of exercise sessions and repetitions (item 3.5), in SQLite.
// Nothing leaves the phone. Each rep keeps its verdict, cue, peak angles, timings and
// the 100-frame normalised skeleton, so it can be replayed and re-checked later.

import 'dart:convert';

import 'package:path/path.dart' as p;
import 'package:sqflite/sqflite.dart';

class SessionRow {
  const SessionRow({
    required this.id,
    required this.exercise,
    required this.startedMs,
    this.endedMs,
    this.nReps = 0,
    this.nIncorrect = 0,
    this.nRejected = 0,
  });

  factory SessionRow.fromMap(Map<String, Object?> m) => SessionRow(
        id: m['id']! as int,
        exercise: m['exercise']! as String,
        startedMs: m['started_ms']! as int,
        endedMs: m['ended_ms'] as int?,
        nReps: (m['n_reps'] as int?) ?? 0,
        nIncorrect: (m['n_incorrect'] as int?) ?? 0,
        nRejected: (m['n_rejected'] as int?) ?? 0,
      );

  final int id;
  final String exercise;
  final int startedMs;
  final int? endedMs;
  final int nReps;
  final int nIncorrect;
  final int nRejected;

  int get nScored => nReps - nRejected;
  double? get correctRate => nScored > 0 ? (nScored - nIncorrect) / nScored : null;
}

class RepRow {
  const RepRow({
    this.id,
    required this.sessionId,
    required this.index,
    required this.startMs,
    required this.endMs,
    required this.rejected,
    this.rejectReason,
    this.pIncorrect,
    this.threshold,
    this.incorrect,
    this.cueFeature,
    this.cueEn,
    this.cueMs,
    this.rom,
    this.peaks = const {},
    this.skeleton,
    this.preprocessUs = 0,
    this.inferenceUs = 0,
    this.flaggedWrong = false,
  });

  factory RepRow.fromMap(Map<String, Object?> m) => RepRow(
        id: m['id'] as int?,
        sessionId: m['session_id']! as int,
        index: m['idx']! as int,
        startMs: m['start_ms']! as int,
        endMs: m['end_ms']! as int,
        rejected: (m['rejected']! as int) == 1,
        rejectReason: m['reject_reason'] as String?,
        pIncorrect: (m['p_incorrect'] as num?)?.toDouble(),
        threshold: (m['threshold'] as num?)?.toDouble(),
        incorrect: m['incorrect'] == null ? null : (m['incorrect']! as int) == 1,
        cueFeature: m['cue_feature'] as String?,
        cueEn: m['cue_en'] as String?,
        cueMs: m['cue_ms'] as String?,
        rom: (m['rom'] as num?)?.toDouble(),
        peaks: {
          for (final e in (jsonDecode((m['peaks'] as String?) ?? '{}') as Map).entries)
            e.key as String: (((e.value as List)[0] as num).toDouble(), ((e.value as List)[1] as num).toDouble()),
        },
        skeleton: m['skeleton'] == null
            ? null
            : [
                for (final f in jsonDecode(m['skeleton']! as String) as List)
                  [for (final v in f as List) (v as num).toDouble()],
              ],
        preprocessUs: (m['preprocess_us'] as int?) ?? 0,
        inferenceUs: (m['inference_us'] as int?) ?? 0,
        flaggedWrong: (m['flagged_wrong'] as int?) == 1,
      );

  final int? id;
  final int sessionId;
  final int index;
  final int startMs;
  final int endMs;
  final bool rejected;
  final String? rejectReason;
  final double? pIncorrect;
  final double? threshold;
  final bool? incorrect;
  final String? cueFeature;
  final String? cueEn;
  final String? cueMs;

  /// Range-of-motion value (the exercise's romFeature, degrees).
  final double? rom;
  final Map<String, (double, double)> peaks;

  /// Normalised joints per frame: [frames][12 * dims], for replay.
  final List<List<double>>? skeleton;
  final int preprocessUs;
  final int inferenceUs;

  /// The user marked this verdict as wrong (monitoring).
  final bool flaggedWrong;

  String? cue(String language) => language == 'ms' ? cueMs : cueEn;

  Map<String, Object?> toMap() => {
        if (id != null) 'id': id,
        'session_id': sessionId,
        'idx': index,
        'start_ms': startMs,
        'end_ms': endMs,
        'rejected': rejected ? 1 : 0,
        'reject_reason': rejectReason,
        'p_incorrect': pIncorrect,
        'threshold': threshold,
        'incorrect': incorrect == null ? null : (incorrect! ? 1 : 0),
        'cue_feature': cueFeature,
        'cue_en': cueEn,
        'cue_ms': cueMs,
        'rom': rom,
        'peaks': jsonEncode({for (final e in peaks.entries) e.key: [e.value.$1, e.value.$2]}),
        'skeleton': skeleton == null ? null : jsonEncode(skeleton),
        'preprocess_us': preprocessUs,
        'inference_us': inferenceUs,
        'flagged_wrong': flaggedWrong ? 1 : 0,
      };

  /// JSON for the export file (no skeleton unless asked: it is large).
  Map<String, Object?> toJson({bool withSkeleton = false}) {
    final m = toMap()..remove('skeleton');
    m['peaks'] = {for (final e in peaks.entries) e.key: [e.value.$1, e.value.$2]};
    if (withSkeleton) m['skeleton'] = skeleton;
    return m;
  }
}

class LocalStore {
  LocalStore._(this._db);

  final Database _db;

  static Future<LocalStore> open({String name = 'rehablens.db', bool inMemory = false}) async {
    final path = inMemory ? inMemoryDatabasePath : p.join(await getDatabasesPath(), name);
    final db = await openDatabase(path, version: 1, onCreate: (db, _) async {
      await db.execute('''
        CREATE TABLE sessions(
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          exercise TEXT NOT NULL,
          started_ms INTEGER NOT NULL,
          ended_ms INTEGER,
          n_reps INTEGER DEFAULT 0,
          n_incorrect INTEGER DEFAULT 0,
          n_rejected INTEGER DEFAULT 0)''');
      await db.execute('''
        CREATE TABLE reps(
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
          idx INTEGER NOT NULL,
          start_ms INTEGER NOT NULL,
          end_ms INTEGER NOT NULL,
          rejected INTEGER NOT NULL,
          reject_reason TEXT,
          p_incorrect REAL,
          threshold REAL,
          incorrect INTEGER,
          cue_feature TEXT,
          cue_en TEXT,
          cue_ms TEXT,
          rom REAL,
          peaks TEXT,
          skeleton TEXT,
          preprocess_us INTEGER,
          inference_us INTEGER,
          flagged_wrong INTEGER DEFAULT 0)''');
      await db.execute('CREATE INDEX reps_session ON reps(session_id)');
    });
    return LocalStore._(db);
  }

  Future<int> startSession(String exercise, int startedMs) =>
      _db.insert('sessions', {'exercise': exercise, 'started_ms': startedMs});

  Future<int> addRep(RepRow r) async {
    final id = await _db.insert('reps', r.toMap());
    await _refreshCounts(r.sessionId);
    return id;
  }

  Future<void> endSession(int id, int endedMs) async {
    await _db.update('sessions', {'ended_ms': endedMs}, where: 'id = ?', whereArgs: [id]);
    await _refreshCounts(id);
  }

  Future<void> _refreshCounts(int id) => _db.rawUpdate('''
      UPDATE sessions SET
        n_reps = (SELECT COUNT(*) FROM reps WHERE session_id = ?1),
        n_incorrect = (SELECT COUNT(*) FROM reps WHERE session_id = ?1 AND incorrect = 1),
        n_rejected = (SELECT COUNT(*) FROM reps WHERE session_id = ?1 AND rejected = 1)
      WHERE id = ?1''', [id]);

  Future<List<SessionRow>> sessions({String? exercise, int limit = 200}) async => [
        for (final m in await _db.query('sessions',
            where: exercise == null ? null : 'exercise = ?',
            whereArgs: exercise == null ? null : [exercise],
            orderBy: 'started_ms DESC',
            limit: limit))
          SessionRow.fromMap(m),
      ];

  Future<SessionRow?> session(int id) async {
    final r = await _db.query('sessions', where: 'id = ?', whereArgs: [id]);
    return r.isEmpty ? null : SessionRow.fromMap(r.first);
  }

  Future<List<RepRow>> reps(int sessionId) async => [
        for (final m in await _db.query('reps', where: 'session_id = ?', whereArgs: [sessionId], orderBy: 'idx'))
          RepRow.fromMap(m),
      ];

  /// All reps, newest first, without skeletons (monitoring, export).
  Future<List<RepRow>> allReps({int limit = 5000}) async => [
        for (final m in await _db.query('reps',
            columns: [
              'id', 'session_id', 'idx', 'start_ms', 'end_ms', 'rejected', 'reject_reason', 'p_incorrect',
              'threshold', 'incorrect', 'cue_feature', 'cue_en', 'cue_ms', 'rom', 'peaks', 'preprocess_us',
              'inference_us', 'flagged_wrong',
            ],
            orderBy: 'id DESC',
            limit: limit))
          RepRow.fromMap(m),
      ];

  Future<void> setFlaggedWrong(int repId, bool value) async {
    await _db.update('reps', {'flagged_wrong': value ? 1 : 0}, where: 'id = ?', whereArgs: [repId]);
  }

  Future<void> deleteSession(int id) async {
    await _db.delete('reps', where: 'session_id = ?', whereArgs: [id]);
    await _db.delete('sessions', where: 'id = ?', whereArgs: [id]);
  }

  Future<void> deleteAll() async {
    await _db.delete('reps');
    await _db.delete('sessions');
  }

  /// Everything as one JSON document (developer export).
  Future<Map<String, Object?>> exportJson({bool withSkeleton = false}) async {
    final out = <Map<String, Object?>>[];
    for (final s in await sessions(limit: 100000)) {
      out.add({
        'id': s.id,
        'exercise': s.exercise,
        'started_ms': s.startedMs,
        'ended_ms': s.endedMs,
        'n_reps': s.nReps,
        'n_incorrect': s.nIncorrect,
        'n_rejected': s.nRejected,
        'reps': [for (final r in await reps(s.id)) r.toJson(withSkeleton: withSkeleton)],
      });
    }
    return {'app': 'RehabLens', 'exported_ms': DateTime.now().millisecondsSinceEpoch, 'sessions': out};
  }

  Future<void> close() => _db.close();
}
