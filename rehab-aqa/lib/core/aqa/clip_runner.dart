// clip_runner.dart
// Clip test (proposal Table 4, E3, and V-F, ML Kit vs MediaPipe): runs recorded
// video frames through the app's own pipeline on the phone, the same way as live
// frames: ML Kit pose (stream mode) -> RawPoseFrame.fromMlKit -> AqaSession
// (segmenter, preprocessing, shipped model, rules). Shown in Settings > Developer.
//
// Input: Documents/clips/<clip>/meta.json {exercise, fps, n_frames} and
// f_000000.jpg ... (made by ml/scripts/46_make_clips.py from the REHAB24-6 hold-out
// videos and copied over with devicectl). Output: Documents/clips_out/<clip>_<exercise>_
// {signal.csv, reps.jsonl}, the same format as the live log (AqaLog), which
// ml/scripts/47_clip_results.py scores against the annotations and MediaPipe.
// Only landmarks are written; the frames themselves stay where they were copied.

import 'dart:convert';
import 'dart:io';

import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';
import 'package:path_provider/path_provider.dart';
import 'package:ryo/core/aqa/aqa_classifier.dart';
import 'package:ryo/core/aqa/aqa_log.dart';
import 'package:ryo/core/aqa/aqa_session.dart';
import 'package:ryo/core/aqa/pose_frame.dart';
import 'package:ryo/core/aqa/preprocess_spec.dart';
import 'package:ryo/core/vision/pose_gate.dart';
import 'package:ryo/core/vision/vision_engine.dart' show gatePointsOf;

/// Long side of the clip frames (46_make_clips.py), for PoseGate's size threshold.
const double clipLongSide = 640;

class ClipResult {
  const ClipResult(this.clip, this.exercise, this.frames, this.posed, this.reps, this.seconds);
  final String clip, exercise;
  final int frames, posed, reps;
  final double seconds;
}

/// Runs every clip under Documents/clips. [progress] gets (clip, frame, n_frames).
Future<List<ClipResult>> runClips(PreprocessSpec spec,
    {void Function(String clip, int frame, int total)? progress}) async {
  final docs = await getApplicationDocumentsDirectory();
  final root = Directory('${docs.path}/clips');
  if (!root.existsSync()) return const [];
  final clips = root.listSync().whereType<Directory>().toList()..sort((a, b) => a.path.compareTo(b.path));
  final out = <ClipResult>[];
  for (final d in clips) {
    final metaFile = File('${d.path}/meta.json');
    if (!metaFile.existsSync()) continue;
    final meta = jsonDecode(metaFile.readAsStringSync()) as Map<String, dynamic>;
    final ex = meta['exercise'] as String;
    if (!spec.exercises.containsKey(ex)) continue;
    final fps = (meta['fps'] as num).toDouble();
    final n = meta['n_frames'] as int;
    final name = d.uri.pathSegments.where((s) => s.isNotEmpty).last;
    final sw = Stopwatch()..start();
    // A fresh detector per clip, so ML Kit's tracking does not carry over between videos.
    final detector = PoseDetector(options: PoseDetectorOptions(mode: PoseDetectionMode.stream));
    final session = AqaSession(spec: spec, classifier: AqaClassifier(spec), exercise: ex);
    await session.start();
    final log = await AqaLog.open(ex, joints: spec.joints, zScale: spec.zScale, folder: 'clips_out', name: name);
    final gate = PoseGate(); // as live (VisionEngine): poses it rejects count as none
    var posed = 0, reps = 0;
    try {
      for (var i = 0; i < n; i++) {
        final path = '${d.path}/f_${i.toString().padLeft(6, '0')}.jpg';
        final poses = await detector.processImage(InputImage.fromFilePath(path));
        final t = (i * 1000 / fps).round();
        final pts = poses.isEmpty ? null : gatePointsOf(poses.first);
        final person = pts != null && gate.accept(t, pts, clipLongSide);
        final lm = person ? poses.first.landmarks : <PoseLandmarkType, PoseLandmark>{};
        if (person) posed++;
        final raw = RawPoseFrame.fromMlKit(lm, t, spec.mlkitIndex, zScale: spec.zScale);
        final r = session.addFrame(raw);
        log.frame(t, session.liveSignal, session.segmenter.state.name, raw);
        if (r != null) {
          reps++;
          log.rep(ex, r);
        }
        if (i % 100 == 0) {
          await log.flush();
          progress?.call(name, i, n);
        }
      }
    } finally {
      await log.close();
      await detector.close();
    }
    out.add(ClipResult(name, ex, n, posed, reps, sw.elapsedMilliseconds / 1000));
  }
  return out;
}
