// exercise_screen.dart
// Live exercise screen (proposal Fig. 7a): camera, skeleton, rep counter, a
// Correct / Incorrect verdict and a cue after every repetition, and the
// "step back" hint when the joints the exercise needs are out of view.

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:ryo/core/aqa/framing.dart';
import 'package:ryo/core/vision/camera_service.dart';
import 'package:ryo/core/vision/vision_engine.dart';
import 'package:ryo/features/rehab/exercise_info.dart';
import 'package:ryo/features/rehab/live_session.dart';
import 'package:ryo/features/rehab/rehab_settings.dart';
import 'package:ryo/features/rehab/results_screen.dart';
import 'package:ryo/features/rehab/skeleton_painter.dart';

class ExerciseScreen extends ConsumerStatefulWidget {
  const ExerciseScreen({super.key, required this.exercise});

  final String exercise;

  @override
  ConsumerState<ExerciseScreen> createState() => _ExerciseScreenState();
}

class _ExerciseScreenState extends ConsumerState<ExerciseScreen> {
  bool _switching = false;

  @override
  void initState() {
    super.initState();
    ref.read(cameraServiceProvider).init().then((_) {
      if (mounted) setState(() {});
    });
  }

  Future<void> _finish() async {
    final id = await ref.read(liveSessionProvider(widget.exercise).notifier).end();
    ref.read(storeVersionProvider.notifier).state++;
    if (!mounted) return;
    if (id == null) {
      Navigator.pop(context);
      return;
    }
    await Navigator.pushReplacement(
      context,
      MaterialPageRoute<void>(builder: (_) => ResultsScreen(sessionId: id)),
    );
  }

  @override
  Widget build(BuildContext context) {
    final cam = ref.watch(cameraServiceProvider);
    final frame = ref.watch(visionFrameProvider).valueOrNull;
    final s = ref.watch(liveSessionProvider(widget.exercise));
    final settings = ref.watch(rehabSettingsProvider);
    final lang = settings.language;
    final info = exerciseInfo(widget.exercise);
    ref.listen<AsyncValue<VisionFrame?>>(visionFrameProvider, (_, next) {
      final f = next.valueOrNull;
      if (f != null) ref.read(liveSessionProvider(widget.exercise).notifier).addFrame(f);
    });

    return Scaffold(
      backgroundColor: Colors.black,
      body: Stack(
        fit: StackFit.expand,
        children: [
          if (cam.error != null)
            Center(child: Text(cam.error!, style: const TextStyle(color: Colors.white)))
          else if (cam.isReady && !_switching)
            _Preview(controller: cam.controller!)
          else
            const Center(child: CircularProgressIndicator()),
          if (cam.isReady && frame != null)
            CustomPaint(
              painter: LiveSkeletonPainter(frame.landmarks, frame.imageSize, highlight: cueLandmarks(s.lastCue?.feature)),
            ),
          SafeArea(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Row(
                    children: [
                      IconButton.filledTonal(
                        onPressed: () => Navigator.pop(context),
                        icon: const Icon(Icons.close),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: _Pill(
                          child: Text(
                            '${info.name(lang)}  ·  ${lang == 'ms' ? 'ulangan' : 'reps'} ${s.repCount}'
                            '${s.liveAngle != null ? '\n${info.angleLabel(lang)} ${s.liveAngle!.toStringAsFixed(0)}°' : ''}'
                            '${s.liveTrunk != null ? '${s.liveAngle != null ? '  ·  ' : '\n'}${lang == 'ms' ? 'badan' : 'trunk'} ${s.liveTrunk!.toStringAsFixed(0)}°' : ''}',
                            style: const TextStyle(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w600),
                          ),
                        ),
                      ),
                      if (cam.canSwitch) ...[
                        const SizedBox(width: 8),
                        IconButton.filledTonal(
                          onPressed: _switching
                              ? null
                              : () async {
                                  setState(() => _switching = true);
                                  await cam.switchCamera();
                                  if (mounted) setState(() => _switching = false);
                                },
                          icon: const Icon(Icons.cameraswitch_outlined),
                        ),
                      ],
                    ],
                  ),
                  const SizedBox(height: 10),
                  _statusCard(s, lang, info, settings.developer),
                  const Spacer(),
                  FilledButton.icon(
                    style: FilledButton.styleFrom(minimumSize: const Size.fromHeight(56)),
                    onPressed: s.ready ? _finish : null,
                    icon: const Icon(Icons.stop_circle_outlined),
                    label: Text(lang == 'ms' ? 'Tamat sesi' : 'Finish session', style: const TextStyle(fontSize: 18)),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _statusCard(LiveUiState s, String lang, ExerciseInfo info, bool dev) {
    if (s.error != null) return _Banner(color: Colors.grey.shade800, text: 'Model error: ${s.error}');
    if (!s.ready) return _Banner(color: Colors.grey.shade800, text: lang == 'ms' ? 'Memuatkan model…' : 'Loading model…');
    if (s.bodyHidden) {
      return _Banner(
        color: Colors.orange.shade800,
        icon: Icons.open_in_full,
        text: s.hiddenParts.isEmpty ? info.placement(lang) : missingPartsText(s.hiddenParts, lang),
        sub: s.hiddenParts.isEmpty ? null : info.placement(lang),
      );
    }
    if (s.wrongFacing) {
      final side = sideViewExercises.contains(info.id);
      return _Banner(
        color: Colors.orange.shade800,
        icon: Icons.screen_rotation_alt,
        text: side
            ? (lang == 'ms' ? 'Pusing ke sisi: sisi badan menghadap telefon' : 'Turn side-on: your side should face the phone')
            : (lang == 'ms' ? 'Hadap telefon' : 'Face the phone'),
        sub: info.placement(lang),
      );
    }
    final last = s.last;
    if (last == null) {
      return _Banner(color: Colors.black54, icon: Icons.info_outline, text: info.how(lang));
    }
    if (last.rejected) {
      return _Banner(
        color: Colors.orange.shade800,
        icon: Icons.videocam_off_outlined,
        text: lang == 'ms'
            ? 'Ulangan ${last.window.index}: badan tidak jelas. Alihkan telefon supaya seluruh badan kelihatan.'
            : 'Rep ${last.window.index}: body not clearly visible. Move the phone so your whole body is in view.',
      );
    }
    final v = last.verdict!;
    final good = !v.incorrect;
    final title = good
        ? (lang == 'ms' ? 'Ulangan ${last.window.index}: Betul' : 'Rep ${last.window.index}: Correct')
        : (lang == 'ms' ? 'Ulangan ${last.window.index}: Perlu dibaiki' : 'Rep ${last.window.index}: Needs work');
    return _Banner(
      color: good ? Colors.green.shade700 : Colors.red.shade700,
      icon: good ? Icons.check_circle_outline : Icons.error_outline,
      text: title,
      sub: [
        if (s.lastCue != null) s.lastCue!.text(lang),
        if (dev)
          'P(incorrect) ${(v.pIncorrect * 100).toStringAsFixed(0)}% · prep '
              '${(last.preprocessUs / 1000).toStringAsFixed(1)} ms · model ${(v.inferenceUs / 1000).toStringAsFixed(1)} ms'
              ' · ${v.variant}',
      ].join('\n'),
    );
  }
}

class _Preview extends StatelessWidget {
  const _Preview({required this.controller});

  final CameraController controller;

  @override
  Widget build(BuildContext context) => LayoutBuilder(builder: (context, c) {
        final raw = controller.value.aspectRatio;
        final portrait = raw > 1 ? 1 / raw : raw;
        final w = c.maxWidth / c.maxHeight > portrait ? c.maxWidth : c.maxHeight * portrait;
        final h = c.maxWidth / c.maxHeight > portrait ? c.maxWidth / portrait : c.maxHeight;
        return ClipRect(
          child: OverflowBox(
            minWidth: w,
            maxWidth: w,
            minHeight: h,
            maxHeight: h,
            child: CameraPreview(controller),
          ),
        );
      });
}

class _Pill extends StatelessWidget {
  const _Pill({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
        decoration: BoxDecoration(color: Colors.black54, borderRadius: BorderRadius.circular(24)),
        child: child,
      );
}

class _Banner extends StatelessWidget {
  const _Banner({required this.color, required this.text, this.icon, this.sub});

  final Color color;
  final String text;
  final IconData? icon;
  final String? sub;

  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.all(14),
        decoration: BoxDecoration(color: color.withValues(alpha: 0.9), borderRadius: BorderRadius.circular(16)),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            if (icon != null) ...[Icon(icon, color: Colors.white, size: 28), const SizedBox(width: 10)],
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(text, style: const TextStyle(color: Colors.white, fontSize: 18, fontWeight: FontWeight.w600)),
                  if (sub != null && sub!.isNotEmpty)
                    Padding(
                      padding: const EdgeInsets.only(top: 4),
                      child: Text(sub!, style: const TextStyle(color: Colors.white, fontSize: 16)),
                    ),
                ],
              ),
            ),
          ],
        ),
      );
}
