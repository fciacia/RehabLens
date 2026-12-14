// exercise_info.dart
// The four exercise presets: names, camera placement and how-to text (EN / MS).

import 'package:flutter/material.dart';

class ExerciseInfo {
  const ExerciseInfo({
    required this.id,
    required this.en,
    required this.ms,
    required this.icon,
    required this.placementEn,
    required this.placementMs,
    required this.howEn,
    required this.howMs,
    required this.romLabelEn,
    required this.romLabelMs,
    required this.romHigherIsBetter,
  });

  final String id;
  final String en;
  final String ms;
  final IconData icon;
  final String placementEn;
  final String placementMs;
  final String howEn;
  final String howMs;

  /// What the range-of-motion number means (see cue_engine.romFeature).
  final String romLabelEn;
  final String romLabelMs;

  /// True when a larger ROM angle means more movement (abduction, standing up);
  /// false when a smaller angle does (deeper squat / lunge).
  final bool romHigherIsBetter;

  String name(String lang) => lang == 'ms' ? ms : en;
  String placement(String lang) => lang == 'ms' ? placementMs : placementEn;
  String how(String lang) => lang == 'ms' ? howMs : howEn;
  /// Name of the live angle that drives the rep counter (spec segmenter signal).
  String angleLabel(String lang) =>
      id == 'shoulder_abduction' ? (lang == 'ms' ? 'lengan' : 'arm') : (lang == 'ms' ? 'lutut' : 'knee');
  String romLabel(String lang) => lang == 'ms' ? romLabelMs : romLabelEn;
}

const exercises = <ExerciseInfo>[
  ExerciseInfo(
    id: 'deep_squat',
    en: 'Deep squat',
    ms: 'Cangkung dalam',
    icon: Icons.accessibility_new,
    placementEn: 'Place the phone at hip height, 2–3 m away, to your side. Your whole body must be in view.',
    placementMs: 'Letakkan telefon pada paras pinggul, 2–3 m jauh, di sisi anda. Seluruh badan mesti kelihatan.',
    howEn: 'Stand tall, heels on the floor, squat down until your hips are below your knees, keep your chest up, stand back up. Pause standing between reps.',
    howMs: 'Berdiri tegak, tumit di lantai, cangkung sehingga pinggul di bawah lutut, dada tegak, kemudian berdiri semula. Berhenti seketika antara ulangan.',
    romLabelEn: 'Deepest knee angle',
    romLabelMs: 'Sudut lutut paling dalam',
    romHigherIsBetter: false,
  ),
  ExerciseInfo(
    id: 'inline_lunge',
    en: 'Inline lunge',
    ms: 'Lunge sebaris',
    icon: Icons.directions_walk,
    placementEn: 'Place the phone at hip height, 2–3 m away, to your side. Your whole body must be in view.',
    placementMs: 'Letakkan telefon pada paras pinggul, 2–3 m jauh, di sisi anda. Seluruh badan mesti kelihatan.',
    howEn: 'Step one foot forward in line, lower the back knee towards the floor without touching it, keep your body upright, return. Pause between reps.',
    howMs: 'Langkah satu kaki ke hadapan sebaris, rendahkan lutut belakang ke arah lantai tanpa menyentuhnya, badan tegak, kembali. Berhenti antara ulangan.',
    romLabelEn: 'Deepest knee angle',
    romLabelMs: 'Sudut lutut paling dalam',
    romHigherIsBetter: false,
  ),
  ExerciseInfo(
    id: 'sit_to_stand',
    en: 'Sit-to-stand',
    ms: 'Duduk ke berdiri',
    icon: Icons.chair_alt,
    placementEn: 'Place the phone at hip height, 2–3 m away, to your side, with the chair in view.',
    placementMs: 'Letakkan telefon pada paras pinggul, 2–3 m jauh, di sisi anda, dengan kerusi kelihatan.',
    howEn: 'Start seated with your arms crossed on your chest, stand up fully without using your hands, weight on both legs, body upright, sit back down with control.',
    howMs: 'Mula dengan duduk, tangan disilangkan di dada, berdiri sepenuhnya tanpa menggunakan tangan, berat pada kedua-dua kaki, badan tegak, duduk semula dengan terkawal.',
    romLabelEn: 'Knee angle when standing',
    romLabelMs: 'Sudut lutut semasa berdiri',
    romHigherIsBetter: true,
  ),
  ExerciseInfo(
    id: 'shoulder_abduction',
    en: 'Shoulder abduction',
    ms: 'Abduksi bahu',
    icon: Icons.sports_gymnastics,
    placementEn: 'Face the phone, 2–3 m away, at chest height. Your arms and hips must be in view.',
    placementMs: 'Hadap telefon, 2–3 m jauh, pada paras dada. Lengan dan pinggul mesti kelihatan.',
    howEn: 'Arm by your side, raise it out to the side with the elbow straight until it is beside your head, body upright and head straight, lower it slowly.',
    howMs: 'Lengan di sisi, angkat ke sisi dengan siku lurus sehingga di sebelah kepala, badan tegak dan kepala lurus, turunkan perlahan-lahan.',
    romLabelEn: 'Highest arm angle',
    romLabelMs: 'Sudut lengan paling tinggi',
    romHigherIsBetter: true,
  ),
];

ExerciseInfo exerciseInfo(String id) => exercises.firstWhere((e) => e.id == id);
