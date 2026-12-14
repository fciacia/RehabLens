import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:ryo/core/aqa/framing.dart';
import 'package:ryo/core/aqa/pose_frame.dart';

void main() {
  // deep_squat quality: one leg chain (shoulder, hip, knee, ankle) of either side.
  const squat = [
    [
      [0, 6, 8, 10],
      [1, 7, 9, 11],
    ],
  ];
  const abduction = [
    [
      [0, 2, 6],
      [1, 3, 7],
    ],
  ];

  test('missingParts names the hidden part', () {
    final ok = List<double>.filled(12, 0.9);
    expect(missingParts(ok, squat, 0.5), isEmpty);
    final noFeet = [...ok]..[10] = 0.2..[11] = 0.3;
    expect(missingParts(noFeet, squat, 0.5), ['feet']);
    final noHips = [...ok]..[6] = 0.1..[7] = 0.2;
    expect(missingParts(noHips, abduction, 0.5), ['hips']);
    // One side fully visible is enough.
    final oneSide = [...ok]..[10] = 0.1;
    expect(missingParts(oneSide, squat, 0.5), isEmpty);
    // Mixed sides: name each part with a hidden joint.
    final mixed = [...ok]..[10] = 0.1..[9] = 0.1;
    expect(missingParts(mixed, squat, 0.5), ['knees', 'feet']);
  });

  test('wrongFacing uses the median over the last second', () {
    expect(wrongFacing('deep_squat', [0.2, 0.2, 0.2, 0.2, 0.2]), isFalse);
    expect(wrongFacing('deep_squat', [0.6, 0.55, 0.57, 0.2, 0.6]), isTrue);
    expect(wrongFacing('deep_squat', [0.6, 0.6]), isFalse); // too few frames
    expect(wrongFacing('shoulder_abduction', [0.8, 0.7, 0.75, 0.8, 0.9]), isFalse);
    expect(wrongFacing('shoulder_abduction', [0.2, 0.15, 0.2, 0.1, 0.2]), isTrue);
  });

  test('missingPartsText in both languages', () {
    expect(missingPartsText(['hips', 'feet'], 'en'), contains('hips and feet'));
    expect(missingPartsText(['knees', 'hips', 'feet'], 'en'), contains('knees, hips and feet'));
    expect(missingPartsText(['hips'], 'ms'), contains('pinggul'));
  });

  test('liveTrunkLean: degrees from vertical, from the side that is seen', () {
    final xyz = Float64List(36);
    final conf = Float64List(12);
    // Left side only: hip at the origin, shoulder 1 forward and 1 up = 45 deg.
    xyz[0] = 1;
    xyz[1] = 1;
    conf[0] = conf[6] = 0.9;
    final f = RawPoseFrame(tMs: 0, xyz: xyz, conf: conf);
    expect(liveTrunkLean(f, 0.5), closeTo(45, 1e-9));
    expect(liveTrunkLean(f, 0.95), isNull);
  });
}
