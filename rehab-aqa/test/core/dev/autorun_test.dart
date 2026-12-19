import 'package:flutter_test/flutter_test.dart';
import 'package:ryo/core/dev/autorun.dart';

void main() {
  test('no RYO_AUTORUN means no developer run', () {
    expect(autorunTasks({}), isEmpty);
    expect(autorunTasks({'RYO_AUTORUN': ''}), isEmpty);
  });

  test('tasks are comma-separated and trimmed', () {
    expect(autorunTasks({'RYO_AUTORUN': 'latency, report,'}), ['latency', 'report']);
  });

  test('a launch argument may join tasks with plus signs', () {
    expect(parseAutorun('latency+report'), ['latency', 'report']);
    expect(parseAutorun(null), isEmpty);
  });
}
