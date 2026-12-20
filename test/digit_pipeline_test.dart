import 'package:arabic_digit_recognizer/digit_pipeline.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;

void main() {
  test('finds three blue strokes as three digits', () {
    final im = img.Image(width: 300, height: 120);
    img.fill(im, color: img.ColorRgb8(255, 255, 255));
    for (final x in [40, 140, 240]) {
      img.fillRect(
        im,
        x1: x,
        y1: 20,
        x2: x + 14,
        y2: 90,
        color: img.ColorRgb8(30, 70, 190),
      );
    }

    final detection = detectDigits(im);

    expect(detection.ink, InkSource.blue);
    expect(detection.boxes.length, 3);
    expect(detection.canvases.length, 3);
    expect(detection.canvases.first.length, kCanvasSize * kCanvasSize);
    expect(detection.failure, isNull);
  });

  test('reports a failure on a blank page', () {
    final im = img.Image(width: 200, height: 200);
    img.fill(im, color: img.ColorRgb8(255, 255, 255));

    final detection = detectDigits(im);

    expect(detection.boxes, isEmpty);
    expect(detection.failure, isNotNull);
  });
}
