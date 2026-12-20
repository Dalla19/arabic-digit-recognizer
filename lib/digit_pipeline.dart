import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;

/// Side of the square the model expects.
const int kCanvasSize = 28;

/// Long side, in pixels, each digit is scaled to before it is centred.
const int kDigitLongSide = 20;

/// Longest side a photo is downscaled to before the search runs.
const int kMaxWorkingSide = 1600;

/// Which ink the digits were found with.
enum InkSource { blue, dark }

/// One detected digit region, in working-image coordinates.
class DigitBox {
  const DigitBox(this.x, this.y, this.w, this.h);

  final int x;
  final int y;
  final int w;
  final int h;

  int get right => x + w;
  int get bottom => y + h;
  double get centerY => y + h / 2;
}

/// Result of locating digits in a photo.
class DigitDetection {
  const DigitDetection({
    required this.working,
    required this.boxes,
    required this.canvases,
    required this.ink,
    this.failure,
  });

  /// The downscaled photo the boxes refer to.
  final img.Image working;

  /// Digits, left to right.
  final List<DigitBox> boxes;

  /// One 28x28 (784 byte) buffer per box: digit dark on a white background.
  final List<Uint8List> canvases;

  final InkSource ink;

  /// Set when nothing usable was found.
  final String? failure;
}

/// Finds the handwritten digits in [source] and normalises each one to the
/// 28x28 grayscale input the model was trained on.
///
/// Blue ink is tried first, then dark ink on light paper. Each attempt is the
/// same chain: build an ink mask, close small gaps, split it into connected
/// components, group the components into text rows, keep the strongest row,
/// merge neighbouring parts of one digit, then crop, scale and centre.
DigitDetection detectDigits(img.Image source) {
  final working = _downscale(source);

  for (final ink in InkSource.values) {
    final mask = ink == InkSource.blue
        ? _blueInkMask(working)
        : _darkInkMask(working);
    final boxes = _findDigitBoxes(mask, working.width, working.height);
    if (boxes.isEmpty) {
      continue;
    }
    return DigitDetection(
      working: working,
      boxes: boxes,
      canvases: _toCanvases(mask, working.width, working.height, boxes),
      ink: ink,
    );
  }

  return DigitDetection(
    working: working,
    boxes: const <DigitBox>[],
    canvases: const <Uint8List>[],
    ink: InkSource.blue,
    failure: 'لم يتم العثور على أرقام في الصورة. قرّب الكاميرا من السطر '
        'واكتب بقلم أزرق أو حبر غامق على ورق فاتح.',
  );
}

/// Draws the found boxes and the recognised digits on [base].
img.Image annotate(img.Image base, List<DigitBox> boxes, List<int> digits) {
  final out = base.convert(numChannels: 3);
  final thickness = math.max(2, (out.width / 400).round());
  for (var i = 0; i < boxes.length; i++) {
    final b = boxes[i];
    img.drawRect(
      out,
      x1: b.x,
      y1: b.y,
      x2: b.right,
      y2: b.bottom,
      color: img.ColorRgb8(0, 200, 83),
      thickness: thickness,
    );
    if (i < digits.length) {
      final size = math.max(20, out.height ~/ 24);
      img.drawString(
        out,
        digits[i].toString(),
        font: size > 40 ? img.arial48 : img.arial24,
        x: b.x,
        y: math.max(0, b.y - size),
        color: img.ColorRgb8(230, 40, 40),
      );
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Photo preparation
// ---------------------------------------------------------------------------

img.Image _downscale(img.Image src) {
  final longSide = math.max(src.width, src.height);
  if (longSide <= kMaxWorkingSide) {
    return src;
  }
  final scale = kMaxWorkingSide / longSide;
  return img.copyResize(
    src,
    width: math.max(1, (src.width * scale).round()),
    height: math.max(1, (src.height * scale).round()),
    interpolation: img.Interpolation.average,
  );
}

// ---------------------------------------------------------------------------
// Ink masks
// ---------------------------------------------------------------------------

/// Blue ballpoint: hue 85-140 on OpenCV's 0-179 scale, with the saturation and
/// value windows the notebook used.
Uint8List _blueInkMask(img.Image im) {
  final mask = Uint8List(im.width * im.height);
  var i = 0;
  for (final p in im) {
    final r = p.r.toInt();
    final g = p.g.toInt();
    final b = p.b.toInt();
    final maxC = math.max(r, math.max(g, b));
    final minC = math.min(r, math.min(g, b));
    final delta = maxC - minC;

    var hue = 0;
    if (delta != 0) {
      double degrees;
      if (maxC == r) {
        degrees = 60 * (((g - b) / delta) % 6);
      } else if (maxC == g) {
        degrees = 60 * ((b - r) / delta + 2);
      } else {
        degrees = 60 * ((r - g) / delta + 4);
      }
      if (degrees < 0) {
        degrees += 360;
      }
      hue = (degrees / 2).round();
    }
    final sat = maxC == 0 ? 0 : (((maxC - minC) * 255) / maxC).round();

    if (hue >= 85 && hue <= 140 && sat >= 30 && maxC >= 20 && maxC <= 230) {
      mask[i] = 1;
    }
    i++;
  }
  return _close(
    _removeHorizontalLines(mask, im.width, im.height, fraction: 0.6),
    im.width,
    im.height,
  );
}

/// Dark ink on light paper: an adaptive threshold over a 31px window, then the
/// long horizontal strokes (ruled lines) are removed, as in the notebook.
Uint8List _darkInkMask(img.Image im) {
  final w = im.width;
  final h = im.height;
  final gray = Uint8List(w * h);
  var i = 0;
  for (final p in im) {
    final lum = p.r * 0.299 + p.g * 0.587 + p.b * 0.114;
    gray[i++] = lum.round().clamp(0, 255);
  }

  // Summed-area table: the local mean costs four lookups per pixel.
  final integral = Int32List((w + 1) * (h + 1));
  for (var y = 0; y < h; y++) {
    var rowSum = 0;
    for (var x = 0; x < w; x++) {
      rowSum += gray[y * w + x];
      integral[(y + 1) * (w + 1) + (x + 1)] =
          integral[y * (w + 1) + (x + 1)] + rowSum;
    }
  }

  const block = 31;
  const half = block ~/ 2;
  const c = 10;
  final mask = Uint8List(w * h);
  var ink = 0;
  for (var y = 0; y < h; y++) {
    final y0 = math.max(0, y - half);
    final y1 = math.min(h - 1, y + half);
    for (var x = 0; x < w; x++) {
      final x0 = math.max(0, x - half);
      final x1 = math.min(w - 1, x + half);
      final sum = integral[(y1 + 1) * (w + 1) + (x1 + 1)] -
          integral[y0 * (w + 1) + (x1 + 1)] -
          integral[(y1 + 1) * (w + 1) + x0] +
          integral[y0 * (w + 1) + x0];
      final count = (x1 - x0 + 1) * (y1 - y0 + 1);
      if (gray[y * w + x] < sum / count - c) {
        mask[y * w + x] = 1;
        ink++;
      }
    }
  }

  // A photo that is mostly dark has no digits worth reading.
  if (ink > w * h * 0.5) {
    return Uint8List(w * h);
  }
  return _close(_removeHorizontalLines(mask, w, h, fraction: 0.2), w, h);
}

/// Removes ruled notebook lines: a 1-D morphological opening with a kernel a
/// fifth of the width wide keeps only strokes at least that long.
///
/// On a binary row, opening keeps a horizontal run unchanged exactly when the
/// run is at least as long as the kernel, so this is the same operation
/// without the cost of a per-pixel erosion and dilation.
Uint8List _removeHorizontalLines(
  Uint8List mask,
  int w,
  int h, {
  required double fraction,
}) {
  final kernelW = math.max(20, (w * fraction).floor());
  final lines = Uint8List(w * h);
  for (var y = 0; y < h; y++) {
    final rowStart = y * w;
    var x = 0;
    while (x < w) {
      if (mask[rowStart + x] != 1) {
        x++;
        continue;
      }
      var end = x;
      while (end < w && mask[rowStart + end] == 1) {
        end++;
      }
      if (end - x >= kernelW) {
        for (var k = x; k < end; k++) {
          lines[rowStart + k] = 1;
        }
      }
      x = end;
    }
  }
  final result = Uint8List(w * h);
  for (var i = 0; i < mask.length; i++) {
    result[i] = (mask[i] == 1 && lines[i] == 0) ? 1 : 0;
  }
  return result;
}

/// Dilation then erosion with a 3x3 cross, which is OpenCV's 3x3 ellipse.
Uint8List _close(Uint8List mask, int w, int h) {
  var cur = _dilate(mask, w, h);
  cur = _erode(cur, w, h);
  cur = _dilate(cur, w, h);
  return _erode(cur, w, h);
}

Uint8List _dilate(Uint8List mask, int w, int h) {
  final out = Uint8List(w * h);
  for (var y = 0; y < h; y++) {
    final yUp = (y - 1) * w;
    final yDn = (y + 1) * w;
    for (var x = 0; x < w; x++) {
      final i = y * w + x;
      if (mask[i] == 1 ||
          (x > 0 && mask[i - 1] == 1) ||
          (x < w - 1 && mask[i + 1] == 1) ||
          (y > 0 && mask[yUp + x] == 1) ||
          (y < h - 1 && mask[yDn + x] == 1)) {
        out[i] = 1;
      }
    }
  }
  return out;
}

Uint8List _erode(Uint8List mask, int w, int h) {
  final out = Uint8List(w * h);
  for (var y = 0; y < h; y++) {
    final yUp = (y - 1) * w;
    final yDn = (y + 1) * w;
    for (var x = 0; x < w; x++) {
      final i = y * w + x;
      if (mask[i] != 1) continue;
      final left = x > 0 ? mask[i - 1] : 1;
      final right = x < w - 1 ? mask[i + 1] : 1;
      final up = y > 0 ? mask[yUp + x] : 1;
      final down = y < h - 1 ? mask[yDn + x] : 1;
      if (left == 1 && right == 1 && up == 1 && down == 1) {
        out[i] = 1;
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Components, rows and boxes
// ---------------------------------------------------------------------------

class _Component {
  _Component(this.x0, this.y0, this.x1, this.y1, this.area);

  final int x0;
  final int y0;
  final int x1;
  final int y1;
  final int area;

  int get w => x1 - x0 + 1;
  int get h => y1 - y0 + 1;
  int get x => x0;
  int get y => y0;
  double get centerY => (y0 + y1 + 1) / 2;
}

/// 8-connected components of [mask], keeping blobs big enough to be ink.
List<_Component> _components(Uint8List mask, int w, int h) {
  final seen = Uint8List(w * h);
  final stack = <int>[];
  final out = <_Component>[];

  for (var start = 0; start < mask.length; start++) {
    if (mask[start] != 1 || seen[start] == 1) continue;
    seen[start] = 1;
    stack
      ..clear()
      ..add(start);
    var x0 = w, y0 = h, x1 = 0, y1 = 0, area = 0;

    while (stack.isNotEmpty) {
      final i = stack.removeLast();
      final px = i % w;
      final py = i ~/ w;
      area++;
      if (px < x0) x0 = px;
      if (px > x1) x1 = px;
      if (py < y0) y0 = py;
      if (py > y1) y1 = py;
      for (var dy = -1; dy <= 1; dy++) {
        final ny = py + dy;
        if (ny < 0 || ny >= h) continue;
        for (var dx = -1; dx <= 1; dx++) {
          final nx = px + dx;
          if (nx < 0 || nx >= w) continue;
          final n = ny * w + nx;
          if (mask[n] == 1 && seen[n] == 0) {
            seen[n] = 1;
            stack.add(n);
          }
        }
      }
    }

    if (y1 - y0 + 1 >= 6 && x1 - x0 + 1 >= 2 && area >= 3) {
      out.add(_Component(x0, y0, x1, y1, area));
    }
  }
  return out;
}

/// Groups components into rows, keeps the row that looks most like a written
/// number, and merges parts of the same digit back together.
List<DigitBox> _findDigitBoxes(Uint8List mask, int w, int h) {
  final components = _components(mask, w, h);
  if (components.isEmpty) {
    return const <DigitBox>[];
  }

  final tolerance = math.max(18, (h * 0.025).floor());
  final rows = <List<_Component>>[];
  final sorted = List<_Component>.of(components)
    ..sort((a, b) => a.centerY.compareTo(b.centerY));

  for (final c in sorted) {
    List<_Component>? match;
    for (final row in rows) {
      var sum = 0.0;
      for (final r in row) {
        sum += r.centerY;
      }
      if ((c.centerY - sum / row.length).abs() <= tolerance) {
        match = row;
        break;
      }
    }
    if (match == null) {
      rows.add(<_Component>[c]);
    } else {
      match.add(c);
    }
  }

  // The strongest row: ink mass, weighted up for the number of parts.
  List<_Component> best = rows.first;
  var bestScore = -1.0;
  for (final row in rows) {
    var mass = 0;
    for (final c in row) {
      mass += c.area;
    }
    final score = mass * math.sqrt(row.length);
    if (score > bestScore) {
      bestScore = score;
      best = row;
    }
  }

  // Drop specks well shorter than the row's typical digit.
  final heights = best.map((c) => c.h).toList()..sort();
  final medianHeight = heights[heights.length ~/ 2];
  final minHeight = math.max(6, medianHeight * 0.20);
  final kept = best.where((c) => c.h >= minHeight).toList()
    ..sort((a, b) => a.x.compareTo(b.x));

  final boxes = <DigitBox>[];
  for (final c in kept) {
    if (boxes.isNotEmpty) {
      final prev = boxes.last;
      final gap = c.x - prev.right;
      final overlap =
          math.max(0, math.min(prev.bottom, c.y + c.h) - math.max(prev.y, c.y));
      final ratio = overlap / math.max(1, math.min(prev.h, c.h));
      final maxGap = math.max(8, (0.15 * math.max(prev.h, c.h)).floor());
      if (gap <= maxGap && ratio >= 0.25) {
        final right = math.max(prev.right, c.x + c.w);
        final bottom = math.max(prev.bottom, c.y + c.h);
        final top = math.min(prev.y, c.y);
        boxes[boxes.length - 1] =
            DigitBox(prev.x, top, right - prev.x, bottom - top);
        continue;
      }
    }
    boxes.add(DigitBox(c.x, c.y, c.w, c.h));
  }
  return boxes;
}

/// Crops each box from [mask], scales its long side to 20px and centres it on a
/// white 28x28 canvas with the ink dark, which is what the model was trained on.
List<Uint8List> _toCanvases(
  Uint8List mask,
  int w,
  int h,
  List<DigitBox> boxes,
) {
  final out = <Uint8List>[];
  for (final b in boxes) {
    final marginX = math.max(2, (b.w * 0.10).floor());
    final marginY = math.max(2, (b.h * 0.10).floor());
    final x1 = math.max(0, b.x - marginX);
    final y1 = math.max(0, b.y - marginY);
    final x2 = math.min(w, b.right + marginX);
    final y2 = math.min(h, b.bottom + marginY);
    final roiW = x2 - x1;
    final roiH = y2 - y1;
    if (roiW <= 0 || roiH <= 0) continue;

    final scale = kDigitLongSide / math.max(roiW, roiH);
    final newW = math.max(1, (roiW * scale).truncate());
    final newH = math.max(1, (roiH * scale).truncate());

    final canvas = Uint8List(kCanvasSize * kCanvasSize)
      ..fillRange(0, kCanvasSize * kCanvasSize, 255);
    final offX = (kCanvasSize - newW) ~/ 2;
    final offY = (kCanvasSize - newH) ~/ 2;

    for (var y = 0; y < newH; y++) {
      for (var x = 0; x < newW; x++) {
        // Area-average the source pixels that fall in this output cell.
        final sx0 = x1 + ((x * roiW) / newW).floor();
        final sx1 = math.max(sx0 + 1, x1 + (((x + 1) * roiW) / newW).floor());
        final sy0 = y1 + ((y * roiH) / newH).floor();
        final sy1 = math.max(sy0 + 1, y1 + (((y + 1) * roiH) / newH).floor());
        var sum = 0;
        var count = 0;
        for (var sy = sy0; sy < math.min(sy1, y2); sy++) {
          for (var sx = sx0; sx < math.min(sx1, x2); sx++) {
            sum += mask[sy * w + sx];
            count++;
          }
        }
        final value = count == 0 ? 0 : (255 * sum / count).round();
        canvas[(offY + y) * kCanvasSize + (offX + x)] = 255 - value;
      }
    }
    out.add(canvas);
  }
  return out;
}
