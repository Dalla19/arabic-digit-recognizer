import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_litert/flutter_litert.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';

import 'digit_pipeline.dart';

const String _modelAsset = 'assets/models/digit_cnn.tflite';
const String _arabicDigits = '٠١٢٣٤٥٦٧٨٩';

void main() {
  runApp(const ArabicDigitRecognizerApp());
}

class ArabicDigitRecognizerApp extends StatelessWidget {
  const ArabicDigitRecognizerApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Arabic-Indic Digit Recognition',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.indigo),
        scaffoldBackgroundColor: const Color(0xFFF3F4F8),
        useMaterial3: true,
      ),
      builder: (context, child) =>
          Directionality(textDirection: TextDirection.rtl, child: child!),
      home: const RecognitionHomeScreen(),
    );
  }
}

class RecognitionHomeScreen extends StatefulWidget {
  const RecognitionHomeScreen({super.key});

  @override
  State<RecognitionHomeScreen> createState() => _RecognitionHomeScreenState();
}

class _RecognitionHomeScreenState extends State<RecognitionHomeScreen> {
  final ImagePicker _picker = ImagePicker();

  File? _photo;
  Interpreter? _interpreter;
  bool _busy = false;
  String? _modelError;

  String? _arabicNumber;
  String? _latinNumber;
  String? _confidence;
  String? _count;
  String? _ink;
  Uint8List? _annotated;

  @override
  void initState() {
    super.initState();
    _loadModel();
  }

  @override
  void dispose() {
    _interpreter?.close();
    super.dispose();
  }

  Future<void> _loadModel() async {
    try {
      final interpreter = await Interpreter.fromAsset(_modelAsset);
      final input = interpreter.getInputTensor(0);
      final output = interpreter.getOutputTensor(0);
      debugPrint('model ready: input ${input.shape} output ${output.shape}');
      if (!mounted) return;
      setState(() => _interpreter = interpreter);
    } catch (error) {
      if (!mounted) return;
      setState(() => _modelError = 'تعذّر تحميل الموديل: $error');
    }
  }

  Future<void> _pick(ImageSource source) async {
    final picked = await _picker.pickImage(source: source, imageQuality: 95);
    if (picked == null) return;
    setState(() {
      _photo = File(picked.path);
      _annotated = null;
      _arabicNumber = null;
      _latinNumber = null;
      _confidence = null;
      _count = null;
      _ink = null;
    });
  }

  Future<void> _recognize() async {
    final photo = _photo;
    final interpreter = _interpreter;
    if (photo == null || interpreter == null || _busy) return;

    setState(() => _busy = true);
    try {
      final bytes = await photo.readAsBytes();
      final decoded = img.decodeImage(bytes);
      if (decoded == null) {
        throw const FormatException('تعذّر قراءة الصورة');
      }

      final detection = detectDigits(decoded);
      if (detection.failure != null) {
        throw FormatException(detection.failure!);
      }

      final output = List<List<double>>.generate(1, (_) => List.filled(10, 0));
      final digits = <int>[];
      final confidences = <double>[];

      for (final canvas in detection.canvases) {
        final input = [
          List<List<List<double>>>.generate(
            kCanvasSize,
            (y) => List<List<double>>.generate(
              kCanvasSize,
              (x) => [canvas[y * kCanvasSize + x] / 255.0],
            ),
          ),
        ];
        interpreter.run(input, output);
        final probabilities = output[0];
        var best = 0;
        var bestProbability = probabilities[0];
        for (var i = 1; i < probabilities.length; i++) {
          if (probabilities[i] > bestProbability) {
            bestProbability = probabilities[i];
            best = i;
          }
        }
        digits.add(best);
        confidences.add(bestProbability);
      }

      final latin = digits.join();
      final arabic = latin
          .split('')
          .map((digit) => _arabicDigits[int.parse(digit)])
          .join();
      final average = confidences.reduce((a, b) => a + b) / confidences.length;
      final png = img.encodePng(
        annotate(detection.working, detection.boxes, digits),
      );

      if (!mounted) return;
      setState(() {
        _arabicNumber = arabic;
        _latinNumber = latin;
        _confidence = '${(average * 100).toStringAsFixed(1)}%';
        _count = '${digits.length}';
        _ink = detection.ink == InkSource.blue ? 'حبر أزرق' : 'حبر غامق';
        _annotated = png;
      });
    } catch (error) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text('$error'),
          backgroundColor: Colors.redAccent,
          duration: const Duration(seconds: 4),
        ),
      );
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final ready = _interpreter != null;
    return Scaffold(
      appBar: AppBar(
        centerTitle: true,
        elevation: 0,
        backgroundColor: Colors.indigo,
        foregroundColor: Colors.white,
        title: const Column(
          children: [
            Text('التعرّف على الأرقام العربية', style: TextStyle(fontSize: 18)),
            Text(
              'يعمل بدون إنترنت',
              style: TextStyle(fontSize: 11, fontWeight: FontWeight.w300),
            ),
          ],
        ),
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            _card(
              child: Row(
                children: [
                  Icon(
                    ready ? Icons.check_circle : Icons.hourglass_top,
                    color: ready ? Colors.green : Colors.orange,
                    size: 20,
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      _modelError ?? (ready ? 'الموديل جاهز على الجهاز' : 'جارٍ تحميل الموديل…'),
                      style: const TextStyle(fontWeight: FontWeight.w600),
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 12),
            Container(
              height: 260,
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(15),
                boxShadow: const [
                  BoxShadow(color: Colors.black12, blurRadius: 6),
                ],
              ),
              clipBehavior: Clip.antiAlias,
              child: _annotated != null
                  ? Image.memory(_annotated!, fit: BoxFit.contain)
                  : _photo != null
                      ? Image.file(_photo!, fit: BoxFit.contain)
                      : const Center(
                          child: Text(
                            'لا توجد صورة',
                            style: TextStyle(color: Colors.grey),
                          ),
                        ),
            ),
            const SizedBox(height: 16),
            Row(
              children: [
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed: _busy ? null : () => _pick(ImageSource.camera),
                    icon: const Icon(Icons.camera_alt),
                    label: const Text('كاميرا'),
                    style: ElevatedButton.styleFrom(
                      padding: const EdgeInsets.symmetric(vertical: 14),
                    ),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed: _busy ? null : () => _pick(ImageSource.gallery),
                    icon: const Icon(Icons.photo_library),
                    label: const Text('المعرض'),
                    style: ElevatedButton.styleFrom(
                      padding: const EdgeInsets.symmetric(vertical: 14),
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 20),
            if (_photo != null)
              ElevatedButton(
                onPressed: (_busy || !ready) ? null : _recognize,
                style: ElevatedButton.styleFrom(
                  backgroundColor: Colors.indigo,
                  foregroundColor: Colors.white,
                  padding: const EdgeInsets.symmetric(vertical: 16),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(12),
                  ),
                ),
                child: _busy
                    ? const SizedBox(
                        height: 22,
                        width: 22,
                        child: CircularProgressIndicator(
                          color: Colors.white,
                          strokeWidth: 2.5,
                        ),
                      )
                    : const Text(
                        'تعرّف على الرقم',
                        style: TextStyle(fontSize: 16),
                      ),
              ),
            if (_arabicNumber != null) ...[
              const SizedBox(height: 20),
              _card(
                child: Column(
                  children: [
                    const Text(
                      'النتيجة',
                      style: TextStyle(
                        fontSize: 17,
                        fontWeight: FontWeight.bold,
                        color: Colors.indigo,
                      ),
                    ),
                    const Divider(),
                    Text(
                      _arabicNumber!,
                      textDirection: TextDirection.rtl,
                      style: const TextStyle(
                        fontSize: 44,
                        fontWeight: FontWeight.bold,
                        color: Colors.green,
                      ),
                    ),
                    const SizedBox(height: 4),
                    _row('الرقم بالإنجليزية', _latinNumber ?? ''),
                    _row('متوسط الثقة', _confidence ?? ''),
                    _row('عدد الأرقام', _count ?? ''),
                    _row('نوع الحبر', _ink ?? ''),
                  ],
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _card({required Widget child}) => Card(
        elevation: 4,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(15)),
        child: Padding(padding: const EdgeInsets.all(16), child: child),
      );

  Widget _row(String label, String value) => Padding(
        padding: const EdgeInsets.symmetric(vertical: 4),
        child: Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Text(label, style: const TextStyle(fontSize: 15)),
            Text(
              value,
              style: const TextStyle(
                fontSize: 16,
                fontWeight: FontWeight.w600,
              ),
            ),
          ],
        ),
      );
}
