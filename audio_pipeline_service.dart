// lib/services/audio_pipeline_service.dart
//
// Native Mobile Audio Pipeline
//   1. Record mic audio
//   2. STT via Gemini (inline audio → transcript)
//   3. Get AI Response via Gemini Chat (Streamed)
//   4. TTS via ElevenLabs

import 'dart:async';
import 'dart:io';
import 'dart:convert';

import 'package:google_generative_ai/google_generative_ai.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';
import 'package:audioplayers/audioplayers.dart';

import '../audio_recorder_service.dart';
import '../config/app_config.dart';
import '../models/transcription_result.dart';
import 'dataset_service.dart';

enum PipelineState { idle, recording, saving, sending, processing, done, error }

class AudioPipelineService {
  final AudioRecorderService _recorder = AudioRecorderService();
  final DatasetService _datasetService = DatasetService();
  PipelineState _state = PipelineState.idle;
  
  final List<Content> _chatHistory = [];

  void clearChatHistory() {
    _chatHistory.clear();
  }

  PipelineState get state => _state;
  bool get isRecording => _recorder.isRecording;

  Future<void> startRecording() async {
    _state = PipelineState.recording;
    await _recorder.startRecording();
  }

  Future<TranscriptionResult> stopAndProcess({
    required void Function(PipelineState state) onStateChange,
    required void Function(String chunk) onTextChunk,
    AppModule module = AppModule.general,
  }) async {
    try {
      if (AppConfig.geminiApiKey.trim().isEmpty) {
        throw Exception("Gemini API Key is missing. Please enter it in the input box.");
      }

      // ── Step 1: Save Audio ──────────────────────────────────────────────────
      _setState(PipelineState.saving, onStateChange);
      final audioBytes = await _recorder.stopRecordingAsBytes();
      // We don't necessarily need to save to a temp file, we can send bytes directly!

      // ── Step 2: STT (Gemini Audio Understanding) ────────────────────────────
      _setState(PipelineState.sending, onStateChange);
      final transcript = await _transcribeAudioWithGemini(audioBytes);

      // ── Step 2.5: Dataset Context Retrieval ─────────────────────────────────
      String moduleContext = '';
      if (module != AppModule.general) {
        try {
          moduleContext = await _datasetService.getRelevantContext(module, transcript);
        } catch (e) {
          print('[Pipeline] Dataset query failed: $e');
        }
      }

      // ── Step 3: Chat Completions (Live Streamed) ────────────────────────────
      _setState(PipelineState.processing, onStateChange);
      final aiText = await _streamChatCompletionGemini(transcript, onTextChunk, ragContext: moduleContext);

      if (aiText.trim().isEmpty) {
        return TranscriptionResult(transcript: transcript, errorMessage: "AI returned an empty response.");
      }

      // ── Step 4: TTS (ElevenLabs API) ────────────────────────────────────────
      await _generateSpeechElevenLabs(aiText);

      _setState(PipelineState.done, onStateChange);
      return TranscriptionResult(transcript: aiText, audioUrl: "Played on Device Speakers");
    } catch (e) {
      _setState(PipelineState.error, onStateChange);
      return TranscriptionResult(errorMessage: e.toString());
    }
  }

  /// Process a text query directly (no STT needed).
  /// Used by the ChatController when the user types a message.
  Future<String> processTextQuery({
    required String text,
    required AppModule module,
    void Function(String chunk)? onTextChunk,
  }) async {
    // ── Dataset Context Retrieval ──────────────────────────────────────────
    String moduleContext = '';
    if (module != AppModule.general) {
      try {
        moduleContext = await _datasetService.getRelevantContext(module, text);
      } catch (e) {
        print('[Pipeline] Dataset query failed: $e');
      }
    }

    // ── Chat Completion (Live Streamed) ────────────────────────────────────
    final aiText = await _streamChatCompletionGemini(
      text,
      onTextChunk,
      ragContext: moduleContext,
    );

    if (aiText.trim().isEmpty) {
      throw Exception('AI returned an empty response.');
    }

    // ── TTS (ElevenLabs) ──────────────────────────────────────────────────
    try {
      await _generateSpeechElevenLabs(aiText);
    } catch (e) {
      print('[Pipeline] TTS failed (non-fatal): $e');
    }

    return aiText;
  }

  // ─────────────────────────────────────────────────────────
  // Gemini & Native API Calls
  // ─────────────────────────────────────────────────────────

  Future<String> _transcribeAudioWithGemini(List<int> bytes) async {
    if (AppConfig.geminiApiKey.trim().isEmpty) {
      throw Exception("Gemini API Key is missing.");
    }

    // Gemini STT: send audio as inline base64 data with a transcription prompt.
    // gemini-2.5-flash can understand audio content directly.
    final model = GenerativeModel(
      model: 'gemini-2.5-flash',
      apiKey: AppConfig.geminiApiKey.trim(),
    );

    final audioBase64 = base64Encode(bytes);

    final response = await model.generateContent([
      Content.multi([
        DataPart('audio/mp4', base64Decode(audioBase64)),
        TextPart(
          'Transcribe the following audio exactly as spoken. '
          'The speaker is speaking in Pakistani Urdu (اردو). '
          'Return only the spoken words in Urdu script with no additional commentary, '
          'labels, translations, or punctuation beyond what is naturally spoken.',
        ),
      ]),
    ]);

    final transcript = response.text?.trim() ?? '';
    if (transcript.isEmpty) {
      throw Exception('Gemini STT returned an empty transcript.');
    }
    return transcript;
  }

  Future<String> _streamChatCompletionGemini(String userText, void Function(String chunk)? onTextChunk, {String ragContext = ''}) async {
    String systemPrompt = 'You are a highly capable AI assistant named رہبر (Rehbar) interacting over a speech interface. '
        'You MUST ALWAYS reply in Pakistani Urdu (اردو) using Urdu script. Never reply in English or any other language, even if the user writes in English. '
        'Keep responses very concise, accurate, and conversational in natural Pakistani Urdu.';
    if (ragContext.isNotEmpty) {
      systemPrompt += '\n\nUse the following context from uploaded documents to answer the user\'s question. If the context doesn\'t help, answer from your own knowledge.\n\n--- DOCUMENT CONTEXT ---\n$ragContext\n--- END CONTEXT ---';
    }

    final model = GenerativeModel(
      model: 'gemini-2.5-flash',
      apiKey: AppConfig.geminiApiKey.trim(),
      systemInstruction: Content.system(systemPrompt),
    );

    _chatHistory.add(Content.text(userText));

    final responseStream = model.generateContentStream(_chatHistory);
    
    StringBuffer fullText = StringBuffer();
    
    await for (final chunk in responseStream) {
      if (chunk.text != null) {
        fullText.write(chunk.text!);
        onTextChunk?.call(chunk.text!);
      }
    }
    
    _chatHistory.add(Content.model([TextPart(fullText.toString())]));
    
    return fullText.toString();
  }

  Future<void> _generateSpeechElevenLabs(String text) async {
    if (AppConfig.elevenLabsApiKey.trim().isEmpty) {
      throw Exception("ElevenLabs API Key is missing.");
    }
    
    // Using Adam voice by default
    const voiceId = 'pNInz6obpgDQGcFmaJgB';
    final url = Uri.parse('https://api.elevenlabs.io/v1/text-to-speech/$voiceId');
    
    final response = await http.post(
      url,
      headers: {
        'Accept': 'audio/mpeg',
        'Content-Type': 'application/json',
        'xi-api-key': AppConfig.elevenLabsApiKey.trim(),
      },
      body: jsonEncode({
        'text': text,
        'model_id': 'eleven_multilingual_v2',
        'voice_settings': {
          'stability': 0.5,
          'similarity_boost': 0.75,
        }
      }),
    );

    if (response.statusCode != 200) {
      throw Exception('ElevenLabs TTS failed: ${response.body}');
    }

    final bytes = response.bodyBytes;
    final dir = await getTemporaryDirectory();
    final file = File('${dir.path}/elevenlabs_response.mp3');
    await file.writeAsBytes(bytes);

    final player = AudioPlayer();
    await player.play(DeviceFileSource(file.path));
    
    // Wait for the audio to finish playing
    await player.onPlayerComplete.first;
    await player.dispose();
  }

  // ─────────────────────────────────────────────────────────


  void _setState(PipelineState s, void Function(PipelineState)? cb) {
    _state = s;
    cb?.call(s);
  }

  void dispose() {
    _recorder.dispose();
  }
}
