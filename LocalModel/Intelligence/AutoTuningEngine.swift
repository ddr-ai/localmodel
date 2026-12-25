import Foundation

/// Introspected metadata read directly from any loaded GGUF file header.
struct ModelMetadataSnapshot: Codable, Equatable, Sendable {
    let modelId: String
    let modelName: String
    let architecture: String
    let quantizationDescription: String
    let trainedContextLength: Int32
    let parameterCount: UInt64
    let modelSizeBytes: UInt64
    let hasEmbeddedChatTemplate: Bool
    let embeddedSamplingTemp: Float?
    let embeddedSamplingTopP: Float?
    let embeddedSamplingTopK: Int32?
    let embeddedSamplingMinP: Float?
    let embeddedRepeatPenalty: Float?

    var formattedParameters: String {
        guard parameterCount > 0 else { return "Unknown params" }
        let billions = Double(parameterCount) / 1_000_000_000.0
        if billions >= 1.0 {
            return String(format: "%.2fB params", billions)
        }
        let millions = Double(parameterCount) / 1_000_000.0
        return String(format: "%.0fM params", millions)
    }
}

enum KVCacheQuantMode: String, Codable, Sendable {
    case f16 = "F16"
    case q8_0 = "Q8_0 (2x Context Saver)"
    case q4_0 = "Q4_0 (4x Max Context)"
}

/// Hardware-verified context & maximum token budget for the loaded AI model.
struct MaxTokenAllocation: Codable, Equatable, Sendable {
    let modelTrainedMaxContext: Int32
    let targetContextWindow: Int32
    let fallbackContextLadder: [Int32]
    let batchSize: Int32
    let ubatchSize: Int32
    let kvCacheMode: KVCacheQuantMode
    let flashAttentionEnabled: Bool
    let gpuOffloadLayers: Int32

    /// Calculates the full maximum output token budget remaining in the allocated context window.
    func maxOutputTokens(forPromptTokenCount promptTokens: Int) -> Int {
        let safetyMargin = 24
        let available = Int(targetContextWindow) - promptTokens - safetyMargin
        return max(128, available)
    }
}

/// Complete sampling, DRY, penalty, stop-sequence, and system-prompt configuration chosen for a specific model + task.
struct TunedInferenceConfiguration: Codable, Equatable, Sendable {
    let taskProfile: ResolvedTaskProfile
    let temperature: Float
    let topK: Int32
    let topP: Float
    let minP: Float
    let repeatPenalty: Float
    let penaltyLastN: Int32
    let frequencyPenalty: Float
    let presencePenalty: Float
    let dryMultiplier: Float
    let dryBase: Float
    let dryAllowedLength: Int32
    let dryPenaltyLastN: Int32
    let stopSequences: [String]
    let systemPrompt: String
    let tuningRationale: String
}

/// Chooses optimal anti-repetition, anti-hallucination, production-coding, and max-token settings for any Hugging Face model.
enum AutoTuningEngine {
    /// Computes the highest safe context window (up to the model's `n_ctx_train`) for iPhone 14 Pro Max's 6 GB unified RAM.
    static func computeMaxTokenAllocation(
        metadata: ModelMetadataSnapshot,
        hardware: DeviceHardwareProfile = .current,
        availableMemoryBytes: UInt64 = DeviceHardwareProfile.availableMemoryBytes()
    ) -> MaxTokenAllocation {
        let trainedMax = metadata.trainedContextLength > 0 ? metadata.trainedContextLength : 8192

        // Calculate remaining RAM after model weights + Metal runtime overhead (~420 MB)
        let totalRAM = hardware.totalRAMBytes
        let effectiveCeiling = UInt64(Double(totalRAM) * 0.72)
        let modelFootprint = metadata.modelSizeBytes
        let runtimeOverhead: UInt64 = 420 * 1024 * 1024

        let estimatedHeadroom: UInt64
        if effectiveCeiling > modelFootprint + runtimeOverhead {
            estimatedHeadroom = min(availableMemoryBytes, effectiveCeiling - modelFootprint - runtimeOverhead)
        } else {
            estimatedHeadroom = min(availableMemoryBytes, 384 * 1024 * 1024)
        }

        let headroomMiB = Double(estimatedHeadroom) / (1024.0 * 1024.0)

        // Choose maximum safe KV context window based on model size & available unified memory,
        // using Q8_0 KV quantization + Flash Attention so 8K-32K contexts fit effortlessly on 6 GB RAM!
        let hardwareCap: Int32
        let kvMode: KVCacheQuantMode
        if headroomMiB >= 1500 {
            hardwareCap = 32768
            kvMode = trainedMax >= 16384 ? .q8_0 : .f16
        } else if headroomMiB >= 950 {
            hardwareCap = 16384
            kvMode = .q8_0
        } else if headroomMiB >= 550 {
            hardwareCap = 8192
            kvMode = .q8_0
        } else {
            hardwareCap = 4096
            kvMode = .q4_0
        }

        let targetCtx = max(2048, min(trainedMax, hardwareCap))

        // Build ordered fallback ladder so context initialization NEVER crashes even under sudden iOS memory pressure
        let candidates: [Int32] = [targetCtx, 24576, 16384, 12288, 8192, 6144, 4096, 3072, 2048]
        var ladder: [Int32] = []
        for c in candidates where c <= targetCtx && !ladder.contains(c) {
            ladder.append(c)
        }
        if ladder.isEmpty {
            ladder = [2048]
        }

        let batch: Int32 = targetCtx >= 8192 ? 1024 : 512
        let ubatch: Int32 = 512

        return MaxTokenAllocation(
            modelTrainedMaxContext: trainedMax,
            targetContextWindow: targetCtx,
            fallbackContextLadder: ladder,
            batchSize: batch,
            ubatchSize: ubatch,
            kvCacheMode: kvMode,
            flashAttentionEnabled: true,
            gpuOffloadLayers: 99
        )
    }

    /// Selects family-specific & task-specific sampling parameters, DRY sequence breakers, stop strings, and grounded system prompt.
    static func tuneConfiguration(
        for metadata: ModelMetadataSnapshot,
        taskProfile: ResolvedTaskProfile,
        recalledMemoryBlock: String
    ) -> TunedInferenceConfiguration {
        let arch = metadata.architecture.lowercased()
        let lowerName = metadata.modelName.lowercased()

        let isQwen = arch.contains("qwen") || lowerName.contains("qwen")
        let isGemma = arch.contains("gemma") || lowerName.contains("gemma")
        let isDeepSeekR1 = lowerName.contains("deepseek-r1") || lowerName.contains("r1-distill")
        let isLlama3 = (arch.contains("llama") && (lowerName.contains("llama-3") || lowerName.contains("llama3")))

        // Family-sensitive base repetition penalty:
        // Qwen2.5/Qwen3 and Gemma2 degrade syntax if repeat_penalty > 1.13, whereas Llama/Mistral handle 1.12 cleanly.
        let familyMaxSafeRepeat: Float = (isQwen || isGemma) ? 1.08 : 1.12

        let temp: Float
        let topK: Int32
        let topP: Float
        let minP: Float
        let repeatPenalty: Float
        let penaltyLastN: Int32
        let freqPenalty: Float
        let presPenalty: Float
        let dryMult: Float
        let dryAllowedLen: Int32
        let dryWindow: Int32
        let rationale: String

        switch taskProfile {
        case .productionCoding:
            // Deterministic, anti-hallucination code generation with code-safe DRY (allowed length 4 so valid syntax/imports never break)
            temp = isDeepSeekR1 ? 0.35 : 0.14
            topK = 40
            topP = 0.92
            minP = 0.08
            repeatPenalty = min(familyMaxSafeRepeat, 1.05)
            penaltyLastN = 256
            freqPenalty = 0.02
            presPenalty = 0.02
            dryMult = 0.55
            dryAllowedLen = 4
            dryWindow = 1024
            rationale = "Coding Mode (\(metadata.architecture.uppercased())): Low temp (\(String(format: "%.2f", temp))) + min_p (0.08) prevents hallucinated APIs; code-safe DRY (0.55, len≥4) blocks infinite loops without penalizing valid syntax; full max-token budget enabled."

        case .accurateKnowledge:
            // Grounded factual sampling: min_p=0.10 aggressively cuts off low-confidence hallucination tail; DRY=0.85 eliminates phrase loops
            temp = isDeepSeekR1 ? 0.45 : (metadata.embeddedSamplingTemp.map { min($0, 0.30) } ?? 0.22)
            topK = 35
            topP = 0.90
            minP = 0.10
            repeatPenalty = familyMaxSafeRepeat
            penaltyLastN = 256
            freqPenalty = 0.06
            presPenalty = 0.05
            dryMult = 0.85
            dryAllowedLen = 2
            dryWindow = 1024
            rationale = "Clear & Accurate (\(metadata.architecture.uppercased())): Grounded temp (\(String(format: "%.2f", temp))) + min_p (0.10) eliminates low-probability hallucinations; DRY (0.85) + repeat penalty (\(String(format: "%.2f", repeatPenalty))) prevents repetitive loops."

        case .deepReasoning:
            temp = isDeepSeekR1 ? 0.50 : 0.26
            topK = 40
            topP = 0.92
            minP = 0.08
            repeatPenalty = min(familyMaxSafeRepeat, 1.08)
            penaltyLastN = 256
            freqPenalty = 0.04
            presPenalty = 0.04
            dryMult = 0.80
            dryAllowedLen = 3
            dryWindow = 1024
            rationale = "Verified Reasoning (\(metadata.architecture.uppercased())): Balanced temp (\(String(format: "%.2f", temp))) + min_p (0.08) + DRY (0.80) supports multi-step verification without repetitive reasoning loops."
        }

        var stops: [String] = [
            "<|im_end|>",
            "<|eot_id|>",
            "<end_of_turn>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<|endoftext|>",
            "</s>",
            "<|user|>",
            "<|start_header_id|>user<|end_header_id|>"
        ]
        if isLlama3 {
            stops.append("<|eom_id|>")
        }

        let systemPrompt = buildSystemPrompt(
            taskProfile: taskProfile,
            recalledMemoryBlock: recalledMemoryBlock
        )

        return TunedInferenceConfiguration(
            taskProfile: taskProfile,
            temperature: temp,
            topK: topK,
            topP: topP,
            minP: minP,
            repeatPenalty: repeatPenalty,
            penaltyLastN: penaltyLastN,
            frequencyPenalty: freqPenalty,
            presencePenalty: presPenalty,
            dryMultiplier: dryMult,
            dryBase: 1.75,
            dryAllowedLength: dryAllowedLen,
            dryPenaltyLastN: dryWindow,
            stopSequences: stops,
            systemPrompt: systemPrompt,
            tuningRationale: rationale
        )
    }

    private static func buildSystemPrompt(
        taskProfile: ResolvedTaskProfile,
        recalledMemoryBlock: String
    ) -> String {
        var sections: [String] = []

        switch taskProfile {
        case .productionCoding:
            sections.append("""
            You are a principal software engineer producing complete, production-ready code.
            Follow these mandatory engineering rules:
            1. DELIVER COMPLETE CODE: Output the entire working implementation for the requested task. Never write placeholders, stubs, or omissions such as `// TODO`, `// ... rest of implementation`, `# add logic here`, or `...`.
            2. PRODUCTION QUALITY: Include all required imports, clean modular structure, explicit types, input validation, edge-case handling, and proper error handling.
            3. NO HALLUCINATED APIS: Only use real, standard, documented libraries and APIs for the target language/platform. Never invent nonexistent methods or packages.
            4. NO REPETITION: Keep explanations concise and clear before or after the code block without repeating paragraphs or restating code line-by-line.
            """)

        case .accurateKnowledge:
            sections.append("""
            You are a precise, reliable, and clear AI assistant.
            Follow these mandatory accuracy and clarity rules:
            1. ZERO HALLUCINATION: Base every statement strictly on verified facts, user-provided context, and saved memory. If a specific fact, version, or detail is uncertain or unknown, explicitly say so instead of guessing or fabricating information.
            2. CLEAR & DIRECT: Answer directly in well-structured, easy-to-read prose or bullet points. Define terms accurately and avoid vague filler.
            3. ZERO REPETITION: Never repeat sentences, points, or concluding summaries. Once an answer is complete and accurate, stop cleanly.
            """)

        case .deepReasoning:
            sections.append("""
            You are a rigorous analytical assistant.
            1. Verify each logical or mathematical step carefully before stating conclusions.
            2. Do not fabricate assumptions, theorems, or facts; state any uncertainty explicitly.
            3. Avoid circular reasoning or repeating earlier steps, and present a clear, complete final answer.
            """)
        }

        let trimmedMemory = recalledMemoryBlock.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedMemory.isEmpty {
            sections.append("""
            SAVED USER MEMORY & CONTEXT (Refer to these saved facts naturally when relevant to the user's request):
            \(trimmedMemory)
            """)
        }

        return sections.joined(separator: "\n\n")
    }
}
