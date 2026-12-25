import Foundation
import LlamaSwift

enum LlamaEngineError: LocalizedError {
    case fileMissing(String)
    case modelLoadFailed(String)
    case contextAllocationFailed(String)
    case modelNotLoaded
    case tokenizationFailed
    case decodeFailed(Int32)

    var errorDescription: String? {
        switch self {
        case .fileMissing(let path):
            return "Model file not found at \(path)."
        case .modelLoadFailed(let name):
            return "Could not load '\(name)' into unified memory. Close background apps or choose a smaller quantization (such as Q4_K_M or IQ4_XS)."
        case .contextAllocationFailed(let name):
            return "Could not allocate Metal KV cache for '\(name)'. Close background apps to free RAM."
        case .modelNotLoaded:
            return "Load an AI model first from the Models or Hugging Face tab."
        case .tokenizationFailed:
            return "Failed to tokenize input prompt for the loaded model."
        case .decodeFailed(let code):
            return "Metal inference decode step returned status \(code)."
        }
    }
}

struct GenerationProgressUpdate: Sendable {
    let textSoFar: String
    let tokensGenerated: Int
    let promptTokenCount: Int
    let maxOutputTokensBudget: Int
    let tokensPerSecond: Double
    let isFinished: Bool
    let hitTokenCeiling: Bool
    let stopReason: String?
}

/// Thread-safe Metal-accelerated `llama.cpp` inference engine supporting any GGUF model from Hugging Face.
actor LlamaInferenceEngine {
    static let shared = LlamaInferenceEngine()

    private var backendInitialized = false
    private var model: OpaquePointer?
    private var context: OpaquePointer?
    private var vocab: OpaquePointer?

    private(set) var loadedModel: InstalledModel?
    private(set) var loadedMetadata: ModelMetadataSnapshot?
    private(set) var activeAllocation: MaxTokenAllocation?
    private var isCancelled = false

    private init() {}

    func cancelGeneration() {
        isCancelled = true
    }

    func unloadModel() {
        if let ctx = context {
            llama_free(ctx)
            context = nil
        }
        if let mdl = model {
            llama_model_free(mdl)
            model = nil
        }
        vocab = nil
        loadedModel = nil
        loadedMetadata = nil
        activeAllocation = nil
    }

    /// Loads any GGUF model onto A16 Bionic Metal GPU, inspects GGUF headers, and allocates the maximum safe context window.
    func loadModel(_ installed: InstalledModel) throws -> (ModelMetadataSnapshot, MaxTokenAllocation) {
        let path = installed.localURL.path
        guard FileManager.default.fileExists(atPath: path) else {
            throw LlamaEngineError.fileMissing(installed.fileName)
        }

        if loadedModel?.id == installed.id,
           let meta = loadedMetadata,
           let alloc = activeAllocation,
           model != nil,
           context != nil {
            return (meta, alloc)
        }

        unloadModel()

        if !backendInitialized {
            llama_backend_init()
            backendInitialized = true
        }

        let hardware = DeviceHardwareProfile.current

        // Try full Metal GPU offload first, then step down gracefully if unified memory is constrained
        let gpuLayerCandidates: [Int32]
        #if targetEnvironment(simulator)
        gpuLayerCandidates = [0]
        #else
        gpuLayerCandidates = [99, 28, 16, 0]
        #endif

        var loadedMdl: OpaquePointer?
        var chosenGPULayers: Int32 = 99
        for layers in gpuLayerCandidates {
            var mparams = llama_model_default_params()
            mparams.n_gpu_layers = layers
            if let candidate = llama_model_load_from_file(path, mparams) {
                loadedMdl = candidate
                chosenGPULayers = layers
                break
            }
        }

        guard let mdl = loadedMdl, let vcb = llama_model_get_vocab(mdl) else {
            throw LlamaEngineError.modelLoadFailed(installed.displayTitle)
        }

        let metadata = Self.inspectMetadata(model: mdl, installed: installed)
        var allocation = AutoTuningEngine.computeMaxTokenAllocation(
            metadata: metadata,
            hardware: hardware
        )

        // Attempt allocating the largest safe context window from the model's trained context ladder
        var createdCtx: OpaquePointer?
        var actualCtxSize: Int32 = allocation.targetContextWindow
        var actualKVMode: KVCacheQuantMode = allocation.kvCacheMode

        outerLoop: for candidateCtx in allocation.fallbackContextLadder {
            // Attempt 1: Quantized KV cache + Flash Attention for maximum token capacity
            if allocation.kvCacheMode != .f16 {
                var cparams = llama_context_default_params()
                cparams.n_ctx = UInt32(candidateCtx)
                cparams.n_batch = UInt32(min(candidateCtx, allocation.batchSize))
                cparams.n_ubatch = UInt32(min(candidateCtx, allocation.ubatchSize))
                cparams.n_threads = hardware.recommendedGenerationThreads
                cparams.n_threads_batch = hardware.recommendedBatchThreads
                cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED
                let kvType: ggml_type = (allocation.kvCacheMode == .q4_0) ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0
                cparams.type_k = kvType
                cparams.type_v = kvType

                if let ctx = llama_init_from_model(mdl, cparams) {
                    createdCtx = ctx
                    actualCtxSize = Int32(llama_n_ctx(ctx))
                    actualKVMode = allocation.kvCacheMode
                    break outerLoop
                }
            }

            // Attempt 2: Universal F16 KV cache + Auto Flash Attention (works on 100% of GGUF architectures)
            var fallbackParams = llama_context_default_params()
            fallbackParams.n_ctx = UInt32(candidateCtx)
            fallbackParams.n_batch = UInt32(min(candidateCtx, allocation.batchSize))
            fallbackParams.n_ubatch = UInt32(min(candidateCtx, allocation.ubatchSize))
            fallbackParams.n_threads = hardware.recommendedGenerationThreads
            fallbackParams.n_threads_batch = hardware.recommendedBatchThreads
            fallbackParams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO

            if let ctx = llama_init_from_model(mdl, fallbackParams) {
                createdCtx = ctx
                actualCtxSize = Int32(llama_n_ctx(ctx))
                actualKVMode = .f16
                break outerLoop
            }
        }

        guard let finalCtx = createdCtx else {
            llama_model_free(mdl)
            throw LlamaEngineError.contextAllocationFailed(installed.displayTitle)
        }

        allocation = MaxTokenAllocation(
            modelTrainedMaxContext: metadata.trainedContextLength,
            targetContextWindow: actualCtxSize,
            fallbackContextLadder: allocation.fallbackContextLadder,
            batchSize: Int32(llama_n_batch(finalCtx)),
            ubatchSize: Int32(llama_n_ubatch(finalCtx)),
            kvCacheMode: actualKVMode,
            flashAttentionEnabled: true,
            gpuOffloadLayers: chosenGPULayers
        )

        self.model = mdl
        self.vocab = vcb
        self.context = finalCtx
        self.loadedModel = installed
        self.loadedMetadata = metadata
        self.activeAllocation = allocation

        return (metadata, allocation)
    }

    /// Streams response tokens using the model's exact chat template, DRY + min_p + penalty sampler stack, and full max-token budget.
    func generateResponse(
        messages: [(role: String, content: String)],
        assistantPrefill: String = "",
        config: TunedInferenceConfiguration,
        onUpdate: @Sendable (GenerationProgressUpdate) async -> Void
    ) async throws {
        guard let mdl = model,
              let ctx = context,
              let vcb = vocab,
              let allocation = activeAllocation,
              let metadata = loadedMetadata else {
            throw LlamaEngineError.modelNotLoaded
        }

        isCancelled = false

        // Clear KV memory cleanly before evaluating the formatted multi-turn prompt
        if let memory = llama_get_memory(ctx) {
            llama_memory_clear(memory, false)
        }

        // Format prompt using model's native GGUF chat template (or architecture-matched fallback)
        var formattedPrompt = Self.applyChatTemplate(
            model: mdl,
            architecture: metadata.architecture,
            modelName: metadata.modelName,
            messages: messages
        )
        if !assistantPrefill.isEmpty {
            formattedPrompt += assistantPrefill
        }

        // Tokenize prompt; respect BOS token behavior so we never double-insert BOS
        var promptTokens = Self.tokenize(vocab: vcb, text: formattedPrompt)
        guard !promptTokens.isEmpty else {
            throw LlamaEngineError.tokenizationFailed
        }

        let contextLimit = Int(llama_n_ctx(ctx))
        // Reserve at least 512 tokens for output even on huge prompts by trimming middle prompt tokens if needed
        let maxAllowedPromptTokens = max(256, contextLimit - 512)
        if promptTokens.count > maxAllowedPromptTokens {
            let headKeep = min(192, maxAllowedPromptTokens / 4)
            let tailKeep = maxAllowedPromptTokens - headKeep
            promptTokens = Array(promptTokens.prefix(headKeep)) + Array(promptTokens.suffix(tailKeep))
        }

        let maxOutputBudget = allocation.maxOutputTokens(forPromptTokenCount: promptTokens.count)

        guard let batch = llama_batch_ext_init(ctx) else {
            throw LlamaEngineError.decodeFailed(-1)
        }
        defer { llama_batch_ext_free(batch) }

        // Build anti-repetition & anti-hallucination sampler chain
        let sampler = Self.buildSamplerChain(vocab: vcb, config: config)
        defer { llama_sampler_free(sampler) }

        // Prime sampler history with recent prompt tokens so DRY & repeat penalties prevent echoing user input
        for tok in promptTokens.suffix(256) {
            llama_sampler_accept(sampler, tok)
        }

        // Evaluate prompt in safe chunks of `n_batch`
        let batchCapacity = max(64, Int(llama_n_batch(ctx)))
        var offset = 0
        while offset < promptTokens.count {
            if isCancelled { return }
            let end = min(promptTokens.count, offset + batchCapacity)
            llama_batch_ext_clear(batch)

            for i in offset..<end {
                let idx = llama_batch_ext_add_token(batch, 0, promptTokens[i])
                if idx < 0 {
                    throw LlamaEngineError.decodeFailed(idx)
                }
                var pos = Int32(i)
                _ = llama_batch_ext_set_pos(batch, idx, &pos)
                let isVeryLastPromptToken = (i == promptTokens.count - 1)
                _ = llama_batch_ext_set_output_logits(batch, idx, isVeryLastPromptToken)
            }

            let status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)
            if status != 0 {
                throw LlamaEngineError.decodeFailed(status)
            }
            offset = end
        }

        // Generation loop up to the model's full remaining max token capacity
        var currentPos = Int32(promptTokens.count)
        var generatedCount = 0
        var accumulatedText = assistantPrefill
        var pendingUTF8Bytes: [UInt8] = []
        let startTime = CFAbsoluteTimeGetCurrent()
        var lastUIUpdateTime = startTime
        var hitCeiling = false
        var stopReason: String?

        while generatedCount < maxOutputBudget {
            if isCancelled {
                stopReason = "Stopped by user"
                break
            }

            let nextToken = llama_sampler_sample(sampler, ctx, -1)

            if llama_vocab_is_eog(vcb, nextToken) {
                stopReason = "Model completed response (EOG)"
                break
            }

            let pieceBytes = Self.tokenToBytes(vocab: vcb, token: nextToken)
            pendingUTF8Bytes.append(contentsOf: pieceBytes)

            if let validPiece = Self.drainValidUTF8Prefix(&pendingUTF8Bytes), !validPiece.isEmpty {
                accumulatedText += validPiece

                // Run streaming anti-repetition & stop-sequence guard
                let verdict = RepetitionGuard.evaluate(
                    currentText: accumulatedText,
                    stopSequences: config.stopSequences
                )
                if case .stopAndTrim(let cleaned, let reason) = verdict {
                    accumulatedText = cleaned
                    stopReason = reason
                    break
                }
            }

            generatedCount += 1

            let now = CFAbsoluteTimeGetCurrent()
            if now - lastUIUpdateTime >= 0.045 {
                let elapsed = max(0.001, now - startTime)
                let tps = Double(generatedCount) / elapsed
                lastUIUpdateTime = now
                await onUpdate(
                    GenerationProgressUpdate(
                        textSoFar: accumulatedText,
                        tokensGenerated: generatedCount,
                        promptTokenCount: promptTokens.count,
                        maxOutputTokensBudget: maxOutputBudget,
                        tokensPerSecond: tps,
                        isFinished: false,
                        hitTokenCeiling: false,
                        stopReason: nil
                    )
                )
            }

            if Int(currentPos) + 1 >= contextLimit {
                hitCeiling = true
                stopReason = "Reached model context window (\(contextLimit) tokens)"
                break
            }

            // Decode sampled token
            llama_batch_ext_clear(batch)
            let bIdx = llama_batch_ext_add_token(batch, 0, nextToken)
            if bIdx < 0 {
                throw LlamaEngineError.decodeFailed(bIdx)
            }
            var pos = currentPos
            _ = llama_batch_ext_set_pos(batch, bIdx, &pos)
            _ = llama_batch_ext_set_output_logits(batch, bIdx, true)
            currentPos += 1

            let decodeStatus = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)
            if decodeStatus != 0 {
                throw LlamaEngineError.decodeFailed(decodeStatus)
            }
        }

        if generatedCount >= maxOutputBudget {
            hitCeiling = true
            stopReason = "Reached maximum token capacity (\(maxOutputBudget) output tokens)"
        }

        if !pendingUTF8Bytes.isEmpty {
            accumulatedText += String(decoding: pendingUTF8Bytes, as: UTF8.self)
            pendingUTF8Bytes.removeAll()
        }

        let totalElapsed = max(0.001, CFAbsoluteTimeGetCurrent() - startTime)
        let finalTPS = Double(max(1, generatedCount)) / totalElapsed

        await onUpdate(
            GenerationProgressUpdate(
                textSoFar: accumulatedText,
                tokensGenerated: generatedCount,
                promptTokenCount: promptTokens.count,
                maxOutputTokensBudget: maxOutputBudget,
                tokensPerSecond: finalTPS,
                isFinished: true,
                hitTokenCeiling: hitCeiling,
                stopReason: stopReason
            )
        )
    }

    // MARK: - Helpers

    private static func buildSamplerChain(
        vocab: OpaquePointer,
        config: TunedInferenceConfiguration
    ) -> UnsafeMutablePointer<llama_sampler> {
        let chainParams = llama_sampler_chain_default_params()
        let chain = llama_sampler_chain_init(chainParams)!
        let nVocab = llama_vocab_n_tokens(vocab)

        // 1. Repetition, frequency, and presence penalties across recent window
        if config.penaltyLastN > 0 && (config.repeatPenalty > 1.0 || config.frequencyPenalty > 0.0 || config.presencePenalty > 0.0) {
            if let pen = llama_sampler_init_penalties(
                nVocab,
                config.penaltyLastN,
                config.repeatPenalty,
                config.frequencyPenalty,
                config.presencePenalty
            ) {
                llama_sampler_chain_add(chain, pen)
            }
        }

        // 2. DRY (Don't Repeat Yourself) n-gram sequence repetition breaker
        if config.dryMultiplier > 0.0 {
            let breakers = ["\n", ":", "\"", "*"]
            var cPtrs: [UnsafePointer<CChar>?] = breakers.map { str in
                guard let dup = strdup(str) else { return nil }
                return UnsafePointer(dup)
            }
            defer {
                for ptr in cPtrs {
                    if let ptr {
                        free(UnsafeMutableRawPointer(mutating: ptr))
                    }
                }
            }
            cPtrs.withUnsafeMutableBufferPointer { buf in
                if let dry = llama_sampler_init_dry(
                    vocab,
                    config.dryMultiplier,
                    config.dryBase,
                    config.dryAllowedLength,
                    config.dryPenaltyLastN,
                    buf.baseAddress,
                    buf.count
                ) {
                    llama_sampler_chain_add(chain, dry)
                }
            }
        }

        // 3. Top-K, Top-P, and Min-P (hallucination tail truncation)
        if config.topK > 0 {
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(config.topK))
        }
        if config.topP < 1.0 {
            llama_sampler_chain_add(chain, llama_sampler_init_top_p(config.topP, 1))
        }
        if config.minP > 0.0 {
            llama_sampler_chain_add(chain, llama_sampler_init_min_p(config.minP, 1))
        }

        // 4. Temperature + Categorical Distribution Sampler
        if config.temperature <= 0.01 {
            llama_sampler_chain_add(chain, llama_sampler_init_greedy())
        } else {
            llama_sampler_chain_add(chain, llama_sampler_init_temp(config.temperature))
            let seed = UInt32.random(in: 1..<(UInt32.max - 1))
            llama_sampler_chain_add(chain, llama_sampler_init_dist(seed))
        }

        return chain
    }

    private static func inspectMetadata(model: OpaquePointer, installed: InstalledModel) -> ModelMetadataSnapshot {
        let arch = readMetaString(model: model, key: "general.architecture") ?? "llama"
        let gName = readMetaString(model: model, key: "general.name") ?? installed.displayTitle
        let desc = readModelDesc(model: model)
        let trainedCtx = llama_model_n_ctx_train(model)
        let params = llama_model_n_params(model)
        let sizeBytes = max(llama_model_size(model), UInt64(max(0, installed.sizeBytes)))
        let hasTmpl = (llama_model_chat_template(model, nil) != nil)

        let embTemp = readSamplingFloat(model: model, key: LLAMA_MODEL_META_KEY_SAMPLING_TEMP)
        let embTopP = readSamplingFloat(model: model, key: LLAMA_MODEL_META_KEY_SAMPLING_TOP_P)
        let embMinP = readSamplingFloat(model: model, key: LLAMA_MODEL_META_KEY_SAMPLING_MIN_P)
        let embRepeat = readSamplingFloat(model: model, key: LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT)
        let embTopK = readSamplingInt(model: model, key: LLAMA_MODEL_META_KEY_SAMPLING_TOP_K)

        return ModelMetadataSnapshot(
            modelId: installed.id,
            modelName: gName,
            architecture: arch,
            quantizationDescription: desc.isEmpty ? installed.quantization : desc,
            trainedContextLength: trainedCtx > 0 ? trainedCtx : 8192,
            parameterCount: params,
            modelSizeBytes: sizeBytes,
            hasEmbeddedChatTemplate: hasTmpl,
            embeddedSamplingTemp: embTemp,
            embeddedSamplingTopP: embTopP,
            embeddedSamplingTopK: embTopK,
            embeddedSamplingMinP: embMinP,
            embeddedRepeatPenalty: embRepeat
        )
    }

    private static func readMetaString(model: OpaquePointer, key: String) -> String? {
        var buf = [CChar](repeating: 0, count: 512)
        let len = llama_model_meta_val_str(model, key, &buf, buf.count)
        guard len > 0 else { return nil }
        let bytes = buf.prefix(Int(len)).map { UInt8(bitPattern: $0) }
        return String(decoding: bytes, as: UTF8.self)
    }

    private static func readModelDesc(model: OpaquePointer) -> String {
        var buf = [CChar](repeating: 0, count: 256)
        let len = llama_model_desc(model, &buf, buf.count)
        guard len > 0 else { return "" }
        let bytes = buf.prefix(Int(len)).map { UInt8(bitPattern: $0) }
        return String(decoding: bytes, as: UTF8.self)
    }

    private static func readSamplingFloat(model: OpaquePointer, key: llama_model_meta_key) -> Float? {
        guard let keyPtr = llama_model_meta_key_str(key) else { return nil }
        let keyStr = String(cString: keyPtr)
        guard let valStr = readMetaString(model: model, key: keyStr) else { return nil }
        return Float(valStr)
    }

    private static func readSamplingInt(model: OpaquePointer, key: llama_model_meta_key) -> Int32? {
        guard let keyPtr = llama_model_meta_key_str(key) else { return nil }
        let keyStr = String(cString: keyPtr)
        guard let valStr = readMetaString(model: model, key: keyStr) else { return nil }
        return Int32(valStr)
    }

    private static func applyChatTemplate(
        model: OpaquePointer,
        architecture: String,
        modelName: String,
        messages: [(role: String, content: String)]
    ) -> String {
        if let tmplPtr = llama_model_chat_template(model, nil) {
            var allocatedPtrs: [UnsafeMutablePointer<CChar>] = []
            defer {
                for p in allocatedPtrs { free(p) }
            }

            var cMessages: [llama_chat_message] = []
            for msg in messages {
                if let rPtr = strdup(msg.role), let cPtr = strdup(msg.content) {
                    allocatedPtrs.append(rPtr)
                    allocatedPtrs.append(cPtr)
                    cMessages.append(llama_chat_message(role: UnsafePointer(rPtr), content: UnsafePointer(cPtr)))
                }
            }

            let estimatedChars = max(1024, messages.reduce(0) { $0 + $1.content.utf8.count + 64 } * 2)
            var outBuf = [CChar](repeating: 0, count: estimatedChars)

            let written = cMessages.withUnsafeBufferPointer { msgBuf -> Int32 in
                llama_chat_apply_template(
                    tmplPtr,
                    msgBuf.baseAddress,
                    msgBuf.count,
                    true,
                    &outBuf,
                    Int32(outBuf.count)
                )
            }

            if written > Int32(outBuf.count) {
                outBuf = [CChar](repeating: 0, count: Int(written) + 64)
                let retryWritten = cMessages.withUnsafeBufferPointer { msgBuf -> Int32 in
                    llama_chat_apply_template(
                        tmplPtr,
                        msgBuf.baseAddress,
                        msgBuf.count,
                        true,
                        &outBuf,
                        Int32(outBuf.count)
                    )
                }
                if retryWritten > 0 {
                    let bytes = outBuf.prefix(Int(retryWritten)).map { UInt8(bitPattern: $0) }
                    return String(decoding: bytes, as: UTF8.self)
                }
            } else if written > 0 {
                let bytes = outBuf.prefix(Int(written)).map { UInt8(bitPattern: $0) }
                return String(decoding: bytes, as: UTF8.self)
            }
        }

        // Architecture-aware fallback if GGUF lacks a recognized built-in template
        let lowerArch = architecture.lowercased()
        let lowerName = modelName.lowercased()
        if lowerArch.contains("gemma") || lowerName.contains("gemma") {
            var out = ""
            var sysPrefix = ""
            for msg in messages {
                if msg.role == "system" {
                    sysPrefix = msg.content + "\n\n"
                } else if msg.role == "user" {
                    out += "<start_of_turn>user\n\(sysPrefix)\(msg.content)<end_of_turn>\n"
                    sysPrefix = ""
                } else {
                    out += "<start_of_turn>model\n\(msg.content)<end_of_turn>\n"
                }
            }
            out += "<start_of_turn>model\n"
            return out
        } else if lowerName.contains("llama-3") || lowerName.contains("llama3") {
            var out = "<|begin_of_text|>"
            for msg in messages {
                out += "<|start_header_id|>\(msg.role)<|end_header_id|>\n\n\(msg.content)<|eot_id|>"
            }
            out += "<|start_header_id|>assistant<|end_header_id|>\n\n"
            return out
        } else {
            // Standard ChatML (Qwen, Yi, SmolLM, OpenHermes, DeepSeek-ChatML, etc.)
            var out = ""
            for msg in messages {
                out += "<|im_start|>\(msg.role)\n\(msg.content)<|im_end|>\n"
            }
            out += "<|im_start|>assistant\n"
            return out
        }
    }

    private static func tokenize(vocab: OpaquePointer, text: String) -> [llama_token] {
        let utf8Count = Int32(text.utf8.count)
        guard utf8Count > 0 else { return [] }

        // Avoid duplicate BOS if template already prepended the BOS text string
        var addSpecial = llama_vocab_get_add_bos(vocab)
        let bosId = llama_vocab_bos(vocab)
        if bosId >= 0, let bosTextPtr = llama_vocab_get_text(vocab, bosId) {
            let bosStr = String(cString: bosTextPtr)
            if !bosStr.isEmpty && text.hasPrefix(bosStr) {
                addSpecial = false
            }
        }

        var buffer = [llama_token](repeating: 0, count: Int(utf8Count) + 8)
        var count = llama_tokenize(
            vocab,
            text,
            utf8Count,
            &buffer,
            Int32(buffer.count),
            addSpecial,
            true
        )
        if count < 0 && count != Int32.min {
            buffer = [llama_token](repeating: 0, count: Int(-count) + 4)
            count = llama_tokenize(
                vocab,
                text,
                utf8Count,
                &buffer,
                Int32(buffer.count),
                addSpecial,
                true
            )
        }
        guard count > 0 else { return [] }
        return Array(buffer.prefix(Int(count)))
    }

    private static func tokenToBytes(vocab: OpaquePointer, token: llama_token) -> [UInt8] {
        var buf = [CChar](repeating: 0, count: 32)
        var len = llama_token_to_piece(vocab, token, &buf, Int32(buf.count), 0, false)
        if len < 0 {
            buf = [CChar](repeating: 0, count: Int(-len) + 4)
            len = llama_token_to_piece(vocab, token, &buf, Int32(buf.count), 0, false)
        }
        guard len > 0 else { return [] }
        return buf.prefix(Int(len)).map { UInt8(bitPattern: $0) }
    }

    /// Drains complete valid UTF-8 code points while holding back trailing incomplete multi-byte sequences.
    private static func drainValidUTF8Prefix(_ bytes: inout [UInt8]) -> String? {
        guard !bytes.isEmpty else { return nil }
        if let full = String(bytes: bytes, encoding: .utf8) {
            bytes.removeAll()
            return full
        }
        // Check holding back 1..3 trailing bytes for split multi-byte UTF-8 characters (emojis, symbols, CJK)
        for holdBack in 1...min(3, bytes.count) {
            let prefixCount = bytes.count - holdBack
            guard prefixCount > 0 else { break }
            let slice = Array(bytes.prefix(prefixCount))
            if let valid = String(bytes: slice, encoding: .utf8) {
                bytes.removeFirst(prefixCount)
                return valid
            }
        }
        return nil
    }
}
