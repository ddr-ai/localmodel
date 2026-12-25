import Foundation
import SwiftUI

/// Central `@MainActor` coordinator binding UI, Model loading, Task classification, Auto-Tuning, Max-Token budget, and Memory Vault.
@MainActor
final class ChatViewModel: ObservableObject {
    static let shared = ChatViewModel()

    @Published var inputText: String = ""
    @Published private(set) var isLoadingModel: Bool = false
    @Published private(set) var isGenerating: Bool = false
    @Published private(set) var activeModel: InstalledModel?
    @Published private(set) var activeMetadata: ModelMetadataSnapshot?
    @Published private(set) var activeAllocation: MaxTokenAllocation?
    @Published private(set) var lastAppliedTuning: TunedInferenceConfiguration?
    @Published private(set) var liveStatusLine: String = "Select or download a Hugging Face model to begin"
    @Published var errorBannerMessage: String?

    /// Automatically continue truncated code blocks up to 2 seamless continuation passes when coding tasks hit an unclosed fence.
    @Published var autoContinueCodingEnabled: Bool = true {
        didSet { UserDefaults.standard.set(autoContinueCodingEnabled, forKey: "auto_continue_coding") }
    }

    private let engine = LlamaInferenceEngine.shared
    private let conversations = ConversationStore.shared
    private let memoryVault = MemoryVault.shared
    private let downloads = ModelDownloadManager.shared

    private init() {
        if UserDefaults.standard.object(forKey: "auto_continue_coding") != nil {
            self.autoContinueCodingEnabled = UserDefaults.standard.bool(forKey: "auto_continue_coding")
        }
    }

    func loadSelectedModel(_ model: InstalledModel) async {
        guard !isLoadingModel else { return }
        isLoadingModel = true
        errorBannerMessage = nil
        liveStatusLine = "Loading \(model.displayTitle) onto A16 Metal GPU…"

        do {
            let (meta, alloc) = try await engine.loadModel(model)
            self.activeModel = model
            self.activeMetadata = meta
            self.activeAllocation = alloc
            UserDefaults.standard.set(model.id, forKey: "last_loaded_model_id")
            self.liveStatusLine = "\(meta.architecture.uppercased()) • \(alloc.targetContextWindow) Max Ctx (\(alloc.kvCacheMode.rawValue))"
        } catch {
            self.errorBannerMessage = error.localizedDescription
            self.liveStatusLine = "Model load failed"
        }

        isLoadingModel = false
    }

    func autoLoadMostRecentModelIfNeeded() async {
        guard activeModel == nil, !isLoadingModel else { return }
        let savedId = UserDefaults.standard.string(forKey: "last_loaded_model_id")
        if let candidate = downloads.installedModel(for: savedId) {
            await loadSelectedModel(candidate)
        }
    }

    func stopGeneration() {
        Task {
            await engine.cancelGeneration()
        }
    }

    func sendPrompt() async {
        let prompt = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty, !isGenerating else { return }

        if activeModel == nil {
            if let firstInstalled = downloads.installedModels.first {
                await loadSelectedModel(firstInstalled)
            }
            if activeModel == nil {
                errorBannerMessage = "No AI model loaded yet. Open the Hugging Face tab to download a GGUF model first."
                return
            }
        }

        guard let thread = conversations.activeThread,
              let metadata = activeMetadata,
              let allocation = activeAllocation else { return }

        inputText = ""
        errorBannerMessage = nil

        // 1. Extract & save any durable facts/preferences into persistent MemoryVault
        memoryVault.extractAndStoreMemories(fromUserMessage: prompt)

        // 2. Classify task (Production Coding vs Clear & Accurate vs Verified Reasoning)
        let recentStrings = thread.messages.suffix(4).map(\.content)
        let resolvedProfile = TaskClassifier.classify(
            prompt: prompt,
            recentHistory: recentStrings,
            modeOverride: thread.preferredTaskMode
        )

        // 3. Retrieve relevant saved memories across all sessions
        let memoryBudgetChars = max(1200, min(3200, Int(allocation.targetContextWindow) / 3))
        let retrievedMemory = memoryVault.retrieveRelevantMemories(
            forPrompt: prompt,
            recentContext: recentStrings.joined(separator: "\n"),
            maxCharacters: memoryBudgetChars
        )

        // 4. Auto-tune model parameters for anti-repetition, anti-hallucination, production code & max tokens
        let tunedConfig = AutoTuningEngine.tuneConfiguration(
            for: metadata,
            taskProfile: resolvedProfile,
            recalledMemoryBlock: retrievedMemory.formattedBlock
        )
        self.lastAppliedTuning = tunedConfig

        // 5. Append user message + placeholder assistant message
        let userMessage = ChatMessage(role: .user, content: prompt, taskProfile: resolvedProfile)
        conversations.appendMessage(userMessage, to: thread.id)

        let assistantMessage = ChatMessage(
            role: .assistant,
            content: "",
            taskProfile: resolvedProfile,
            modelName: activeModel?.displayTitle ?? metadata.modelName,
            contextWindowUsed: allocation.targetContextWindow,
            referencedMemoryTitles: retrievedMemory.referencedEntries.map(\.title),
            tuningSummary: tunedConfig.tuningRationale
        )
        conversations.appendMessage(assistantMessage, to: thread.id)

        await runGenerationLoop(
            threadId: thread.id,
            assistantMessageId: assistantMessage.id,
            tunedConfig: tunedConfig,
            allocation: allocation,
            continuationDepth: 0
        )
    }

    /// Continues an incomplete or context-ceiling-limited response seamlessly from where it stopped.
    func continueAssistantMessage(_ message: ChatMessage) async {
        guard !isGenerating,
              let thread = conversations.activeThread,
              let metadata = activeMetadata,
              let allocation = activeAllocation else { return }

        let profile = message.taskProfile ?? .productionCoding
        let memoryPkg = memoryVault.retrieveRelevantMemories(forPrompt: message.content)
        let tunedConfig = AutoTuningEngine.tuneConfiguration(
            for: metadata,
            taskProfile: profile,
            recalledMemoryBlock: memoryPkg.formattedBlock
        )
        self.lastAppliedTuning = tunedConfig

        await runGenerationLoop(
            threadId: thread.id,
            assistantMessageId: message.id,
            tunedConfig: tunedConfig,
            allocation: allocation,
            existingAssistantText: message.content,
            continuationDepth: 1
        )
    }

    private func runGenerationLoop(
        threadId: UUID,
        assistantMessageId: UUID,
        tunedConfig: TunedInferenceConfiguration,
        allocation: MaxTokenAllocation,
        existingAssistantText: String = "",
        continuationDepth: Int
    ) async {
        isGenerating = true
        liveStatusLine = "\(tunedConfig.taskProfile.rawValue) • Generating…"

        // Allocate ~55% of total context chars for history so at least ~45% of max context remains free for complete code/output
        let maxHistoryChars = max(2400, Int(allocation.targetContextWindow) * 2)
        let (rollingSummary, recentTurns) = conversations.buildContextMessages(
            for: threadId,
            excludingMessageId: assistantMessageId,
            maxHistoryCharacters: maxHistoryChars
        )

        var systemContent = tunedConfig.systemPrompt
        if !rollingSummary.isEmpty {
            systemContent += "\n\nEARLIER CONVERSATION SUMMARY:\n\(rollingSummary)"
        }

        var promptMessages: [(role: String, content: String)] = [
            (role: "system", content: systemContent)
        ]
        promptMessages.append(contentsOf: recentTurns)

        // When continuing a very long coding output, pass the tail of what was generated so far cleanly
        var prefillForEngine = ""
        let prefixPreservedOutsideWindow: String
        if !existingAssistantText.isEmpty {
            if existingAssistantText.count > 4000 {
                let tail = String(existingAssistantText.suffix(2400))
                prefixPreservedOutsideWindow = String(existingAssistantText.dropLast(2400))
                prefillForEngine = tail
            } else {
                prefixPreservedOutsideWindow = ""
                prefillForEngine = existingAssistantText
            }
        } else {
            prefixPreservedOutsideWindow = ""
        }

        var finalHitCeiling = false
        var finalText = existingAssistantText

        do {
            try await engine.generateResponse(
                messages: promptMessages,
                assistantPrefill: prefillForEngine,
                config: tunedConfig
            ) { [weak self] update in
                await MainActor.run {
                    guard let self else { return }
                    let combinedText = prefixPreservedOutsideWindow + update.textSoFar
                    finalText = combinedText
                    finalHitCeiling = update.hitTokenCeiling

                    self.conversations.updateMessage(id: assistantMessageId, in: threadId) { msg in
                        msg.content = combinedText
                        msg.tokensGenerated = (msg.tokensGenerated ?? 0) > update.tokensGenerated && !existingAssistantText.isEmpty
                            ? msg.tokensGenerated
                            : update.tokensGenerated
                        msg.tokensPerSecond = update.tokensPerSecond
                    }

                    if update.isFinished {
                        self.liveStatusLine = String(
                            format: "%.1f tok/s • %d/%d max tokens used",
                            update.tokensPerSecond,
                            update.tokensGenerated,
                            update.maxOutputTokensBudget
                        )
                    } else {
                        self.liveStatusLine = String(
                            format: "%@ • %.1f tok/s (%d tok)",
                            tunedConfig.taskProfile.rawValue,
                            update.tokensPerSecond,
                            update.tokensGenerated
                        )
                    }
                }
            }
        } catch {
            errorBannerMessage = error.localizedDescription
            liveStatusLine = "Inference error"
        }

        // Check coding completeness: if an unclosed ``` code fence remains, auto-continue seamlessly (up to 2 passes)
        var needsManualContinue = finalHitCeiling
        if tunedConfig.taskProfile == .productionCoding {
            let assessment = CodeCompletenessGuard.assess(text: finalText, hitTokenCeiling: finalHitCeiling)
            needsManualContinue = !assessment.isComplete
            if assessment.hasUnclosedCodeFence && autoContinueCodingEnabled && continuationDepth < 2 && errorBannerMessage == nil {
                conversations.persistNow()
                await runGenerationLoop(
                    threadId: threadId,
                    assistantMessageId: assistantMessageId,
                    tunedConfig: tunedConfig,
                    allocation: allocation,
                    existingAssistantText: finalText,
                    continuationDepth: continuationDepth + 1
                )
                return
            }
        }

        conversations.updateMessage(id: assistantMessageId, in: threadId) { msg in
            msg.needsContinuation = needsManualContinue
        }
        conversations.persistNow()
        isGenerating = false
    }
}
