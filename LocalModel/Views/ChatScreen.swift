import SwiftUI
import UIKit

struct ChatScreen: View {
    @EnvironmentObject private var chatVM: ChatViewModel
    @EnvironmentObject private var conversations: ConversationStore
    @EnvironmentObject private var downloadManager: ModelDownloadManager
    @EnvironmentObject private var memoryVault: MemoryVault

    let switchToHubAction: () -> Void

    @State private var showThreadsSheet = false
    @State private var showModelPickerSheet = false
    @FocusState private var isInputFocused: Bool

    private var currentThread: ConversationThread? {
        conversations.activeThread
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                headerStatusStrip

                if let banner = chatVM.errorBannerMessage {
                    HStack(spacing: 8) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(.yellow)
                        Text(banner)
                            .font(.caption)
                            .foregroundStyle(.white)
                        Spacer()
                        Button {
                            chatVM.errorBannerMessage = nil
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(.white.opacity(0.7))
                        }
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .background(Color.red.opacity(0.28))
                }

                messagesList

                composerBar
            }
            .background(Color(red: 0.04, green: 0.06, blue: 0.10).ignoresSafeArea())
            .navigationTitle(currentThread?.title ?? "LocalModel AI")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button {
                        showThreadsSheet = true
                    } label: {
                        Image(systemName: "sidebar.left")
                    }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    HStack(spacing: 12) {
                        if let thread = currentThread {
                            Menu {
                                ForEach(InferenceTaskMode.allCases) { mode in
                                    Button {
                                        conversations.setPreferredMode(mode, for: thread.id)
                                    } label: {
                                        Label(
                                            mode.rawValue,
                                            systemImage: thread.preferredTaskMode == mode ? "checkmark.circle.fill" : mode.iconName
                                        )
                                    }
                                }
                            } label: {
                                HStack(spacing: 4) {
                                    Image(systemName: thread.preferredTaskMode.iconName)
                                    Text(thread.preferredTaskMode.rawValue)
                                        .font(.caption.weight(.semibold))
                                }
                                .padding(.horizontal, 9)
                                .padding(.vertical, 5)
                                .background(Color.blue.opacity(0.20))
                                .clipShape(Capsule())
                            }
                        }

                        Button {
                            conversations.createNewThread()
                        } label: {
                            Image(systemName: "square.and.pencil")
                        }
                    }
                }
            }
            .sheet(isPresented: $showThreadsSheet) {
                ThreadsDrawerSheet()
            }
            .sheet(isPresented: $showModelPickerSheet) {
                QuickModelPickerSheet(openHubAction: {
                    showModelPickerSheet = false
                    switchToHubAction()
                })
            }
        }
    }

    private var headerStatusStrip: some View {
        HStack(spacing: 10) {
            Button {
                if downloadManager.installedModels.isEmpty {
                    switchToHubAction()
                } else {
                    showModelPickerSheet = true
                }
            } label: {
                HStack(spacing: 6) {
                    Circle()
                        .fill(chatVM.activeModel != nil ? Color.green : Color.orange)
                        .frame(width: 8, height: 8)
                    if chatVM.isLoadingModel {
                        ProgressView()
                            .scaleEffect(0.7)
                    }
                    Text(chatVM.activeModel?.displayTitle ?? "Download / Load HF Model")
                        .font(.caption.weight(.semibold))
                        .lineLimit(1)
                    Image(systemName: "chevron.down")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(Color.white.opacity(0.08))
                .clipShape(Capsule())
            }
            .buttonStyle(.plain)

            Spacer()

            if let alloc = chatVM.activeAllocation {
                HStack(spacing: 4) {
                    Image(systemName: "bolt.fill")
                        .font(.caption2)
                        .foregroundStyle(.cyan)
                    Text("\(alloc.targetContextWindow) Max Tok")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.cyan)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(Color.cyan.opacity(0.14))
                .clipShape(Capsule())
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(Color(red: 0.07, green: 0.09, blue: 0.14))
    }

    private var messagesList: some View {
        ScrollViewReader { proxy in
            ScrollView {
                let msgs = currentThread?.messages ?? []
                if msgs.isEmpty {
                    emptyWelcomeState
                        .padding(.top, 28)
                } else {
                    LazyVStack(spacing: 14) {
                        ForEach(msgs) { message in
                            MessageBubbleCard(
                                message: message,
                                onContinue: {
                                    Task { await chatVM.continueAssistantMessage(message) }
                                },
                                onSaveToMemory: {
                                    memoryVault.addMemory(
                                        title: "",
                                        content: String(message.content.prefix(320)),
                                        category: message.taskProfile == .productionCoding ? .codingStack : .projectFact,
                                        isPinned: false
                                    )
                                }
                            )
                            .id(message.id)
                        }
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 14)
                }
            }
            .scrollDismissesKeyboard(.interactively)
            .onChange(of: currentThread?.messages.last?.content) { _, _ in
                if let lastId = currentThread?.messages.last?.id {
                    proxy.scrollTo(lastId, anchor: .bottom)
                }
            }
        }
    }

    private var emptyWelcomeState: some View {
        VStack(spacing: 18) {
            Image(systemName: "sparkles.rectangle.stack.fill")
                .font(.system(size: 44))
                .foregroundStyle(
                    LinearGradient(
                        colors: [.cyan, .blue],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )

            Text("On-Device AI for iPhone 14 Pro Max")
                .font(.title3.weight(.bold))
                .multilineTextAlignment(.center)

            Text("Auto-tuned for zero repetition, anti-hallucination accuracy, complete production-ready code, maximum model tokens, and persistent memory.")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 24)

            if chatVM.activeModel == nil {
                Button {
                    switchToHubAction()
                } label: {
                    Label("Browse & Download Models on Hugging Face", systemImage: "arrow.down.circle.fill")
                        .font(.subheadline.weight(.semibold))
                        .padding(.horizontal, 18)
                        .padding(.vertical, 12)
                        .background(Color.blue)
                        .foregroundStyle(.white)
                        .clipShape(Capsule())
                }
            }

            VStack(alignment: .leading, spacing: 10) {
                Text("QUICK PROMPTS")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.secondary)

                ForEach([
                    "Build a complete, production-ready Swift async HTTP retry client with exponential backoff and unit tests.",
                    "Remember that my primary stack is Swift 6, Python FastAPI, and PostgreSQL, and I always want complete error handling.",
                    "Explain how quantized KV caching works on Apple A16 Metal without hallucinating unsupported specs."
                ], id: \.self) { sample in
                    Button {
                        chatVM.inputText = sample
                    } label: {
                        HStack {
                            Text(sample)
                                .font(.footnote)
                                .foregroundStyle(.white.opacity(0.9))
                                .multilineTextAlignment(.leading)
                            Spacer()
                            Image(systemName: "arrow.up.left")
                                .font(.caption)
                                .foregroundStyle(.cyan)
                        }
                        .padding(12)
                        .background(Color.white.opacity(0.06))
                        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 18)
            .padding(.top, 6)
        }
    }

    private var composerBar: some View {
        VStack(spacing: 6) {
            HStack {
                Text(chatVM.liveStatusLine)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                Spacer()
                if !memoryVault.entries.filter(\.isEnabled).isEmpty {
                    Label("\(memoryVault.entries.filter(\.isEnabled).count) memories active", systemImage: "brain")
                        .font(.caption2)
                        .foregroundStyle(.cyan.opacity(0.9))
                }
            }
            .padding(.horizontal, 16)

            HStack(alignment: .bottom, spacing: 10) {
                TextField("Ask anything or request production code…", text: $chatVM.inputText, axis: .vertical)
                    .lineLimit(1...6)
                    .focused($isInputFocused)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(Color.white.opacity(0.08))
                    .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))

                if chatVM.isGenerating {
                    Button {
                        chatVM.stopGeneration()
                    } label: {
                        Image(systemName: "stop.circle.fill")
                            .font(.system(size: 34))
                            .foregroundStyle(.red)
                    }
                } else {
                    Button {
                        isInputFocused = false
                        Task { await chatVM.sendPrompt() }
                    } label: {
                        Image(systemName: "arrow.up.circle.fill")
                            .font(.system(size: 34))
                            .foregroundStyle(
                                chatVM.inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                    ? Color.gray.opacity(0.45)
                                    : Color.blue
                            )
                    }
                    .disabled(chatVM.inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
            .padding(.horizontal, 12)
            .padding(.bottom, 10)
        }
        .padding(.top, 8)
        .background(Color(red: 0.07, green: 0.09, blue: 0.14))
    }
}

private struct MessageBubbleCard: View {
    let message: ChatMessage
    let onContinue: () -> Void
    let onSaveToMemory: () -> Void

    @State private var showTuningDetail = false
    @State private var showRecalledMemories = false

    var body: some View {
        VStack(alignment: message.role == .user ? .trailing : .leading, spacing: 6) {
            if message.role == .user {
                Text(message.content)
                    .font(.system(size: 16))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(
                        LinearGradient(
                            colors: [Color(red: 0.16, green: 0.42, blue: 0.86), Color(red: 0.12, green: 0.32, blue: 0.72)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                    .frame(maxWidth: 330, alignment: .trailing)
                    .contextMenu {
                        Button {
                            UIPasteboard.general.string = message.content
                        } label: {
                            Label("Copy Message", systemImage: "doc.on.doc")
                        }
                        Button {
                            onSaveToMemory()
                        } label: {
                            Label("Save to Memory Vault", systemImage: "brain")
                        }
                    }
            } else {
                VStack(alignment: .leading, spacing: 8) {
                    // Metadata badges row
                    HStack(spacing: 6) {
                        if let profile = message.taskProfile {
                            Label(
                                profile.rawValue,
                                systemImage: profile == .productionCoding ? "chevron.left.forwardslash.chevron.right" : "checkmark.shield.fill"
                            )
                            .font(.caption2.weight(.semibold))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(profile == .productionCoding ? Color.cyan.opacity(0.18) : Color.green.opacity(0.18))
                            .foregroundStyle(profile == .productionCoding ? .cyan : .green)
                            .clipShape(Capsule())
                        }

                        if !message.referencedMemoryTitles.isEmpty {
                            Button {
                                withAnimation { showRecalledMemories.toggle() }
                            } label: {
                                Label("\(message.referencedMemoryTitles.count) memories referred", systemImage: "brain.fill")
                                    .font(.caption2.weight(.medium))
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 3)
                                    .background(Color.purple.opacity(0.20))
                                    .foregroundStyle(Color(red: 0.85, green: 0.70, blue: 1.0))
                                    .clipShape(Capsule())
                            }
                            .buttonStyle(.plain)
                        }

                        Spacer()
                    }

                    if showRecalledMemories && !message.referencedMemoryTitles.isEmpty {
                        VStack(alignment: .leading, spacing: 3) {
                            Text("Referred to Saved Memory:")
                                .font(.caption2.weight(.bold))
                                .foregroundStyle(.secondary)
                            ForEach(message.referencedMemoryTitles, id: \.self) { title in
                                Text("• \(title)")
                                    .font(.caption2)
                                    .foregroundStyle(.white.opacity(0.82))
                            }
                        }
                        .padding(8)
                        .background(Color.purple.opacity(0.12))
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                    }

                    if message.content.isEmpty {
                        HStack(spacing: 8) {
                            ProgressView()
                            Text("Evaluating prompt & generating with Metal…")
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                        }
                        .padding(.vertical, 6)
                    } else {
                        MarkdownCodeRendererView(rawText: message.content)
                    }

                    if message.needsContinuation {
                        Button {
                            onContinue()
                        } label: {
                            Label("Continue Generation (Complete Remaining Output)", systemImage: "arrow.clockwise.circle.fill")
                                .font(.caption.weight(.semibold))
                                .padding(.horizontal, 12)
                                .padding(.vertical, 7)
                                .background(Color.cyan.opacity(0.22))
                                .foregroundStyle(.cyan)
                                .clipShape(Capsule())
                        }
                        .buttonStyle(.plain)
                    }

                    // Footer telemetry & tuning rationale toggle
                    HStack(spacing: 10) {
                        if let model = message.modelName {
                            Text(model)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }
                        if let tps = message.tokensPerSecond, let count = message.tokensGenerated {
                            Text(String(format: "• %d tok @ %.1f tok/s", count, tps))
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        if message.tuningSummary != nil {
                            Button {
                                withAnimation { showTuningDetail.toggle() }
                            } label: {
                                Image(systemName: "slider.horizontal.2.square")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        Button {
                            UIPasteboard.general.string = message.content
                        } label: {
                            Image(systemName: "doc.on.doc")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Button {
                            onSaveToMemory()
                        } label: {
                            Image(systemName: "bookmark")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .padding(.top, 2)

                    if showTuningDetail, let summary = message.tuningSummary {
                        Text(summary)
                            .font(.caption2)
                            .foregroundStyle(.cyan.opacity(0.9))
                            .padding(8)
                            .background(Color.cyan.opacity(0.08))
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                    }
                }
                .padding(13)
                .background(Color.white.opacity(0.06))
                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .stroke(Color.white.opacity(0.07), lineWidth: 1)
                )
            }
        }
        .frame(maxWidth: .infinity, alignment: message.role == .user ? .trailing : .leading)
    }
}

private struct ThreadsDrawerSheet: View {
    @EnvironmentObject private var conversations: ConversationStore
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                ForEach(conversations.threads) { thread in
                    Button {
                        conversations.selectThread(thread.id)
                        dismiss()
                    } label: {
                        HStack {
                            VStack(alignment: .leading, spacing: 4) {
                                Text(thread.title)
                                    .font(.subheadline.weight(.semibold))
                                    .foregroundStyle(.white)
                                Text("\(thread.messages.count) messages • \(thread.updatedAt.formatted(date: .abbreviated, time: .shortened))")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                            if conversations.activeThreadId == thread.id {
                                Image(systemName: "checkmark.circle.fill")
                                    .foregroundStyle(.blue)
                            }
                        }
                    }
                }
                .onDelete { offsets in
                    let ids = offsets.map { conversations.threads[$0].id }
                    for id in ids {
                        conversations.deleteThread(id)
                    }
                }
            }
            .navigationTitle("Saved Conversations")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button("Close") { dismiss() }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        conversations.createNewThread()
                        dismiss()
                    } label: {
                        Label("New Chat", systemImage: "plus")
                    }
                }
            }
        }
    }
}

private struct QuickModelPickerSheet: View {
    @EnvironmentObject private var downloadManager: ModelDownloadManager
    @EnvironmentObject private var chatVM: ChatViewModel
    @Environment(\.dismiss) private var dismiss
    let openHubAction: () -> Void

    var body: some View {
        NavigationStack {
            List {
                Section("Installed Local Models") {
                    ForEach(downloadManager.installedModels) { model in
                        Button {
                            Task {
                                await chatVM.loadSelectedModel(model)
                                dismiss()
                            }
                        } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(model.displayTitle)
                                        .font(.subheadline.weight(.semibold))
                                        .foregroundStyle(.white)
                                    Text("\(model.quantization) • \(model.formattedSize)")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                if chatVM.activeModel?.id == model.id {
                                    Image(systemName: "checkmark.circle.fill")
                                        .foregroundStyle(.green)
                                }
                            }
                        }
                    }
                }

                Section {
                    Button {
                        openHubAction()
                    } label: {
                        Label("Download More Models from Hugging Face", systemImage: "globe.americas.fill")
                    }
                }
            }
            .navigationTitle("Switch AI Model")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }
}
