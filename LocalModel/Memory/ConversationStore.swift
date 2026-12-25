import Foundation

enum MessageRole: String, Codable, Sendable {
    case system
    case user
    case assistant
}

struct ChatMessage: Identifiable, Codable, Equatable, Sendable {
    let id: UUID
    let role: MessageRole
    var content: String
    let createdAt: Date
    var taskProfile: ResolvedTaskProfile?
    var modelName: String?
    var tokensGenerated: Int?
    var tokensPerSecond: Double?
    var contextWindowUsed: Int32?
    var referencedMemoryTitles: [String]
    var tuningSummary: String?
    var needsContinuation: Bool

    init(
        id: UUID = UUID(),
        role: MessageRole,
        content: String,
        createdAt: Date = Date(),
        taskProfile: ResolvedTaskProfile? = nil,
        modelName: String? = nil,
        tokensGenerated: Int? = nil,
        tokensPerSecond: Double? = nil,
        contextWindowUsed: Int32? = nil,
        referencedMemoryTitles: [String] = [],
        tuningSummary: String? = nil,
        needsContinuation: Bool = false
    ) {
        self.id = id
        self.role = role
        self.content = content
        self.createdAt = createdAt
        self.taskProfile = taskProfile
        self.modelName = modelName
        self.tokensGenerated = tokensGenerated
        self.tokensPerSecond = tokensPerSecond
        self.contextWindowUsed = contextWindowUsed
        self.referencedMemoryTitles = referencedMemoryTitles
        self.tuningSummary = tuningSummary
        self.needsContinuation = needsContinuation
    }
}

struct ConversationThread: Identifiable, Codable, Equatable, Sendable {
    let id: UUID
    var title: String
    let createdAt: Date
    var updatedAt: Date
    var messages: [ChatMessage]
    var rollingSummary: String
    var preferredTaskMode: InferenceTaskMode

    init(
        id: UUID = UUID(),
        title: String = "New Conversation",
        createdAt: Date = Date(),
        updatedAt: Date = Date(),
        messages: [ChatMessage] = [],
        rollingSummary: String = "",
        preferredTaskMode: InferenceTaskMode = .auto
    ) {
        self.id = id
        self.title = title
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.messages = messages
        self.rollingSummary = rollingSummary
        self.preferredTaskMode = preferredTaskMode
    }
}

/// Persistent multi-thread conversation store with rolling context memory compaction so long sessions stay intact.
@MainActor
final class ConversationStore: ObservableObject {
    static let shared = ConversationStore()

    @Published private(set) var threads: [ConversationThread] = []
    @Published var activeThreadId: UUID?

    nonisolated private static var storageURL: URL {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        try? FileManager.default.createDirectory(at: support, withIntermediateDirectories: true)
        return support.appendingPathComponent("Conversations.json")
    }

    private init() {
        load()
        if threads.isEmpty {
            let initial = ConversationThread()
            threads = [initial]
            activeThreadId = initial.id
            save()
        } else if activeThreadId == nil {
            activeThreadId = threads.first?.id
        }
    }

    var activeThread: ConversationThread? {
        guard let id = activeThreadId else { return threads.first }
        return threads.first(where: { $0.id == id }) ?? threads.first
    }

    @discardableResult
    func createNewThread(mode: InferenceTaskMode = .auto) -> ConversationThread {
        let thread = ConversationThread(preferredTaskMode: mode)
        threads.insert(thread, at: 0)
        activeThreadId = thread.id
        save()
        return thread
    }

    func selectThread(_ id: UUID) {
        activeThreadId = id
    }

    func deleteThread(_ id: UUID) {
        threads.removeAll { $0.id == id }
        if threads.isEmpty {
            let fresh = ConversationThread()
            threads = [fresh]
            activeThreadId = fresh.id
        } else if activeThreadId == id {
            activeThreadId = threads.first?.id
        }
        save()
    }

    func setPreferredMode(_ mode: InferenceTaskMode, for threadId: UUID) {
        guard let idx = threads.firstIndex(where: { $0.id == threadId }) else { return }
        threads[idx].preferredTaskMode = mode
        save()
    }

    func appendMessage(_ message: ChatMessage, to threadId: UUID) {
        guard let idx = threads.firstIndex(where: { $0.id == threadId }) else { return }
        threads[idx].messages.append(message)
        threads[idx].updatedAt = Date()

        if message.role == .user && (threads[idx].title == "New Conversation" || threads[idx].messages.count <= 2) {
            threads[idx].title = Self.generateTitle(from: message.content)
        }
        save()
    }

    func updateMessage(
        id messageId: UUID,
        in threadId: UUID,
        mutate: (inout ChatMessage) -> Void
    ) {
        guard let tIdx = threads.firstIndex(where: { $0.id == threadId }),
              let mIdx = threads[tIdx].messages.firstIndex(where: { $0.id == messageId }) else { return }
        mutate(&threads[tIdx].messages[mIdx])
        threads[tIdx].updatedAt = Date()
    }

    func persistNow() {
        save()
    }

    /// Builds a history window that fits within `maxHistoryCharacters` while compacting older messages into durable session memory.
    func buildContextMessages(
        for threadId: UUID,
        excludingMessageId: UUID? = nil,
        maxHistoryCharacters: Int
    ) -> (rollingSummary: String, recentTurns: [(role: String, content: String)]) {
        guard let idx = threads.firstIndex(where: { $0.id == threadId }) else {
            return ("", [])
        }
        let allMessages = threads[idx].messages.filter {
            $0.id != excludingMessageId && !$0.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }

        var chosenReversed: [(role: String, content: String)] = []
        var usedChars = 0
        var droppedMessages: [ChatMessage] = []

        for msg in allMessages.reversed() {
            let roleStr = msg.role == .user ? "user" : "assistant"
            let len = msg.content.count
            if usedChars + len > maxHistoryCharacters && !chosenReversed.isEmpty {
                droppedMessages.insert(msg, at: 0)
            } else {
                chosenReversed.append((role: roleStr, content: msg.content))
                usedChars += len
            }
        }

        var summary = threads[idx].rollingSummary
        if !droppedMessages.isEmpty {
            let condensed = droppedMessages.suffix(8).map { msg -> String in
                let tag = msg.role == .user ? "User asked" : "Assistant answered"
                let snippet = msg.content
                    .replacingOccurrences(of: "\n", with: " ")
                    .prefix(160)
                return "• \(tag): \(snippet)"
            }.joined(separator: "\n")

            if !condensed.isEmpty && summary != condensed {
                summary = condensed
                threads[idx].rollingSummary = summary
                save()
            }
        }

        return (summary, chosenReversed.reversed())
    }

    private static func generateTitle(from prompt: String) -> String {
        let firstLine = prompt
            .components(separatedBy: .newlines)
            .first { !$0.trimmingCharacters(in: .whitespaces).isEmpty } ?? prompt
        let cleaned = firstLine.trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.count <= 38 {
            return cleaned
        }
        return String(cleaned.prefix(38)) + "…"
    }

    private func load() {
        guard let data = try? Data(contentsOf: Self.storageURL),
              let decoded = try? JSONDecoder().decode([ConversationThread].self, from: data) else {
            return
        }
        self.threads = decoded.sorted { $0.updatedAt > $1.updatedAt }
    }

    private func save() {
        if let data = try? JSONEncoder().encode(threads) {
            try? data.write(to: Self.storageURL, options: .atomic)
        }
    }
}
